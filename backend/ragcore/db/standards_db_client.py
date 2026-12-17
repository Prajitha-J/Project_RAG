"""
standards_db_client.py — Data-access layer for the STANDARDS standards corpus
(ISSAI/IAASB/STANDARDS-P/GUID pronouncements), mirroring ragcore_db_client.py's
exact pattern (connection pool, parameterized SQL, pgvector cosine search)
against a DIFFERENT set of tables in the same `ragcore` Postgres database --
no new connection config needed, same config.RAGCORE_DB_*.

Three tables back this client:
  - standards_chunks (13,107 rows, one per section): chunk_id, doc_id, doc_name,
    issai_number, document_type, title, subtitle, section_number,
    subsection_number, clause, sub_clause, content, has_figure, figure(jsonb),
    has_table, table(jsonb), ref(jsonb), section_id, section_level,
    source_page, page_start, page_end, embedding (pgvector, bge-m3,
    1024-dim), source_corpus (which of the 33 original tables a row came
    from -- 'legacy_issai' or a GUID/STANDARDS-P doc_id -- kept for audit
    trail, not used in queries). Built this session by consolidating the
    legacy `issai_chunks` table (17 docs) with 32 separate per-document
    tables (`GUID5090_Chunks`, `STANDARDSP1_Chunks`, etc.) into one table,
    the same shape `audit_chunks` already uses for RAGCORE.
  - standards_doc_metadata (49 rows, one per document): doc_id, doc_name,
    document_type ('Principles'|'Standards'|'GUID'|'STANDARDS-P'|'ISQM'|...),
    issai_number, layer, primary_audit_type, chunk_count. `layer` and
    `primary_audit_type` encode the document's place in STANDARDS's own
    layered-rulebook structure (see inter_issai_metadata below) --
    "1"=STANDARDS-P (constitutional), "2"=general ISSAI principles,
    "3"=per-type ISSAI principles, "4"=per-type detailed ISSAI standards,
    "5"=GUID (extra guidance, some type-specific, some cross-cutting).
  - inter_issai_metadata (211 rows): the CITATION GRAPH between these
    documents -- from_doc_id cites to_doc_id, with each side's own
    layer/audit_type and an excerpt of the citing text (example_context).
    This is what get_related_pronouncements traverses -- the only way to
    answer "what does GUID-5100 build on" is real graph traversal, a flat
    vector search can't reconstruct that chain.

Asset retrieval reuses the existing issai_asset_narration/
issai_asset_context_narration tables (already span all three sources,
disambiguated by doc_id prefix) -- same MinIO bucket (ragcore-issai) as the
original ISSAI asset ingestion.
"""
import logging
import threading
from typing import Any

import psycopg2
import psycopg2.extras
from ragcore.db import chunk_tables
from ragcore.db import db_gateway
from psycopg2.pool import ThreadedConnectionPool

from ragcore.core.config import (
    RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME, RAGCORE_DB_USER, RAGCORE_DB_PASSWORD,
    RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX, RAGCORE_DB_TIMEOUT,
    RAGCORE_DB_DEFAULT_TOP_K, RAGCORE_DB_MAX_TOP_K,
    RAGCORE_MINIO_ENDPOINT, RAGCORE_MINIO_USE_SSL, RAGCORE_MINIO_ISSAI_BUCKET,
)

logger = logging.getLogger(__name__)

TOP_K = RAGCORE_DB_DEFAULT_TOP_K


def _resolve_top_k(requested: int | None) -> int:
    k = requested if requested is not None else TOP_K
    return max(1, min(k, RAGCORE_DB_MAX_TOP_K))


# Asset-boosted re-ranking (see search_standards_chunks docstring): how much
# wider than the requested top_k the initial chunk-embedding candidate pool
# is fetched, so a chunk with a mediocre own-text score but a strong
# attached-asset score still has a chance to surface after re-ranking.
WIDE_POOL_MULTIPLIER = 4
WIDE_POOL_MIN = 100
WIDE_POOL_MAX = 400




# ═══════════════════════════════════════════════════════════════════════════════
# Connection pool -- same ragcore DB as ragcore_db_client, so a SEPARATE pool
# here is deliberate (not sharing ragcore_db_client._pool): each module owns
# its own pool the way audit_db_client/ragcore_db_client already do, keeps
# the two modules independent so neither's connection churn affects the
# other's, and avoids the two clients quietly depending on each other's
# internals.
# ═══════════════════════════════════════════════════════════════════════════════

def _make_pool() -> ThreadedConnectionPool:
    pool = ThreadedConnectionPool(
        minconn=RAGCORE_DB_POOL_MIN,
        maxconn=RAGCORE_DB_POOL_MAX,
        host=RAGCORE_DB_HOST,
        port=RAGCORE_DB_PORT,
        user=RAGCORE_DB_USER,
        password=RAGCORE_DB_PASSWORD,
        dbname=RAGCORE_DB_NAME,
        connect_timeout=RAGCORE_DB_TIMEOUT,
    )
    logger.info(
        "Connected to RAGCORE_DB (Postgres) at %s:%s/%s for STANDARDS corpus (pool %d-%d)",
        RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME,
        RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX,
    )
    return pool


_db = db_gateway.ResilientPool("standards", _make_pool)   # stale-connection recovery and visible failure live in db_gateway


def _query(sql: str, params: list | tuple = ()) -> list[dict]:
    return _db.run(sql, params)


# standards_chunks.embedding has an ivfflat ANN index (100 lists) -- Postgres'
# session default ivfflat.probes=1 only searches ~1% of the table's
# clusters, which SILENTLY drops rows from the result set entirely rather
# than just ranking them lower. Confirmed live as the actual root cause
# behind a "sometimes it finds the right document, sometimes it doesn't"
# bug: the same real, on-topic chunk (GUID5100-110, cosine score 0.68,
# nowhere near irrelevant) was completely absent from a 400-row ORDER BY
# ... LIMIT 400 fetch at probes=1 (only 168 rows even came back -- not a
# ranking loss, a genuine missing-candidate bug), and present at probes=10+
# every time. No amount of widening top_k or re-ranking can recover a
# candidate the ANN index itself never returned. probes=20 (empirically
# ~40ms for this table, negligible) is used for every ANN vector search
# against standards_chunks -- SET is session-scoped, so this is issued fresh
# on whichever pooled connection serves the call rather than assumed to
# have been set once globally.
ANN_PROBES = 20


def _query_ann(sql: str, params: list | tuple = (), probes: int = ANN_PROBES, pool_size: int | None = None) -> list[dict]:
    """Every ANN vector search against standards_chunks: the ivfflat probes setting (original table) and, when `pool_size` is
    given, the HNSW settings (the _v2 table) are issued on the same connection, right before the query."""
    sets = [("SET ivfflat.probes = %s", [probes])] + (db_gateway.ann_settings(pool_size) if pool_size else [])
    return _db.run(sql, params, session_sets=sets)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


# ═══════════════════════════════════════════════════════════════════════════════
# Filter → SQL WHERE builder (parameterized)
# ═══════════════════════════════════════════════════════════════════════════════

# field_name (as the understander's normalize_standards_filters calls it) -> (table alias, column)
_FIELD_TO_TABLE_COLUMN = {
    "document_type": ("d", "document_type"),
    # pronouncement_family is a real, backfilled column (added and
    # populated directly from this corpus's own source folder structure --
    # Documents_WG/STANDARDS pronouncements/{GUID,STANDARDS P,ISSAI} -- 49/49
    # documents matched by filename, zero unmatched) holding exactly the
    # three real top-level categories the corpus is organized into: "GUID"
    # (27), "STANDARDS-P" (5), "ISSAI" (17). This is DIFFERENT from
    # document_type, which for the 17 ISSAI-folder documents instead holds
    # a finer sub-classification (Principles/Standards/Guidelines/ISQM/
    # ISSA/ISRS/Preface) -- there is no single document_type value that
    # means "the whole ISSAI folder", which is exactly why a query asking
    # for "how many ISSAI documents" needs this separate, real column
    # rather than a value invented at query time.
    "pronouncement_family": ("d", "pronouncement_family"),
    # framework_scope/ifpp_category: real, backfilled columns implementing
    # the IFPP/Non-IFPP authority taxonomy (see
    # IFPP_and_Non_IFPP_Taxonomy_for_RAG.md at the project root) --
    # framework_scope is "IFPP" (a current, official STANDARDS professional
    # pronouncement) or "NON_IFPP" (everything else -- handbooks, research,
    # supplementary material). ifpp_category is which of the three real
    # IFPP categories (STANDARDS-P/ISSAI/GUID) an IFPP document belongs to,
    # null for NON_IFPP documents. NOTE this is NOT the same split as
    # pronouncement_family: of the 17 "ISSAI-folder" documents, only the 11
    # that carry a real ISSAI number (ISSAI-100/130/140/150/200/300/400/
    # 2000/3000/4000) are actually IFPP -- the other 6 (the 5 IAASB
    # Handbook volumes plus the general "Financial Auditing Standards"
    # doc) are the underlying source material those standards are built
    # from, not themselves a numbered ISSAI pronouncement, so they're
    # framework_scope=NON_IFPP per the taxonomy's own rule that a document
    # isn't IFPP just because it's "based on"/related to an ISSAI.
    "framework_scope": ("d", "framework_scope"),
    "ifpp_category": ("d", "ifpp_category"),
    "issai_number": ("d", "issai_number"),
    "layer": ("d", "layer"),
    "audit_type": ("d", "primary_audit_type"),
    "doc_id": ("c", "doc_id"),
    "doc_title": ("d", "doc_name"),
    "section_level": ("c", "section_level"),
}
_TABLE_ALIAS = {"standards_doc_metadata": "d", "standards_chunks": "c"}


IFPP_SCOPE = "IFPP"            # framework_scope of STANDARDS's formal pronouncements (IFPP_and_Non_IFPP_Taxonomy_for_RAG.md)
NON_IFPP_GROUP = "Non-IFPP"    # how a grouped count labels documents outside the IFPP


def _has(val) -> bool:
    return val is not None and str(val) not in ("None", "null", "")


def _build_standards_where(norm_filters: dict | None) -> tuple[str, list]:
    """d = standards_doc_metadata, c = standards_chunks (aliases used by every
    query below) -- same _eq/_bool_filter pattern as
    ragcore_db_client._build_ragcore_where, scoped to this corpus's own
    fields (no country/sai_name/language/publication_year -- those don't
    apply to a standards corpus)."""
    if not norm_filters:
        return "", []

    clauses: list[str] = []
    params: list = []

    def _eq(col: str, key: str):
        val = norm_filters.get(key)
        if val is not None and str(val) not in ("None", "null", ""):
            clauses.append(f"{col} = %s")
            params.append(val)

    def _bool_filter(col: str, key: str):
        val = norm_filters.get(key)
        if val is None or str(val).strip().lower() in ("none", "null", ""):
            return
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "1", "yes")
        clauses.append(f"{col} = %s")
        params.append(bool(val))

    _eq("d.document_type", "document_type")
    _eq("d.pronouncement_family", "pronouncement_family")
    # A pronouncement family (ISSAI, GUID, STANDARDS-P) exists only within the IFPP: documents outside it that carry a
    # family label -- confirmed 2026-10-30: the five IAASB Handbook volumes and one financial-standards file are
    # labelled ISSAI but scoped NON_IFPP -- are supplementary material, not that family's pronouncements.
    if _has(norm_filters.get("pronouncement_family")) and not _has(norm_filters.get("framework_scope")):
        clauses.append("d.framework_scope = %s")
        params.append(IFPP_SCOPE)
    _eq("d.framework_scope", "framework_scope")
    _eq("d.ifpp_category", "ifpp_category")
    _eq("d.issai_number", "issai_number")
    _eq("d.layer", "layer")
    _eq("d.primary_audit_type", "audit_type")
    _eq("c.doc_id", "doc_id")
    _title = norm_filters.get("doc_title")
    if _title is not None and str(_title) not in ("None", "null", ""):
        clauses.append(chunk_tables.title_match_sql("d.doc_name"))  # quote style and case ignored, see title_match_sql
        params.append(_title)
    _doc_ids = norm_filters.get("doc_ids")   # a set of documents resolved by the canonical registry (registry.documents_matching)
    if isinstance(_doc_ids, (list, tuple, set)):
        clauses.append("c.doc_id = ANY(%s)")   # an empty set matches nothing, on purpose: no document satisfies the attributes
        params.append(list(_doc_ids))
    _eq("c.section_level", "section_level")
    _bool_filter("c.has_table", "has_table")
    _bool_filter("c.has_figure", "has_figure")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


_HIT_SELECT_COLUMNS = """
    c.chunk_id, c.doc_id, d.doc_name AS doc_title, d.document_type AS doc_type,
    d.pronouncement_family, d.framework_scope, d.ifpp_category, d.issai_number, d.layer, d.primary_audit_type AS audit_type,
    c.title, c.subtitle, c.content, c.figure AS figures, c."table",
    c.section_id, c.section_level, c.has_table, c.has_figure, c.source_page,
    c.page_start, c.page_end
""" + chunk_tables.citation_select("c")

# See ragcore_db_client._hoist_doc_level_fields's docstring -- same helper,
# duplicated per corpus (this file's own established pattern) since each
# corpus's own DB module is self-contained. No hardcoded field list: a
# field only gets hoisted if it's actually identical across every row.
def _hoist_doc_level_fields(rows: list[dict]) -> tuple[dict, list[dict]]:
    if not rows:
        return {}, []
    first = rows[0]
    doc_meta = {
        k: v for k, v in first.items()
        if not isinstance(v, list) and all(r.get(k) == v for r in rows)
    }
    chunks = [{k: v for k, v in r.items() if k not in doc_meta} for r in rows]
    return doc_meta, chunks


# ═══════════════════════════════════════════════════════════════════════════════
# Asset retrieval (issai_asset_narration / issai_asset_context_narration) --
# same tables the original ISSAI/GUID/STANDARDS-P asset ingestion already
# populated this session, just queried by the new doc_id/chunk_id space.
# ═══════════════════════════════════════════════════════════════════════════════

def _minio_url(bucket: str, key: str) -> str:
    scheme = "https" if RAGCORE_MINIO_USE_SSL else "http"
    return f"{scheme}://{RAGCORE_MINIO_ENDPOINT}/{bucket}/{key}"


def _image_filenames(tables_or_figures: list[dict] | list[str] | None) -> list[str]:
    """standards_chunks.figure/table entries are plain filename strings
    (e.g. 'page015_figure_01.png'), unlike RAGCORE's {image:...} dicts --
    see the ingestion scripts from this session's GUID/STANDARDS-P work."""
    out = []
    for entry in tables_or_figures or []:
        if isinstance(entry, str) and entry:
            out.append(entry.rsplit("/", 1)[-1])
        elif isinstance(entry, dict) and entry.get("image"):
            out.append(entry["image"].rsplit("/", 1)[-1])
    return out


def get_chunk_assets(doc_id: str, chunk_id: str) -> list[dict]:
    """Every real table/figure belonging to one STANDARDS chunk -- matched by
    (doc_id, image filename) against issai_asset_narration, same
    filename-is-ground-truth principle as ragcore_db_client.get_chunk_assets."""
    chunk_rows = _query(
        'SELECT "table", figure FROM standards_chunks WHERE doc_id = %s AND chunk_id = %s',
        [doc_id, chunk_id],
    )
    if not chunk_rows:
        return []
    filenames = _image_filenames(chunk_rows[0]["table"]) + _image_filenames(chunk_rows[0]["figure"])
    if not filenames:
        return []
    sql = """
        SELECT n.asset_id, n.asset_type, n.image_path, n.html_path, n.narration
        FROM issai_asset_narration n
        WHERE n.doc_id = %s AND substring(n.image_path from '[^/]+$') = ANY(%s)
        ORDER BY n.asset_type, n.asset_id
    """
    rows = _query(sql, [doc_id, filenames])
    for r in rows:
        r["image_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['image_path']}")
        if r.get("html_path"):
            r["html_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['html_path']}")
    return rows


def _attach_assets(hits: list[dict], query_vector: list[float] | None = None, min_relevance: float = 0.3) -> None:
    """Same batch-fetch + relevance-gating pattern as
    ragcore_db_client._attach_assets -- has_table/has_figure true means SOME
    asset is on that chunk, not that it's relevant to the current query;
    query_vector, when given, gates attachment by cosine similarity
    against each candidate's own narration_embedding."""
    for h in hits:
        h["assets"] = []

    pairs: list[tuple[str, str]] = []
    pair_to_hits: dict[tuple[str, str], list[dict]] = {}
    for h in hits:
        if not (h.get("has_table") or h.get("has_figure")):
            continue
        for fn in _image_filenames(h.get("table")) + _image_filenames(h.get("figures")):
            key = (h["doc_id"], fn)
            pairs.append(key)
            pair_to_hits.setdefault(key, []).append(h)

    if not pairs:
        return

    doc_ids = [p[0] for p in set(pairs)]
    filenames = [p[1] for p in set(pairs)]
    if query_vector is not None:
        vec = _vector_literal(query_vector)
        sql = """
            SELECT n.doc_id, substring(n.image_path from '[^/]+$') AS filename,
                   n.asset_id, n.asset_type, n.image_path, n.html_path, n.narration,
                   1 - (n.narration_embedding <=> %s::vector) AS relevance_score
            FROM issai_asset_narration n
            WHERE (n.doc_id, substring(n.image_path from '[^/]+$')) IN (
                SELECT * FROM unnest(%s::text[], %s::text[])
            )
            ORDER BY n.asset_type, n.asset_id
        """
        rows = _query(sql, [vec, doc_ids, filenames])
    else:
        sql = """
            SELECT n.doc_id, substring(n.image_path from '[^/]+$') AS filename,
                   n.asset_id, n.asset_type, n.image_path, n.html_path, n.narration
            FROM issai_asset_narration n
            WHERE (n.doc_id, substring(n.image_path from '[^/]+$')) IN (
                SELECT * FROM unnest(%s::text[], %s::text[])
            )
            ORDER BY n.asset_type, n.asset_id
        """
        rows = _query(sql, [doc_ids, filenames])

    for r in rows:
        if query_vector is not None and r.get("relevance_score", 1.0) < min_relevance:
            continue
        if "relevance_score" in r and r["relevance_score"] is not None:
            r["relevance_score"] = float(r["relevance_score"])
        r["image_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['image_path']}")
        if r.get("html_path"):
            r["html_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['html_path']}")
        key = (r.pop("doc_id"), r.pop("filename"))
        for h in pair_to_hits.get(key, []):
            h["assets"].append(dict(r))


_RRF_K = 60  # same de-facto standard constant used for the vector+BM25 fusion above


def _order_by_rrf(rows: list[dict]) -> list[dict]:
    """Final ordering is the hybrid SQL's own vector+BM25 RRF score, no
    cross-encoder pass; an attached asset's relevance only breaks exact
    ties -- see ragcore_db_client._order_by_rrf. Duplicated per-module,
    matching this codebase's pattern of each corpus client owning its own
    logic."""
    def _best_asset(r: dict) -> float:
        return max(((a.get("relevance_score") or 0.0) for a in r.get("assets") or []), default=0.0)

    rows.sort(key=lambda r: (r["score"], _best_asset(r)), reverse=True)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# Vector search
# ═══════════════════════════════════════════════════════════════════════════════

def search_standards_chunks(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Cosine-similarity search over standards_chunks.embedding, filtered via
    standards_doc_metadata (doc-level: document_type/issai_number/layer/
    audit_type) + standards_chunks (chunk-level: section_level/has_table/
    has_figure) per norm_filters. Every hit with has_table/has_figure=true
    gets its real asset content auto-attached under hit["assets"] (see
    _attach_assets), same switch-diversion-free pattern RAGCORE search_chunks
    uses (no key_summary/full_content mode split here -- these documents'
    chunks are short reference text, not multi-thousand-character audit
    report sections, so returning full content directly is fine).

    ASSET-BOOSTED RE-RANKING: a chunk's OWN embedding is built from its raw
    text -- for a chunk whose real content is mostly a flowchart/table (OCR'd
    as short disconnected labels, not prose), that embeds weakly against a
    naturally-phrased query even when the chunk is the exact right answer,
    while the SAME figure's narration (deliberately written as fluent
    descriptive prose) embeds strongly. Confirmed live as a real miss: a
    chunk holding the corpus's only "Audit Design Matrix" example figure
    scored ~0.55 on its own text against "generate a sample audit design
    matrix" and got crowded out of the top-25 by ~300 OTHER chunks sharing
    the same general audit-methodology vocabulary (GUID-3910/3920,
    ISSAI-3000/4000 all explain the same objective->questions->criteria-
    >evidence->findings terminology repeatedly) -- while that exact figure's
    own narration scored 0.66, #1 by a wide margin, against the same query.

    So this widens the initial candidate pool (WIDE_POOL_MULTIPLIER x the
    requested top_k) instead of taking the requested top_k directly from
    chunk-embedding order alone, computes each candidate's real attached-
    asset relevance (already needed for _attach_assets' own gating, reused
    here rather than computed twice), and uses it to break ties in the
    final RRF order (see _order_by_rrf) before truncating to top_k.

    RANKING: ANN + BM25 fused by Reciprocal Rank Fusion, no cross-encoder
    -- see ragcore_db_client.search_chunks. The BM25 leg matters most here:
    exact ISSAI/GUID/STANDARDS-P numbers and titles are the kind of precise
    term cosine similarity alone under-ranks when many documents share the
    same boilerplate. Each hit carries vector_similarity and text_rank.

    If query_vector isn't supplied, embeds query_text via the same bge-m3
    endpoint used at ingestion (llm_client.get_embedding).
    """
    if query_vector is None:
        if not query_text:
            logger.warning("search_standards_chunks called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_standards_where(norm_filters)
    vec = _vector_literal(query_vector)

    pool_size = min(max(k * WIDE_POOL_MULTIPLIER, WIDE_POOL_MIN), WIDE_POOL_MAX)
    if query_text:
        # HYBRID: pgvector cosine fused with Postgres full-text search via
        # Reciprocal Rank Fusion -- same reasoning as ragcore_db_client.
        # search_chunks' own hybrid path. Especially relevant here: exact
        # ISSAI/GUID/STANDARDS-P numbers and citations are exactly the kind
        # of precise term pure cosine similarity structurally under-ranks.
        # Still runs through _query_ann (ivfflat.probes set) since the
        # vector_ranked CTE still does a real ANN ORDER BY.
        # BM25 leg: any query word matches, scored by corpus-wide IDF -- see corpus_bm25.
        from ragcore.retrieval.corpus_bm25 import text_leg_sql
        bm25_match, match_params, bm25_score, score_params = text_leg_sql(query_text)
        # content_tsv: stored, GIN-indexed generated column -- see ragcore_db_client.search_chunks.
        fts_predicate = bm25_match
        text_where_sql = (f"{where_sql} AND {fts_predicate}" if where_sql else f"WHERE {fts_predicate}")
        rrf_k = 60
        sql = f"""
            WITH vector_ranked AS (
                SELECT c.doc_id, c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rnk
                FROM standards_chunks c
                JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
                {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            text_ranked AS (
                SELECT c.doc_id, c.chunk_id,
                       ROW_NUMBER() OVER (
                           ORDER BY {bm25_score} DESC
                       ) AS rnk
                FROM standards_chunks c
                JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
                {text_where_sql}
                ORDER BY {bm25_score} DESC
                LIMIT %s
            ),
            fused AS (
                SELECT COALESCE(v.doc_id, t.doc_id) AS doc_id, COALESCE(v.chunk_id, t.chunk_id) AS chunk_id,
                       COALESCE(1.0 / ({rrf_k} + v.rnk), 0) + COALESCE(1.0 / ({rrf_k} + t.rnk), 0) AS rrf_score
                FROM vector_ranked v
                FULL OUTER JOIN text_ranked t ON t.doc_id = v.doc_id AND t.chunk_id = v.chunk_id
            )
            SELECT {_HIT_SELECT_COLUMNS}, f.rrf_score AS score, 1 - (c.embedding <=> %s::vector) AS vector_similarity, {bm25_score} AS text_rank
            FROM fused f
            JOIN standards_chunks c ON c.doc_id = f.doc_id AND c.chunk_id = f.chunk_id
            JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params = [
            vec, *where_params, vec, pool_size,
            *score_params, *where_params, *match_params, *score_params, pool_size,
            vec, *score_params,  # vector_similarity, text_rank
            pool_size,
        ]
        logger.debug("search_standards_chunks (hybrid)  where='%s'  pool_size=%d  top_k=%d", where_sql, pool_size, k)
    else:
        sql = f"""
            SELECT {_HIT_SELECT_COLUMNS},
                   1 - (c.embedding <=> %s::vector) AS score,
                   1 - (c.embedding <=> %s::vector) AS vector_similarity, 0.0 AS text_rank
            FROM standards_chunks c
            JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = [vec, vec, *where_params, vec, pool_size]
        logger.debug("search_standards_chunks (vector-only)  where='%s'  pool_size=%d  top_k=%d", where_sql, pool_size, k)
    rows = _query_ann(sql, params, pool_size=pool_size)
    for r in rows:
        r["score"] = float(r["score"])
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
    _attach_assets(rows, query_vector=query_vector)

    rows = _order_by_rrf(rows)
    rows = rows[:k]

    logger.info(
        "search_standards_chunks → %d hit(s)  filters=%s  pool_size=%d  assets_attached=%d",
        len(rows), norm_filters, pool_size, sum(len(r["assets"]) for r in rows),
    )
    return rows


def get_standards_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    """Full content for one specific STANDARDS chunk -- no truncation, same
    reasoning as ragcore_db_client.get_chunk_content (these chunks are far
    smaller than audit-report chunks, so this is never the bottleneck)."""
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        WHERE c.doc_id = %s AND c.chunk_id = %s
        """,
        [doc_id, chunk_id],
    )
    if not rows:
        return None
    row = rows[0]
    chunk_tables.stitch_split_pieces(_query, "standards_chunks", row)
    _attach_assets([row])
    return row


# ═══════════════════════════════════════════════════════════════════════════════
# Asset narration search — direct semantic search over table/figure
# descriptions for STANDARDS documents.
# ═══════════════════════════════════════════════════════════════════════════════

def search_standards_asset_narrations(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    if query_vector is None:
        if not query_text:
            logger.warning("search_standards_asset_narrations called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_standards_where(norm_filters)
    where_sql = where_sql.replace("c.", "ic.")
    if asset_type in ("table", "figure"):
        where_sql = (where_sql + " AND n.asset_type = %s") if where_sql else "WHERE n.asset_type = %s"
        where_params = [*where_params, asset_type]

    vec = _vector_literal(query_vector)
    sql = f"""
        SELECT n.asset_id, n.doc_id, n.chunk_id, n.asset_type, n.image_path, n.html_path,
               n.narration, d.doc_name AS doc_title, d.document_type AS doc_type,
               d.pronouncement_family, d.framework_scope, d.ifpp_category, d.issai_number, d.layer, d.primary_audit_type AS audit_type,
               1 - (n.narration_embedding <=> %s::vector) AS score
        FROM issai_asset_narration n
        JOIN standards_chunks ic ON {chunk_tables.asset_join('ic', 'n')}
        JOIN standards_doc_metadata d ON d.doc_id = n.doc_id
        {where_sql}
        ORDER BY n.narration_embedding <=> %s::vector
        LIMIT %s
    """
    params = [vec, *where_params, vec, k]
    # issai_asset_narration also has an ivfflat index (lists=10) -- same
    # under-probing risk as standards_chunks, just on a much smaller table.
    rows = _query_ann(sql, params)
    for r in rows:
        r["score"] = float(r["score"])
        r["image_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['image_path']}")
        if r.get("html_path"):
            r["html_url"] = _minio_url(RAGCORE_MINIO_ISSAI_BUCKET, f"assets/{r['html_path']}")
    logger.info("search_standards_asset_narrations → %d hit(s)  filters=%s", len(rows), norm_filters)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
def get_standards_document_chunks(doc_id: str) -> dict[str, Any]:
    """Every chunk of ONE STANDARDS document, in true reading order (page,
    then paragraph sequence within page) -- see ragcore_db_client.
    get_document_chunks's docstring for the full "why this exists" (a
    similarity search is the wrong tool for a genuine "list everything
    verbatim" request; confirmed live on this exact corpus with GUID
    5100's own 1.3/1.4 paragraphs).

    No cap -- see ragcore_db_client.get_document_chunks's docstring for why
    a prior max_chunks=150 ceiling was removed here too.

    chunk_id here is TEXT shaped "<doc_id>-<N>" (not a plain integer like
    RAGCORE's own audit_chunks.chunk_id), so the numeric tiebreaker within a
    page has to strip the "<doc_id>-" prefix and cast the trailing number,
    rather than sorting chunk_id directly (which would put "...-10" before
    "...-2" as plain text).

    Doc-level fields (doc_title/doc_type/pronouncement_family/framework_
    scope/ifpp_category/issai_number/layer/audit_type) are hoisted to the
    TOP LEVEL of this result instead of repeated on every chunk -- see
    ragcore_db_client._hoist_doc_level_fields's docstring for why (confirmed
    live as a real, large cost: for GUID 5100's own 110 chunks, those
    constant-per-document fields alone accounted for 68% of the total JSON
    handed to the LLM)."""
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        WHERE c.doc_id = %s
        ORDER BY {chunk_tables.reading_order('c', "c.page_start NULLS LAST, (regexp_replace(c.chunk_id, '^.*-', ''))::int")}
        """,
        [doc_id],
    )
    _attach_assets(rows)
    doc_meta, chunks = _hoist_doc_level_fields(rows)
    result = {"doc_id": doc_id, **doc_meta, "chunks": chunks, "total_chunks": len(chunks), "truncated": False}
    logger.info("get_standards_document_chunks(doc_id=%s) → %d chunks", doc_id, len(chunks))
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Document count
# ═══════════════════════════════════════════════════════════════════════════════

def get_standards_document_count(norm_filters: dict | None = None) -> dict[str, Any]:
    """document_ids/documents come straight from standards_doc_metadata (the
    real doc-level metadata table) with NO cap -- see ragcore_db_client.
    get_document_count's docstring for why this matters (a "list them"
    follow-up needs the real full list, not a 10-item sample)."""
    where_sql, params = _build_standards_where(norm_filters)

    sql = f"""
        SELECT COUNT(DISTINCT c.doc_id) AS unique_document_count, COUNT(*) AS chunk_count
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        {where_sql}
    """
    agg = _query(sql, params)
    unique_count = agg[0]["unique_document_count"] if agg else 0
    chunk_count = agg[0]["chunk_count"] if agg else 0

    ids_sql = f"""
        SELECT DISTINCT d.doc_id, d.doc_name AS doc_title, d.framework_scope, d.ifpp_category
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        {where_sql}
        ORDER BY d.doc_id
    """
    doc_rows = _query(ids_sql, params)
    documents = [
        {
            "doc_id": r["doc_id"], "doc_title": r["doc_title"],
            "framework_scope": r["framework_scope"], "ifpp_category": r["ifpp_category"],
        }
        for r in doc_rows
    ]

    total = _query("SELECT COUNT(*) AS n FROM standards_chunks")
    total_chunks_in_store = total[0]["n"] if total else 0

    result = {
        "unique_document_count": unique_count,
        "document_ids": [d["doc_id"] for d in documents],
        "documents": documents,
        "chunk_count": chunk_count,
        "total_chunks_in_store": total_chunks_in_store,
        "filters_applied": norm_filters or {},
    }
    logger.info(
        "get_standards_document_count → unique_document_count=%d chunk_count=%d",
        result["unique_document_count"], result["chunk_count"],
    )
    return result


def get_standards_document_count_by_group(dimension: str, norm_filters: dict | None = None) -> dict[str, Any]:
    """ONE-SHOT "count by X" aggregation for the STANDARDS corpus -- see
    ragcore_db_client.get_document_count_by_group's docstring for the full
    rationale (closes the confirmed 3x/6x-repeat-call bug for N-way
    comparison counts, e.g. "GUID vs ISSAI vs STANDARDS-P", down to one call).

    Returns {"dimension": str, "groups": [{"value": str, "unique_document_
    count": int}], "filters_applied": dict}."""
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"get_standards_document_count_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = table  # already the alias itself in this module's dict (d/c)

    where_sql, params = _build_standards_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    # Grouped by family, a document outside the IFPP is counted as what it is, not under the family label it carries
    # (see _build_standards_where).
    value_sql = (f"CASE WHEN d.framework_scope = %s THEN {alias}.{column} ELSE %s END" if column == "pronouncement_family"
                 else f"{alias}.{column}")
    value_params = [IFPP_SCOPE, NON_IFPP_GROUP] if column == "pronouncement_family" else []
    sql = f"""
        SELECT {value_sql} AS value, COUNT(DISTINCT c.doc_id) AS unique_document_count
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        {where_sql}
        GROUP BY 1
        ORDER BY unique_document_count DESC
    """
    rows = _query(sql, value_params + params)
    groups = [{"value": r["value"], "unique_document_count": r["unique_document_count"]} for r in rows]
    logger.info(
        "get_standards_document_count_by_group(dimension=%s) → %d group(s)", dimension, len(groups),
    )
    return {"dimension": dimension, "groups": groups, "filters_applied": norm_filters or {}}


# ═══════════════════════════════════════════════════════════════════════════════
# Breakdown ("by document_type", "by audit_type", etc.) -- one-to-many
# ═══════════════════════════════════════════════════════════════════════════════

def search_standards_chunks_by_group(
    query_vector: list[float] | None = None,
    query_text: str = "",
    dimension: str = "document_type",
    norm_filters: dict | None = None,
    total_budget: int | None = None,
    min_score: float = 0.3,
) -> dict[str, Any]:
    """Same one-shot per-group retrieval as ragcore_db_client.search_chunks_by_group
    (each group judged on its OWN best match, never starved out by a
    corpus-wide top-k), for dimensions like document_type ("compare how
    GUID vs ISSAI treat X") or audit_type ("compare Financial vs
    Performance vs Compliance guidance on X")."""
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"search_standards_chunks_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = table  # already the alias itself in this module's dict (d/c)

    if query_vector is None:
        if not query_text:
            logger.warning("search_standards_chunks_by_group called with neither query_vector nor query_text")
            return {"groups": []}
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    if total_budget is None:
        total_budget = TOP_K

    vec = _vector_literal(query_vector)
    where_sql, where_params = _build_standards_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    group_sql = f"""
        SELECT {alias}.{column} AS value, MAX(1 - (c.embedding <=> %s::vector)) AS score
        FROM standards_chunks c
        JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        HAVING MAX(1 - (c.embedding <=> %s::vector)) >= %s
        ORDER BY score DESC
    """
    group_rows = _query(group_sql, [vec, *where_params, vec, min_score])
    if not group_rows:
        logger.info("search_standards_chunks_by_group → 0 qualifying groups for dimension=%s", dimension)
        return {"groups": []}

    per_group_k = max(3, total_budget // len(group_rows))
    values = [r["value"] for r in group_rows]

    ranked_sql = f"""
        SELECT * FROM (
            SELECT {_HIT_SELECT_COLUMNS}, {alias}.{column} AS group_value,
                   1 - (c.embedding <=> %s::vector) AS score,
                   ROW_NUMBER() OVER (
                       PARTITION BY {alias}.{column}
                       ORDER BY c.embedding <=> %s::vector
                   ) AS rank_in_group
            FROM standards_chunks c
            JOIN standards_doc_metadata d ON d.doc_id = c.doc_id
            {where_sql} AND {alias}.{column} = ANY(%s)
        ) ranked
        WHERE rank_in_group <= %s
        ORDER BY group_value, rank_in_group
    """
    params = [vec, vec, *where_params, values, per_group_k]
    rows = _query(ranked_sql, params)
    for r in rows:
        r["score"] = float(r["score"])
    _attach_assets(rows, query_vector=query_vector)

    by_value: dict = {}
    for r in rows:
        by_value.setdefault(r.pop("group_value"), []).append(r)

    groups = [
        {dimension: gr["value"], "score": gr["score"], "hit_count": len(by_value.get(gr["value"], [])),
         "hits": by_value.get(gr["value"], [])}
        for gr in group_rows
    ]
    logger.info(
        "search_standards_chunks_by_group → %d group(s), %d total hit(s), per_group_k=%d, dimension=%s",
        len(groups), len(rows), per_group_k, dimension,
    )
    return {"groups": groups}


# ═══════════════════════════════════════════════════════════════════════════════
# Hierarchy traversal -- the actual retrieval-optimization payoff for this
# corpus: no RAGCORE equivalent, because RAGCORE documents don't cite each
# other. STANDARDS pronouncements form a real dependency graph (see module
# docstring / inter_issai_metadata), and this is how the executor walks it.
# ═══════════════════════════════════════════════════════════════════════════════

def governing_pronouncements(doc_ids: list[str]) -> list[dict]:
    """The pronouncements that the given documents cite AND that sit in a
    more fundamental layer than the citing document (layer 1 = STANDARDS-P,
    the founding principles; then ISSAI 100-level principles, audit-type
    principles, audit-type standards, and GUIDs at layer 5 -- as stored in
    standards_doc_metadata/inter_issai_metadata, not assumed here). One row per
    parent: its doc_id, its layer, and the total number of citations it gets
    from the given documents -- how strongly the retrieved guidance leans on
    it. Strongest first; parents already among doc_ids are excluded."""
    if not doc_ids:
        return []
    return _query(
        """
        SELECT to_doc_id AS doc_id, min(to_layer) AS layer, sum(citation_count) AS citations,
               count(DISTINCT from_doc_id) AS cited_by
        FROM inter_issai_metadata
        WHERE from_doc_id = ANY(%s) AND NOT (to_doc_id = ANY(%s))
          AND to_layer ~ '^[0-9]+$' AND from_layer ~ '^[0-9]+$'
          AND to_layer::int < from_layer::int
        GROUP BY to_doc_id
        ORDER BY sum(citation_count) DESC, min(to_layer)
        """,
        [list(doc_ids), list(doc_ids)],
    )


def get_related_pronouncements(
    doc_id: str,
    direction: str = "both",
    max_depth: int = 2,
) -> dict[str, Any]:
    """
    Traverses inter_issai_metadata from doc_id:
      - direction="cites": what doc_id points to (what it's built on --
        climbing toward STANDARDS-P, the constitutional layer).
      - direction="cited_by": what points to doc_id (what depends on it).
      - direction="both" (default): both directions.

    Returns {"doc_id": ..., "cites": [...], "cited_by": [...]}, each entry
    carrying to_doc_id/to_doc_name/to_layer/to_audit_type (or the from_*
    equivalents for cited_by) plus citation_count and example_context, so
    the executor/synthesizer can genuinely explain a chain like "GUID-5100
    -> cites -> ISSAI-3000 -> cites -> ISSAI-300 -> cites -> ISSAI-100 ->
    cites -> STANDARDS-P-1" instead of asserting a relationship vector
    similarity alone can't prove.

    max_depth bounds recursion (BFS by doc_id, not by row) so a single call
    can't walk the entire graph -- depth 2 is enough to reach the
    constitutional layer from almost any document per the graph's actual
    shape (GUID -> ISSAI-standard -> ISSAI-principle typically 2-3 hops,
    -> STANDARDS-P one more).
    """
    if direction not in ("cites", "cited_by", "both"):
        raise ValueError(f"get_related_pronouncements: direction must be 'cites', 'cited_by', or 'both', got {direction!r}")

    def _bfs(start_doc_id: str, dir_: str) -> list[dict]:
        """BFS by doc_id (not by row) -- a node reachable via multiple
        parallel edges (e.g. several GUID docs all citing issai100r) is
        only reported ONCE, at its shallowest depth, via the edge that
        first discovered it. Without this, a document cited by many
        others at the same depth would flood the result with duplicate
        rows for the same target, wasting the caller's (and the LLM's)
        attention on noise instead of the actual dependency chain."""
        visited = {start_doc_id}
        frontier = [start_doc_id]
        results = []
        for _depth in range(max_depth):
            if not frontier:
                break
            if dir_ == "cites":
                sql = """
                    SELECT from_doc_id AS via, to_doc_id, to_doc_name, to_layer, to_audit_type,
                           citation_count, example_context
                    FROM inter_issai_metadata WHERE from_doc_id = ANY(%s)
                """
            else:
                sql = """
                    SELECT to_doc_id AS via, from_doc_id AS to_doc_id, from_doc_name AS to_doc_name,
                           from_layer AS to_layer, from_audit_type AS to_audit_type,
                           citation_count, example_context
                    FROM inter_issai_metadata WHERE to_doc_id = ANY(%s)
                """
            rows = _query(sql, [frontier])
            next_frontier = []
            for r in rows:
                if r["to_doc_id"] in visited:
                    continue  # already reported at a shallower (or equal) depth
                visited.add(r["to_doc_id"])
                r["depth"] = _depth + 1
                results.append(r)
                next_frontier.append(r["to_doc_id"])
            frontier = next_frontier
        return results

    out: dict[str, Any] = {"doc_id": doc_id}
    if direction in ("cites", "both"):
        out["cites"] = _bfs(doc_id, "cites")
    if direction in ("cited_by", "both"):
        out["cited_by"] = _bfs(doc_id, "cited_by")
    logger.info(
        "get_related_pronouncements(%s, direction=%s) → cites=%d cited_by=%d",
        doc_id, direction, len(out.get("cites", [])), len(out.get("cited_by", [])),
    )
    return out


def get_doc_id_to_doc_name() -> list[dict]:
    """Every standards_doc_metadata row's (doc_id, doc_name) pair -- used by
    standards_doc_resolver to resolve each doc_id to its real MinIO source
    PDF key. doc_name is the join key here (not a separate source_file
    column like RAGCORE's document_metadata has) because it was set, for
    every document in this corpus, from the exact filename stem the
    source PDF/OCR folder already used -- confirmed live: "GUID5090"'s
    doc_name is "GUID-5090-Audit-of-International-Institutions", matching
    the real PDF "GUID-5090-Audit-of-International-Institutions.pdf"
    basename exactly, same for the legacy ISSAI docs and their already-
    uploaded PDFs."""
    return _query("SELECT doc_id, doc_name FROM standards_doc_metadata")


# ═══════════════════════════════════════════════════════════════════════════════
# Metadata helper — used by ragcore_filter_normalizer's StandardsMetadataCache
# ═══════════════════════════════════════════════════════════════════════════════

def get_unique_values(field_name: str, limit: int = 16_384) -> set:
    table, column = _FIELD_TO_TABLE_COLUMN.get(field_name, ("d", field_name.lower()))
    real_table = "standards_doc_metadata" if table == "d" else "standards_chunks"
    sql = f"""
        SELECT DISTINCT {column} AS v FROM {real_table}
        WHERE {column} IS NOT NULL AND {column}::text != ''
        LIMIT %s
    """
    rows = _query(sql, [limit])
    values = {str(r["v"]).strip() for r in rows if r.get("v")}
    values.discard("")
    logger.info(
        "get_unique_values('%s' → %s.%s) → %d unique values", field_name, real_table, column, len(values)
    )
    return values
