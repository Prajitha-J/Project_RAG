"""
ragcore_db_client.py — Data-access layer for the RAGCORE chunk schema.

REAL implementation against Postgres/pgvector (ragcore database, same server
as AUDIT_DB). Mirrors the pattern in audit_db_client.py — connection pool,
parameterized SQL, pgvector cosine search — while satisfying the exact
function contract ragcore_filter_normalizer.py and ragcore_tools.py already depend on:

    get_unique_values(field_name)         -> set[str]
    search_chunks(query_vector, ...)      -> list[dict]
    get_document_count(norm_filters=None) -> dict
    get_chunk_assets(doc_id, chunk_id)    -> list[dict]

Four tables back this client:
  - document_metadata (202 rows, one per document): doc_id, doc_title,
    document_type, audit_type, country, sai_name, published_on,
    publication_month, publication_year. Never embedded -- pure filter table.
  - audit_chunks (4,057 rows, one per section) -- renamed from `chunks`
    mid-project: chunk_id, doc_id, title, subtitle, content, figures, tables,
    language, section_id, section_level, has_figure, has_table, embedding
    (pgvector, bge-m3, 1024-dim).
  - assets_metadata (698 rows, one per real table/figure): asset_id, doc_id,
    chunk_id, asset_type, caption, minio_bucket, minio_image_key,
    minio_html_key, table_markdown. Pure metadata, no embedding -- FK'd to
    audit_chunks(doc_id, chunk_id). Mirrors document_metadata's role, one
    level down (assets_metadata : audit_chunks.tables/figures :: document_metadata : audit_chunks).
  - asset_narrations (698 rows, 1:1 with assets_metadata): asset_id, doc_id,
    chunk_id, narration (Gemma-reviewed description), table_markdown,
    narration_embedding (pgvector, bge-m3, 1024-dim). FK'd to both
    audit_chunks and assets_metadata.

norm_filters dict keys (from ragcore_filter_normalizer.normalize_filters):
    country            -> document_metadata.country              (exact)
    sai_name           -> document_metadata.sai_name              (exact)
    doc_type           -> document_metadata.document_type         (exact)
    audit_type         -> document_metadata.audit_type            (exact)
    language           -> audit_chunks.language                   (exact)
    publication_month  -> document_metadata.publication_month     (exact)
    publication_year   -> document_metadata.publication_year      (exact)
    section_level      -> audit_chunks.section_level               (exact)
    has_table          -> audit_chunks.has_table                   (exact)
    has_figure         -> audit_chunks.has_figure                  (exact)

Chunk hit shape returned by search_chunks (matches the schema this module
replaces, so no caller changes needed), PLUS a new "assets" key:
    chunk_id, doc_id, doc_title, doc_type, audit_type, country, title,
    subtitle, content, figures, table, language, section_id, section_level,
    publication_month, publication_year, has_table, has_figure, SAI_name,
    score, assets

Note: "table" (singular, for schema-contract compatibility with the old
placeholder) is audit_chunks.tables — a JSON list of {caption, image, html}
dicts, not a single string; same for "figures".

Asset retrieval — the point this whole project's later steps were built for:
a chunk hit with has_table=true or has_figure=true is, on its own, a dead
end -- the JSONB tables/figures entries are just a filename and caption, not
the real content. search_chunks auto-attaches the real content for every
such hit (see `_attach_assets`), joining assets_metadata (MinIO location,
reconstructed table_markdown) + asset_narrations (the Gemma-reviewed
description) by (doc_id, chunk_id) -- so the synthesizer always has what it
needs without depending on the LLM remembering a second tool call.
get_chunk_assets() is also exposed standalone for an explicit lookup.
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
    RAGCORE_MINIO_ENDPOINT, RAGCORE_MINIO_BUCKET, RAGCORE_MINIO_USE_SSL,
)

logger = logging.getLogger(__name__)

TOP_K = RAGCORE_DB_DEFAULT_TOP_K

# Widened pool: each leg of the hybrid search (vector ANN, BM25) ranks a
# wider pool than the caller asked for, so a chunk that only one leg finds
# still gets into the RRF fusion before truncating down to top_k. Same
# constants standards_db_client.py and envaudit_db_client.py use.
WIDE_POOL_MULTIPLIER = 4
WIDE_POOL_MIN = 100
WIDE_POOL_MAX = 400


def _resolve_top_k(requested: int | None) -> int:
    """
    requested or TOP_K (default), clamped to RAGCORE_DB_MAX_TOP_K -- NOT to
    TOP_K itself. The old `min(top_k or TOP_K, TOP_K)` silently discarded any
    top_k above the *default* of 5 (clamping a caller-requested 10 back down
    to 5), which made RAGCORE_DB_MAX_TOP_K dead config and, confirmed live,
    caused a real retrieval miss: for the Danish Maritime Authority query,
    the one chunk with the actual answer ranked #6 by embedding similarity --
    one place past the broken 5-cap -- so it was silently dropped from every
    result set regardless of what top_k a caller asked for.
    """
    k = requested if requested is not None else TOP_K
    return max(1, min(k, RAGCORE_DB_MAX_TOP_K))



# ═══════════════════════════════════════════════════════════════════════════════
# Connection pool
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
        "Connected to RAGCORE_DB (Postgres) at %s:%s/%s (pool %d-%d)",
        RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME,
        RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX,
    )
    return pool


_db = db_gateway.ResilientPool("ragcore", _make_pool)   # stale-connection recovery and visible failure live in db_gateway


# pgvector's HNSW index returns at most hnsw.ef_search rows (default 40)
# from an ORDER BY embedding <=> ... LIMIT n scan, however large n is --
# silently, no error. Confirmed live (2026-09-28): an unfiltered
# audit_chunks vector search asked for 100 candidates returned exactly 40,
# so the semantic half of every unfiltered hybrid search_chunks call (the
# common case -- search_all_corpora_chunks sends no filters) was working
# from 20-40% of its intended candidate pool. Same class of bug as
# standards_db_client's ivfflat.probes fix. Selective filters (e.g. one
# country) weren't affected: the planner skips the index for those and
# scans exactly. pgvector caps ef_search at 1000.
_HNSW_EF_SEARCH_MAX = 1000


def _query(sql: str, params: list | tuple = (), ef_search: int | None = None) -> list[dict]:
    # SET LOCAL: scoped to this query's transaction, which the pool rolls back on putconn -- never leaks onto the next
    # caller that reuses this pooled connection. `ef_search` is the number of candidates the query wants.
    sets = db_gateway.ann_settings(ef_search) if ef_search else []
    return _db.run(sql, params, session_sets=sets)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


# ═══════════════════════════════════════════════════════════════════════════════
# Filter → SQL WHERE builder (parameterized)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_ragcore_where(norm_filters: dict | None) -> tuple[str, list]:
    """dm = document_metadata, c = audit_chunks (aliases used by every query below)."""
    if not norm_filters:
        return "", []

    clauses: list[str] = []
    params: list = []

    def _eq(col: str, key: str):
        val = norm_filters.get(key)
        if isinstance(val, (list, tuple)):
            # several values (the countries of a region): any of them
            vals = [v for v in val if v is not None and str(v) not in ("None", "null", "")]
            if vals:
                clauses.append(f"{col} = ANY(%s)")
                params.append(list(vals))
        elif val is not None and str(val) not in ("None", "null", ""):
            clauses.append(f"{col} = %s")
            params.append(val)

    def _eq_or_range(col: str, key: str):
        """Same as _eq, but a (min, max) tuple/list -- see
        ragcore_filter_normalizer._parse_year's note on a "2023-2024"-style
        query -- becomes ">= min" instead of an exact match, so a genuine
        year SPAN isn't silently narrowed down to just its first year.

        Deliberately an open lower bound, NOT "BETWEEN min AND max": verified
        live as a real bug the BETWEEN version introduced -- a query asking
        for findings "since 2023-2024" is asking for RECENT findings, min
        year onward, not a closed two-year window. With BETWEEN, that exact
        query's single best semantic match (a UK "Government cyber
        resilience" report, published 2025, cosine score 0.624 -- higher
        than every one of the 10 USA-only results the BETWEEN version
        actually returned, best score 0.563) was silently excluded for being
        one year "too recent", and the answer came back USA-only even though
        a more relevant, more recent UK document existed. ">=" can't make
        that mistake -- it only ever adds documents a closed range would have
        dropped, never removes one a real range request wanted excluded (a
        genuine "only 2019-2020, not later" query is rare enough for this
        audit-search use case that recall from being over-inclusive here is
        the safer failure mode than silently dropping the most relevant,
        most recent document)."""
        val = norm_filters.get(key)
        if val is None or str(val) in ("None", "null", ""):
            return
        year = chunk_tables.year_clause(col, val) if key == "publication_year" else None
        if year is not None:
            clauses.append(year[0])
            params.extend(year[1])
        elif isinstance(val, (tuple, list)) and len(val) == 2:
            clauses.append(f"{col} >= %s")
            params.append(min(v for v in val if v is not None))
        else:
            clauses.append(f"{col} = %s")
            params.append(val)

    _eq("dm.country", "country")
    _eq("dm.sai_name", "sai_name")
    _eq("dm.document_type", "doc_type")
    _eq("dm.audit_type", "audit_type")
    _eq("c.language", "language")
    _eq("dm.publication_month", "publication_month")
    _eq_or_range("dm.publication_year", "publication_year")
    _eq("c.section_level", "section_level")
    # Confirmed live as a real, missing capability: doc_type/country alone
    # can't narrow to ONE specific document when multiple documents share
    # the same type (e.g. two different Kosovo "IT Audit Report"s) -- a
    # user picking one specific document by name/ID had no way to actually
    # filter down to it, so search_chunks kept mixing both documents back
    # in every time.
    _eq("c.doc_id", "doc_id")
    _title = norm_filters.get("doc_title")
    if _title is not None and str(_title) not in ("None", "null", ""):
        clauses.append(chunk_tables.title_match_sql("dm.doc_title"))  # quote style and case ignored, see title_match_sql
        params.append(_title)
    _doc_ids = norm_filters.get("doc_ids")   # a set of documents resolved by the canonical registry (registry.documents_matching)
    if isinstance(_doc_ids, (list, tuple, set)):
        clauses.append("c.doc_id = ANY(%s)")   # an empty set matches nothing, on purpose: no document satisfies the attributes
        params.append(list(_doc_ids))

    def _bool_filter(col: str, key: str):
        """Same 'null'-string sentinel handling as _eq -- confirmed live as
        a real correctness bug, not just cosmetic: an unset has_table/
        has_figure field round-trips through the LLM's tool-call JSON as
        the literal string "null" (not Python None), and `is not None`
        alone doesn't catch that. bool("null") is True, so this used to
        silently add "has_table = true AND has_figure = true" to EVERY
        query whose filters still carried those unset placeholders --
        confirmed to zero out a real "how many Sweden documents" count
        that should have returned 16."""
        val = norm_filters.get(key)
        if val is None or str(val).strip().lower() in ("none", "null", ""):
            return
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "1", "yes")
        clauses.append(f"{col} = %s")
        params.append(bool(val))

    _bool_filter("c.has_table", "has_table")
    _bool_filter("c.has_figure", "has_figure")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


_HIT_SELECT_COLUMNS = """
    c.chunk_id, c.doc_id, dm.doc_title, dm.document_type AS doc_type,
    dm.audit_type, dm.country, c.title, c.subtitle, c.content,
    c.figures, c.tables AS "table", c.language, c.section_id, c.section_level,
    dm.publication_month, dm.publication_year, c.has_table, c.has_figure,
    dm.sai_name AS "SAI_name", c.source_pages
""" + chunk_tables.citation_select("c")

def _hoist_doc_level_fields(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Split a get_document_chunks-style row set into (doc-level fields,
    per-chunk rows with those fields stripped out) -- used to avoid
    repeating constant-per-document metadata (doc_title, country, etc.) on
    every single chunk of a get_full_document result. Confirmed live as a
    real, large cost: for one 110-chunk document, those constant fields
    alone accounted for 68% of the total JSON handed to the LLM, dwarfing
    the actual chunk content.

    No hardcoded field list (doc-level or otherwise) -- a field only gets
    hoisted if it's actually identical across EVERY row in THIS result,
    self-verified against whatever was actually queried, so this never
    needs to be kept in sync with _HIT_SELECT_COLUMNS by hand. Safe even
    for the degenerate one-chunk-document case (where every field is
    trivially "constant" across a single row and would all get hoisted,
    leaving that one chunk empty): the caller always re-spreads doc_meta
    onto every chunk when using this result (see ragcore_pipeline.
    _collect_evidence_from_tool_calls), so the chunk ends up exactly as
    complete as it started -- there's no field this could actually lose,
    only a difference in which dict it temporarily lives in."""
    if not rows:
        return {}, []
    first = rows[0]
    doc_meta = {
        k: v for k, v in first.items()
        if not isinstance(v, list) and all(r.get(k) == v for r in rows)
    }
    chunks = [{k: v for k, v in r.items() if k not in doc_meta} for r in rows]
    return doc_meta, chunks


# Same as _HIT_SELECT_COLUMNS but swaps c.content for the pre-computed
# key_audit_chunks.key_summary (LEFT JOIN -- nullable until the corpus-wide
# generate_chunk_key_summaries.py backfill covers every chunk). This is the
# "triage" half of the switch-diversion pattern: search_chunks in
# key_summary mode returns this short-but-detailed summary instead of full
# content so the synthesizer can judge relevance cheaply, then calls
# get_chunk_content(doc_id, chunk_id) to "divert" to the real full content
# only for the chunk(s) it decides actually matter. See config.
# RAGCORE_RETRIEVAL_MODE and ragcore_tools.search_chunks for where this is used.
_HIT_SELECT_COLUMNS_KEY_SUMMARY = """
    c.chunk_id, c.doc_id, dm.doc_title, dm.document_type AS doc_type,
    dm.audit_type, dm.country, c.title, c.subtitle,
    COALESCE(k.key_summary, c.content) AS content,
    (k.key_summary IS NOT NULL) AS has_key_summary,
    c.figures, c.tables AS "table", c.language, c.section_id, c.section_level,
    dm.publication_month, dm.publication_year, c.has_table, c.has_figure,
    dm.sai_name AS "SAI_name", c.source_pages
""" + chunk_tables.citation_select("c")


# ═══════════════════════════════════════════════════════════════════════════════
# Asset retrieval (assets_metadata + asset_narrations) — table/figure content
# ═══════════════════════════════════════════════════════════════════════════════

_ASSET_SELECT_COLUMNS = """
    a.asset_id, a.asset_type, a.caption, a.minio_bucket, a.minio_image_key,
    a.minio_html_key, a.table_markdown, n.narration
"""


def _minio_url(bucket: str, key: str) -> str:
    """Direct (non-presigned) MinIO URL -- works as-is if the bucket has a
    public/anonymous read policy; otherwise callers should presign via
    get_minio_client().presigned_get_object(bucket, key) instead."""
    scheme = "https" if RAGCORE_MINIO_USE_SSL else "http"
    return f"{scheme}://{RAGCORE_MINIO_ENDPOINT}/{bucket}/{key}"


def _image_filenames(tables_or_figures: list[dict] | None) -> list[str]:
    """Extracts basenames from a chunk's own tables/figures JSONB (e.g.
    'tables/page015_table_01.png' -> 'page015_table_01.png')."""
    out = []
    for entry in tables_or_figures or []:
        img = (entry or {}).get("image") or ""
        if img:
            out.append(img.rsplit("/", 1)[-1])
    return out


def _assets_by_filenames(pairs: list[tuple[str, str]], query_vector: list[float] | None = None) -> list[dict]:
    """Looks up assets_metadata by (doc_id, image filename) rather than
    (doc_id, chunk_id). This matters: a chunk's own tables/figures JSONB
    entry is sometimes duplicated onto an adjacent chunk covering the same
    source page (a pre-existing artifact of the original chunking pass,
    confirmed on real data -- ~35% of has_table/has_figure chunks have this),
    so trusting assets_metadata.chunk_id to equal the *querying* chunk's own
    chunk_id silently drops those hits. The filename is the ground truth --
    it's how assets were originally resolved to their real chunk in the
    first place (see generate_asset_descriptions.py / the backfill scripts).

    query_vector, when given, additionally scores each candidate asset by
    cosine similarity against its own asset_narrations.narration_embedding
    -- has_table/has_figure being true on the covering chunk means SOME
    table/figure sits on that chunk, not that THIS particular one is
    relevant to what's actually being asked. Returned as relevance_score
    per row; _attach_assets uses it to gate which ones actually get
    attached. Omit query_vector (get_chunk_content's case -- no ranking
    query in play, the executor already decided this specific chunk is
    worth its full content) to get every match unconditionally, as before."""
    if not pairs:
        return []
    doc_ids = [p[0] for p in pairs]
    filenames = [p[1] for p in pairs]
    if query_vector is not None:
        vec = _vector_literal(query_vector)
        sql = f"""
            SELECT a.doc_id, substring(a.minio_image_key from '[^/]+$') AS filename,
                   {_ASSET_SELECT_COLUMNS},
                   1 - (n.narration_embedding <=> %s::vector) AS relevance_score
            FROM assets_metadata a
            JOIN asset_narrations n ON n.asset_id = a.asset_id
            WHERE (a.doc_id, substring(a.minio_image_key from '[^/]+$')) IN (
                SELECT * FROM unnest(%s::text[], %s::text[])
            )
            ORDER BY a.asset_type, a.asset_id
        """
        rows = _query(sql, [vec, doc_ids, filenames])
    else:
        sql = f"""
            SELECT a.doc_id, substring(a.minio_image_key from '[^/]+$') AS filename,
                   {_ASSET_SELECT_COLUMNS}
            FROM assets_metadata a
            JOIN asset_narrations n ON n.asset_id = a.asset_id
            WHERE (a.doc_id, substring(a.minio_image_key from '[^/]+$')) IN (
                SELECT * FROM unnest(%s::text[], %s::text[])
            )
            ORDER BY a.asset_type, a.asset_id
        """
        rows = _query(sql, [doc_ids, filenames])
    for r in rows:
        if "relevance_score" in r:
            r["relevance_score"] = float(r["relevance_score"])
        r["image_url"] = _minio_url(r["minio_bucket"], r["minio_image_key"])
        if r.get("minio_html_key"):
            r["html_url"] = _minio_url(r["minio_bucket"], r["minio_html_key"])
    return rows


def get_chunk_assets(doc_id: str, chunk_id: int) -> list[dict]:
    """
    Every real table/figure belonging to one chunk: MinIO location (image +
    HTML for tables), the reconstructed table_markdown, and the Gemma-
    reviewed narration description -- the actual content behind a chunk's
    has_table/has_figure flag. Matched by image filename (see
    _assets_by_filenames), not by trusting chunk_id alone.
    """
    chunk_rows = _query(
        "SELECT tables, figures FROM audit_chunks WHERE doc_id = %s AND chunk_id = %s",
        [doc_id, chunk_id],
    )
    if not chunk_rows:
        return []
    filenames = _image_filenames(chunk_rows[0]["tables"]) + _image_filenames(chunk_rows[0]["figures"])
    rows = _assets_by_filenames([(doc_id, fn) for fn in filenames])
    for r in rows:
        r.pop("doc_id", None)
        r.pop("filename", None)
    return rows


def _attach_assets(hits: list[dict], query_vector: list[float] | None = None, min_relevance: float = 0.3) -> None:
    """Batch-fetches and attaches hit["assets"] in place for every hit whose
    has_table or has_figure is true -- one query instead of one per hit.
    Matched by image filename, not chunk_id (see _assets_by_filenames).

    query_vector, when given, gates attachment by cosine similarity against
    each candidate asset's own narration_embedding, not just co-location on
    a flagged chunk -- has_table/has_figure true means SOME table/figure is
    on that chunk, not that this specific one actually answers the current
    query. An asset scoring below min_relevance is skipped entirely (never
    attached), same principle as list_matching_entities/search_chunks_by_
    group not attaching a group that loses a relevance threshold, not a
    ranking contest. Pass query_vector=None (get_chunk_content's case) to
    keep the old unconditional-attach behavior for a chunk the executor
    already decided, on its own, is worth its full content."""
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

    rows = _assets_by_filenames(list(set(pairs)), query_vector=query_vector)
    for r in rows:
        if query_vector is not None and r.get("relevance_score", 1.0) < min_relevance:
            continue
        key = (r.pop("doc_id"), r.pop("filename"))
        for h in pair_to_hits.get(key, []):
            h["assets"].append(dict(r))


_RRF_K = 60  # same de-facto standard constant used for the vector+BM25 fusion above


def _order_by_rrf(rows: list[dict]) -> list[dict]:
    """
    Final ordering is the hybrid SQL's own vector+BM25 Reciprocal Rank
    Fusion score -- no cross-encoder pass (removed 2026-09-28 by design:
    ranking is ANN + BM25 + RRF only). An attached table/figure's own
    relevance only breaks exact RRF ties, never outranks a better text
    match -- confirmed live earlier that letting asset relevance vote as
    an equal term let a chunk with several loosely-related tables outrank
    a directly on-topic text-only chunk.
    """
    def _best_asset(r: dict) -> float:
        return max(((a.get("relevance_score") or 0.0) for a in r.get("assets") or []), default=0.0)

    rows.sort(key=lambda r: (r["score"], _best_asset(r)), reverse=True)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# Vector search
# ═══════════════════════════════════════════════════════════════════════════════

def search_chunks(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    mode: str | None = None,
) -> list[dict]:
    """
    Cosine-similarity search over audit_chunks.embedding (pgvector), filtered
    via document_metadata (doc-level) + audit_chunks (chunk-level) per
    norm_filters. Every hit with has_table/has_figure=true gets its real
    table/figure content auto-attached under hit["assets"] (see
    _attach_assets) -- callers never need a second tool call to see it.

    Ranking always uses audit_chunks.embedding regardless of mode -- the
    switch-diversion redesign only changes what CONTENT comes back for each
    ranked hit, never how hits are ranked (per explicit design: no separate
    summary embedding).

    mode controls hit["content"]:
      - "key_summary" (default: config.RAGCORE_RETRIEVAL_MODE): content is the
        pre-computed key_audit_chunks.key_summary for each hit (falls back to
        raw c.content if that chunk hasn't been summarized yet -- see
        has_key_summary on each hit). Callers should fetch full content via
        get_chunk_content(doc_id, chunk_id) for whichever hit(s) they decide
        are actually relevant.
      - "full_content": content is the raw audit_chunks.content, unchanged
        from the pre-redesign behavior.

    If query_vector isn't supplied, embeds query_text via the same bge-m3
    endpoint used at ingestion (llm_client.get_embedding) so this still works
    when called with just text.

    RANKING: ANN (pgvector cosine) + BM25 (Postgres full-text on
    content_tsv, which includes the chunk's title/subtitle) fused by
    Reciprocal Rank Fusion -- no cross-encoder pass. Each hit also carries
    its raw leg signals, vector_similarity (exact cosine) and text_rank
    (ts_rank), so search_all_corpora_chunks can re-fuse hits from several
    corpora on one scale, and relevance gates have an absolute measure (an
    RRF score only says where a hit ranked in its own list). Plain cosine
    ranking when query_text wasn't given (only a bare query_vector).
    """
    if query_vector is None:
        if not query_text:
            logger.warning("search_chunks called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding  # lazy import, avoids circular deps  # lazy import, avoids circular deps
        query_vector = get_embedding(query_text)

    if mode is None:
        from ragcore.core.config import RAGCORE_RETRIEVAL_MODE
        mode = RAGCORE_RETRIEVAL_MODE

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_ragcore_where(norm_filters)
    vec = _vector_literal(query_vector)
    pool_size = min(max(k * WIDE_POOL_MULTIPLIER, WIDE_POOL_MIN), WIDE_POOL_MAX)

    if mode == "key_summary":
        select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY
        join_sql = "LEFT JOIN key_audit_chunks k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id"
    else:
        select_cols = _HIT_SELECT_COLUMNS
        join_sql = ""

    if query_text:
        # HYBRID: pgvector cosine (semantic) fused with Postgres full-text
        # search (exact keyword/acronym/number match) via Reciprocal Rank
        # Fusion -- pure vector search structurally under-ranks an exact
        # match on something like a specific case name, code, or number
        # that doesn't carry much semantic weight on its own. Any query
        # word matches (not all of them): a generated search query is a
        # topic description, not a boolean search string -- requiring every
        # word to co-occur in one chunk would silently exclude a chunk
        # holding the one precise term. RRF_K=60 is the
        # de-facto standard constant used across the hybrid-search
        # community, not tuned specifically for this corpus.
        # BM25 leg: any query word matches, scored by corpus-wide IDF -- see corpus_bm25.
        from ragcore.retrieval.corpus_bm25 import text_leg_sql
        bm25_match, match_params, bm25_score, score_params = text_leg_sql(query_text)
        # content_tsv is a stored, GIN-indexed GENERATED column: to_tsvector('english', title
        # || subtitle || content). Ranking against it instead of to_tsvector(c.content) avoids
        # rebuilding every matched row's tsvector per query -- measured live at 2.54s -> 0.02s
        # for this CTE on audit_chunks (an any-word query matches most rows).
        fts_predicate = bm25_match
        text_where_sql = (f"{where_sql} AND {fts_predicate}" if where_sql else f"WHERE {fts_predicate}")
        rrf_k = 60
        sql = f"""
            WITH vector_ranked AS (
                SELECT c.doc_id, c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rnk
                FROM audit_chunks c
                JOIN document_metadata dm ON dm.doc_id = c.doc_id
                {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            text_ranked AS (
                SELECT c.doc_id, c.chunk_id,
                       ROW_NUMBER() OVER (
                           ORDER BY {bm25_score} DESC
                       ) AS rnk
                FROM audit_chunks c
                JOIN document_metadata dm ON dm.doc_id = c.doc_id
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
            SELECT {select_cols}, f.rrf_score AS score, 1 - (c.embedding <=> %s::vector) AS vector_similarity, {bm25_score} AS text_rank
            FROM fused f
            JOIN audit_chunks c ON c.doc_id = f.doc_id AND c.chunk_id = f.chunk_id
            JOIN document_metadata dm ON dm.doc_id = c.doc_id
            {join_sql}
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params = [
            vec, *where_params, vec, pool_size,                           # vector_ranked
            *score_params, *where_params, *match_params, *score_params, pool_size,  # text_ranked
            vec, *score_params,                                               # vector_similarity, text_rank
            pool_size,                                                     # final LIMIT
        ]
        logger.debug("search_chunks (hybrid)  mode=%s  where='%s'  pool_size=%d  top_k=%d", mode, where_sql, pool_size, k)
    else:
        sql = f"""
            SELECT {select_cols},
                   1 - (c.embedding <=> %s::vector) AS score,
                   1 - (c.embedding <=> %s::vector) AS vector_similarity, 0.0 AS text_rank
            FROM audit_chunks c
            JOIN document_metadata dm ON dm.doc_id = c.doc_id
            {join_sql}
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = [vec, vec, *where_params, vec, pool_size]
        logger.debug("search_chunks (vector-only)  mode=%s  where='%s'  pool_size=%d  top_k=%d", mode, where_sql, pool_size, k)
    rows = _query(sql, params, ef_search=pool_size)
    for r in rows:
        r["score"] = float(r["score"])
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
    _attach_assets(rows, query_vector=query_vector)

    rows = _order_by_rrf(rows)
    rows = rows[:k]

    logger.info(
        "search_chunks → %d hit(s)  mode=%s  filters=%s  pool_size=%d  assets_attached=%d",
        len(rows), mode, norm_filters, pool_size, sum(len(r["assets"]) for r in rows),
    )
    return rows


def get_chunk_content(doc_id: str, chunk_id: int) -> dict | None:
    """
    Full, untruncated content for one specific chunk -- the "fetch" half of
    the preview-then-fetch pattern search_chunks uses (see ragcore_tools.
    search_chunks docstring). No truncation applied here on purpose:
    confirmed against the real corpus that even the single largest chunk in
    all 4,057 rows is ~74,866 characters (~18,700 tokens) -- comfortably
    under the model's real 65,536-token context window on its own. The
    token-bloat problem was never individual chunks being too large; it was
    stacking many full chunks into one prompt at once, which this pattern
    avoids by only fetching full content for the 1-3 chunks actually worth it.
    """
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        WHERE c.doc_id = %s AND c.chunk_id = %s
        """,
        [doc_id, chunk_id],
    )
    if not rows:
        return None
    row = rows[0]
    if chunk_tables.use_v2():
        _stitch_split_pieces(row)
    _attach_assets([row])
    return row


def _stitch_split_pieces(row: dict) -> None:
    """A chunk that was too large to embed as one vector is stored as several consecutive pieces that
    share the same original chunk (same merged_chunk_ids). Fetching the full text of any one piece must
    return the whole original, in order -- the LLM reads exactly what it read before the split."""
    parts = _query(
        """
        SELECT c.chunk_id, c.content, c.tables, c.figures, c.has_table, c.has_figure, c.part
        FROM audit_chunks c
        WHERE c.doc_id = %s AND c.part IS NOT NULL
          AND c.merged_chunk_ids && (SELECT merged_chunk_ids FROM audit_chunks WHERE doc_id = %s AND chunk_id = %s)
        ORDER BY c.part
        """,
        [row["doc_id"], row["doc_id"], row["chunk_id"]],
    )
    if len(parts) < 2:
        return
    row["content"] = "\n".join(p["content"] for p in parts)
    row["stitched_from_pieces"] = [p["chunk_id"] for p in parts]
    tables = [t for p in parts for t in (p["tables"] or [])]
    figures = [f for p in parts for f in (p["figures"] or [])]
    if tables:
        row["table"] = tables
    if figures:
        row["figures"] = figures
    row["has_table"] = any(p["has_table"] for p in parts)
    row["has_figure"] = any(p["has_figure"] for p in parts)


def get_key_summaries(pairs: list[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """
    Batched key_audit_chunks.key_summary lookup for a list of (doc_id,
    chunk_id) pairs -- the cheap-representation half of the same switch the
    "key_summary" retrieval mode already uses, but callable directly for a
    specific set of chunks rather than as a whole search call's mode. Built
    for "full_content" mode's own cost control: hits ranked below the top-N
    full-text cutoff (see ragcore_pipeline._downgrade_low_rank_full_content_
    hits) get downgraded to this same summary instead of their full raw
    content, rather than every one of a search's top_k hits (up to 50+ per
    call) paying full-text token cost regardless of rank.

    Only returns an entry for pairs that actually have a real summary
    (key_summary IS NOT NULL) -- the caller falls back to keeping the raw
    content for any pair missing here, same has_key_summary-driven fallback
    search_chunks' own key_summary mode already uses.
    """
    if not pairs:
        return {}
    rows = _query(
        """
        SELECT k.doc_id, k.chunk_id, k.key_summary
        FROM key_audit_chunks k
        WHERE (k.doc_id, k.chunk_id) IN %s AND k.key_summary IS NOT NULL
        """,
        [tuple(pairs)],
    )
    return {(r["doc_id"], r["chunk_id"]): r["key_summary"] for r in rows}


# ═══════════════════════════════════════════════════════════════════════════════
# Asset narration search — direct semantic search over table/figure
# descriptions, for queries specifically about a chart/table's content
# (independent of first finding a covering text chunk).
# ═══════════════════════════════════════════════════════════════════════════════

def search_asset_narrations(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Cosine-similarity search over asset_narrations.narration_embedding,
    joined back to assets_metadata (MinIO location) and document_metadata
    (for the same country/sai_name/doc_type/audit_type filters search_chunks
    honors). Use when the query is specifically about what a table/figure
    shows, rather than needing the surrounding chunk text first.
    """
    if query_vector is None:
        if not query_text:
            logger.warning("search_asset_narrations called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_ragcore_where(norm_filters)
    # _build_ragcore_where's clauses reference dm.*/c.* -- swap "c." (chunks
    # alias) for "ac." (audit_chunks alias used in this query) so
    # has_table/has_figure/language filters still apply here too.
    where_sql = where_sql.replace("c.", "ac.")
    if asset_type in ("table", "graph"):
        where_sql = (where_sql + " AND a.asset_type = %s") if where_sql else "WHERE a.asset_type = %s"
        where_params = [*where_params, asset_type]

    vec = _vector_literal(query_vector)
    sql = f"""
        SELECT a.asset_id, a.doc_id, a.chunk_id, a.asset_type, a.caption,
               a.minio_bucket, a.minio_image_key, a.minio_html_key, a.table_markdown,
               n.narration, dm.doc_title, dm.document_type AS doc_type, dm.audit_type,
               dm.country, dm.sai_name AS "SAI_name", dm.publication_month, dm.publication_year,
               1 - (n.narration_embedding <=> %s::vector) AS score
        FROM asset_narrations n
        JOIN assets_metadata a ON a.asset_id = n.asset_id
        JOIN audit_chunks ac ON {chunk_tables.asset_join('ac', 'a')}
        JOIN document_metadata dm ON dm.doc_id = a.doc_id
        {where_sql}
        ORDER BY n.narration_embedding <=> %s::vector
        LIMIT %s
    """
    params = [vec, *where_params, vec, k]
    rows = _query(sql, params)
    for r in rows:
        r["score"] = float(r["score"])
        r["image_url"] = _minio_url(r["minio_bucket"], r["minio_image_key"])
        if r.get("minio_html_key"):
            r["html_url"] = _minio_url(r["minio_bucket"], r["minio_html_key"])
    logger.info("search_asset_narrations → %d hit(s)  filters=%s", len(rows), norm_filters)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# Document count
# ═══════════════════════════════════════════════════════════════════════════════

def get_document_chunks(doc_id: str) -> dict[str, Any]:
    """Every chunk of ONE document, in true reading order (page, then
    chunk sequence within page) -- for a genuine "list/show me the full
    text/all paragraphs verbatim" request, where a similarity/rerank
    search is structurally the wrong tool: it ranks chunks by relevance to
    a query and drops real but less keyword-distinctive ones, which is
    fine for "what does X say about Y" but wrong for "give me everything."
    Confirmed live as a real, concrete case: GUID 5100's own paragraphs
    1.3/1.4 are correctly extracted, real chunks that a top-k search
    simply never surfaced for a "list all paragraphs verbatim" request --
    not a data gap, a retrieval-strategy gap.

    No cap -- every corpus here is small enough that returning the full
    document is cheap (same reasoning as get_document_count's own
    uncapped document list). A prior max_chunks=150 cap on this function
    was removed on request: it never actually fired for any document seen
    so far, and an artificial ceiling on "give me everything" defeats the
    entire point of this tool over an ordinary ranked search.

    Doc-level fields (doc_title/doc_type/audit_type/country/publication_
    month/publication_year/SAI_name) are hoisted to the TOP LEVEL of this
    result, once, instead of repeated on every chunk -- see
    _hoist_doc_level_fields's own docstring for why (confirmed live as a
    real, large cost: for a 110-chunk document, those constant-per-
    document fields alone accounted for 60190 of 88798 total JSON chars
    (68%) of what this tool's result cost to hand to the LLM, dwarfing the
    28608 chars of actual chunk content). ragcore_pipeline._collect_evidence_
    from_tool_calls denormalizes these back onto each chunk hit in pure
    Python, AFTER the LLM has already seen (and paid tokens for) only the
    compact form -- so downstream citation/synthesizer code still sees
    every hit fully populated, exactly as a search hit would be."""
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        WHERE c.doc_id = %s
        ORDER BY {chunk_tables.reading_order('c', 'c.source_pages[1] NULLS LAST, c.chunk_id')}
        """,
        [doc_id],
    )
    _attach_assets(rows)
    doc_meta, chunks = _hoist_doc_level_fields(rows)
    result = {"doc_id": doc_id, **doc_meta, "chunks": chunks, "total_chunks": len(chunks), "truncated": False}
    logger.info("get_document_chunks(doc_id=%s) → %d chunks", doc_id, len(chunks))
    return result


def get_document_count(norm_filters: dict | None = None) -> dict[str, Any]:
    """
    Count unique documents + matching chunks for the given filters (exact
    SQL aggregation, mirrors audit_db_client.fetch_all_ir_chunks_for_count).

    document_ids/documents come straight from document_metadata -- the real
    doc-level metadata table -- with NO cap (used to be LIMIT 10, silently
    truncating; confirmed live as a real bug: a "how many STANDARDS
    pronouncements are there, list them" follow-up couldn't be answered
    from the count call's own evidence because it only ever carried 10 of
    the real 49 names, so the executor fell back to an ordinary content
    search that returned unrelated chunk-level results instead of the
    actual document list). Every corpus here is small enough (low
    hundreds of documents at most) that returning the full list is cheap.
    """
    where_sql, params = _build_ragcore_where(norm_filters)

    sql = f"""
        SELECT COUNT(DISTINCT c.doc_id) AS unique_document_count, COUNT(*) AS chunk_count
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        {where_sql}
    """
    agg = _query(sql, params)
    unique_count = agg[0]["unique_document_count"] if agg else 0
    chunk_count = agg[0]["chunk_count"] if agg else 0

    ids_sql = f"""
        SELECT DISTINCT dm.doc_id, dm.doc_title, dm.country, dm.publication_year FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        {where_sql}
        ORDER BY dm.doc_id
    """
    doc_rows = _query(ids_sql, params)
    documents = [
        {"doc_id": r["doc_id"], "doc_title": r["doc_title"], "country": r["country"], "publication_year": r["publication_year"]}
        for r in doc_rows
    ]

    total = _query("SELECT COUNT(*) AS n FROM audit_chunks")
    total_chunks_in_store = total[0]["n"] if total else 0

    # "How many countries/what year had the most documents" needs a real
    # per-document breakdown, not just a bare count -- confirmed live as a
    # real bug: "how many countries does the ENVAUDIT corpus cover" and "which
    # year had the most RAGCORE documents" both had no way to be answered
    # from this tool's old output (just doc_id + doc_title), so the
    # synthesizer either declined to answer or guessed from whatever
    # source citations happened to be in its own context window (off by
    # one on a "how many countries" count once observed live). country/
    # publication_year are the same document_metadata columns already
    # being selected above, so this is a zero-extra-query addition.
    countries = sorted({d["country"] for d in documents if d["country"]})
    documents_by_year: dict[str, int] = {}
    for d in documents:
        year = d["publication_year"]
        if year:
            documents_by_year[str(year)] = documents_by_year.get(str(year), 0) + 1

    result = {
        "unique_document_count": unique_count,
        "document_ids": [d["doc_id"] for d in documents],
        "documents": documents,
        "chunk_count": chunk_count,
        "total_chunks_in_store": total_chunks_in_store,
        "filters_applied": norm_filters or {},
        "unique_countries": countries,
        "unique_country_count": len(countries),
        "documents_by_year": dict(sorted(documents_by_year.items())),
    }
    logger.info(
        "get_document_count → unique_document_count=%d chunk_count=%d",
        result["unique_document_count"], result["chunk_count"],
    )
    return result


def get_document_count_by_group(dimension: str, norm_filters: dict | None = None) -> dict[str, Any]:
    """
    ONE-SHOT "count by X" aggregation: how many documents fall under EACH
    real value of `dimension`, in a single query -- same one-call-not-N-
    calls principle as search_chunks_by_group, applied to counting instead
    of content search. Added specifically to close a confirmed, repeated
    real bug this session: an N-way comparison count ("how many GUID vs
    ISSAI vs STANDARDS-P documents") had no way to be answered except N
    separate get_document_count calls, one per value -- inflating a single
    turn's tool-call count and prompt-token cost by a factor of N with no
    way to avoid it. This returns every real value's count together.

    Returns {"dimension": str, "groups": [{"value": str, "unique_document_
    count": int}], "filters_applied": dict}. Only counts values that are
    non-null/non-empty (same NOT NULL discipline search_chunks_by_group
    already applies) -- a document with no value for `dimension` simply
    doesn't appear in any group, rather than appearing under a misleading
    blank one.
    """
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"get_document_count_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = _TABLE_ALIAS[table]

    where_sql, params = _build_ragcore_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    sql = f"""
        SELECT {alias}.{column} AS value, COUNT(DISTINCT c.doc_id) AS unique_document_count
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        ORDER BY unique_document_count DESC
    """
    rows = _query(sql, params)
    groups = [{"value": r["value"], "unique_document_count": r["unique_document_count"]} for r in rows]
    logger.info(
        "get_document_count_by_group(dimension=%s) → %d group(s)", dimension, len(groups),
    )
    return {"dimension": dimension, "groups": groups, "filters_applied": norm_filters or {}}


# ═══════════════════════════════════════════════════════════════════════════════
# Metadata helper — used by ragcore_filter_normalizer.MetadataCache at startup
# ═══════════════════════════════════════════════════════════════════════════════

# field_name (as ragcore_filter_normalizer calls it) -> (table name, column)
_FIELD_TO_TABLE_COLUMN = {
    "country": ("document_metadata", "country"),
    "sai_name": ("document_metadata", "sai_name"),
    "SAI_name": ("document_metadata", "sai_name"),
    "doc_type": ("document_metadata", "document_type"),
    "document_type": ("document_metadata", "document_type"),
    "audit_type": ("document_metadata", "audit_type"),
    "doc_id": ("document_metadata", "doc_id"),
    "doc_title": ("document_metadata", "doc_title"),
    "publication_year": ("document_metadata", "publication_year"),
    "publication_month": ("document_metadata", "publication_month"),
    "language": ("audit_chunks", "language"),  # chunk-level, not doc-level
    "section_level": ("audit_chunks", "section_level"),
}
_TABLE_ALIAS = {"document_metadata": "dm", "audit_chunks": "c"}


def list_matching_entities(
    query_vector: list[float] | None = None,
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
    min_score: float = 0.3,
    limit: int = 50,
) -> list[dict]:
    """
    For a "breakdown by X" query (e.g. "summarize cybersecurity findings,
    country wise" -- but genuinely ANY dimension in _FIELD_TO_TABLE_COLUMN,
    not a hardcoded subset: sai_name, doc_type, audit_type, publication_year,
    whatever the query actually asks to break down by), a flat top-k
    search_chunks call silently starves whole groups out of the answer: it
    returns the single most-similar chunks CORPUS-WIDE, not "the best chunk
    per group" -- confirmed live on a real query where Netherlands (3rd-most
    relevant content in the ENTIRE corpus, 139 matching chunks) never
    appeared in the top 8, because a couple of other countries' documents
    happened to score marginally higher and filled every slot, even after
    top_k was later raised to 25.

    This does the opposite: GROUP BY the requested dimension and take each
    group's OWN best cosine score, so a group only gets dropped for
    genuinely having no relevant content (below min_score), never for
    losing a popularity contest against other groups.

    dimension must be a key already in _FIELD_TO_TABLE_COLUMN -- the same
    single source of truth every other filter/lookup in this module already
    validates against (get_unique_values, _build_ragcore_where's columns),
    not a second, narrower list invented just for this function. Anything
    the rest of the app already treats as a real, queryable field works
    here too, chunk-level or doc-level alike.

    Callers should follow this with one search_chunks call PER returned
    value (that value added into norm_filters) -- the exact same "never
    merge, search each independently" pattern already used for
    comparison_entities, just with discovered values instead of
    user-named ones.

    Returns [{"<dimension>": value, "score": float, "chunk_count": int}, ...]
    ordered by score descending. Raises ValueError for a dimension this
    module doesn't otherwise recognize, rather than building SQL off an
    unvalidated column name.
    """
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"list_matching_entities: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = _TABLE_ALIAS[table]

    if query_vector is None:
        if not query_text:
            logger.warning("list_matching_entities called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding  # lazy import, avoids circular deps  # lazy import, avoids circular deps
        query_vector = get_embedding(query_text)

    vec = _vector_literal(query_vector)
    where_sql, where_params = _build_ragcore_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    sql = f"""
        SELECT {alias}.{column} AS value,
               MAX(1 - (c.embedding <=> %s::vector)) AS score,
               COUNT(*) AS chunk_count
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        HAVING MAX(1 - (c.embedding <=> %s::vector)) >= %s
        ORDER BY score DESC
        LIMIT %s
    """
    params = [vec, *where_params, vec, min_score, limit]
    rows = _query(sql, params)
    for r in rows:
        r["score"] = float(r["score"])
        r[dimension] = r.pop("value")
    logger.info(
        "list_matching_entities → %d value(s) for dimension=%s  filters=%s",
        len(rows), dimension, norm_filters,
    )
    return rows


def search_chunks_by_group(
    query_vector: list[float] | None = None,
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
    total_budget: int | None = None,
    min_score: float = 0.3,
    mode: str | None = None,
) -> dict[str, Any]:
    """
    One-shot "breakdown by X" retrieval: discovers which values of `dimension`
    have genuinely relevant content AND fetches each one's own top chunks, in
    a SINGLE call -- collapsing the previous two-step pattern
    (list_matching_entities, then one search_chunks call per discovered
    value) from N+1 real tool calls down to 1. Same per-group ranking
    principle as list_matching_entities (each group judged on its OWN best
    match, not a corpus-wide top-k that can silently starve a group out --
    see that function's docstring), but the actual chunk fetch happens here
    too, in the same call, instead of requiring the caller to loop.

    Internally two SQL round trips (which groups qualify, then a single
    windowed query fetching every qualifying group's top chunks at once) --
    external contract is still exactly one function/tool call regardless of
    how many groups exist, same total_budget-divided-by-group-count behavior
    list_matching_entities's suggested_top_k gave callers before, just
    applied automatically instead of trusting the caller to pass it back.

    Returns {"groups": [{"<dimension>": value, "score": float, "hit_count":
    int, "hits": [...]}]}, each group's hits already carrying the same
    shape/auto-attached assets as a normal search_chunks call. Empty
    "groups" list if nothing meets min_score anywhere.
    """
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"search_chunks_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = _TABLE_ALIAS[table]

    if query_vector is None:
        if not query_text:
            logger.warning("search_chunks_by_group called with neither query_vector nor query_text")
            return {"groups": []}
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    if mode is None:
        from ragcore.core.config import RAGCORE_RETRIEVAL_MODE
        mode = RAGCORE_RETRIEVAL_MODE
    if total_budget is None:
        from ragcore.core.config import TOP_K
        total_budget = TOP_K

    vec = _vector_literal(query_vector)
    where_sql, where_params = _build_ragcore_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    # Pass 1: which groups actually qualify, and their own best score --
    # same query list_matching_entities runs, needed here to know how many
    # groups to divide total_budget across before the real fetch.
    group_sql = f"""
        SELECT {alias}.{column} AS value, MAX(1 - (c.embedding <=> %s::vector)) AS score
        FROM audit_chunks c
        JOIN document_metadata dm ON dm.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        HAVING MAX(1 - (c.embedding <=> %s::vector)) >= %s
        ORDER BY score DESC
    """
    group_rows = _query(group_sql, [vec, *where_params, vec, min_score])
    if not group_rows:
        logger.info("search_chunks_by_group → 0 qualifying groups for dimension=%s", dimension)
        return {"groups": []}

    per_group_k = max(3, total_budget // len(group_rows))
    values = [r["value"] for r in group_rows]

    if mode == "key_summary":
        select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY
        join_sql = "LEFT JOIN key_audit_chunks k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id"
    else:
        select_cols = _HIT_SELECT_COLUMNS
        join_sql = ""

    # Pass 2: top per_group_k chunks for EVERY qualifying group, in one
    # windowed query -- this is the actual "one-to-many" fetch.
    ranked_sql = f"""
        SELECT * FROM (
            SELECT {select_cols}, {alias}.{column} AS group_value,
                   1 - (c.embedding <=> %s::vector) AS score,
                   ROW_NUMBER() OVER (
                       PARTITION BY {alias}.{column}
                       ORDER BY c.embedding <=> %s::vector
                   ) AS rank_in_group
            FROM audit_chunks c
            JOIN document_metadata dm ON dm.doc_id = c.doc_id
            {join_sql}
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
        "search_chunks_by_group → %d group(s), %d total hit(s), per_group_k=%d, dimension=%s",
        len(groups), len(rows), per_group_k, dimension,
    )
    return {"groups": groups}


def get_doc_id_to_source_file() -> list[dict]:
    """Every document_metadata row's (doc_id, source_file) pair -- used by
    ragcore_doc_resolver to resolve each doc_id to its real MinIO source PDF
    key. Not filtered/joined -- the resolver does its own basename matching
    against the live MinIO object list."""
    rows = _query("SELECT doc_id, source_file FROM document_metadata")
    return rows


def get_unique_values(field_name: str, limit: int = 16_384) -> set:
    """Return unique non-empty values for a scalar field (called at startup
    by ragcore_filter_normalizer.MetadataCache.load_metadata)."""
    table, column = _FIELD_TO_TABLE_COLUMN.get(field_name, ("document_metadata", field_name.lower()))
    sql = f"""
        SELECT DISTINCT {column} AS v FROM {table}
        WHERE {column} IS NOT NULL AND {column}::text != ''
        LIMIT %s
    """
    rows = _query(sql, [limit])
    values = {str(r["v"]).strip() for r in rows if r.get("v")}
    values.discard("")
    logger.info(
        "get_unique_values('%s' → %s.%s) → %d unique values", field_name, table, column, len(values)
    )
    return values


def get_sai_name_countries() -> dict[str, list[str]]:
    """Each real sai_name -> the countries whose documents use it, read live
    from document_metadata. Lets the filter matcher see that one name can belong to
    several countries' SAIs, and one country's SAI can appear under several
    names -- see ragcore_agents._prefer_country_over_sai_name."""
    rows = _query(
        'SELECT sai_name, array_agg(DISTINCT country) AS countries FROM document_metadata '
        'WHERE sai_name IS NOT NULL AND country IS NOT NULL GROUP BY sai_name'
    )
    return {r["sai_name"]: sorted(r["countries"]) for r in rows}
