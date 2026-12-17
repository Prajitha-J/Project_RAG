"""
envaudit_db_client.py — Data-access layer for the ENVAUDIT (environmental audit)
chunk schema. Mirrors ragcore_db_client.py's exact pattern (same connection
pool, same parameterized-SQL style, same switch-diversion-free asset
attachment) -- pointed at the ENVAUDIT_-prefixed tables instead of the
unprefixed RAGCORE ones, since they're the same shape:

  - ENVAUDIT_document_metadata (62 rows): doc_id, doc_title, document_type,
    audit_type ('environmental' for every row -- this whole corpus IS
    ENVAUDIT), country, sai_name, published_on, publication_month,
    publication_year.
  - ENVAUDIT_audit_chunks (8,702 rows): chunk_id (TEXT here, not int -- the
    re-chunk's own ids are strings like "IND_01-ENV_GOVERNANCE-1", unlike
    RAGCORE's integer chunk_id), doc_id, title, subtitle, content, figures,
    tables, section_id, section_level, has_figure, has_table, embedding
    (bge-m3, 1024-dim), PLUS domain/domain_code -- the one real schema
    difference from RAGCORE's audit_chunks, added this session specifically
    for this corpus (15 environmental domains: Climate Change & Emissions,
    Energy, Air Quality & Pollution Control, etc.).
  - ENVAUDIT_assets_metadata / ENVAUDIT_asset_narrations (1,319 rows each, 1:1):
    same shape as RAGCORE's assets_metadata/asset_narrations, asset_type
    'table'/'graph', same MinIO bucket ('ragcore', not a separate ENVAUDIT
    bucket -- these images live alongside RAGCORE's own under
    assets/{graphs,tables}/<Country>/<doc_name>/<file>).
  - ENVAUDIT_key_audit_chunks: created but not yet populated (no key-summary
    generation has run for this corpus) -- the LEFT JOIN below degrades
    gracefully to raw content, has_key_summary=false, same as a RAGCORE
    chunk that hasn't been summarized yet.

norm_filters dict keys (via normalize_envaudit_filters in ragcore_tools.py):
    country, sai_name, doc_type, audit_type, publication_month,
    publication_year, doc_id, doc_title, section_level, has_table,
    has_figure, domain, domain_code -- domain/domain_code are the one
    filter RAGCORE's own _build_ragcore_where doesn't have a column for.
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
    RAGCORE_MINIO_ENDPOINT, RAGCORE_MINIO_USE_SSL,
)

logger = logging.getLogger(__name__)

TOP_K = RAGCORE_DB_DEFAULT_TOP_K


def _resolve_top_k(requested: int | None) -> int:
    k = requested if requested is not None else TOP_K
    return max(1, min(k, RAGCORE_DB_MAX_TOP_K))


# Same asset-boosted re-ranking as standards_db_client.search_standards_chunks
# (see that module's docstring for the full "Audit Design Matrix" story
# behind why this exists) -- a chunk whose real content is mostly a
# figure/table embeds weakly on its own raw text but strongly via its
# narration, so the initial candidate pool is fetched wider than top_k and
# re-ranked by max(chunk_score, best_attached_asset_score) before
# truncating to what the caller actually asked for.
WIDE_POOL_MULTIPLIER = 4
WIDE_POOL_MIN = 100
WIDE_POOL_MAX = 400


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
        "Connected to RAGCORE_DB (Postgres) at %s:%s/%s for ENVAUDIT (pool %d-%d)",
        RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME,
        RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX,
    )
    return pool


_db = db_gateway.ResilientPool("envaudit", _make_pool)   # stale-connection recovery and visible failure live in db_gateway


def _query(sql: str, params: list | tuple = (), ann_pool: int | None = None) -> list[dict]:
    """`ann_pool`: the number of candidates a vector search wants -- sets the HNSW search settings (see db_gateway.ann_settings)."""
    return _db.run(sql, params, session_sets=db_gateway.ann_settings(ann_pool) if ann_pool else ())


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def _build_envaudit_where(norm_filters: dict | None) -> tuple[str, list]:
    """dm = ENVAUDIT_document_metadata, c = ENVAUDIT_audit_chunks (aliases used by
    every query below)."""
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
        """Same open-lower-bound-not-BETWEEN reasoning as ragcore_db_client's
        _eq_or_range -- a year-span query wants recent-onward, not a closed
        window that can silently exclude the most relevant, most recent
        document."""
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
    _eq_or_range("dm.publication_year", "publication_year")
    _eq("dm.publication_month", "publication_month")
    _eq("c.section_level", "section_level")
    _eq("c.doc_id", "doc_id")
    _title = norm_filters.get("doc_title")
    if _title is not None and str(_title) not in ("None", "null", ""):
        clauses.append(chunk_tables.title_match_sql("dm.doc_title"))  # quote style and case ignored, see title_match_sql
        params.append(_title)
    _doc_ids = norm_filters.get("doc_ids")   # a set of documents resolved by the canonical registry (registry.documents_matching)
    if isinstance(_doc_ids, (list, tuple, set)):
        clauses.append("c.doc_id = ANY(%s)")   # an empty set matches nothing, on purpose: no document satisfies the attributes
        params.append(list(_doc_ids))
    _eq("c.domain", "domain")
    _eq("c.domain_code", "domain_code")

    def _bool_filter(col: str, key: str):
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
    dm.sai_name AS "SAI_name", c.source_pages, c.domain, c.domain_code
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


# Same switch-diversion "triage" pattern as RAGCORE's own
# _HIT_SELECT_COLUMNS_KEY_SUMMARY -- degrades gracefully to raw content
# right now since ENVAUDIT_key_audit_chunks is still empty (no key-summary
# generation has run for this corpus yet).
_HIT_SELECT_COLUMNS_KEY_SUMMARY = """
    c.chunk_id, c.doc_id, dm.doc_title, dm.document_type AS doc_type,
    dm.audit_type, dm.country, c.title, c.subtitle,
    COALESCE(k.key_summary, c.content) AS content,
    (k.key_summary IS NOT NULL) AS has_key_summary,
    c.figures, c.tables AS "table", c.language, c.section_id, c.section_level,
    dm.publication_month, dm.publication_year, c.has_table, c.has_figure,
    dm.sai_name AS "SAI_name", c.source_pages, c.domain, c.domain_code
""" + chunk_tables.citation_select("c")

_ASSET_SELECT_COLUMNS = """
    a.asset_id, a.asset_type, a.caption, a.minio_bucket, a.minio_image_key,
    a.minio_html_key, a.table_markdown, n.narration
"""


def _minio_url(bucket: str, key: str) -> str:
    scheme = "https" if RAGCORE_MINIO_USE_SSL else "http"
    return f"{scheme}://{RAGCORE_MINIO_ENDPOINT}/{bucket}/{key}"


def _image_filenames(tables_or_figures: list[dict] | None) -> list[str]:
    out = []
    for entry in tables_or_figures or []:
        img = (entry or {}).get("image") or ""
        if img:
            out.append(img.rsplit("/", 1)[-1])
    return out


def _assets_by_filenames(pairs: list[tuple[str, str]], query_vector: list[float] | None = None) -> list[dict]:
    """Same filename-based matching as ragcore_db_client's own version, and
    for the same reason (a chunk's own tables/figures JSONB is the ground
    truth for which real asset it points to, not chunk_id alone)."""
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
            FROM "ENVAUDIT_assets_metadata" a
            JOIN "ENVAUDIT_asset_narrations" n ON n.asset_id = a.asset_id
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
            FROM "ENVAUDIT_assets_metadata" a
            JOIN "ENVAUDIT_asset_narrations" n ON n.asset_id = a.asset_id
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


def get_chunk_assets(doc_id: str, chunk_id: str) -> list[dict]:
    chunk_rows = _query(
        'SELECT tables, figures FROM "ENVAUDIT_audit_chunks" WHERE doc_id = %s AND chunk_id = %s',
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
    """Final ordering is the hybrid SQL's own vector+BM25 RRF score, no
    cross-encoder pass; an attached asset's relevance only breaks exact
    ties -- see ragcore_db_client._order_by_rrf. Duplicated per-module,
    matching this codebase's pattern of each corpus client owning its own
    logic."""
    def _best_asset(r: dict) -> float:
        return max(((a.get("relevance_score") or 0.0) for a in r.get("assets") or []), default=0.0)

    rows.sort(key=lambda r: (r["score"], _best_asset(r)), reverse=True)
    return rows


def search_envaudit_chunks(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    mode: str | None = None,
) -> list[dict]:
    """
    Hybrid ANN + BM25 search over ENVAUDIT_audit_chunks fused by Reciprocal
    Rank Fusion (no cross-encoder), with the same asset attachment and
    asset tie-break as standards_db_client.search_standards_chunks. Each hit
    carries vector_similarity and text_rank (see ragcore_db_client.
    search_chunks).

    mode controls hit["content"] the same way ragcore_db_client.search_chunks
    does ("key_summary" vs "full_content") -- ENVAUDIT_key_audit_chunks is
    currently empty, so key_summary mode degrades to raw content with
    has_key_summary=false on every hit until that gets backfilled.
    """
    if query_vector is None:
        if not query_text:
            logger.warning("search_envaudit_chunks called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    if mode is None:
        from ragcore.core.config import RAGCORE_RETRIEVAL_MODE
        mode = RAGCORE_RETRIEVAL_MODE

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_envaudit_where(norm_filters)
    vec = _vector_literal(query_vector)
    pool_size = min(max(k * WIDE_POOL_MULTIPLIER, WIDE_POOL_MIN), WIDE_POOL_MAX)

    if mode == "key_summary":
        select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY
        join_sql = 'LEFT JOIN "ENVAUDIT_key_audit_chunks" k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id'
    else:
        select_cols = _HIT_SELECT_COLUMNS
        join_sql = ""

    if query_text:
        # HYBRID: pgvector cosine fused with Postgres full-text search via
        # Reciprocal Rank Fusion -- same reasoning as ragcore_db_client.
        # search_chunks' own hybrid path (see its docstring for the full
        # rationale).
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
                FROM "ENVAUDIT_audit_chunks" c
                JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
                {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            text_ranked AS (
                SELECT c.doc_id, c.chunk_id,
                       ROW_NUMBER() OVER (
                           ORDER BY {bm25_score} DESC
                       ) AS rnk
                FROM "ENVAUDIT_audit_chunks" c
                JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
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
            JOIN "ENVAUDIT_audit_chunks" c ON c.doc_id = f.doc_id AND c.chunk_id = f.chunk_id
            JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
            {join_sql}
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params = [
            vec, *where_params, vec, pool_size,
            *score_params, *where_params, *match_params, *score_params, pool_size,
            vec, *score_params,  # vector_similarity, text_rank
            pool_size,
        ]
        logger.debug("search_envaudit_chunks (hybrid)  mode=%s  where='%s'  pool_size=%d  top_k=%d", mode, where_sql, pool_size, k)
    else:
        sql = f"""
            SELECT {select_cols},
                   1 - (c.embedding <=> %s::vector) AS score,
                   1 - (c.embedding <=> %s::vector) AS vector_similarity, 0.0 AS text_rank
            FROM "ENVAUDIT_audit_chunks" c
            JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
            {join_sql}
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = [vec, vec, *where_params, vec, pool_size]
        logger.debug("search_envaudit_chunks (vector-only)  mode=%s  where='%s'  pool_size=%d  top_k=%d", mode, where_sql, pool_size, k)
    rows = _query(sql, params, ann_pool=pool_size)
    for r in rows:
        r["score"] = float(r["score"])
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
    _attach_assets(rows, query_vector=query_vector)

    rows = _order_by_rrf(rows)
    rows = rows[:k]

    logger.info(
        "search_envaudit_chunks → %d hit(s)  mode=%s  filters=%s  pool_size=%d  assets_attached=%d",
        len(rows), mode, norm_filters, pool_size, sum(len(r["assets"]) for r in rows),
    )
    return rows


def search_envaudit_chunks_by_group(
    query_vector: list[float] | None = None,
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
    total_budget: int | None = None,
    min_score: float = 0.3,
    mode: str | None = None,
) -> dict[str, Any]:
    """
    One-shot "breakdown by X" retrieval for the ENVAUDIT corpus -- same
    contract, same two-SQL-round-trip shape, as ragcore_db_client.
    search_chunks_by_group/standards_db_client.search_standards_chunks_by_group
    (see ragcore_db_client.search_chunks_by_group's own docstring for the
    full rationale). Added so ENVAUDIT has the same grouped-retrieval
    capability RAGCORE/STANDARDS already had -- previously the only corpus
    without one, forcing a breakdown-by-domain/country ENVAUDIT query into N
    separate search_envaudit_chunks calls instead of one.

    Returns {"groups": [{"<dimension>": value, "score": float, "hit_count":
    int, "hits": [...]}]}, each group's hits shaped like a normal
    search_envaudit_chunks hit (assets included). Empty "groups" if nothing
    meets min_score anywhere.
    """
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"search_envaudit_chunks_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = _TABLE_ALIAS[table]

    if query_vector is None:
        if not query_text:
            logger.warning("search_envaudit_chunks_by_group called with neither query_vector nor query_text")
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
    where_sql, where_params = _build_envaudit_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    group_sql = f"""
        SELECT {alias}.{column} AS value, MAX(1 - (c.embedding <=> %s::vector)) AS score
        FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        HAVING MAX(1 - (c.embedding <=> %s::vector)) >= %s
        ORDER BY score DESC
    """
    group_rows = _query(group_sql, [vec, *where_params, vec, min_score])
    if not group_rows:
        logger.info("search_envaudit_chunks_by_group → 0 qualifying groups for dimension=%s", dimension)
        return {"groups": []}

    per_group_k = max(3, total_budget // len(group_rows))
    values = [r["value"] for r in group_rows]

    if mode == "key_summary":
        select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY
        join_sql = 'LEFT JOIN "ENVAUDIT_key_audit_chunks" k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id'
    else:
        select_cols = _HIT_SELECT_COLUMNS
        join_sql = ""

    ranked_sql = f"""
        SELECT * FROM (
            SELECT {select_cols}, {alias}.{column} AS group_value,
                   1 - (c.embedding <=> %s::vector) AS score,
                   ROW_NUMBER() OVER (
                       PARTITION BY {alias}.{column}
                       ORDER BY c.embedding <=> %s::vector
                   ) AS rank_in_group
            FROM "ENVAUDIT_audit_chunks" c
            JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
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
        "search_envaudit_chunks_by_group → %d group(s), %d total hit(s), per_group_k=%d, dimension=%s",
        len(groups), len(rows), per_group_k, dimension,
    )
    return {"groups": groups}


def get_key_summaries(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Same batched lookup as ragcore_db_client.get_key_summaries, against this corpus's own
    ENVAUDIT_key_audit_chunks (resolves to _v2 the same way every other table here does). Currently
    returns {} for every pair since that table has no rows yet -- callers already treat a missing
    entry as "keep raw content", so this degrades the same way as always, not a new behaviour."""
    if not pairs:
        return {}
    rows = _query(
        """
        SELECT k.doc_id, k.chunk_id, k.key_summary
        FROM "ENVAUDIT_key_audit_chunks" k
        WHERE (k.doc_id, k.chunk_id) IN %s AND k.key_summary IS NOT NULL
        """,
        [tuple(pairs)],
    )
    return {(r["doc_id"], r["chunk_id"]): r["key_summary"] for r in rows}


def get_envaudit_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        WHERE c.doc_id = %s AND c.chunk_id = %s
        """,
        [doc_id, chunk_id],
    )
    if not rows:
        return None
    row = rows[0]
    chunk_tables.stitch_split_pieces(_query, '"ENVAUDIT_audit_chunks"', row)
    _attach_assets([row])
    return row


def search_envaudit_asset_narrations(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    if query_vector is None:
        if not query_text:
            logger.warning("search_envaudit_asset_narrations called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_envaudit_where(norm_filters)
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
               ac.domain, ac.domain_code,
               1 - (n.narration_embedding <=> %s::vector) AS score
        FROM "ENVAUDIT_asset_narrations" n
        JOIN "ENVAUDIT_assets_metadata" a ON a.asset_id = n.asset_id
        JOIN "ENVAUDIT_audit_chunks" ac ON {chunk_tables.asset_join('ac', 'a')}
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = a.doc_id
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
    logger.info("search_envaudit_asset_narrations → %d hit(s)  filters=%s", len(rows), norm_filters)
    return rows


def get_envaudit_document_chunks(doc_id: str) -> dict[str, Any]:
    """Every chunk of ONE ENVAUDIT document, in true reading order -- see
    ragcore_db_client.get_document_chunks's docstring for the full "why this
    exists" (including why a prior max_chunks=150 cap was removed here
    too). ENVAUDIT's chunk_id is TEXT shaped "<doc_id>-<label>-<N>" (same
    convention as STANDARDS's, not RAGCORE's plain integer), so the numeric
    tiebreaker strips everything up to the last hyphen before casting.

    Doc-level fields (doc_title/doc_type/audit_type/country/publication_
    month/publication_year/SAI_name) are hoisted to the TOP LEVEL of this
    result instead of repeated on every chunk -- see ragcore_db_client.
    _hoist_doc_level_fields's docstring for why."""
    rows = _query(
        f"""
        SELECT {_HIT_SELECT_COLUMNS}
        FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        WHERE c.doc_id = %s
        ORDER BY {chunk_tables.reading_order('c', "c.source_pages[1] NULLS LAST, (regexp_replace(c.chunk_id, '^.*-', ''))::int")}
        """,
        [doc_id],
    )
    _attach_assets(rows)
    doc_meta, chunks = _hoist_doc_level_fields(rows)
    result = {"doc_id": doc_id, **doc_meta, "chunks": chunks, "total_chunks": len(chunks), "truncated": False}
    logger.info("get_envaudit_document_chunks(doc_id=%s) → %d chunks", doc_id, len(chunks))
    return result


def get_envaudit_document_count(norm_filters: dict | None = None) -> dict[str, Any]:
    """document_ids/documents come straight from ENVAUDIT_document_metadata
    (the real doc-level metadata table) with NO cap -- see ragcore_db_client.
    get_document_count's docstring for why this matters (a "list them"
    follow-up needs the real full list, not a 10-item sample)."""
    where_sql, params = _build_envaudit_where(norm_filters)

    sql = f"""
        SELECT COUNT(DISTINCT c.doc_id) AS unique_document_count, COUNT(*) AS chunk_count
        FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        {where_sql}
    """
    agg = _query(sql, params)
    unique_count = agg[0]["unique_document_count"] if agg else 0
    chunk_count = agg[0]["chunk_count"] if agg else 0

    ids_sql = f"""
        SELECT DISTINCT dm.doc_id, dm.doc_title, dm.country, dm.publication_year FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        {where_sql}
        ORDER BY dm.doc_id
    """
    doc_rows = _query(ids_sql, params)
    documents = [
        {"doc_id": r["doc_id"], "doc_title": r["doc_title"], "country": r["country"], "publication_year": r["publication_year"]}
        for r in doc_rows
    ]

    total = _query('SELECT COUNT(*) AS n FROM "ENVAUDIT_audit_chunks"')
    total_chunks_in_store = total[0]["n"] if total else 0

    # Same country/year breakdown addition as ragcore_db_client.get_document_
    # count -- see its docstring/comment for the real bug this closes
    # ("how many countries does the ENVAUDIT corpus cover" had no way to be
    # answered from doc_id+doc_title alone).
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
        "get_envaudit_document_count → unique_document_count=%d chunk_count=%d",
        result["unique_document_count"], result["chunk_count"],
    )
    return result


def get_envaudit_document_count_by_group(dimension: str, norm_filters: dict | None = None) -> dict[str, Any]:
    """ONE-SHOT "count by X" aggregation for the ENVAUDIT corpus -- see
    ragcore_db_client.get_document_count_by_group's docstring for the full
    rationale. Returns {"dimension": str, "groups": [{"value": str,
    "unique_document_count": int}], "filters_applied": dict}."""
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"get_envaudit_document_count_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    table, column = _FIELD_TO_TABLE_COLUMN[dimension]
    alias = _TABLE_ALIAS[table]

    where_sql, params = _build_envaudit_where(norm_filters)
    not_null_clause = f"{alias}.{column} IS NOT NULL AND {alias}.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    sql = f"""
        SELECT {alias}.{column} AS value, COUNT(DISTINCT c.doc_id) AS unique_document_count
        FROM "ENVAUDIT_audit_chunks" c
        JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id
        {where_sql}
        GROUP BY {alias}.{column}
        ORDER BY unique_document_count DESC
    """
    rows = _query(sql, params)
    groups = [{"value": r["value"], "unique_document_count": r["unique_document_count"]} for r in rows]
    logger.info(
        "get_envaudit_document_count_by_group(dimension=%s) → %d group(s)", dimension, len(groups),
    )
    return {"dimension": dimension, "groups": groups, "filters_applied": norm_filters or {}}


# field_name (as ragcore_filter_normalizer calls it) -> (table name, column)
_FIELD_TO_TABLE_COLUMN = {
    "country": ("ENVAUDIT_document_metadata", "country"),
    "sai_name": ("ENVAUDIT_document_metadata", "sai_name"),
    "SAI_name": ("ENVAUDIT_document_metadata", "sai_name"),
    "doc_type": ("ENVAUDIT_document_metadata", "document_type"),
    "document_type": ("ENVAUDIT_document_metadata", "document_type"),
    "audit_type": ("ENVAUDIT_document_metadata", "audit_type"),
    "doc_id": ("ENVAUDIT_document_metadata", "doc_id"),
    "doc_title": ("ENVAUDIT_document_metadata", "doc_title"),
    "publication_year": ("ENVAUDIT_document_metadata", "publication_year"),
    "publication_month": ("ENVAUDIT_document_metadata", "publication_month"),
    "section_level": ("ENVAUDIT_audit_chunks", "section_level"),
    "domain": ("ENVAUDIT_audit_chunks", "domain"),
    "domain_code": ("ENVAUDIT_audit_chunks", "domain_code"),
}
_TABLE_ALIAS = {"ENVAUDIT_document_metadata": "dm", "ENVAUDIT_audit_chunks": "c"}


def get_doc_id_to_source_file() -> list[dict]:
    """ENVAUDIT has no source PDFs uploaded to MinIO (unlike RAGCORE/STANDARDS) --
    the original per-document PDFs this corpus's OCR was run against were
    never uploaded anywhere the pipeline can serve them from. source_file
    on ENVAUDIT_document_metadata is just the jsonl filename, not a real PDF
    key -- so no envaudit_doc_resolver exists yet and has_source_pdf will
    correctly read false for every ENVAUDIT hit until/unless that's added."""
    rows = _query('SELECT doc_id, source_file FROM "ENVAUDIT_document_metadata"')
    return rows


def get_unique_values(field_name: str, limit: int = 16_384) -> set:
    table, column = _FIELD_TO_TABLE_COLUMN.get(field_name, ("ENVAUDIT_document_metadata", field_name.lower()))
    sql = f"""
        SELECT DISTINCT {column} AS v FROM "{table}"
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
    from "ENVAUDIT_document_metadata". Lets the filter matcher see that one name can belong to
    several countries' SAIs, and one country's SAI can appear under several
    names -- see ragcore_agents._prefer_country_over_sai_name."""
    rows = _query(
        'SELECT sai_name, array_agg(DISTINCT country) AS countries FROM "ENVAUDIT_document_metadata" '
        'WHERE sai_name IS NOT NULL AND country IS NOT NULL GROUP BY sai_name'
    )
    return {r["sai_name"]: sorted(r["countries"]) for r in rows}
