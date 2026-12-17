"""
ragcore_manuals_db_client.py — Data-access layer for the RAGCORE_manuals corpus:
6 of CAG's (India's Comptroller and Auditor General) own internal procedural
audit manuals (Civil/Commercial/Compliance/Finance-Sector-Commercial/PRIs/IS
audit manuals), 1,571 chunks. Distinct from "ragcore" (country-level audit
report FINDINGS) and "standards" (international standard-setting pronouncements)
-- this corpus is one SAI's own internal guidance on HOW to audit.

Single real table, no "_v2" twin (not in chunk_tables.V2_TABLES -- plain SQL,
no resolve()/citation_select()/reading_order() wrapping needed). All doc-level
fields (doc_title, country, sai_name, published_on, document_type, citation)
are denormalized directly onto every chunk row -- same shape as
ENVAUDIT_audit_chunks_v2 -- so there is no separate *_doc_metadata table to JOIN.

No asset narrations (no separate figure/table narration table was built
during this corpus's ingestion -- has_table/has_figure/tables/figures exist
on the chunk row but nothing attaches to them yet, so every hit's "assets"
is always []). No citation graph between documents (no governing_
pronouncements/related_pronouncements -- single-SAI manuals don't cite each
other the way STANDARDS pronouncements do). No key-summary table either: mode=
"key_summary" degrades to raw content with has_key_summary=false on every
hit, same as any other corpus before its key-summary generation has run.

norm_filters dict keys (via normalize_ragcore_manuals_filters in ragcore_tools.py):
    doc_id, doc_title, published_on, section_level, has_table, has_figure --
    country/sai_name/document_type are constant across every row ("India" /
    "Comptroller and Auditor General of India (CAG)" / "Manual") so they are
    returned as display/citation fields but intentionally NOT filterable here
    (filtering on a constant can't narrow anything) and not in
    _FIELD_TO_TABLE_COLUMN / the metadata cache.
"""
import logging
from typing import Any

import psycopg2.extras
from ragcore.db import chunk_tables
from ragcore.db import db_gateway
from psycopg2.pool import ThreadedConnectionPool

from ragcore.core.config import (
    RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME, RAGCORE_DB_USER, RAGCORE_DB_PASSWORD,
    RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX, RAGCORE_DB_TIMEOUT,
    RAGCORE_DB_DEFAULT_TOP_K, RAGCORE_DB_MAX_TOP_K,
)

logger = logging.getLogger(__name__)

TOP_K = RAGCORE_DB_DEFAULT_TOP_K

TABLE = '"RAGCORE_manuals"'

# Same wide-pool-then-truncate reasoning as envaudit_db_client/standards_db_client.
WIDE_POOL_MULTIPLIER = 4
WIDE_POOL_MIN = 100
WIDE_POOL_MAX = 400

_RRF_K = 60


def _resolve_top_k(requested: int | None) -> int:
    k = requested if requested is not None else TOP_K
    return max(1, min(k, RAGCORE_DB_MAX_TOP_K))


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
        "Connected to RAGCORE_DB (Postgres) at %s:%s/%s for RAGCORE_manuals (pool %d-%d)",
        RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME,
        RAGCORE_DB_POOL_MIN, RAGCORE_DB_POOL_MAX,
    )
    return pool


_db = db_gateway.ResilientPool("ragcore_manuals", _make_pool)


def _query(sql: str, params: list | tuple = (), ann_pool: int | None = None) -> list[dict]:
    return _db.run(sql, params, session_sets=db_gateway.ann_settings(ann_pool) if ann_pool else ())


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


# field_name (as ragcore_filter_normalizer calls it) -> chunk-row column. Single table, so no alias dict needed.
_FIELD_TO_TABLE_COLUMN = {
    "doc_id": "doc_id",
    "doc_title": "doc_title",
    "published_on": "published_on",
    "section_level": "section_level",
    "has_table": "has_table",
    "has_figure": "has_figure",
}


def _build_ragcore_manuals_where(norm_filters: dict | None) -> tuple[str, list]:
    """c = RAGCORE_manuals (the only alias any query below uses)."""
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

    def _bool_filter(col: str, key: str):
        val = norm_filters.get(key)
        if val is None or str(val).strip().lower() in ("none", "null", ""):
            return
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "1", "yes")
        clauses.append(f"{col} = %s")
        params.append(bool(val))

    _eq("c.doc_id", "doc_id")
    _title = norm_filters.get("doc_title")
    if _title is not None and str(_title) not in ("None", "null", ""):
        clauses.append(chunk_tables.title_match_sql("c.doc_title"))  # quote style and case ignored, see title_match_sql
        params.append(_title)
    _eq("c.published_on", "published_on")
    _eq("c.section_level", "section_level")
    _bool_filter("c.has_table", "has_table")
    _bool_filter("c.has_figure", "has_figure")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


_HIT_SELECT_COLUMNS = """
    c.chunk_id, c.doc_id, c.doc_title, c.document_type AS doc_type, c.country,
    c.sai_name AS "SAI_name", c.title, c.subtitle, c.content, c.figures,
    c.tables AS "table", c.language, c.section_id, c.section_level,
    c.published_on, c.has_table, c.has_figure, c.source_pages, c.citation
"""

# Same switch-diversion pattern as every other corpus client -- degrades to raw content (has_key_summary=false)
# since this corpus has no key-summary table at all, not just an unpopulated one.
_HIT_SELECT_COLUMNS_KEY_SUMMARY = _HIT_SELECT_COLUMNS.replace(
    "c.content,", "c.content, false AS has_key_summary,"
)


def _hoist_doc_level_fields(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Same helper as every other corpus client (duplicated per-module, this codebase's established
    pattern) -- a field only gets hoisted if it's actually identical across every row."""
    if not rows:
        return {}, []
    first = rows[0]
    doc_meta = {
        k: v for k, v in first.items()
        if not isinstance(v, list) and all(r.get(k) == v for r in rows)
    }
    chunks = [{k: v for k, v in r.items() if k not in doc_meta} for r in rows]
    return doc_meta, chunks


def search_ragcore_manuals_chunks(
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    mode: str | None = None,
) -> list[dict]:
    """Hybrid ANN + BM25 search over RAGCORE_manuals, fused by Reciprocal Rank Fusion (no cross-encoder)
    -- same shape as envaudit_db_client.search_envaudit_chunks, minus asset attachment (nothing to attach).
    Each hit carries vector_similarity and text_rank. mode="key_summary" degrades to raw content with
    has_key_summary=false (no key-summary table exists for this corpus)."""
    if query_vector is None:
        if not query_text:
            logger.warning("search_ragcore_manuals_chunks called with neither query_vector nor query_text")
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    if mode is None:
        from ragcore.core.config import RAGCORE_RETRIEVAL_MODE
        mode = RAGCORE_RETRIEVAL_MODE

    k = _resolve_top_k(top_k)
    where_sql, where_params = _build_ragcore_manuals_where(norm_filters)
    vec = _vector_literal(query_vector)
    pool_size = min(max(k * WIDE_POOL_MULTIPLIER, WIDE_POOL_MIN), WIDE_POOL_MAX)
    select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY if mode == "key_summary" else _HIT_SELECT_COLUMNS

    if query_text:
        from ragcore.retrieval.corpus_bm25 import text_leg_sql
        bm25_match, match_params, bm25_score, score_params = text_leg_sql(query_text)
        text_where_sql = (f"{where_sql} AND {bm25_match}" if where_sql else f"WHERE {bm25_match}")
        sql = f"""
            WITH vector_ranked AS (
                SELECT c.doc_id, c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rnk
                FROM {TABLE} c
                {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            text_ranked AS (
                SELECT c.doc_id, c.chunk_id,
                       ROW_NUMBER() OVER (ORDER BY {bm25_score} DESC) AS rnk
                FROM {TABLE} c
                {text_where_sql}
                ORDER BY {bm25_score} DESC
                LIMIT %s
            ),
            fused AS (
                SELECT COALESCE(v.doc_id, t.doc_id) AS doc_id, COALESCE(v.chunk_id, t.chunk_id) AS chunk_id,
                       COALESCE(1.0 / ({_RRF_K} + v.rnk), 0) + COALESCE(1.0 / ({_RRF_K} + t.rnk), 0) AS rrf_score
                FROM vector_ranked v
                FULL OUTER JOIN text_ranked t ON t.doc_id = v.doc_id AND t.chunk_id = v.chunk_id
            )
            SELECT {select_cols}, f.rrf_score AS score, 1 - (c.embedding <=> %s::vector) AS vector_similarity, {bm25_score} AS text_rank
            FROM fused f
            JOIN {TABLE} c ON c.doc_id = f.doc_id AND c.chunk_id = f.chunk_id
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params = [
            vec, *where_params, vec, pool_size,
            *score_params, *where_params, *match_params, *score_params, pool_size,
            vec, *score_params,
            pool_size,
        ]
        logger.debug("search_ragcore_manuals_chunks (hybrid)  mode=%s  where='%s'  pool_size=%d  top_k=%d",
                     mode, where_sql, pool_size, k)
    else:
        sql = f"""
            SELECT {select_cols},
                   1 - (c.embedding <=> %s::vector) AS score,
                   1 - (c.embedding <=> %s::vector) AS vector_similarity, 0.0 AS text_rank
            FROM {TABLE} c
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = [vec, vec, *where_params, vec, pool_size]
        logger.debug("search_ragcore_manuals_chunks (vector-only)  mode=%s  where='%s'  pool_size=%d  top_k=%d",
                     mode, where_sql, pool_size, k)

    rows = _query(sql, params, ann_pool=pool_size)
    for r in rows:
        r["score"] = float(r["score"])
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
        r["assets"] = []   # nothing to attach for this corpus -- see module docstring
    rows.sort(key=lambda r: r["score"], reverse=True)
    rows = rows[:k]

    logger.info("search_ragcore_manuals_chunks → %d hit(s)  mode=%s  filters=%s  pool_size=%d",
                len(rows), mode, norm_filters, pool_size)
    return rows


def search_ragcore_manuals_chunks_by_group(
    query_vector: list[float] | None = None,
    query_text: str = "",
    dimension: str = "doc_title",
    norm_filters: dict | None = None,
    total_budget: int | None = None,
    min_score: float = 0.3,
    mode: str | None = None,
) -> dict[str, Any]:
    """One-shot "breakdown by X" retrieval -- same two-SQL-round-trip shape as envaudit_db_client.
    search_envaudit_chunks_by_group. Returns {"groups": [{"<dimension>": value, "score": float,
    "hit_count": int, "hits": [...]}]}, empty "groups" if nothing meets min_score."""
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"search_ragcore_manuals_chunks_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    column = _FIELD_TO_TABLE_COLUMN[dimension]

    if query_vector is None:
        if not query_text:
            logger.warning("search_ragcore_manuals_chunks_by_group called with neither query_vector nor query_text")
            return {"groups": []}
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    if mode is None:
        from ragcore.core.config import RAGCORE_RETRIEVAL_MODE
        mode = RAGCORE_RETRIEVAL_MODE
    if total_budget is None:
        from ragcore.core.config import TOP_K as _TOP_K
        total_budget = _TOP_K

    vec = _vector_literal(query_vector)
    where_sql, where_params = _build_ragcore_manuals_where(norm_filters)
    not_null_clause = f"c.{column} IS NOT NULL AND c.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    group_sql = f"""
        SELECT c.{column} AS value, MAX(1 - (c.embedding <=> %s::vector)) AS score
        FROM {TABLE} c
        {where_sql}
        GROUP BY c.{column}
        HAVING MAX(1 - (c.embedding <=> %s::vector)) >= %s
        ORDER BY score DESC
    """
    group_rows = _query(group_sql, [vec, *where_params, vec, min_score])
    if not group_rows:
        logger.info("search_ragcore_manuals_chunks_by_group → 0 qualifying groups for dimension=%s", dimension)
        return {"groups": []}

    per_group_k = max(3, total_budget // len(group_rows))
    values = [r["value"] for r in group_rows]
    select_cols = _HIT_SELECT_COLUMNS_KEY_SUMMARY if mode == "key_summary" else _HIT_SELECT_COLUMNS

    ranked_sql = f"""
        SELECT * FROM (
            SELECT {select_cols}, c.{column} AS group_value,
                   1 - (c.embedding <=> %s::vector) AS score,
                   ROW_NUMBER() OVER (
                       PARTITION BY c.{column}
                       ORDER BY c.embedding <=> %s::vector
                   ) AS rank_in_group
            FROM {TABLE} c
            {where_sql} AND c.{column} = ANY(%s)
        ) ranked
        WHERE rank_in_group <= %s
        ORDER BY group_value, rank_in_group
    """
    params = [vec, vec, *where_params, values, per_group_k]
    rows = _query(ranked_sql, params)
    for r in rows:
        r["score"] = float(r["score"])
        r["assets"] = []

    by_value: dict = {}
    for r in rows:
        by_value.setdefault(r.pop("group_value"), []).append(r)

    groups = [
        {dimension: gr["value"], "score": gr["score"], "hit_count": len(by_value.get(gr["value"], [])),
         "hits": by_value.get(gr["value"], [])}
        for gr in group_rows
    ]
    logger.info("search_ragcore_manuals_chunks_by_group → %d group(s), %d total hit(s), per_group_k=%d, dimension=%s",
                len(groups), len(rows), per_group_k, dimension)
    return {"groups": groups}


def get_ragcore_manuals_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    rows = _query(
        f"SELECT {_HIT_SELECT_COLUMNS} FROM {TABLE} c WHERE c.doc_id = %s AND c.chunk_id = %s",
        [doc_id, chunk_id],
    )
    if not rows:
        return None
    row = rows[0]
    row["assets"] = []
    return row


def get_ragcore_manuals_document_chunks(doc_id: str) -> dict[str, Any]:
    """Every chunk of ONE RAGCORE_manuals document, in true reading order (plain `seq` -- this table
    has no `_v2` twin so chunk_tables.reading_order's fallback logic doesn't apply). Doc-level fields
    are hoisted to the TOP LEVEL instead of repeated on every chunk -- see _hoist_doc_level_fields."""
    rows = _query(
        f"SELECT {_HIT_SELECT_COLUMNS} FROM {TABLE} c WHERE c.doc_id = %s ORDER BY c.seq NULLS LAST, c.chunk_id",
        [doc_id],
    )
    for r in rows:
        r["assets"] = []
    doc_meta, chunks = _hoist_doc_level_fields(rows)
    result = {"doc_id": doc_id, **doc_meta, "chunks": chunks, "total_chunks": len(chunks), "truncated": False}
    logger.info("get_ragcore_manuals_document_chunks(doc_id=%s) → %d chunks", doc_id, len(chunks))
    return result


def get_ragcore_manuals_document_count(norm_filters: dict | None = None) -> dict[str, Any]:
    where_sql, params = _build_ragcore_manuals_where(norm_filters)

    sql = f"SELECT COUNT(DISTINCT c.doc_id) AS unique_document_count, COUNT(*) AS chunk_count FROM {TABLE} c {where_sql}"
    agg = _query(sql, params)
    unique_count = agg[0]["unique_document_count"] if agg else 0
    chunk_count = agg[0]["chunk_count"] if agg else 0

    ids_sql = f"""
        SELECT DISTINCT c.doc_id, c.doc_title, c.published_on FROM {TABLE} c
        {where_sql}
        ORDER BY c.doc_id
    """
    doc_rows = _query(ids_sql, params)
    documents = [
        {"doc_id": r["doc_id"], "doc_title": r["doc_title"], "published_on": r["published_on"]}
        for r in doc_rows
    ]

    total = _query(f"SELECT COUNT(*) AS n FROM {TABLE}")
    total_chunks_in_store = total[0]["n"] if total else 0

    result = {
        "unique_document_count": unique_count,
        "document_ids": [d["doc_id"] for d in documents],
        "documents": documents,
        "chunk_count": chunk_count,
        "total_chunks_in_store": total_chunks_in_store,
        "filters_applied": norm_filters or {},
    }
    logger.info("get_ragcore_manuals_document_count → unique_document_count=%d chunk_count=%d",
                result["unique_document_count"], result["chunk_count"])
    return result


def get_ragcore_manuals_document_count_by_group(dimension: str, norm_filters: dict | None = None) -> dict[str, Any]:
    if dimension not in _FIELD_TO_TABLE_COLUMN:
        raise ValueError(
            f"get_ragcore_manuals_document_count_by_group: unrecognized dimension {dimension!r} "
            f"(must be one of {sorted(_FIELD_TO_TABLE_COLUMN)})"
        )
    column = _FIELD_TO_TABLE_COLUMN[dimension]

    where_sql, params = _build_ragcore_manuals_where(norm_filters)
    not_null_clause = f"c.{column} IS NOT NULL AND c.{column}::text != ''"
    where_sql = f"{where_sql} AND {not_null_clause}" if where_sql else f"WHERE {not_null_clause}"

    sql = f"""
        SELECT c.{column} AS value, COUNT(DISTINCT c.doc_id) AS unique_document_count
        FROM {TABLE} c
        {where_sql}
        GROUP BY c.{column}
        ORDER BY unique_document_count DESC
    """
    rows = _query(sql, params)
    groups = [{"value": r["value"], "unique_document_count": r["unique_document_count"]} for r in rows]
    logger.info("get_ragcore_manuals_document_count_by_group(dimension=%s) → %d group(s)", dimension, len(groups))
    return {"dimension": dimension, "groups": groups, "filters_applied": norm_filters or {}}


def get_doc_id_to_source_file() -> list[dict]:
    """Every distinct (doc_id, source_file) pair -- used by
    ragcore_manuals_doc_resolver to resolve each doc_id to its real MinIO
    source PDF key. Not filtered/joined -- the resolver does its own
    basename matching against the live MinIO object list."""
    return _query(f"SELECT DISTINCT doc_id, source_file FROM {TABLE}")


def get_unique_values(field_name: str, limit: int = 16_384) -> set:
    column = _FIELD_TO_TABLE_COLUMN.get(field_name, field_name.lower())
    sql = f"""
        SELECT DISTINCT {column} AS v FROM {TABLE}
        WHERE {column} IS NOT NULL AND {column}::text != ''
        LIMIT %s
    """
    rows = _query(sql, [limit])
    values = {str(r["v"]).strip() for r in rows if r.get("v")}
    values.discard("")
    logger.info("get_unique_values('%s' → RAGCORE_manuals.%s) → %d unique values", field_name, column, len(values))
    return values
