"""
working_groups_db_client.py -- Data-access layer for working-group
reference corpora ingested as one-table-per-group (chunk_table +
sibling <same-prefix>_doc_metadata table, e.g. GROUPA_chunks/GROUPA_doc_metadata,
GROUPG_KSDI_chunks/GROUPG_KSDI_doc_metadata), each sharing one identical
schema -- mirrors ragcore_db_client.py/envaudit_db_client.py/standards_db_client.
py's exact pattern (own connection pool, same hybrid vector+BM25
RRF retrieval), just parameterized by table name instead of one dedicated
module per group, since they're all structurally identical.

WHICH GROUPS EXIST IS DISCOVERED FROM THE DATABASE ITSELF, not a hardcoded
Python list -- see discover_group_tables()'s own docstring for exactly how
and why. Ingesting a new working group tomorrow (a new <CODE>_chunks +
<CODE>_doc_metadata table pair, working_groups.status set to 'ingested')
makes it searchable automatically, with zero code changes here.

RAGCORE-*/ENVAUDIT-* documents from the same "Approved standards chunks" ingestion
are NOT here -- those went straight into the EXISTING audit_chunks/
ENVAUDIT_audit_chunks tables (see ingest_approved_chunks.py) and are already
searchable via ragcore_db_client.search_chunks / envaudit_db_client.
search_envaudit_chunks exactly like the rest of those two corpora -- they're
correctly excluded from discovery here (see discover_group_tables) since
those two tables don't have their own dedicated <prefix>_doc_metadata
sibling table under the same name.
"""
import logging
import re
import time
from typing import Any

import psycopg2
import psycopg2.extras
from ragcore.db import chunk_tables
from ragcore.db import db_gateway
from psycopg2.pool import ThreadedConnectionPool

from ragcore.core.config import (
    RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME, RAGCORE_DB_USER, RAGCORE_DB_PASSWORD,
    RAGCORE_DB_POOL_MIN, RAGCORE_DB_TIMEOUT,
    RAGCORE_DB_DEFAULT_TOP_K, RAGCORE_DB_MAX_TOP_K,
    RAGCORE_MINIO_ENDPOINT, RAGCORE_MINIO_USE_SSL,
    RAGCORE_WG_DB_POOL_MAX,
)

logger = logging.getLogger(__name__)


def _minio_url(bucket: str, key: str) -> str:
    scheme = "https" if RAGCORE_MINIO_USE_SSL else "http"
    return f"{scheme}://{RAGCORE_MINIO_ENDPOINT}/{bucket}/{key}"

TOP_K = RAGCORE_DB_DEFAULT_TOP_K
WIDE_POOL_MULTIPLIER = 4
WIDE_POOL_MIN = 100
WIDE_POOL_MAX = 400

def _make_pool() -> ThreadedConnectionPool:
    pool = ThreadedConnectionPool(
        minconn=RAGCORE_DB_POOL_MIN, maxconn=RAGCORE_WG_DB_POOL_MAX,
        host=RAGCORE_DB_HOST, port=RAGCORE_DB_PORT, user=RAGCORE_DB_USER,
        password=RAGCORE_DB_PASSWORD, dbname=RAGCORE_DB_NAME, connect_timeout=RAGCORE_DB_TIMEOUT,
    )
    logger.info("Connected to RAGCORE_DB for working-group corpora (pool %d-%d)", RAGCORE_DB_POOL_MIN, RAGCORE_WG_DB_POOL_MAX)
    return pool


# This pool sees much higher concurrent demand than the others (see RAGCORE_WG_DB_POOL_MAX in config.py). db_gateway
# retries a busy pool, and -- which this client did not do before -- rebuilds the pool after a dropped connection.
_db = db_gateway.ResilientPool("working_groups", _make_pool)


def _query(sql: str, params: list | tuple = ()) -> list[dict]:
    return _db.run(sql, params)


_GROUP_TABLES_CACHE: dict[str, str] | None = None
_GROUP_TABLES_CACHE_AT: float = 0.0
_GROUP_TABLES_CACHE_TTL = 300  # seconds -- long enough that a busy pipeline isn't re-discovering on every call, short enough that a newly-ingested group shows up within minutes with no restart needed

_GROUP_NAMES_CACHE: dict[str, str] | None = None
_GROUP_NAMES_CACHE_AT: float = 0.0


def get_group_full_names(force_refresh: bool = False) -> dict[str, str]:
    """code -> full_name for every working group with status='ingested' (per the working_groups
    reference table), restricted to codes discover_group_tables() actually confirms has a real
    chunk table -- a row can exist in working_groups before its data lands, and this must never
    claim a group is queryable just because someone registered its name.

    Exists so a prompt can tell the model which code means which group WITHOUT that mapping ever
    being hardcoded as prompt text -- confirmed live as a real bug otherwise: the model has to
    guess a group's code purely from its own training knowledge when a prompt never shows the
    mapping, and two codes that are visually similar in shape (two letters after "WG") are exactly
    the kind of thing it can guess wrong. Cached on the same TTL as discover_group_tables for the
    same reason (a newly-ingested or renamed group shows up without a restart, a busy pipeline
    doesn't re-query every call)."""
    global _GROUP_NAMES_CACHE, _GROUP_NAMES_CACHE_AT
    if not force_refresh and _GROUP_NAMES_CACHE is not None and (time.time() - _GROUP_NAMES_CACHE_AT) < _GROUP_TABLES_CACHE_TTL:
        return _GROUP_NAMES_CACHE
    real_codes = set(discover_group_tables(force_refresh=force_refresh))
    rows = _query("SELECT code, full_name FROM working_groups WHERE status = 'ingested'")
    mapping = {r["code"]: r["full_name"] for r in rows if r["code"] in real_codes and r["full_name"]}
    _GROUP_NAMES_CACHE = mapping
    _GROUP_NAMES_CACHE_AT = time.time()
    return mapping


def discover_group_tables(force_refresh: bool = False) -> dict[str, str]:
    """
    code -> chunk table name, discovered from the DATABASE ITSELF -- not a
    hardcoded Python list. A table counts as a genuine "working-group
    reference corpus" when:
      1. its name ends in "_chunks" and it has a "working_group" column
         (candidates: information_schema.columns), AND
      2. a sibling table named "<same prefix>_doc_metadata" also exists
         (e.g. GROUPA_chunks -> GROUPA_doc_metadata; GROUPG_KSDI_chunks ->
         GROUPG_KSDI_doc_metadata).

    Rule 2 is the real discriminator, not rule 1 alone -- confirmed live
    that audit_chunks (RAGCORE's own bespoke table) ALSO has a working_group
    column with exactly one distinct value ('RAGCORE'), so "one distinct
    working_group value" alone would wrongly treat it as a group-reference
    table too. audit_chunks has no "audit_doc_metadata" sibling (its real
    doc-level table is named "document_metadata", a different name
    entirely) -- same reasoning correctly excludes ENVAUDIT_audit_chunks
    (its real sibling is "ENVAUDIT_document_metadata", not "ENVAUDIT_audit_doc_
    metadata"). Every genuine one-table-per-group ingestion (see
    ingest_approved_chunks_schema.sql) always names its two tables with
    the identical prefix, which is exactly what this checks for.

    The actual working_group CODE stored inside a qualifying table (its
    real column values, not the table name) becomes the returned dict's
    key -- handles a table whose prefix doesn't literally match its own
    FK code (GROUPG_KSDI_chunks stores working_group='GROUPG', the real
    working_groups.code, not 'GROUPG_KSDI') without needing that mapping
    hardcoded anywhere.

    Cached for _GROUP_TABLES_CACHE_TTL seconds (a new group ingested while
    the pipeline is running becomes searchable within that window, no
    restart needed) -- pass force_refresh=True to bypass the cache.
    """
    global _GROUP_TABLES_CACHE, _GROUP_TABLES_CACHE_AT
    if not force_refresh and _GROUP_TABLES_CACHE is not None and (time.time() - _GROUP_TABLES_CACHE_AT) < _GROUP_TABLES_CACHE_TTL:
        return _GROUP_TABLES_CACHE

    candidates = _query("""
        SELECT DISTINCT table_name FROM information_schema.columns
        WHERE column_name = 'working_group' AND table_schema = 'public' AND table_name LIKE '%%\\_chunks'
    """)
    all_tables = {r["table_name"] for r in _query(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )}

    mapping: dict[str, str] = {}
    for row in candidates:
        table = row["table_name"]
        prefix = table[: -len("_chunks")]
        if f"{prefix}_doc_metadata" not in all_tables:
            continue  # audit_chunks/ENVAUDIT_audit_chunks land here -- no such sibling, correctly excluded
        codes = _query(f'SELECT DISTINCT working_group FROM "{table}" WHERE working_group IS NOT NULL')
        for c in codes:
            mapping[c["working_group"]] = table

    _GROUP_TABLES_CACHE = mapping
    _GROUP_TABLES_CACHE_AT = time.time()
    logger.info("discover_group_tables → %d working-group corpora found: %s", len(mapping), sorted(mapping))
    return mapping


def _resolve_top_k(requested: int | None) -> int:
    k = requested if requested is not None else TOP_K
    return max(1, min(k, RAGCORE_DB_MAX_TOP_K))


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def _resolve_group_table(group: str) -> str:
    """code (e.g. 'GROUPF', 'GROUPG') -> its real chunk table name (e.g.
    'GROUPF_chunks', 'GROUPG_KSDI_chunks'), looked up via discover_group_
    tables() -- never assumes table name == f'{code}_chunks', since that's
    exactly false for GROUPG (real table is GROUPG_KSDI_chunks)."""
    g = (group or "").upper()
    mapping = discover_group_tables()
    if g not in mapping:
        raise ValueError(f"Unknown working group {group!r} -- must be one of {sorted(mapping)}")
    return mapping[g]


_ASSET_TABLES_CACHE: dict[str, tuple[str, str] | None] = {}


def _resolve_group_asset_tables(group: str) -> tuple[str, str] | None:
    """chunk table prefix (e.g. 'GROUPF_chunks' -> 'GROUPF') -> its
    ('<prefix>_assets_metadata', '<prefix>_asset_narrations') table names,
    or None when that group has no asset tables yet -- most of the 7
    groups don't (see scripts/ingest_working_group_assets.py, run per
    group as a one-off backfill; GROUPF is the first). Checked against
    information_schema (not assumed to exist) and cached per-process since
    table existence doesn't change mid-run the way discover_group_tables'
    working_group values can."""
    if group in _ASSET_TABLES_CACHE:
        return _ASSET_TABLES_CACHE[group]
    chunk_table = _resolve_group_table(group)
    prefix = chunk_table[: -len("_chunks")]
    meta_table, narr_table = f"{prefix}_assets_metadata", f"{prefix}_asset_narrations"
    existing = {r["table_name"] for r in _query(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='public' AND table_name = ANY(%s)",
        [[meta_table, narr_table]],
    )}
    result = (meta_table, narr_table) if {meta_table, narr_table} <= existing else None
    _ASSET_TABLES_CACHE[group] = result
    return result


def _attach_group_assets(group: str, hits: list[dict]) -> None:
    """Same batch-fetch pattern as standards_db_client._attach_assets, but
    joining directly on (doc_id, chunk_id) -- unlike the shared/ISSAI asset
    tables, each group's own assets_metadata/asset_narrations key by the
    SAME chunk_id space as that group's own chunks table (both text), so
    no filename-based join is needed."""
    for h in hits:
        h["assets"] = []
    tables = _resolve_group_asset_tables(group)
    if not tables:
        return
    meta_table, narr_table = tables
    pairs = [(h["doc_id"], cid) for h in hits if h.get("has_table") or h.get("has_figure")
             for cid in (h.get("asset_chunk_ids") or [h["chunk_id"]])]
    if not pairs:
        return
    doc_ids = [p[0] for p in pairs]
    chunk_ids = [p[1] for p in pairs]
    sql = f"""
        SELECT am.doc_id, am.chunk_id, am.asset_id, am.asset_type, am.caption,
               am.minio_bucket, am.minio_image_key, am.minio_html_key, am.table_markdown,
               an.narration
        FROM "{meta_table}" am
        JOIN "{narr_table}" an ON an.asset_id = am.asset_id
        WHERE (am.doc_id, am.chunk_id) IN (SELECT * FROM unnest(%s::text[], %s::text[]))
        ORDER BY am.asset_type, am.asset_id
    """
    rows = _query(sql, [doc_ids, chunk_ids])
    by_key: dict[tuple, list[dict]] = {}
    for r in rows:
        bucket = r.pop("minio_bucket")
        r["image_url"] = _minio_url(bucket, r.pop("minio_image_key"))
        html_key = r.pop("minio_html_key")
        if html_key:
            r["html_url"] = _minio_url(bucket, html_key)
        key = (r.pop("doc_id"), r.pop("chunk_id"))
        by_key.setdefault(key, []).append(r)
    for h in hits:
        found = [a for cid in (h.get("asset_chunk_ids") or [h.get("chunk_id")]) for a in by_key.get((h.get("doc_id"), cid), [])]
        if found:
            h["assets"] = found
        h.pop("asset_chunk_ids", None)


_HIT_SELECT_COLUMNS = """
    c.chunk_id, c.doc_id, c.doc_title, c.document_type, c.audit_type, c.country,
    c.title, c.subtitle, c.section_id, c.section_level, c.published_on,
    c.source_page, c.page_start, c.page_end, c.has_table, c.has_figure,
    c.content, c.key_summary, (c.key_summary IS NOT NULL) AS has_key_summary,
    c.domain, c.domain_code, c.working_group
""" + chunk_tables.citation_select("c") + (", c.asset_chunk_ids" if chunk_tables.use_v2() else "")
# v2 passages merge several original chunks; the asset rows still key on the ORIGINAL chunk ids,
# which asset_chunk_ids lists (merged ids plus dropped chunks that anchored an asset)


_RRF_K = 60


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


def search_group_chunks(
    group: str,
    query_vector: list[float] | None = None,
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Hybrid search (pgvector cosine + Postgres full-text via Reciprocal Rank
    Fusion, no cross-encoder) over ONE working group's chunk table -- same retrieval
    architecture as ragcore_db_client.search_chunks/envaudit_db_client.
    search_envaudit_chunks/standards_db_client.search_standards_chunks, just
    parameterized by table name since all 7 groups share one identical
    schema. Returns hit["content"] = full chunk text AND hit["key_summary"]
    (real, gemma-generated) -- callers can use either.
    """
    table = _resolve_group_table(group)

    if query_vector is None:
        if not query_text:
            logger.warning("search_group_chunks(%s) called with neither query_vector nor query_text", group)
            return []
        from ragcore.core.llm_client import get_embedding
        query_vector = get_embedding(query_text)

    k = _resolve_top_k(top_k)
    vec = _vector_literal(query_vector)
    pool_size = min(max(k * WIDE_POOL_MULTIPLIER, WIDE_POOL_MIN), WIDE_POOL_MAX)

    where_clauses, params_extra = [], []
    for field, col in [("document_type", "c.document_type"), ("doc_id", "c.doc_id"),
                        ("audit_type", "c.audit_type"), ("domain", "c.domain"), ("domain_code", "c.domain_code")]:
        val = (norm_filters or {}).get(field)
        if val:
            where_clauses.append(f"{col} = %s")
            params_extra.append(val)
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    if query_text:
        # BM25 leg: any query word matches, scored by corpus-wide IDF -- see corpus_bm25.
        from ragcore.retrieval.corpus_bm25 import text_leg_sql
        bm25_match, match_params, bm25_score, score_params = text_leg_sql(query_text)
        # content_tsv: stored, GIN-indexed generated column -- see ragcore_db_client.search_chunks.
        fts_predicate = bm25_match
        text_where_sql = (f"{where_sql} AND {fts_predicate}" if where_sql else f"WHERE {fts_predicate}")
        sql = f"""
            WITH vector_ranked AS (
                SELECT c.doc_id, c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rnk
                FROM "{table}" c
                {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            text_ranked AS (
                SELECT c.doc_id, c.chunk_id,
                       ROW_NUMBER() OVER (ORDER BY {bm25_score} DESC) AS rnk
                FROM "{table}" c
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
            SELECT {_HIT_SELECT_COLUMNS}, f.rrf_score AS score, 1 - (c.embedding <=> %s::vector) AS vector_similarity, {bm25_score} AS text_rank
            FROM fused f
            JOIN "{table}" c ON c.doc_id = f.doc_id AND c.chunk_id = f.chunk_id
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params = [vec, *params_extra, vec, pool_size, *score_params, *params_extra, *match_params, *score_params, pool_size, vec, *score_params, pool_size]
    else:
        sql = f"""
            SELECT {_HIT_SELECT_COLUMNS}, 1 - (c.embedding <=> %s::vector) AS score,
                   1 - (c.embedding <=> %s::vector) AS vector_similarity, 0.0 AS text_rank
            FROM "{table}" c
            {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = [vec, vec, *params_extra, vec, pool_size]

    rows = _query(sql, params)
    for r in rows:
        r["score"] = float(r["score"])
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
    _attach_group_assets(group, rows)

    rows = _order_by_rrf(rows)
    rows = rows[:k]

    logger.info("search_group_chunks(%s) → %d hit(s)  pool_size=%d", group, len(rows), pool_size)
    return rows


def get_group_chunk_content(group: str, doc_id: str, chunk_id: str) -> dict | None:
    """Fetch one specific chunk's full row by doc_id/chunk_id (e.g. after
    search_group_chunks points at a chunk you want the exact text of --
    every hit already carries full content directly, so this is mainly for
    a follow-up re-fetch, not a key-summary/full-text divert)."""
    table = _resolve_group_table(group)
    rows = _query(f'SELECT {_HIT_SELECT_COLUMNS} FROM "{table}" c WHERE c.doc_id = %s AND c.chunk_id = %s', [doc_id, chunk_id])
    if not rows:
        return None
    _attach_group_assets(group, rows)
    return rows[0]


def get_group_document_count(group: str, norm_filters: dict | None = None) -> dict[str, Any]:
    """Same shape as ragcore_db_client.get_document_count -- unique_document_
    count, document_ids, documents (full doc_id/doc_title list, no cap),
    chunk_count, total_chunks_in_store."""
    table = _resolve_group_table(group)
    meta_table = table[: -len("_chunks")] + "_doc_metadata"

    where_clauses, params = [], []
    for field, col in [("document_type", "c.document_type"), ("doc_id", "c.doc_id")]:
        val = (norm_filters or {}).get(field)
        if val:
            where_clauses.append(f"{col} = %s")
            params.append(val)
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    agg = _query(
        f'SELECT COUNT(DISTINCT c.doc_id) AS unique_document_count, COUNT(*) AS chunk_count '
        f'FROM "{table}" c {where_sql}', params,
    )
    unique_count = agg[0]["unique_document_count"] if agg else 0
    chunk_count = agg[0]["chunk_count"] if agg else 0

    doc_rows = _query(
        f'SELECT DISTINCT c.doc_id, m.doc_name AS doc_title FROM "{table}" c '
        f'JOIN "{meta_table}" m ON m.doc_id = c.doc_id {where_sql} ORDER BY c.doc_id', params,
    )
    documents = [{"doc_id": r["doc_id"], "doc_title": r["doc_title"]} for r in doc_rows]

    total = _query(f'SELECT COUNT(*) AS n FROM "{table}"')
    total_chunks_in_store = total[0]["n"] if total else 0

    return {
        "corpus": group,
        "unique_document_count": unique_count,
        "document_ids": [d["doc_id"] for d in documents],
        "documents": documents,
        "chunk_count": chunk_count,
        "total_chunks_in_store": total_chunks_in_store,
        "filters_applied": norm_filters or {},
    }


def get_unique_values(group: str, field_name: str, limit: int = 16_384) -> set:
    table = _resolve_group_table(group)
    col = {"document_type": "document_type", "audit_type": "audit_type", "doc_id": "doc_id",
           "domain": "domain", "domain_code": "domain_code"}.get(field_name, field_name)
    rows = _query(f'SELECT DISTINCT "{col}" AS v FROM "{table}" WHERE "{col}" IS NOT NULL AND "{col}" != \'\' LIMIT %s', [limit])
    return {str(r["v"]).strip() for r in rows if r.get("v")}
