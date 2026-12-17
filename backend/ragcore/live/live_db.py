"""
live_db.py — persistence layer for live-uploaded documents (the "live
ingestion" feature: a user uploads an FRS mid-conversation and it becomes
searchable alongside the RAGCORE/STANDARDS/ENVAUDIT corpora).

Same Postgres server as chat_db.py (CHAT_DB_* env vars), not a new DB — this
is where users.id lives, and that's the one place a real FK is possible (see
the plan's "Live tables live in the chat DB" decision).

EMBEDDINGS LIVE ELSEWHERE — see live_vectors.py. Confirmed LIVE against both
real servers (not a hypothetical): pgvector is installed on the corpus DB
(RAGCORE_DB — extension 'vector' 0.8.1, already backing
audit_chunks.embedding) but is genuinely absent from the chat DB server
(`CREATE EXTENSION vector` there fails with
"Could not open extension control file ... No such file or directory",
i.e. the extension binary itself isn't installed on that Postgres instance,
not a role/permission gap). Per the plan's pre-agreed fallback for exactly
this outcome, live_chunks/live_asset_narrations here hold everything
EXCEPT the embedding vector itself; live_vectors.py holds
(doc_id, chunk_id)/(asset_id) -> embedding on the corpus DB where pgvector
actually works, keyed the same way so the two join application-side.
search_live_chunks/search_live_asset_narrations below do that two-phase
lookup: vector search in live_vectors, then fetch the matching rows here by
key, fused with FTS ranked directly against this table's `content` column.

Schema (all FK'd to users(id)/chat_sessions(id), every row also stamped with
user_id + session_id directly so every live_* query can filter by both
without a join -- see ragcore_tools.py's live-bag tools, which build their SQL
with closures over (user_id, session_id), never LLM-supplied arguments):

    live_documents         one row per uploaded document
    live_pages             one row per rendered page (image + OCR text)
    live_chunks            one row per narrative/table chunk (embedded)
    live_assets            one row per extracted table/graph/photo
    live_asset_narrations  one row per asset's VLM-generated description (embedded)
    live_requirements      one row per extracted requirement (FR-001 etc.)
    live_adm_rows           one row per ADM matrix row
    live_test_cases        one row per test case, FK'd to its ADM row
    live_coverage_gaps     one row per coverage/silence-detection finding

live_chunks / live_asset_narrations deliberately mirror audit_chunks /
asset_narrations's column shape (see ragcore_db_client.py's docstring) so
search_live_chunks can be a near-copy of search_chunks -- same RRF fusion +
ts_headline excerpting + rerank, not a different retrieval strategy for live
docs vs. corpus docs.
"""
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger(__name__)

# Same server as chat_db.py -- intentionally the identical env vars (not a
# separate LIVE_DB_* block), since this is one more set of tables on the
# same Postgres, not a new database.
CHAT_DB_HOST = os.getenv("CHAT_DB_HOST", "localhost")
CHAT_DB_PORT = int(os.getenv("CHAT_DB_PORT", "55443"))
CHAT_DB_NAME = os.getenv("CHAT_DB_NAME", "ragcore_db")
CHAT_DB_USER = os.getenv("CHAT_DB_USER", "postgres")
CHAT_DB_PASSWORD = os.getenv("CHAT_DB_PASSWORD")

# Embedding dimension is live_vectors.EMBEDDING_DIM now (bge-m3, 1024) --
# no vector columns are defined in THIS module's DDL any more; see the
# module docstring above.

LIVE_DOC_RETENTION_DAYS = int(os.getenv("RAGCORE_LIVE_RETENTION_DAYS", "30"))
LIVE_MAX_DOCS_PER_USER = int(os.getenv("RAGCORE_LIVE_MAX_DOCS", "12"))
LIVE_INGEST_VERSION = os.getenv("RAGCORE_LIVE_INGEST_VERSION", "1")

# Valid live_documents.status values, in pipeline order -- mirrors the
# render -> precheck -> preprocess -> convert -> describe -> identify ->
# requirements -> embed -> emit stage list from the plan. "failed" can be
# reached from any stage; status_detail carries the human-readable reason.
STATUSES = (
    "queued", "rendering", "converting", "describing",
    "embedding", "ready", "failed", "recovering",
)
PROCESSING_STATUSES = ("rendering", "converting", "describing", "embedding")   # a worker holds the document

# ── DDL ───────────────────────────────────────────────────────────────────
# Idempotent, same style as chat_db.py/auth.py's DDL strings -- run once per
# process via _ensure_ready(), safe to re-run (CREATE ... IF NOT EXISTS
# throughout). No `vector` columns/extension here — see live_vectors.py.

DDL = f"""
CREATE TABLE IF NOT EXISTS live_documents (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL UNIQUE,
    user_id         BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id      BIGINT REFERENCES chat_sessions(id) ON DELETE CASCADE,
    filename        TEXT NOT NULL,
    mime            TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    page_count      INTEGER,
    status          TEXT NOT NULL DEFAULT 'queued',
    status_detail   TEXT,
    ingest_version  TEXT NOT NULL DEFAULT '{LIVE_INGEST_VERSION}',
    identification  JSONB,
    quality         JSONB,
    minio_prefix    TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT now(),
    ready_at        TIMESTAMPTZ,
    expires_at      TIMESTAMPTZ NOT NULL DEFAULT (now() + interval '{LIVE_DOC_RETENTION_DAYS} days'),
    adm_version     INTEGER NOT NULL DEFAULT 0,
    adm_xlsx_key    TEXT,
    adm_docx_key    TEXT,
    supersedes_doc_id UUID REFERENCES live_documents(doc_id)
);
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS adm_version INTEGER NOT NULL DEFAULT 0;
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS adm_xlsx_key TEXT;
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS adm_docx_key TEXT;
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS supersedes_doc_id UUID;
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ;
ALTER TABLE live_documents ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_live_documents_status ON live_documents (status);
CREATE INDEX IF NOT EXISTS idx_live_documents_user     ON live_documents (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_documents_session  ON live_documents (session_id);
CREATE INDEX IF NOT EXISTS idx_live_documents_sha256   ON live_documents (user_id, sha256);
CREATE INDEX IF NOT EXISTS idx_live_documents_expires  ON live_documents (expires_at);

CREATE TABLE IF NOT EXISTS live_pages (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    page            INTEGER NOT NULL,
    minio_image_key TEXT,
    page_text       TEXT,
    ocr_confidence  REAL,
    precheck        JSONB,
    user_id         BIGINT NOT NULL,
    session_id      BIGINT,
    UNIQUE (doc_id, page)
);
CREATE INDEX IF NOT EXISTS idx_live_pages_doc ON live_pages (doc_id, page);

CREATE TABLE IF NOT EXISTS live_chunks (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    chunk_id        INTEGER NOT NULL,
    title           TEXT,
    subtitle        TEXT,
    content         TEXT NOT NULL,
    section_id      TEXT,
    section_level   INTEGER,
    heading_path    TEXT[],
    chunk_kind      TEXT NOT NULL DEFAULT 'text',  -- text | list | table | table_part
    parent_chunk_id INTEGER,
    source_pages    INTEGER[],
    has_table       BOOLEAN NOT NULL DEFAULT false,
    has_figure      BOOLEAN NOT NULL DEFAULT false,
    requirement_ids TEXT[],
    -- embedding lives in live_vectors.live_chunk_vectors on the corpus DB
    -- (see this module's docstring) -- NOT a column here.
    user_id         BIGINT NOT NULL,
    session_id      BIGINT,
    UNIQUE (doc_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_live_chunks_doc      ON live_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_live_chunks_user     ON live_chunks (user_id, session_id);
CREATE INDEX IF NOT EXISTS idx_live_chunks_reqids   ON live_chunks USING GIN (requirement_ids);

CREATE TABLE IF NOT EXISTS live_assets (
    asset_id        BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    chunk_id        INTEGER,
    asset_type      TEXT NOT NULL,  -- table | graph | photo
    caption         TEXT,
    minio_bucket    TEXT NOT NULL,
    minio_image_key TEXT NOT NULL,
    table_markdown  TEXT,
    page            INTEGER,
    bbox            JSONB,
    user_id         BIGINT NOT NULL,
    session_id      BIGINT
);
CREATE INDEX IF NOT EXISTS idx_live_assets_doc ON live_assets (doc_id, chunk_id);

CREATE TABLE IF NOT EXISTS live_asset_narrations (
    asset_id            BIGINT PRIMARY KEY REFERENCES live_assets(asset_id) ON DELETE CASCADE,
    doc_id              UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    chunk_id            INTEGER,
    narration           TEXT,
    table_markdown      TEXT,
    -- narration_embedding lives in live_vectors.live_narration_vectors on
    -- the corpus DB (see this module's docstring) -- NOT a column here.
    vlm_model           TEXT,
    narration_status    TEXT NOT NULL DEFAULT 'pending',  -- pending | ok | failed
    user_id             BIGINT NOT NULL,
    session_id          BIGINT
);
CREATE INDEX IF NOT EXISTS idx_live_asset_narrations_doc ON live_asset_narrations (doc_id);

-- Dedicated table-structure store for live ingestion, keyed 1:1 to the
-- live_assets row (asset_type='table') that already carries the table's
-- image + VLM narration. live_assets.table_markdown (above) stays exactly
-- as it was -- every existing reader (search_live_asset_narrations,
-- get_page_assets, list_document_assets, the ADM exports) keeps working
-- unchanged. This table adds the HIERARCHY that a flat markdown string
-- structurally cannot represent: a merged multi-row/multi-column header,
-- or a row-group header spanning several data rows, is exactly one
-- markdown table row/column either way -- there's no notation for "this
-- cell actually spans 3 rows" in GFM markdown. Docling's TableFormer
-- (ACCURATE mode) already computes this per-cell grid at conversion time
-- (see ingestion/convert.py's _extract_table_structure) -- this just stops
-- discarding it. `structure` is JSON-safe: num_rows, num_cols, and a
-- cells list, each with text, row_span, col_span, start_row, end_row,
-- start_col, end_col, column_header, row_header, row_section -- the same
-- span/role model HTML tables (rowspan/colspan) and most open-source table-
-- extraction libraries (Camelot, pdfplumber, Docling itself) already use,
-- so any of them could theoretically populate this column without a
-- schema change if the extractor is swapped later.
CREATE TABLE IF NOT EXISTS live_tables (
    table_id        BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    asset_id        BIGINT REFERENCES live_assets(asset_id) ON DELETE CASCADE,
    chunk_id        INTEGER,
    page            INTEGER,
    caption         TEXT,
    markdown        TEXT NOT NULL,
    structure       JSONB,
    num_rows        INTEGER,
    num_cols        INTEGER,
    user_id         BIGINT NOT NULL,
    session_id      BIGINT
);
CREATE INDEX IF NOT EXISTS idx_live_tables_doc ON live_tables (doc_id, chunk_id);
CREATE INDEX IF NOT EXISTS idx_live_tables_asset ON live_tables (asset_id);

CREATE TABLE IF NOT EXISTS live_requirements (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    requirement_id  TEXT NOT NULL,
    text            TEXT NOT NULL,
    module          TEXT,
    req_type        TEXT,
    source_page     INTEGER,
    chunk_id        INTEGER,
    user_id         BIGINT NOT NULL,
    session_id      BIGINT,
    UNIQUE (doc_id, requirement_id)
);
CREATE INDEX IF NOT EXISTS idx_live_requirements_doc ON live_requirements (doc_id);

CREATE TABLE IF NOT EXISTS live_adm_rows (
    id                BIGSERIAL PRIMARY KEY,
    doc_id            UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    adm_version       INTEGER NOT NULL DEFAULT 1,
    area              TEXT NOT NULL,
    objective         TEXT,
    question          TEXT,
    criteria          TEXT,
    criteria_refs     JSONB,
    info_required     TEXT,
    method            TEXT,
    limitations       TEXT,
    risk_impact       TEXT,
    risk_likelihood   TEXT,
    risk_score        INTEGER,
    risk_rationale    TEXT,
    user_id           BIGINT NOT NULL,
    session_id        BIGINT,
    created_at        TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_live_adm_rows_doc ON live_adm_rows (doc_id, adm_version);
-- Persisted so coverage/silence analysis stays correct when a single area is
-- regenerated from the DB read-back (in-memory generation carries this flag).
ALTER TABLE live_adm_rows ADD COLUMN IF NOT EXISTS frs_addresses_area BOOLEAN;

CREATE TABLE IF NOT EXISTS live_test_cases (
    id                  BIGSERIAL PRIMARY KEY,
    doc_id              UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    adm_row_id          BIGINT NOT NULL REFERENCES live_adm_rows(id) ON DELETE CASCADE,
    test_id             TEXT NOT NULL,
    objective           TEXT,
    requirement_ids     TEXT[],
    precondition        TEXT,
    test_data           TEXT,
    steps               JSONB,
    expected_result     TEXT,
    evidence_to_collect TEXT,
    criteria_refs       JSONB,
    technique           TEXT,  -- inquiry | observation | inspection | re-performance | CAAT
    automatable         BOOLEAN DEFAULT false,
    user_id             BIGINT NOT NULL,
    session_id          BIGINT
);
ALTER TABLE live_test_cases ADD COLUMN IF NOT EXISTS criteria_refs JSONB;
-- Verbatim FRS quotes (verified against the uploaded text by adm/generate.py)
-- and whether the test is backed by any: supported | model_inferred.
ALTER TABLE live_test_cases ADD COLUMN IF NOT EXISTS evidence JSONB;
ALTER TABLE live_test_cases ADD COLUMN IF NOT EXISTS evidence_status TEXT;
ALTER TABLE live_adm_rows ADD COLUMN IF NOT EXISTS frs_evidence JSONB;
CREATE INDEX IF NOT EXISTS idx_live_test_cases_doc ON live_test_cases (doc_id);
CREATE INDEX IF NOT EXISTS idx_live_test_cases_row ON live_test_cases (adm_row_id);
CREATE INDEX IF NOT EXISTS idx_live_test_cases_reqids ON live_test_cases USING GIN (requirement_ids);

CREATE TABLE IF NOT EXISTS live_coverage_gaps (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    gap_type        TEXT NOT NULL,  -- uncovered_requirement | absent_control_domain
    subject         TEXT NOT NULL,
    expectation     TEXT,
    corpus_refs     JSONB,
    severity        TEXT,
    user_id         BIGINT NOT NULL,
    session_id      BIGINT
);
CREATE INDEX IF NOT EXISTS idx_live_coverage_gaps_doc ON live_coverage_gaps (doc_id);

CREATE TABLE IF NOT EXISTS live_requirement_diffs (
    id BIGSERIAL PRIMARY KEY, doc_id UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    previous_doc_id UUID NOT NULL, requirement_id TEXT NOT NULL, change_type TEXT NOT NULL,
    previous_text TEXT, current_text TEXT, previous_page INTEGER, current_page INTEGER,
    created_at TIMESTAMPTZ DEFAULT now(), user_id BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_live_requirement_diffs_doc ON live_requirement_diffs (doc_id);

CREATE TABLE IF NOT EXISTS live_interface_findings (
    id BIGSERIAL PRIMARY KEY, doc_id UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    asset_id BIGINT REFERENCES live_assets(asset_id) ON DELETE SET NULL, interface_name TEXT NOT NULL,
    trust_boundary TEXT, data_flow TEXT, evidence TEXT, source_page INTEGER, source_refs JSONB,
    created_at TIMESTAMPTZ DEFAULT now(), user_id BIGINT NOT NULL, session_id BIGINT
);
CREATE INDEX IF NOT EXISTS idx_live_interface_findings_doc ON live_interface_findings (doc_id);

CREATE TABLE IF NOT EXISTS live_adm_audit_log (
    id BIGSERIAL PRIMARY KEY, doc_id UUID NOT NULL REFERENCES live_documents(doc_id) ON DELETE CASCADE,
    entity_type TEXT NOT NULL, entity_id BIGINT NOT NULL, action TEXT NOT NULL,
    before_data JSONB, after_data JSONB, user_id BIGINT NOT NULL, created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_live_adm_audit_doc ON live_adm_audit_log (doc_id, created_at DESC);
"""

_pool: ThreadedConnectionPool | None = None
_ready = False
_lock = threading.Lock()

# psycopg2.InterfaceError ("connection already closed") is a SIBLING of
# OperationalError, not a subclass -- both derive from psycopg2.Error but
# neither derives from the other. A stale/dropped connection can surface as
# either depending on exactly when the server-side close is noticed, so both
# must be caught for the recreate-pool-and-retry-once recovery to actually
# fire (see HANDOFF.md §3.7 -- this exact gap, on this exact module, caused
# a real "connection already closed" failure on a long-running worker).
_CONNECTION_ERRORS = (psycopg2.OperationalError, psycopg2.InterfaceError)


def _recreate_pool() -> None:
    global _pool, _ready
    try:
        if _pool is not None:
            _pool.closeall()
    except Exception:
        pass
    _pool = None
    _ready = False
    _ensure_ready()


def vector_available() -> bool:
    """Delegates to live_vectors.py -- pgvector runs on the CORPUS DB now,
    not this one (see this module's docstring for why, confirmed live).
    Kept as a function here (not just "import live_vectors and call it
    directly everywhere") so every existing call site in this module keeps
    working unchanged, and so a future re-consolidation back into one
    database (if pgvector is ever installed on the chat DB server) is a
    one-line change in this function, not a signature change at every
    caller."""
    from ragcore.live import live_vectors
    return live_vectors._ensure_ready()


def _ensure_ready() -> bool:
    """Lazy connect + DDL, once. Never raises -- mirrors chat_db.py's
    _ensure_ready() exactly, including the "unreachable DB is a degraded
    mode" posture. No vector extension handling here any more -- this
    server (CHAT_DB) genuinely doesn't have pgvector installed (confirmed
    live), so that concern moved entirely to live_vectors.py/RAGCORE_DB."""
    # Guarded by _lock -- see chat_db.py's _ensure_ready for the exact race
    # this prevents (confirmed live there: two threads racing to build the
    # pool right after a restart corrupted psycopg2's connection tracking).
    # Same module shape here, same fix.
    global _pool, _ready
    if _ready:
        return True
    with _lock:
        if _ready:
            return True
        try:
            _pool = ThreadedConnectionPool(
                minconn=1, maxconn=5,
                host=CHAT_DB_HOST, port=CHAT_DB_PORT,
                dbname=CHAT_DB_NAME, user=CHAT_DB_USER, password=CHAT_DB_PASSWORD,
                connect_timeout=8,
            )
            conn = _pool.getconn()
            try:
                with conn.cursor() as cur:
                    cur.execute(DDL)
                conn.commit()
            finally:
                _pool.putconn(conn)
            _ready = True
            logger.info("live_db ready -> %s:%s/%s", CHAT_DB_HOST, CHAT_DB_PORT, CHAT_DB_NAME)
            return True
        except Exception:
            logger.warning("live_db unavailable -- live ingestion disabled", exc_info=True)
            return False


def _query_once(sql: str, params: list | tuple = (), fetch: bool = True):
    """Same rollback-on-error discipline as chat_db.py._query -- a failed
    statement must not poison the connection for the next caller borrowing
    it from the pool."""
    conn = _pool.getconn()
    is_dead = False
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()] if fetch else None
        conn.commit()
        return rows
    except _CONNECTION_ERRORS:
        is_dead = True
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        try:
            _pool.putconn(conn, close=is_dead)
        except Exception:
            pass


def _query(sql: str, params: list | tuple = (), fetch: bool = True):
    """Stale-pooled-connection recovery, same pattern as envaudit_db_client._query
    -- a worker process that's been idle long enough can have every
    connection in its pool closed server-side; the first query against it
    fails, so this recreates the pool and retries exactly once rather than
    propagating a spurious failure (see HANDOFF.md §3.7)."""
    try:
        return _query_once(sql, params, fetch=fetch)
    except _CONNECTION_ERRORS as exc:
        logger.warning("live_db connection appears stale (%s) -- recreating pool and retrying once", exc)
        _recreate_pool()
        return _query_once(sql, params, fetch=fetch)


# ═══════════════════════════════════════════════════════════════════════════
# live_documents lifecycle
# ═══════════════════════════════════════════════════════════════════════════

def create_document(
    user_id: int, session_id: int | None, filename: str, mime: str,
    sha256: str, minio_prefix: str, supersedes_doc_id: str | None = None,
    doc_id: str | None = None,
) -> str | None:
    """Returns the new doc_id (a fresh uuid4 unless the caller already
    generated one -- see api_live_upload, which now stages the PDF in MinIO
    under a doc_id BEFORE this row exists, so it must pick the doc_id
    itself), or the EXISTING doc_id if THIS SAME SESSION already uploaded a
    file with this sha256 (a genuine retry/duplicate click within one
    conversation) -- resolves to the prior extraction instead of re-running
    the whole pipeline. Returns None only on a DB failure.

    Dedup is scoped to (user_id, session_id, sha256), not just (user_id,
    sha256) -- CONFIRMED LIVE as a real cross-session leakage bug when it
    wasn't: uploading the identical file into a SECOND, unrelated chat
    silently re-pointed the existing document's session_id at that new
    chat, which also means it simultaneously VANISHED from the original
    chat (every live_* lookup filters strictly on session_id) -- one
    user's query in a brand-new conversation about a completely different
    topic got contaminated by a document they'd forgotten was still
    "theirs" from days earlier. A document is meant to be scoped to the
    conversation it was uploaded into for its whole life; re-uploading the
    same bytes into a different session now just creates its own separate
    document/session pairing (a little redundant re-extraction work, but
    no cross-session surprises)."""
    if not _ensure_ready():
        return None
    try:
        existing = _query(
            "SELECT doc_id FROM live_documents WHERE user_id = %s AND session_id = %s AND sha256 = %s "
            "AND status = 'ready' ORDER BY created_at DESC LIMIT 1",
            [user_id, session_id, sha256],
        )
        if existing:
            return str(existing[0]["doc_id"])
        doc_id = doc_id or str(uuid.uuid4())
        _query(
            """
            INSERT INTO live_documents (doc_id, user_id, session_id, filename, mime, sha256, minio_prefix, status, supersedes_doc_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued', %s)
            """,
            [doc_id, user_id, session_id, filename[:500], mime, sha256, minio_prefix, supersedes_doc_id],
            fetch=False,
        )
        return doc_id
    except Exception:
        logger.warning("create_document failed", exc_info=True)
        return None


def set_status(doc_id: str, status: str, detail: str | None = None) -> None:
    if status not in STATUSES:
        raise ValueError(f"invalid live_documents.status: {status!r}")
    if not _ensure_ready():
        return
    try:
        if status == "ready":
            _query(
                "UPDATE live_documents SET status = %s, status_detail = %s, ready_at = now() WHERE doc_id = %s",
                [status, detail, doc_id], fetch=False,
            )
        else:
            _query(
                "UPDATE live_documents SET status = %s, status_detail = %s, heartbeat_at = now() WHERE doc_id = %s",
                [status, detail, doc_id], fetch=False,
            )
    except Exception:
        logger.warning("set_status failed for doc_id=%s", doc_id, exc_info=True)


def set_page_count(doc_id: str, page_count: int) -> None:
    if not _ensure_ready():
        return
    try:
        _query("UPDATE live_documents SET page_count = %s WHERE doc_id = %s", [page_count, doc_id], fetch=False)
    except Exception:
        logger.warning("set_page_count failed", exc_info=True)


def set_identification(doc_id: str, identification: dict) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            "UPDATE live_documents SET identification = %s WHERE doc_id = %s",
            [json.dumps(identification, default=str), doc_id], fetch=False,
        )
    except Exception:
        logger.warning("set_identification failed", exc_info=True)


def set_quality(doc_id: str, quality: dict) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            "UPDATE live_documents SET quality = %s WHERE doc_id = %s",
            [json.dumps(quality, default=str), doc_id], fetch=False,
        )
    except Exception:
        logger.warning("set_quality failed", exc_info=True)


def get_document(doc_id: str, user_id: int) -> dict | None:
    """Scoped by user_id always -- this is the one function every /api/live/*
    route and every live_* tool ultimately goes through to resolve a doc_id,
    so the tenancy check lives here once rather than being re-implemented
    at each call site."""
    if not _ensure_ready():
        return None
    rows = _query(
        "SELECT * FROM live_documents WHERE doc_id = %s AND user_id = %s",
        [doc_id, user_id],
    )
    return rows[0] if rows else None


def list_documents(user_id: int, session_id: int | None = None) -> list[dict]:
    if not _ensure_ready():
        return []
    try:
        if session_id is not None:
            return _query(
                "SELECT doc_id, filename, status, status_detail, page_count, created_at, ready_at, session_id "
                "FROM live_documents WHERE user_id = %s AND session_id = %s ORDER BY created_at DESC",
                [user_id, session_id],
            )
        return _query(
            "SELECT doc_id, filename, status, status_detail, page_count, created_at, ready_at, session_id "
            "FROM live_documents WHERE user_id = %s ORDER BY created_at DESC",
            [user_id],
        )
    except Exception:
        logger.warning("list_documents failed", exc_info=True)
        return []


def claim_next_queued() -> dict | None:
    """Worker-side: atomically claim one queued document, so multiple worker
    processes can run against the same table without double-processing the
    same doc_id. FOR UPDATE SKIP LOCKED means a second worker's claim query
    simply skips a row the first worker already has locked, rather than
    blocking on it -- the status column IS the queue (see the plan's
    "no new network protocol between webapp and worker" note)."""
    if not _ensure_ready():
        return None
    for attempt in range(2):
        conn = _pool.getconn()
        is_dead = False
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT * FROM live_documents
                    WHERE status = 'queued'
                    ORDER BY created_at ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                    """
                )
                row = cur.fetchone()
                if row:
                    cur.execute(
                        "UPDATE live_documents SET status = 'rendering', heartbeat_at = now(), attempts = attempts + 1 WHERE doc_id = %s",
                        [row["doc_id"]],
                    )
            conn.commit()
            return dict(row) if row else None
        except _CONNECTION_ERRORS as exc:
            is_dead = True
            if attempt == 0:
                logger.warning("claim_next_queued: stale connection (%s) -- recreating pool and retrying once", exc)
                try:
                    _pool.putconn(conn, close=True)
                except Exception:
                    pass
                _recreate_pool()
                continue
            logger.warning("claim_next_queued failed", exc_info=True)
            return None
        except Exception:
            conn.rollback()
            logger.warning("claim_next_queued failed", exc_info=True)
            return None
        finally:
            if not is_dead:
                try:
                    _pool.putconn(conn)
                except Exception:
                    pass
    return None


def delete_document(doc_id: str, user_id: int) -> bool:
    """Cascades to every CHAT-DB live_* child table via ON DELETE CASCADE.
    Does NOT touch MinIO, and does NOT touch live_vectors (the corpus DB —
    no cross-database cascade is possible; see live_vectors.py's
    docstring) -- every caller (the DELETE route, the eviction sweep) MUST
    also call live_vectors.delete_document_vectors(doc_id) and the MinIO
    prefix-removal helper. Kept as three separate calls rather than one
    "delete everything" function so a DB-only caller isn't forced to take
    a MinIO/second-DB dependency it may not need (mirrors this project's
    existing pattern of MinIO cleanup being the caller's job -- see
    ragcore_tools.remove_minio_prefix's own docstring)."""
    if not _ensure_ready():
        return False
    try:
        rows = _query(
            "DELETE FROM live_documents WHERE doc_id = %s AND user_id = %s RETURNING doc_id",
            [doc_id, user_id],
        )
        return bool(rows)
    except Exception:
        logger.warning("delete_document failed for doc_id=%s", doc_id, exc_info=True)
        return False


def expired_documents(limit: int = 50) -> list[dict]:
    """Documents whose retention has passed: (doc_id, user_id, minio_prefix), oldest first. Selects only. The caller removes each one from
    every store with ragcore.live.purge.purge_document_everywhere, which deletes the row too -- the previous sweep deleted the rows here and
    left their files, vectors and index entries to a caller that nothing ever called, so retention was declared (30 days) and never applied."""
    if not _ensure_ready():
        return []
    return _query(
        "SELECT doc_id, user_id, minio_prefix FROM live_documents WHERE expires_at < now() ORDER BY expires_at ASC LIMIT %s",
        [limit],
    ) or []


def touch_heartbeat(doc_id: str) -> None:
    """The worker holding a document proves it is alive; recover_stranded treats a stale heartbeat as a dead worker."""
    if not _ensure_ready():
        return
    _query("UPDATE live_documents SET heartbeat_at = now() WHERE doc_id = %s AND status = ANY(%s)",
           [doc_id, list(PROCESSING_STATUSES)], fetch=False)


def recover_stranded(stale_minutes: int, max_attempts: int) -> dict[str, list[dict]]:
    """Documents a worker held but stopped reporting on (it was killed, or crashed past its own error handling) would otherwise stay in
    'rendering'/'converting'/'describing'/'embedding' for ever, and the user would wait for ever. Those whose heartbeat is older than
    `stale_minutes` are handled in two steps so a second worker can never pick one up half-cleaned:
      1. a document with attempts left moves to 'recovering' (not claimable); the caller clears the stopped attempt's output and then calls
         finish_recovery(), which queues it. A document out of attempts, or already 'recovering' with a stale heartbeat (the cleanup itself
         died), is failed with a plain message.
    One atomic statement each, so two workers never recover the same document.
    Returns {"recovering": rows, "failed": rows}, each (doc_id, user_id, minio_prefix, attempts)."""
    out: dict[str, list[dict]] = {"recovering": [], "failed": []}
    if not _ensure_ready():
        return out
    stale = "COALESCE(heartbeat_at, created_at) < now() - (%s * interval '1 minute')"
    out["failed"] = _query(
        "UPDATE live_documents SET status = 'failed', status_detail = CASE WHEN status = 'recovering' "
        "THEN 'recovery did not finish (the worker stopped while clearing the previous attempt)' ELSE %s END "
        f"WHERE status = ANY(%s) AND {stale} AND (attempts >= %s OR status = 'recovering') "
        "RETURNING doc_id, user_id, minio_prefix, attempts",
        [f"processing did not finish after {max_attempts} attempts (the worker stopped each time, or the document is too large)",
         list(PROCESSING_STATUSES) + ["recovering"], stale_minutes, max_attempts],
    ) or []
    out["recovering"] = _query(
        "UPDATE live_documents SET status = 'recovering', status_detail = 'processing stopped part-way; clearing it to start again', "
        f"heartbeat_at = now() WHERE status = ANY(%s) AND {stale} AND attempts < %s "
        "RETURNING doc_id, user_id, minio_prefix, attempts",
        [list(PROCESSING_STATUSES), stale_minutes, max_attempts],
    ) or []
    return out


def finish_recovery(doc_id: str) -> bool:
    """The stopped attempt's output is cleared: make the document claimable again."""
    if not _ensure_ready():
        return False
    rows = _query(
        "UPDATE live_documents SET status = 'queued', status_detail = 'processing stopped part-way; started again', heartbeat_at = NULL "
        "WHERE doc_id = %s AND status = 'recovering' RETURNING doc_id", [doc_id])
    return bool(rows)


# What an ingestion attempt writes, in the chat database. A document that is started again must not find the previous attempt's rows:
# assets are keyed by a generated id, so a repeated insert would duplicate them.
_INGEST_OUTPUT_TABLES = ("live_chunks", "live_requirements", "live_tables", "live_assets")


def clear_ingest_output(doc_id: str) -> None:
    """Remove what a stopped attempt wrote for `doc_id` (chunks, requirements, tables, assets and their narrations by cascade), keeping the
    document row and its pages. Vectors, search-index entries and stored files are the caller's to clear (ragcore.live.purge)."""
    if not _ensure_ready():
        return
    for table in _INGEST_OUTPUT_TABLES:
        _query(f"DELETE FROM {table} WHERE doc_id = %s", [doc_id], fetch=False)


def enforce_user_cap(user_id: int, max_docs: int = LIVE_MAX_DOCS_PER_USER) -> list[dict]:
    """Returns the (doc_id, minio_prefix) rows evicted, oldest-first, past
    max_docs for this user -- same policy as the finance-LLM design's Redis
    ZSET eviction, just against Postgres directly since this project has no
    Redis layer (see the plan's "No Redis" decision)."""
    if not _ensure_ready():
        return []
    try:
        rows = _query(
            "SELECT doc_id FROM live_documents WHERE user_id = %s ORDER BY created_at DESC OFFSET %s",
            [user_id, max_docs],
        )
        evicted = []
        for r in rows:
            deleted = _query(
                "DELETE FROM live_documents WHERE doc_id = %s RETURNING doc_id, minio_prefix",
                [r["doc_id"]],
            )
            evicted.extend(deleted or [])
        return evicted
    except Exception:
        logger.warning("enforce_user_cap failed for user_id=%s", user_id, exc_info=True)
        return []


# ═══════════════════════════════════════════════════════════════════════════
# live_pages
# ═══════════════════════════════════════════════════════════════════════════

def upsert_page(
    doc_id: str, page: int, user_id: int, session_id: int | None,
    minio_image_key: str | None = None, page_text: str | None = None,
    ocr_confidence: float | None = None, precheck: dict | None = None,
) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            """
            INSERT INTO live_pages (doc_id, page, minio_image_key, page_text, ocr_confidence, precheck, user_id, session_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id, page) DO UPDATE SET
                minio_image_key = COALESCE(EXCLUDED.minio_image_key, live_pages.minio_image_key),
                page_text       = COALESCE(EXCLUDED.page_text, live_pages.page_text),
                ocr_confidence  = COALESCE(EXCLUDED.ocr_confidence, live_pages.ocr_confidence),
                precheck        = COALESCE(EXCLUDED.precheck, live_pages.precheck)
            """,
            [doc_id, page, minio_image_key, page_text, ocr_confidence,
             json.dumps(precheck, default=str) if precheck else None, user_id, session_id],
            fetch=False,
        )
    except Exception:
        logger.warning("upsert_page failed for doc_id=%s page=%s", doc_id, page, exc_info=True)


def get_page(doc_id: str, user_id: int, page: int) -> dict | None:
    if not _ensure_ready():
        return None
    rows = _query(
        "SELECT * FROM live_pages WHERE doc_id = %s AND user_id = %s AND page = %s",
        [doc_id, user_id, page],
    )
    return rows[0] if rows else None


# ═══════════════════════════════════════════════════════════════════════════
# live_chunks
# ═══════════════════════════════════════════════════════════════════════════

def insert_chunks(doc_id: str, user_id: int, session_id: int | None, chunks: list[dict]) -> int:
    """chunks: list of dicts with keys matching the live_chunks columns
    (chunk_id, title, subtitle, content, section_id, section_level,
    heading_path, chunk_kind, parent_chunk_id, source_pages, has_table,
    has_figure, requirement_ids) PLUS an optional "embedding" key -- if
    present, it's written to live_vectors (the corpus DB), not to a column
    here (there isn't one; see this module's docstring). Text/metadata rows
    are always inserted regardless of whether embedding succeeded, so a
    document with a partial embedding failure still has fully searchable
    FTS text for every chunk."""
    if not _ensure_ready() or not chunks:
        return 0
    n = 0
    for attempt in range(2):
        conn = _pool.getconn()
        is_dead = False
        try:
            with conn.cursor() as cur:
                for c in chunks:
                    cur.execute(
                        """
                        INSERT INTO live_chunks (
                            doc_id, chunk_id, title, subtitle, content, section_id, section_level,
                            heading_path, chunk_kind, parent_chunk_id, source_pages, has_table,
                            has_figure, requirement_ids, user_id, session_id
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (doc_id, chunk_id) DO NOTHING
                        """,
                        [
                            doc_id, c["chunk_id"], c.get("title"), c.get("subtitle"), c["content"],
                            c.get("section_id"), c.get("section_level"), c.get("heading_path"),
                            c.get("chunk_kind", "text"), c.get("parent_chunk_id"), c.get("source_pages"),
                            bool(c.get("has_table")), bool(c.get("has_figure")), c.get("requirement_ids"),
                            user_id, session_id,
                        ],
                    )
                    n += cur.rowcount
            conn.commit()
            break
        except _CONNECTION_ERRORS as exc:
            is_dead = True
            try:
                _pool.putconn(conn, close=True)
            except Exception:
                pass
            if attempt == 0:
                logger.warning("insert_chunks: stale connection (%s) -- recreating pool and retrying once", exc)
                _recreate_pool()
                n = 0
                continue
            logger.warning("insert_chunks failed for doc_id=%s", doc_id, exc_info=True)
            return n
        except Exception:
            conn.rollback()
            logger.warning("insert_chunks failed for doc_id=%s", doc_id, exc_info=True)
            return n
        finally:
            if not is_dead:
                try:
                    _pool.putconn(conn)
                except Exception:
                    pass

    from ragcore.live import live_vectors
    vector_rows = [
        (doc_id, c["chunk_id"], user_id, session_id, c["embedding"])
        for c in chunks if c.get("embedding")
    ]
    if vector_rows:
        live_vectors.upsert_chunk_vectors_batch(vector_rows)
    return n


def set_chunk_embedding(doc_id: str, chunk_id: int, user_id: int, session_id: int | None, embedding: list[float]) -> None:
    from ragcore.live import live_vectors
    live_vectors.upsert_chunk_vector(doc_id, chunk_id, user_id, session_id, embedding)


def get_chunk(doc_id: str, user_id: int, chunk_id: int, session_id: int | None = None) -> dict | None:
    """session_id=None (the default) searches across every session this user has ever uploaded
    into -- callers that want strict per-conversation scope (every executor-facing tool call does)
    must pass the current session_id explicitly, same convention as search_live_chunks above."""
    if not _ensure_ready():
        return None
    where = ["doc_id = %s", "user_id = %s", "chunk_id = %s"]
    params: list = [doc_id, user_id, chunk_id]
    if session_id is not None:
        where.append("session_id = %s")
        params.append(session_id)
    rows = _query(
        "SELECT chunk_id, doc_id, title, subtitle, content, section_id, section_level, "
        "heading_path, chunk_kind, parent_chunk_id, source_pages, has_table, has_figure, "
        f"requirement_ids FROM live_chunks WHERE {' AND '.join(where)}",
        params,
    )
    return rows[0] if rows else None


def get_all_chunks(doc_id: str, user_id: int, session_id: int | None = None) -> list[dict]:
    """Every chunk of ONE uploaded document, in chunk_id (reading) order --
    the live-document equivalent of ragcore_db_client.get_document_chunks,
    used by get_full_document(corpus="live"). No such "whole document, not
    a ranked search" path existed for live documents before this: only
    search_live_chunks (a top-k similarity/FTS search) was available, which
    is unreliable for a broad "give me the findings and recommendations"
    request -- confirmed live that it ranked short section-header stub
    chunks (e.g. "Considering the audit observations, it is recommended
    that:") above the actual substantive sibling chunks holding the real
    recommendation text, because the stub's few words matched the query
    terms more densely than the real content did. Sequential retrieval
    sidesteps that relevance-ranking risk entirely, same reasoning as
    get_document_chunks's own docstring.

    session_id=None (the default) searches across every session this user has ever uploaded
    into -- callers that want strict per-conversation scope (every executor-facing tool call does)
    must pass the current session_id explicitly, same convention as search_live_chunks above."""
    if not _ensure_ready():
        return []
    where = ["c.doc_id = %s", "c.user_id = %s"]
    params: list = [doc_id, user_id]
    if session_id is not None:
        where.append("c.session_id = %s")
        params.append(session_id)
    # doc_title (the file name) is what search hits carry too: without it a passage read in full does not say which document it
    # belongs to, and the answer step cannot tell that it comes from the document the question names.
    return _query(
        "SELECT c.chunk_id, c.doc_id, c.title, c.subtitle, c.content, c.section_id, c.section_level, "
        "c.heading_path, c.chunk_kind, c.parent_chunk_id, c.source_pages, c.has_table, c.has_figure, "
        "c.requirement_ids, d.filename AS doc_title FROM live_chunks c JOIN live_documents d ON d.doc_id = c.doc_id "
        f"WHERE {' AND '.join(where)} ORDER BY c.chunk_id",
        params,
    )


def read_within_budget(doc_id: str, user_id: int, session_id: int | None, query_text: str,
                       query_vector: list[float] | None, budget_chars: int) -> dict:
    """One uploaded document read for a question, never larger than `budget_chars`. Every chunk is scored for the question by
    the document's own hybrid search (the score is what the answer step cuts by later, so a cut never falls on the end of the
    document by position). A document that fits is returned whole, in reading order. A longer one is returned as the best-scoring
    chunks that fit, back in reading order, with a note saying how much was left out. Without a question there is nothing to choose
    passages by, so a document that does not fit raises -- it is never cut at an arbitrary point.
    Returns {"chunks", "total", "shown", "note"}."""
    chunks = get_all_chunks(doc_id, user_id, session_id=session_id)
    total = len(chunks)
    if not total:
        return {"chunks": [], "total": 0, "shown": 0, "note": None}
    size = lambda c: len(c.get("content") or "")
    fits = sum(size(c) for c in chunks) <= budget_chars
    score: dict = {}
    if query_text or query_vector is not None:
        ranked = search_live_chunks(user_id, session_id, query_text, query_vector, top_k=total, doc_id=doc_id)
        score = {r["chunk_id"]: r["score"] for r in ranked}
    elif not fits:
        raise ValueError("this document is too long to read in full and there is no question to choose its passages by")
    for c in chunks:
        c["score"] = score.get(c["chunk_id"], 0.0)
    if fits:
        return {"chunks": chunks, "total": total, "shown": total, "note": None}
    kept, used = [], 0
    for c in sorted((c for c in chunks if c["score"] > 0), key=lambda c: -c["score"]):
        if used + size(c) <= budget_chars:
            kept.append(c)
            used += size(c)
    if not kept:
        raise ValueError("no passage of this document could be matched to the question, and the document is too long to read in full")
    kept.sort(key=lambda c: c["chunk_id"])
    note = (f"The uploaded document has {total} passages, too long to read in full: the {len(kept)} most relevant to the question are "
            "shown, in reading order. Do not say anything about the rest of the document, and say when part of it was not read.")
    return {"chunks": kept, "total": total, "shown": len(kept), "note": note}


_LIVE_CHUNK_SELECT = """
    c.chunk_id, c.doc_id, c.title, c.subtitle, c.content, c.section_id,
    c.section_level, c.heading_path, c.chunk_kind, c.parent_chunk_id,
    c.source_pages, c.has_table, c.has_figure, c.requirement_ids,
    d.filename AS doc_title
"""


# Internal candidate-pool ceiling for both the text (FTS) and vector legs
# of the RRF fusion below -- raised alongside top_k's own new default (see
# search_live_chunks's docstring) so a caller that explicitly asks for a
# larger top_k (e.g. the executor doing a broad "summarise the whole
# document" pass on a big FRS) actually gets more real candidates to rank
# from, not just a bigger slice truncated from the same old 40-deep pool.
_LIVE_CHUNK_CANDIDATE_POOL_SIZE = 80


def _any_word_text_hits(where_sql: str, params: list, query_text: str, pool: int) -> list[dict]:
    """The keyword leg for an uploaded document: a chunk matches when it holds ANY query word, and each word counts by how rare it is
    among the chunks searched (BM25's idf over the scope itself, not the corpus: an uploaded document's rare terms are often absent
    from the corpus statistics). Same shape as the corpus keyword leg (corpus_bm25.text_leg_sql):
    score = sum(idf x ts_rank(chunk, word, length-normalised)). A query word that no chunk holds cannot match and is left out."""
    import math
    lexemes = [r["lex"] for r in _query("SELECT unnest(tsvector_to_array(to_tsvector('english', %s))) AS lex", [query_text])][:24]
    if not lexemes:
        return []
    counts_sql = ("SELECT count(*) AS n, " + ", ".join(f"count(*) FILTER (WHERE s.tsv @@ quote_literal(%s)::tsquery) AS d{i}" for i in range(len(lexemes)))
                  + f" FROM (SELECT to_tsvector('english', c.content) AS tsv FROM live_chunks c JOIN live_documents d ON d.doc_id = c.doc_id {where_sql}) s")
    row = _query(counts_sql, [*lexemes, *params])[0]
    n = int(row["n"])
    terms = [(lex, math.log(1 + (n - int(row[f"d{i}"]) + 0.5) / (int(row[f"d{i}"]) + 0.5))) for i, lex in enumerate(lexemes) if int(row[f"d{i}"]) > 0]
    if not terms:
        return []
    match = " || ".join("quote_literal(%s)::tsquery" for _ in terms)
    score = " + ".join(f"{idf:.6f} * ts_rank(s.tsv, quote_literal(%s)::tsquery, 1)" for _, idf in terms)
    sql = (f"SELECT s.doc_id, s.chunk_id, ({score}) AS text_score FROM "
           f"(SELECT c.doc_id, c.chunk_id, to_tsvector('english', c.content) AS tsv FROM live_chunks c JOIN live_documents d ON d.doc_id = c.doc_id {where_sql}) s "
           f"WHERE s.tsv @@ ({match}) ORDER BY text_score DESC LIMIT %s")
    lex_only = [lex for lex, _ in terms]
    return _query(sql, [*lex_only, *params, *lex_only, pool])


def search_live_chunks(
    user_id: int, session_id: int | None, query_text: str,
    query_vector: list[float] | None, top_k: int = 30, doc_id: str | None = None,
) -> list[dict]:
    """Hybrid search scoped to (user_id, session_id) -- mirrors
    ragcore_db_client.search_chunks's RRF fusion of vector + FTS, minus the
    cross-encoder rerank pass (left to the caller, same as that function's
    own docstring notes callers may layer reranking on top). session_id may
    be None to search across every live doc this user has ever uploaded
    (not just this chat) -- callers that want strict per-conversation scope
    should pass the current session_id explicitly.

    top_k default raised 8 -> 30 -- confirmed live this was a real gap: 8
    was tuned for searching across the ~200-document main corpus, where a
    small top-k keeps results focused, but the live-doc search space is
    exactly ONE document. Real uploaded documents in this DB range from
    58 to 488 chunks -- at top_k=8, a "summarise the uploaded document"
    request only ever saw 2-14% of a typical document's content. 30 stays
    within the CANDIDATE_POOL_SIZE ceiling below (so this doesn't need a
    bigger initial candidate pool query), while giving the synthesizer a
    genuinely more representative slice for broad summarization asks, not
    just narrow lookups.

    TWO-DATABASE FUSION: vector ranking comes from live_vectors.py (the
    corpus DB — see this module's docstring for why), text ranking comes
    from THIS table's `content` column (the chat DB). RRF-fuses both rank
    lists in Python rather than SQL, since there's no single connection
    that can see both tables at once — this is the "application-side join"
    the plan's live_vectors.py docstring describes, not a different fusion
    formula than ragcore_db_client.search_chunks uses (same
    1/(60+rank) RRF constant on both sides).

    Falls back to FTS-only when live_vectors is unavailable or no
    query_vector was computed, rather than raising -- a live doc should
    still be searchable in a degraded environment."""
    if not _ensure_ready():
        return []

    where = ["c.user_id = %s"]
    params: list = [user_id]
    if session_id is not None:
        where.append("c.session_id = %s")
        params.append(session_id)
    if doc_id is not None:
        where.append("c.doc_id = %s")
        params.append(doc_id)
    where_sql = "WHERE " + " AND ".join(where)

    fts_query_expr = "plainto_tsquery('english', %s)"
    fts_predicate = f"to_tsvector('english', c.content) @@ {fts_query_expr}"

    try:
        from ragcore.core import config as _config
        if _config.RAGCORE_LIVE_SEARCH_V2:
            text_hits = _any_word_text_hits(where_sql, params, query_text, _LIVE_CHUNK_CANDIDATE_POOL_SIZE)
        else:
            text_hits = _query(
                f"""
                SELECT c.doc_id, c.chunk_id, ts_rank(to_tsvector('english', c.content), {fts_query_expr}) AS text_score
                FROM live_chunks c
                JOIN live_documents d ON d.doc_id = c.doc_id
                {where_sql} AND {fts_predicate}
                ORDER BY text_score DESC
                LIMIT %s
                """,
                [query_text, *params, query_text, _LIVE_CHUNK_CANDIDATE_POOL_SIZE],
            )
        text_rank = {(str(r["doc_id"]), r["chunk_id"]): i + 1 for i, r in enumerate(text_hits)}

        vector_rank: dict[tuple[str, int], int] = {}
        if query_vector is not None:
            from ragcore.live import live_vectors
            vec_hits = live_vectors.search_chunk_vectors(user_id, session_id, query_vector, doc_id=doc_id, top_k=_LIVE_CHUNK_CANDIDATE_POOL_SIZE)
            vector_rank = {(str(h["doc_id"]), h["chunk_id"]): i + 1 for i, h in enumerate(vec_hits)}

        es_rank: dict[tuple[str, int], int] = {}
        if _config.RAGCORE_LIVE_ES and query_text:
            from ragcore.live import live_es
            try:
                es_hits = live_es.search(user_id, session_id, query_text, doc_id, _LIVE_CHUNK_CANDIDATE_POOL_SIZE)
            except live_es.ElasticsearchError as exc:
                from ragcore.core import turn_ledger
                raise turn_ledger.StageFailure("retrieval", f"the keyword search of the uploaded document failed ({exc})", retryable=True, cause=exc) from exc
            es_rank = {(str(h["doc_id"]), h["chunk_id"]): i + 1 for i, h in enumerate(es_hits)}

        if not text_rank and not vector_rank and not es_rank:
            return []

        all_keys = set(text_rank) | set(vector_rank) | set(es_rank)
        rrf_scores = {
            key: 1.0 / (60 + text_rank.get(key, 1000)) + 1.0 / (60 + vector_rank.get(key, 1000))
            + (1.0 / (60 + es_rank.get(key, 1000)) if _config.RAGCORE_LIVE_ES else 0.0)
            for key in all_keys
        }
        top_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        if not top_keys:
            return []

        doc_ids = [k[0] for k in top_keys]
        chunk_ids = [k[1] for k in top_keys]
        rows = _query(
            f"""
            SELECT {_LIVE_CHUNK_SELECT}
            FROM live_chunks c
            JOIN live_documents d ON d.doc_id = c.doc_id
            WHERE c.user_id = %s AND (c.doc_id, c.chunk_id) IN (
                SELECT * FROM unnest(%s::uuid[], %s::int[])
            )
            """,
            [user_id, doc_ids, chunk_ids],
        )
        by_key = {(str(r["doc_id"]), r["chunk_id"]): r for r in rows}
        result = []
        for key in top_keys:
            row = by_key.get(key)
            if row is None:
                continue
            row["score"] = rrf_scores[key]
            result.append(row)
        return result
    except Exception as exc:
        from ragcore.core import turn_ledger
        if isinstance(exc, turn_ledger.StageFailure):
            raise      # a named stage failure must reach the turn, not become "no hits"
        logger.warning("search_live_chunks failed", exc_info=True)
        return []


# ═══════════════════════════════════════════════════════════════════════════
# live_assets / live_asset_narrations
# ═══════════════════════════════════════════════════════════════════════════

def insert_asset(
    doc_id: str, user_id: int, session_id: int | None, chunk_id: int | None,
    asset_type: str, caption: str | None, minio_bucket: str, minio_image_key: str,
    table_markdown: str | None = None, page: int | None = None, bbox: dict | None = None,
) -> int | None:
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            """
            INSERT INTO live_assets (doc_id, chunk_id, asset_type, caption, minio_bucket,
                                      minio_image_key, table_markdown, page, bbox, user_id, session_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING asset_id
            """,
            [doc_id, chunk_id, asset_type, caption, minio_bucket, minio_image_key,
             table_markdown, page, json.dumps(bbox) if bbox else None, user_id, session_id],
        )
        return rows[0]["asset_id"] if rows else None
    except Exception:
        logger.warning("insert_asset failed for doc_id=%s", doc_id, exc_info=True)
        return None


def insert_table(
    doc_id: str, user_id: int, session_id: int | None, asset_id: int | None,
    chunk_id: int | None, page: int | None, caption: str | None,
    markdown: str, structure: dict | None,
) -> int | None:
    """Persists one table's hierarchy-aware structure alongside its flat
    markdown -- see live_tables' own schema comment for why this is a
    separate table from live_assets rather than another column on it.
    Called once per table asset, right after live_db.insert_asset for that
    same asset -- asset_id links the two rows. Never raises; a failure
    here degrades to "no structured table data for this asset" (the
    existing live_assets.table_markdown / narration path is unaffected),
    not a failed ingestion."""
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            """
            INSERT INTO live_tables (doc_id, asset_id, chunk_id, page, caption, markdown,
                                      structure, num_rows, num_cols, user_id, session_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING table_id
            """,
            [doc_id, asset_id, chunk_id, page, caption, markdown,
             json.dumps(structure) if structure else None,
             (structure or {}).get("num_rows"), (structure or {}).get("num_cols"),
             user_id, session_id],
        )
        return rows[0]["table_id"] if rows else None
    except Exception:
        logger.warning("insert_table failed for doc_id=%s", doc_id, exc_info=True)
        return None


def get_table_structure(doc_id: str, asset_id: int, user_id: int) -> dict | None:
    """The structured (hierarchy-aware) counterpart to an asset's flat
    table_markdown -- looked up by asset_id, the 1:1 link insert_table
    persists. Returns None if this asset has no table row (not a table,
    or structure extraction failed at ingestion time -- markdown-only is
    still available via live_assets.table_markdown either way)."""
    if not _ensure_ready():
        return None
    rows = _query(
        """
        SELECT table_id, page, caption, markdown, structure, num_rows, num_cols
        FROM live_tables WHERE doc_id = %s AND asset_id = %s AND user_id = %s
        """,
        [doc_id, asset_id, user_id],
    )
    return rows[0] if rows else None


def list_document_tables(doc_id: str, user_id: int) -> list[dict]:
    """Every structured table for a document, page order -- the table-
    focused counterpart to list_document_assets."""
    if not _ensure_ready():
        return []
    return _query(
        """
        SELECT table_id, asset_id, page, caption, markdown, structure, num_rows, num_cols
        FROM live_tables WHERE doc_id = %s AND user_id = %s
        ORDER BY page NULLS LAST, table_id
        """,
        [doc_id, user_id],
    )


def upsert_narration(
    asset_id: int, doc_id: str, user_id: int, session_id: int | None, chunk_id: int | None,
    narration: str | None, table_markdown: str | None, narration_embedding: list[float] | None,
    vlm_model: str | None, status: str,
) -> None:
    """status: 'ok' | 'failed' | 'pending' -- see the plan's VLM-resilience
    requirement (per-asset success recorded so a partial failure is visible
    in the quality report, never a silent gap). narration_embedding is
    written to live_vectors (the corpus DB) if given and status == 'ok' --
    not to a column here; see this module's docstring."""
    if not _ensure_ready():
        return
    try:
        _query(
            """
            INSERT INTO live_asset_narrations (asset_id, doc_id, chunk_id, narration, table_markdown,
                                                vlm_model, narration_status, user_id, session_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (asset_id) DO UPDATE SET
                narration = EXCLUDED.narration, table_markdown = EXCLUDED.table_markdown,
                vlm_model = EXCLUDED.vlm_model, narration_status = EXCLUDED.narration_status
            """,
            [asset_id, doc_id, chunk_id, narration, table_markdown, vlm_model, status, user_id, session_id],
            fetch=False,
        )
    except Exception:
        logger.warning("upsert_narration failed for asset_id=%s", asset_id, exc_info=True)
        return

    if status == "ok" and narration_embedding:
        from ragcore.live import live_vectors
        live_vectors.upsert_narration_vector(asset_id, doc_id, user_id, session_id, narration_embedding)


def get_assets_missing_narration(doc_id: str) -> list[dict]:
    """Worker-side retry target -- every asset with no 'ok' narration yet,
    used by describe.py's post-pass to re-attempt VLM calls that failed on
    the first try (see the plan's VLM per-image retry + backfill note)."""
    if not _ensure_ready():
        return []
    return _query(
        """
        SELECT a.asset_id, a.doc_id, a.chunk_id, a.minio_bucket, a.minio_image_key, a.asset_type, a.caption
        FROM live_assets a
        LEFT JOIN live_asset_narrations n ON n.asset_id = a.asset_id
        WHERE a.doc_id = %s AND (n.narration_status IS NULL OR n.narration_status != 'ok')
        """,
        [doc_id],
    )


def search_live_asset_narrations(
    user_id: int, session_id: int | None, query_vector: list[float] | None,
    doc_id: str | None = None, asset_type: str | None = None, top_k: int = 8,
) -> list[dict]:
    """Two-phase, same pattern as search_live_chunks: vector-ranked
    asset_ids come from live_vectors (corpus DB), then this fetches the
    matching rows here (chat DB) by key, preserving rank order."""
    if not _ensure_ready() or query_vector is None:
        return []
    from ragcore.live import live_vectors
    vec_hits = live_vectors.search_narration_vectors(user_id, session_id, query_vector, doc_id=doc_id, top_k=top_k * 3)
    if not vec_hits:
        return []
    ordered_asset_ids = [h["asset_id"] for h in vec_hits]
    distance_by_id = {h["asset_id"]: h["distance"] for h in vec_hits}

    where = ["a.user_id = %s", "a.asset_id = ANY(%s)", "n.narration_status = 'ok'"]
    params: list = [user_id, ordered_asset_ids]
    if session_id is not None:
        where.append("a.session_id = %s")
        params.append(session_id)
    if asset_type is not None:
        where.append("a.asset_type = %s")
        params.append(asset_type)
    sql = f"""
        SELECT a.asset_id, a.doc_id, a.chunk_id, a.asset_type, a.caption, a.minio_bucket,
               a.minio_image_key, a.table_markdown, a.page, n.narration
        FROM live_assets a
        JOIN live_asset_narrations n ON n.asset_id = a.asset_id
        WHERE {' AND '.join(where)}
    """
    try:
        rows = _query(sql, params)
        by_id = {r["asset_id"]: r for r in rows}
        result = []
        for asset_id in ordered_asset_ids:
            row = by_id.get(asset_id)
            if row is None:
                continue
            row["score"] = 1 - distance_by_id[asset_id]
            result.append(row)
            if len(result) >= top_k:
                break
        return result
    except Exception:
        logger.warning("search_live_asset_narrations failed", exc_info=True)
        return []


def get_page_assets(doc_id: str, user_id: int, page: int) -> list[dict]:
    """Every asset (with its narration, if ready) on one page -- what the
    Text-view side of the document viewer renders beneath the page text."""
    if not _ensure_ready():
        return []
    return _query(
        """
        SELECT a.asset_id, a.asset_type, a.caption, a.minio_bucket, a.minio_image_key,
               a.table_markdown, n.narration, n.narration_status
        FROM live_assets a
        LEFT JOIN live_asset_narrations n ON n.asset_id = a.asset_id
        WHERE a.doc_id = %s AND a.user_id = %s AND a.page = %s
        ORDER BY a.asset_id
        """,
        [doc_id, user_id, page],
    )


def list_document_assets(doc_id: str, user_id: int) -> list[dict]:
    if not _ensure_ready():
        return []
    return _query(
        """
        SELECT a.asset_id, a.asset_type, a.caption, a.page, a.table_markdown,
               n.narration, n.narration_status
        FROM live_assets a
        LEFT JOIN live_asset_narrations n ON n.asset_id = a.asset_id
        WHERE a.doc_id = %s AND a.user_id = %s
        ORDER BY a.page NULLS LAST, a.asset_id
        """,
        [doc_id, user_id],
    )


# ═══════════════════════════════════════════════════════════════════════════
# live_requirements
# ═══════════════════════════════════════════════════════════════════════════

def insert_requirements(doc_id: str, user_id: int, session_id: int | None, requirements: list[dict]) -> int:
    if not _ensure_ready() or not requirements:
        return 0
    n = 0
    for attempt in range(2):
        conn = _pool.getconn()
        is_dead = False
        try:
            with conn.cursor() as cur:
                for r in requirements:
                    cur.execute(
                        """
                        INSERT INTO live_requirements (doc_id, requirement_id, text, module, req_type,
                                                         source_page, chunk_id, user_id, session_id)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (doc_id, requirement_id) DO NOTHING
                        """,
                        [doc_id, r["requirement_id"], r["text"], r.get("module"), r.get("req_type"),
                         r.get("source_page"), r.get("chunk_id"), user_id, session_id],
                    )
                    n += cur.rowcount
            conn.commit()
            return n
        except _CONNECTION_ERRORS as exc:
            is_dead = True
            try:
                _pool.putconn(conn, close=True)
            except Exception:
                pass
            if attempt == 0:
                logger.warning("insert_requirements: stale connection (%s) -- recreating pool and retrying once", exc)
                _recreate_pool()
                n = 0
                continue
            logger.warning("insert_requirements failed for doc_id=%s", doc_id, exc_info=True)
            return n
        except Exception:
            conn.rollback()
            logger.warning("insert_requirements failed for doc_id=%s", doc_id, exc_info=True)
            return n
        finally:
            if not is_dead:
                try:
                    _pool.putconn(conn)
                except Exception:
                    pass
    return n


def list_requirements(doc_id: str, user_id: int, module: str | None = None, req_type: str | None = None) -> list[dict]:
    if not _ensure_ready():
        return []
    where = ["doc_id = %s", "user_id = %s"]
    params: list = [doc_id, user_id]
    if module:
        where.append("module = %s")
        params.append(module)
    if req_type:
        where.append("req_type = %s")
        params.append(req_type)
    return _query(
        f"SELECT * FROM live_requirements WHERE {' AND '.join(where)} ORDER BY requirement_id",
        params,
    )


def compute_requirement_diff(doc_id: str, previous_doc_id: str, user_id: int) -> list[dict]:
    """Compare normalized requirement inventories by requirement ID."""
    current = {r["requirement_id"]: r for r in list_requirements(doc_id, user_id)}
    previous = {r["requirement_id"]: r for r in list_requirements(previous_doc_id, user_id)}
    changes = []
    for req_id in sorted(current.keys() - previous.keys()):
        r = current[req_id]; changes.append({"requirement_id": req_id, "change_type": "added", "current_text": r.get("text"), "current_page": r.get("source_page")})
    for req_id in sorted(previous.keys() - current.keys()):
        r = previous[req_id]; changes.append({"requirement_id": req_id, "change_type": "removed", "previous_text": r.get("text"), "previous_page": r.get("source_page")})
    for req_id in sorted(current.keys() & previous.keys()):
        c, p = current[req_id], previous[req_id]
        if (c.get("text") or "").strip() != (p.get("text") or "").strip():
            changes.append({"requirement_id": req_id, "change_type": "changed", "current_text": c.get("text"), "previous_text": p.get("text"), "current_page": c.get("source_page"), "previous_page": p.get("source_page")})
    _query("DELETE FROM live_requirement_diffs WHERE doc_id = %s AND user_id = %s", [doc_id, user_id], fetch=False)
    for change in changes:
        _query(
            """INSERT INTO live_requirement_diffs
               (doc_id, previous_doc_id, requirement_id, change_type, previous_text, current_text, previous_page, current_page, user_id)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            [doc_id, previous_doc_id, change["requirement_id"], change["change_type"], change.get("previous_text"), change.get("current_text"), change.get("previous_page"), change.get("current_page"), user_id], fetch=False,
        )
    return changes


def list_requirement_diffs(doc_id: str, user_id: int) -> list[dict]:
    if not _ensure_ready(): return []
    return _query("SELECT * FROM live_requirement_diffs WHERE doc_id = %s AND user_id = %s ORDER BY requirement_id", [doc_id, user_id])


def upsert_interface_finding(doc_id: str, user_id: int, session_id: int | None, finding: dict) -> int | None:
    if not _ensure_ready(): return None
    rows = _query(
        """INSERT INTO live_interface_findings
           (doc_id, asset_id, interface_name, trust_boundary, data_flow, evidence, source_page, source_refs, user_id, session_id)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        [doc_id, finding.get("asset_id"), finding["interface_name"], finding.get("trust_boundary"), finding.get("data_flow"), finding.get("evidence"), finding.get("source_page"), json.dumps(finding.get("source_refs") or []), user_id, session_id],
    )
    return rows[0]["id"] if rows else None


def list_interface_findings(doc_id: str, user_id: int) -> list[dict]:
    if not _ensure_ready(): return []
    return _query("SELECT * FROM live_interface_findings WHERE doc_id = %s AND user_id = %s ORDER BY source_page, id", [doc_id, user_id])


def clear_interface_findings(doc_id: str, user_id: int) -> None:
    if _ensure_ready():
        _query("DELETE FROM live_interface_findings WHERE doc_id = %s AND user_id = %s", [doc_id, user_id], fetch=False)


# ═══════════════════════════════════════════════════════════════════════════
# ADM: rows, test cases, coverage gaps
# ═══════════════════════════════════════════════════════════════════════════

def insert_adm_row(doc_id: str, user_id: int, session_id: int | None, adm_version: int, row: dict) -> int | None:
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            """
            INSERT INTO live_adm_rows (doc_id, adm_version, area, objective, question, criteria,
                                        criteria_refs, info_required, method, limitations,
                                        risk_impact, risk_likelihood, risk_score, risk_rationale,
                                        user_id, session_id, frs_addresses_area, frs_evidence)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id
            """,
            [doc_id, adm_version, row["area"], row.get("objective"), row.get("question"),
             row.get("criteria"), json.dumps(row.get("criteria_refs") or []),
             row.get("info_required"), row.get("method"), row.get("limitations"),
             row.get("risk_impact"), row.get("risk_likelihood"), row.get("risk_score"),
             row.get("risk_rationale"), user_id, session_id, row.get("frs_addresses_area"),
             json.dumps(row.get("frs_evidence") or [])],
        )
        return rows[0]["id"] if rows else None
    except Exception:
        logger.warning("insert_adm_row failed for doc_id=%s", doc_id, exc_info=True)
        return None


def insert_test_case(doc_id: str, adm_row_id: int, user_id: int, session_id: int | None, tc: dict) -> int | None:
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            """
            INSERT INTO live_test_cases (doc_id, adm_row_id, test_id, objective, requirement_ids,
                                          precondition, test_data, steps, expected_result,
                                          evidence_to_collect, criteria_refs, technique, automatable, user_id, session_id,
                                          evidence, evidence_status)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id
            """,
            [doc_id, adm_row_id, tc["test_id"], tc.get("objective"), tc.get("requirement_ids") or [],
             tc.get("precondition"), tc.get("test_data"), json.dumps(tc.get("steps") or []),
             tc.get("expected_result"), tc.get("evidence_to_collect"),
             json.dumps(tc.get("criteria_refs") or []), tc.get("technique"),
             bool(tc.get("automatable")), user_id, session_id,
             json.dumps(tc.get("evidence") or []), tc.get("evidence_status")],
        )
        return rows[0]["id"] if rows else None
    except Exception:
        logger.warning("insert_test_case failed for adm_row_id=%s", adm_row_id, exc_info=True)
        return None


def update_adm_row(row_id: int, doc_id: str, user_id: int, updates: dict) -> dict | None:
    allowed = {"objective", "question", "criteria", "criteria_refs", "info_required", "method", "limitations", "risk_impact", "risk_likelihood", "risk_score", "risk_rationale"}
    fields = {k: v for k, v in updates.items() if k in allowed}
    if not fields: return None
    old_rows = _query("SELECT * FROM live_adm_rows WHERE id = %s AND doc_id = %s AND user_id = %s", [row_id, doc_id, user_id])
    if not old_rows: return None
    sets, params = [], []
    for key, value in fields.items():
        sets.append(f"{key} = %s")
        params.append(json.dumps(value) if key == "criteria_refs" else value)
    params += [row_id, doc_id, user_id]
    _query(f"UPDATE live_adm_rows SET {', '.join(sets)} WHERE id = %s AND doc_id = %s AND user_id = %s", params, fetch=False)
    new_rows = _query("SELECT * FROM live_adm_rows WHERE id = %s", [row_id])
    _query("INSERT INTO live_adm_audit_log (doc_id, entity_type, entity_id, action, before_data, after_data, user_id) VALUES (%s,%s,%s,%s,%s,%s,%s)", [doc_id, "adm_row", row_id, "update", json.dumps(old_rows[0], default=str), json.dumps(new_rows[0] if new_rows else {}, default=str), user_id], fetch=False)
    return new_rows[0] if new_rows else None


def update_test_case(test_id: int, doc_id: str, user_id: int, updates: dict) -> dict | None:
    allowed = {"objective", "requirement_ids", "precondition", "test_data", "steps", "expected_result", "evidence_to_collect", "criteria_refs", "technique", "automatable"}
    fields = {k: v for k, v in updates.items() if k in allowed}
    if not fields: return None
    old_rows = _query("SELECT * FROM live_test_cases WHERE id = %s AND doc_id = %s AND user_id = %s", [test_id, doc_id, user_id])
    if not old_rows: return None
    sets, params = [], []
    for key, value in fields.items():
        sets.append(f"{key} = %s")
        params.append(json.dumps(value) if key in {"steps", "criteria_refs"} else value)
    params += [test_id, doc_id, user_id]
    _query(f"UPDATE live_test_cases SET {', '.join(sets)} WHERE id = %s AND doc_id = %s AND user_id = %s", params, fetch=False)
    new_rows = _query("SELECT * FROM live_test_cases WHERE id = %s", [test_id])
    _query("INSERT INTO live_adm_audit_log (doc_id, entity_type, entity_id, action, before_data, after_data, user_id) VALUES (%s,%s,%s,%s,%s,%s,%s)", [doc_id, "test_case", test_id, "update", json.dumps(old_rows[0], default=str), json.dumps(new_rows[0] if new_rows else {}, default=str), user_id], fetch=False)
    return new_rows[0] if new_rows else None


def list_adm_audit_log(doc_id: str, user_id: int) -> list[dict]:
    if not _ensure_ready(): return []
    return _query("SELECT * FROM live_adm_audit_log WHERE doc_id = %s AND user_id = %s ORDER BY created_at DESC", [doc_id, user_id])


def insert_coverage_gap(doc_id: str, user_id: int, session_id: int | None, gap: dict) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            """
            INSERT INTO live_coverage_gaps (doc_id, gap_type, subject, expectation, corpus_refs,
                                             severity, user_id, session_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            [doc_id, gap["gap_type"], gap["subject"], gap.get("expectation"),
             json.dumps(gap.get("corpus_refs") or []), gap.get("severity"), user_id, session_id],
            fetch=False,
        )
    except Exception:
        logger.warning("insert_coverage_gap failed for doc_id=%s", doc_id, exc_info=True)


def clear_adm(doc_id: str, user_id: int) -> None:
    """Wipes prior ADM rows/test cases/gaps for this doc before a
    regeneration -- test_cases and coverage_gaps aren't independently
    versioned (only adm_rows carries adm_version), so a full-matrix
    regenerate clears all three; per-area regenerate (plan's Phase 2/UI
    feature) should delete only that area's rows instead of calling this."""
    if not _ensure_ready():
        return
    try:
        _query(
            "DELETE FROM live_adm_rows WHERE doc_id = %s AND user_id = %s",
            [doc_id, user_id], fetch=False,
        )
        _query(
            "DELETE FROM live_coverage_gaps WHERE doc_id = %s AND user_id = %s",
            [doc_id, user_id], fetch=False,
        )
    except Exception:
        logger.warning("clear_adm failed for doc_id=%s", doc_id, exc_info=True)


def clear_adm_area(doc_id: str, user_id: int, area: str) -> None:
    """Remove one area's persisted matrix rows and its derived gaps."""
    if not _ensure_ready():
        return
    try:
        _query(
            "DELETE FROM live_adm_rows WHERE doc_id = %s AND user_id = %s AND area = %s",
            [doc_id, user_id, area], fetch=False,
        )
        _query(
            "DELETE FROM live_coverage_gaps WHERE doc_id = %s AND user_id = %s AND subject = %s",
            [doc_id, user_id, area], fetch=False,
        )
    except Exception:
        logger.warning("clear_adm_area failed for doc_id=%s area=%s", doc_id, area, exc_info=True)


def set_adm_artifacts(doc_id: str, version: int, xlsx_key: str, docx_key: str) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            "UPDATE live_documents SET adm_version = %s, adm_xlsx_key = %s, adm_docx_key = %s WHERE doc_id = %s",
            [version, xlsx_key, docx_key, doc_id], fetch=False,
        )
    except Exception:
        logger.warning("set_adm_artifacts failed for doc_id=%s", doc_id, exc_info=True)


def get_adm(doc_id: str, user_id: int) -> dict:
    """Everything the ADM panel and both exporters need in one call: rows
    (each with its test cases nested), gaps, and a reconciled coverage
    count (see the plan's "covered + uncovered == inventory size" gate)."""
    if not _ensure_ready():
        return {"rows": [], "gaps": [], "coverage": {"total": 0, "covered": 0, "uncovered": 0}}
    rows = _query(
        "SELECT * FROM live_adm_rows WHERE doc_id = %s AND user_id = %s ORDER BY risk_score DESC NULLS LAST, area",
        [doc_id, user_id],
    )
    row_ids = [r["id"] for r in rows]
    test_cases_by_row: dict[int, list[dict]] = {rid: [] for rid in row_ids}
    if row_ids:
        tcs = _query(
            "SELECT * FROM live_test_cases WHERE adm_row_id = ANY(%s) AND user_id = %s ORDER BY test_id",
            [row_ids, user_id],
        )
        for tc in tcs:
            test_cases_by_row.setdefault(tc["adm_row_id"], []).append(tc)
    for r in rows:
        r["test_cases"] = test_cases_by_row.get(r["id"], [])

    gaps = _query(
        "SELECT * FROM live_coverage_gaps WHERE doc_id = %s AND user_id = %s ORDER BY severity DESC NULLS LAST",
        [doc_id, user_id],
    )

    total_reqs = _query(
        "SELECT COUNT(*) AS n FROM live_requirements WHERE doc_id = %s AND user_id = %s",
        [doc_id, user_id],
    )
    total = total_reqs[0]["n"] if total_reqs else 0
    covered_reqs = _query(
        """
        SELECT COUNT(DISTINCT req) AS n FROM live_test_cases tc, unnest(tc.requirement_ids) AS req
        WHERE tc.doc_id = %s AND tc.user_id = %s
          AND req IN (SELECT requirement_id FROM live_requirements WHERE doc_id = %s AND user_id = %s)
        """,
        [doc_id, user_id, doc_id, user_id],
    )
    covered = covered_reqs[0]["n"] if covered_reqs else 0
    return {
        "rows": rows, "gaps": gaps,
        "coverage": {"total": total, "covered": covered, "uncovered": max(total - covered, 0)},
    }
