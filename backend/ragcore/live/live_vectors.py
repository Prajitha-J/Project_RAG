"""
live_vectors.py — the embedding half of live-ingestion storage, living on
the CORPUS database (RAGCORE_DB_*), not the chat DB.

Why this file exists (the fallback the plan called for, now confirmed live
-- not hypothetical): pgvector is installed on RAGCORE_DB --
confirmed live: extension 'vector' 0.8.1 -- it already backs
audit_chunks.embedding / asset_narrations.narration_embedding) but is
genuinely NOT installed on the CHAT_DB server -- confirmed
live: `CREATE EXTENSION vector` there fails with "Could not open extension
control file ... No such file or directory", meaning the extension binary
itself isn't present on that Postgres instance, not merely a permissions
gap a role grant could fix.

The plan's decision was "live tables in the chat DB, with a real FK to
users(id)" specifically BECAUSE that's the only place such a FK is
possible -- so rather than abandoning that FK, only the embedding COLUMNS
move to RAGCORE_DB, in two small vector-only tables keyed by
(doc_id, chunk_id)/(asset_id). Everything else -- live_documents,
live_chunks' text/metadata, live_assets, live_requirements, the ADM tables
-- stays in live_db.py/CHAT_DB exactly as designed, with the real FK to
users(id) intact.

This means search_live_chunks/search_live_asset_narrations in live_db.py
do a two-phase lookup: vector search HERE for ranked (doc_id, chunk_id,
score) pairs, then fetch the actual row content from live_db.py's tables
by that key list -- an application-side join across two physical
databases, not a SQL JOIN (Postgres has no cross-server JOIN without an
fdw, and none is configured here). This is genuinely messier, exactly as
the plan warned it would be if this fallback were needed -- but it is a
column-placement problem, not a security or correctness one: every query
here is still scoped by user_id exactly like every live_db.py query (same
closures-not-arguments discipline; see live_db.py's module docstring).

Uses the SAME env vars ragcore_db_client.py already reads (RAGCORE_DB_*) --
this is one more schema on that server, not a new database or new
credentials.
"""
import logging
import threading

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

from ragcore.core.config import (
    RAGCORE_DB_HOST, RAGCORE_DB_NAME, RAGCORE_DB_PASSWORD, RAGCORE_DB_PORT,
    RAGCORE_DB_TIMEOUT, RAGCORE_DB_USER,
)

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024  # bge-m3, matching every other vector column on this server

DDL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS live_chunk_vectors (
    doc_id      UUID NOT NULL,
    chunk_id    INTEGER NOT NULL,
    user_id     BIGINT NOT NULL,
    session_id  BIGINT,
    embedding   vector({EMBEDDING_DIM}) NOT NULL,
    PRIMARY KEY (doc_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_live_chunk_vectors_user ON live_chunk_vectors (user_id);

CREATE TABLE IF NOT EXISTS live_narration_vectors (
    asset_id    BIGINT PRIMARY KEY,
    doc_id      UUID NOT NULL,
    user_id     BIGINT NOT NULL,
    session_id  BIGINT,
    embedding   vector({EMBEDDING_DIM}) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_live_narration_vectors_user ON live_narration_vectors (user_id);
"""

_pool: ThreadedConnectionPool | None = None
_ready = False
_lock = threading.Lock()

# See live_db.py's identical comment: InterfaceError is a sibling of
# OperationalError, not a subclass, so both must be caught for the
# recreate-pool-and-retry-once recovery below to actually fire.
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


def _ensure_ready() -> bool:
    # Guarded by _lock -- see chat_db.py's _ensure_ready for the exact race
    # this prevents (confirmed live there under real concurrent startup
    # traffic). Same module shape here, same fix.
    global _pool, _ready
    if _ready:
        return True
    with _lock:
        if _ready:
            return True
        try:
            _pool = ThreadedConnectionPool(
                minconn=1, maxconn=5,
                host=RAGCORE_DB_HOST, port=RAGCORE_DB_PORT, dbname=RAGCORE_DB_NAME,
                user=RAGCORE_DB_USER, password=RAGCORE_DB_PASSWORD,
                connect_timeout=RAGCORE_DB_TIMEOUT,
            )
            conn = _pool.getconn()
            try:
                with conn.cursor() as cur:
                    cur.execute(DDL)
                conn.commit()
            finally:
                _pool.putconn(conn)
            _ready = True
            logger.info("live_vectors ready -> %s:%s/%s", RAGCORE_DB_HOST, RAGCORE_DB_PORT, RAGCORE_DB_NAME)
            return True
        except Exception:
            logger.warning("live_vectors unavailable -- live search will run FTS-only", exc_info=True)
            return False


def _query_once(sql: str, params: list | tuple = (), fetch: bool = True):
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
    """Stale-pooled-connection recovery -- see live_db.py's identical
    function and HANDOFF.md §3.7 for why this was missing and what broke."""
    try:
        return _query_once(sql, params, fetch=fetch)
    except _CONNECTION_ERRORS as exc:
        logger.warning("live_vectors connection appears stale (%s) -- recreating pool and retrying once", exc)
        _recreate_pool()
        return _query_once(sql, params, fetch=fetch)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def upsert_chunk_vector(doc_id: str, chunk_id: int, user_id: int, session_id: int | None, embedding: list[float]) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            """
            INSERT INTO live_chunk_vectors (doc_id, chunk_id, user_id, session_id, embedding)
            VALUES (%s,%s,%s,%s,%s)
            ON CONFLICT (doc_id, chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding
            """,
            [doc_id, chunk_id, user_id, session_id, _vector_literal(embedding)], fetch=False,
        )
    except Exception:
        logger.warning("upsert_chunk_vector failed for doc_id=%s chunk_id=%s", doc_id, chunk_id, exc_info=True)


def upsert_chunk_vectors_batch(rows: list[tuple[str, int, int, int | None, list[float]]]) -> int:
    """rows: list of (doc_id, chunk_id, user_id, session_id, embedding).
    Bulk variant of upsert_chunk_vector for ingestion's embed stage, which
    otherwise means one round-trip per chunk for a document that can have
    hundreds."""
    if not _ensure_ready() or not rows:
        return 0
    for attempt in range(2):
        conn = _pool.getconn()
        is_dead = False
        n = 0
        try:
            with conn.cursor() as cur:
                for doc_id, chunk_id, user_id, session_id, embedding in rows:
                    cur.execute(
                        """
                        INSERT INTO live_chunk_vectors (doc_id, chunk_id, user_id, session_id, embedding)
                        VALUES (%s,%s,%s,%s,%s)
                        ON CONFLICT (doc_id, chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding
                        """,
                        [doc_id, chunk_id, user_id, session_id, _vector_literal(embedding)],
                    )
                    n += 1
            conn.commit()
            return n
        except _CONNECTION_ERRORS as exc:
            is_dead = True
            try:
                _pool.putconn(conn, close=True)
            except Exception:
                pass
            if attempt == 0:
                logger.warning("upsert_chunk_vectors_batch: stale connection (%s) -- recreating pool and retrying once", exc)
                _recreate_pool()
                continue
            logger.warning("upsert_chunk_vectors_batch failed", exc_info=True)
            return 0
        except Exception:
            conn.rollback()
            logger.warning("upsert_chunk_vectors_batch failed", exc_info=True)
            return 0
        finally:
            if not is_dead:
                try:
                    _pool.putconn(conn)
                except Exception:
                    pass
    return 0


def search_chunk_vectors(user_id: int, session_id: int | None, query_vector: list[float], doc_id: str | None = None, top_k: int = 40) -> list[dict]:
    """Returns [{"doc_id", "chunk_id", "distance"}], nearest-first. Caller
    (live_db.search_live_chunks) fetches the real rows for these keys and
    fuses with its own FTS ranking."""
    if not _ensure_ready():
        return []
    where = ["user_id = %s"]
    params: list = [user_id]
    if session_id is not None:
        where.append("session_id = %s")
        params.append(session_id)
    if doc_id is not None:
        where.append("doc_id = %s")
        params.append(doc_id)
    vec = _vector_literal(query_vector)
    sql = f"""
        SELECT doc_id, chunk_id, embedding <=> %s::vector AS distance
        FROM live_chunk_vectors
        WHERE {' AND '.join(where)}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    try:
        return _query(sql, [vec, *params, vec, top_k])
    except Exception:
        logger.warning("search_chunk_vectors failed", exc_info=True)
        return []


def upsert_narration_vector(asset_id: int, doc_id: str, user_id: int, session_id: int | None, embedding: list[float]) -> None:
    if not _ensure_ready():
        return
    try:
        _query(
            """
            INSERT INTO live_narration_vectors (asset_id, doc_id, user_id, session_id, embedding)
            VALUES (%s,%s,%s,%s,%s)
            ON CONFLICT (asset_id) DO UPDATE SET embedding = EXCLUDED.embedding
            """,
            [asset_id, doc_id, user_id, session_id, _vector_literal(embedding)], fetch=False,
        )
    except Exception:
        logger.warning("upsert_narration_vector failed for asset_id=%s", asset_id, exc_info=True)


def search_narration_vectors(user_id: int, session_id: int | None, query_vector: list[float], doc_id: str | None = None, top_k: int = 20) -> list[dict]:
    if not _ensure_ready():
        return []
    where = ["user_id = %s"]
    params: list = [user_id]
    if session_id is not None:
        where.append("session_id = %s")
        params.append(session_id)
    if doc_id is not None:
        where.append("doc_id = %s")
        params.append(doc_id)
    vec = _vector_literal(query_vector)
    sql = f"""
        SELECT asset_id, doc_id, embedding <=> %s::vector AS distance
        FROM live_narration_vectors
        WHERE {' AND '.join(where)}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    try:
        return _query(sql, [vec, *params, vec, top_k])
    except Exception:
        logger.warning("search_narration_vectors failed", exc_info=True)
        return []


def delete_document_vectors(doc_id: str) -> None:
    """No FK/cascade possible across databases -- live_db.delete_document's
    cascade only reaches chat-DB tables, so callers (the DELETE route, the
    retention sweep, enforce_user_cap) must ALSO call this explicitly, same
    as they must also call remove_minio_prefix. See webapp/server.py's
    delete route and ingestion/worker.py's sweep, which must call all
    three."""
    if not _ensure_ready():
        return
    try:
        _query("DELETE FROM live_chunk_vectors WHERE doc_id = %s", [doc_id], fetch=False)
        _query("DELETE FROM live_narration_vectors WHERE doc_id = %s", [doc_id], fetch=False)
    except Exception:
        logger.warning("delete_document_vectors failed for doc_id=%s", doc_id, exc_info=True)
