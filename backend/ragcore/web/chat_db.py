"""
chat_db.py — persistence layer for the RAGCORE webapp's chat history.

Separate Postgres server from RAGCORE_DB (which holds the actual corpus --
document_metadata / audit_chunks / key_audit_chunks / assets_metadata):
this one only stores conversation history, so a bad chat-DB connection
never blocks the pipeline itself from answering (see save_message's
try/except -- persistence failures are logged, not raised).

Schema:
    chat_sessions   (id, title, created_at, updated_at)
    chat_messages   (id, session_id FK, role, content, meta JSONB, created_at)

`meta` on assistant messages carries the same shape server.py already
returns from /api/chat (tool_calls, token_summary, evidence_summary, etc.)
so a reloaded session can re-render the full decision log / token panel,
not just the answer text.
"""
import json
import logging
import os
import threading
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger(__name__)

CHAT_DB_HOST = os.getenv("CHAT_DB_HOST", "localhost")
CHAT_DB_PORT = int(os.getenv("CHAT_DB_PORT", "55443"))
CHAT_DB_NAME = os.getenv("CHAT_DB_NAME", "ragcore_db")
CHAT_DB_USER = os.getenv("CHAT_DB_USER", "postgres")
CHAT_DB_PASSWORD = os.getenv("CHAT_DB_PASSWORD")

DDL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          BIGSERIAL PRIMARY KEY,
    session_id  BIGINT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    meta        JSONB,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated ON chat_sessions (updated_at DESC);
"""

_pool: ThreadedConnectionPool | None = None
_ready = False
_lock = threading.Lock()


def _ensure_ready() -> bool:
    """Lazy connect + DDL, once. Returns False (never raises) if the chat
    DB is unreachable -- chat persistence is a nice-to-have, not something
    that should ever stop the pipeline from answering a query.

    The check-then-act on `_ready` below is guarded by `_lock` -- without
    it, two requests landing concurrently right after a restart (before
    the first one finishes) both see `_ready is False` and each build
    their OWN ThreadedConnectionPool, both assigning the same global
    `_pool` name. Confirmed live in production: thread A's getconn()
    returns a connection from ITS pool, but by the time it calls
    `_pool.putconn(conn)` the global has already been reassigned to
    thread B's pool object, which never checked that connection out --
    psycopg2 raises PoolError("trying to put unkeyed connection"), the
    DDL/putconn never completes, and `_ready` never gets set, so it was
    silently retried (successfully) on the next request. A lock makes the
    second thread simply wait for the first thread's pool instead of
    racing to build a second one."""
    global _pool, _ready
    if _ready:
        return True
    with _lock:
        if _ready:
            return True
        try:
            _pool = ThreadedConnectionPool(
                # Raised from 5 -- confirmed live as a real bottleneck: 8
                # concurrent chat requests (a batch-eval run) each need
                # several chat_db connections across a single turn (auth
                # check, session lookup, message insert, ...), and 5 was
                # exhausted well before 8 genuinely concurrent users could
                # be served, surfacing as spurious "Not authenticated"
                # failures that were really pool contention, not auth
                # bugs. Same reasoning as RAGCORE_DB_POOL_MAX's own earlier
                # bump for a parallel-fan-out workload.
                minconn=1, maxconn=25,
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
            logger.info("chat_db ready -> %s:%s/%s", CHAT_DB_HOST, CHAT_DB_PORT, CHAT_DB_NAME)
            return True
        except Exception:
            logger.warning("chat_db unavailable -- chat history will not persist", exc_info=True)
            return False


def _query(sql: str, params: list | tuple = (), fetch: bool = True):
    conn = _pool.getconn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()] if fetch else None
        conn.commit()
        return rows
    except Exception:
        # Without this, a query that fails mid-statement (e.g. auth.py's
        # UNIQUE-violation on a duplicate signup username -- an entirely
        # expected, routine error now that signup is user-facing, not just
        # an admin typo) leaves the connection's transaction ABORTED. The
        # pool would then hand that same poisoned connection to the very
        # next caller, whose otherwise-valid query fails with psycopg2's
        # "current transaction is aborted, commands ignored until end of
        # transaction block" -- a confusing failure with no relation to
        # what that caller actually did. Rolling back here means a failed
        # query only ever fails itself, never poisons the pool for
        # whoever borrows this connection next.
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


def create_session(title: str, user_id: int | None = None) -> int | None:
    """user_id is nullable -- auth.py's DDL adds the column via ALTER TABLE
    (auth is a layer on top of pre-existing chat_sessions, not the other
    way around), so a chat_db call site with no logged-in user (auth
    unreachable, or auth.py not yet imported) still creates a working,
    just unowned, session rather than failing outright."""
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            "INSERT INTO chat_sessions (title, user_id) VALUES (%s, %s) RETURNING id",
            [title[:200], user_id],
        )
        return rows[0]["id"] if rows else None
    except Exception:
        logger.warning("create_session failed", exc_info=True)
        return None


def touch_session(session_id: int) -> None:
    if not _ensure_ready():
        return
    try:
        _query("UPDATE chat_sessions SET updated_at = now() WHERE id = %s", [session_id], fetch=False)
    except Exception:
        logger.warning("touch_session failed", exc_info=True)


def save_message(session_id: int, role: str, content: str, meta: dict | None = None) -> int | None:
    """Returns the new row's id (None if chat_db is unreachable or the
    insert failed) -- the webapp's edit-message feature needs a user
    message's own id at save time, to later truncate the session back to
    exactly that point via delete_messages_from."""
    if not _ensure_ready():
        return None
    try:
        rows = _query(
            "INSERT INTO chat_messages (session_id, role, content, meta) VALUES (%s, %s, %s, %s) RETURNING id",
            [session_id, role, content, json.dumps(meta, default=str) if meta else None],
        )
        touch_session(session_id)
        return rows[0]["id"] if rows else None
    except Exception:
        logger.warning("save_message failed", exc_info=True)
        return None


def delete_messages_from(session_id: int, message_id: int) -> bool:
    """Deletes `message_id` and every message after it in this session
    (ids are assigned in insertion order by the same serial sequence, so
    id >= message_id is exactly "this turn and everything since"). Backs
    the webapp's edit-message feature: editing a past question discards
    its old answer and everything that followed, then resends the edited
    text as a fresh turn."""
    if not _ensure_ready():
        return False
    try:
        _query(
            "DELETE FROM chat_messages WHERE session_id = %s AND id >= %s",
            [session_id, message_id], fetch=False,
        )
        touch_session(session_id)
        return True
    except Exception:
        logger.warning("delete_messages_from failed", exc_info=True)
        return False


def list_sessions(limit: int = 100, user_id: int | None = None) -> list[dict]:
    """user_id=None means "no ownership filter" (used by the admin listing,
    which deliberately wants every user's sessions); every non-admin call
    site in server.py always passes the requesting user's own id, so an
    ordinary user's sidebar can never see another user's chats."""
    if not _ensure_ready():
        return []
    try:
        where = "" if user_id is None else "WHERE s.user_id = %s"
        params = [] if user_id is None else [user_id]
        return _query(
            f"""
            SELECT id, title, created_at, updated_at, user_id,
                   (SELECT count(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
            FROM chat_sessions s
            {where}
            ORDER BY updated_at DESC
            LIMIT %s
            """,
            [*params, limit],
        )
    except Exception:
        logger.warning("list_sessions failed", exc_info=True)
        return []


def list_all_sessions_with_owner(limit: int = 500) -> list[dict]:
    """Admin-only view (enforced by server.py's route, not here): every
    session across every user, with the owning username attached -- a
    session with user_id NULL (created before auth existed, or by a
    request that ran with auth unreachable) shows as owner=None rather
    than being silently dropped, since it's still real chat history."""
    if not _ensure_ready():
        return []
    try:
        return _query(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at, s.user_id,
                   u.username AS owner,
                   (SELECT count(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
            FROM chat_sessions s
            LEFT JOIN users u ON u.id = s.user_id
            ORDER BY s.updated_at DESC
            LIMIT %s
            """,
            [limit],
        )
    except Exception:
        logger.warning("list_all_sessions_with_owner failed", exc_info=True)
        return []


def get_session_owner(session_id: int) -> int | None:
    """user_id of the given session, or None if unowned/not found -- used
    by server.py to enforce that a non-admin can only read/delete their
    OWN sessions via /api/sessions/{id}."""
    if not _ensure_ready():
        return None
    rows = _query("SELECT user_id FROM chat_sessions WHERE id = %s", [session_id])
    return rows[0]["user_id"] if rows else None


def get_session_messages(session_id: int) -> list[dict]:
    if not _ensure_ready():
        return []
    try:
        return _query(
            "SELECT id, role, content, meta, created_at FROM chat_messages WHERE session_id = %s ORDER BY created_at ASC",
            [session_id],
        )
    except Exception:
        logger.warning("get_session_messages failed", exc_info=True)
        return []


def delete_session(session_id: int) -> bool:
    if not _ensure_ready():
        return False
    try:
        _query("DELETE FROM chat_sessions WHERE id = %s", [session_id], fetch=False)
        return True
    except Exception:
        logger.warning("delete_session failed", exc_info=True)
        return False
