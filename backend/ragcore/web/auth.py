"""
auth.py — login/session layer for the RAGCORE webapp, stored in the same
chat DB chat_db.py already connects to (CHAT_DB_* env vars) -- no new DB,
no new external dependency (password hashing uses stdlib hashlib.pbkdf2_hmac,
session tokens use stdlib secrets; no bcrypt/passlib/itsdangerous in the
image today and none of this needs them).

Design:
    users         (id, username UNIQUE, password_hash, salt, role, created_at)
    auth_sessions (token PK, user_id FK, created_at, expires_at)

`role` is 'admin' | 'user'. An admin can list/view every user's chat
sessions (see server.py's /api/admin/* routes); an ordinary user only ever
sees their own (chat_db.list_sessions/get_session_messages are scoped by
user_id at the call site in server.py, not here -- this module only proves
WHO is asking).

Session tokens are opaque random strings stored server-side (not a signed
JWT) specifically so a session can be revoked instantly (logout / admin
kill-session just deletes the row) -- same reasoning chat_db.py's own
docstring gives for keeping chat persistence in a real table instead of
client-side state.

Failure posture mirrors chat_db.py's own: if the DB is unreachable, auth
calls return None/False rather than raising, and server.py's middleware
then correctly treats that as "not authenticated" instead of crashing the
whole app on a transient DB hiccup.
"""
import hashlib
import hmac
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone

from ragcore.web import chat_db

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "ragcore_session"
SESSION_TTL_DAYS = 14
_PBKDF2_ITERATIONS = 260_000

DDL = """
CREATE TABLE IF NOT EXISTS users (
    id            BIGSERIAL PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token       TEXT PRIMARY KEY,
    user_id     BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions (user_id);

-- chat_sessions already exists (created by chat_db.py's own DDL, which
-- always runs first -- see _ensure_ready below); attach ownership to it
-- here rather than duplicating chat_sessions' definition in this file.
ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS user_id BIGINT REFERENCES users(id);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions (user_id);
"""


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERATIONS
    ).hex()


def _ensure_ready() -> bool:
    """DDL for the auth tables, run against the same connection pool
    chat_db.py already owns -- chat_db._ensure_ready() must succeed first
    (it creates chat_sessions, which this file's ALTER TABLE depends on)."""
    if not chat_db._ensure_ready():
        return False
    try:
        chat_db._query(DDL, fetch=False)
        _seed_admin_if_empty()
        return True
    except Exception:
        logger.warning("auth._ensure_ready DDL failed", exc_info=True)
        return False


def _seed_admin_if_empty() -> None:
    """First boot only: if the users table is empty, create one admin
    account from ADMIN_USERNAME/ADMIN_PASSWORD -- without this there would
    be no way to log in at all on a fresh chat DB. The password has no
    default: it must come from the environment."""
    rows = chat_db._query("SELECT count(*) AS n FROM users")
    if rows and rows[0]["n"] > 0:
        return
    username = os.getenv("ADMIN_USERNAME", "admin")
    create_user(username, os.environ["ADMIN_PASSWORD"], role="admin")
    logger.warning("auth: seeded initial admin user '%s' from ADMIN_PASSWORD", username)


USERNAME_MIN_LEN = 3
PASSWORD_MIN_LEN = 8


def username_exists(username: str) -> bool:
    if not _ensure_ready():
        return False
    rows = chat_db._query("SELECT 1 FROM users WHERE username = %s", [username.strip()])
    return bool(rows)


def create_user(username: str, password: str, role: str = "user") -> int | None:
    if not _ensure_ready():
        return None
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    try:
        rows = chat_db._query(
            "INSERT INTO users (username, password_hash, salt, role) VALUES (%s, %s, %s, %s) RETURNING id",
            [username.strip(), pw_hash, salt, role],
        )
        return rows[0]["id"] if rows else None
    except Exception:
        # Covers the UNIQUE-violation race (two signups for the same
        # username landing here within the same instant -- the
        # username_exists() pre-check server.py does can't fully close
        # that window on its own) as well as a genuinely unreachable DB;
        # either way the caller just sees "could not create the account".
        logger.warning("create_user failed for '%s'", username, exc_info=True)
        return None


def validate_new_credentials(username: str, password: str) -> str | None:
    """Returns an error string if username/password fail the signup
    policy, else None. Deliberately simple/stdlib-only (no external
    password-strength library in this image) -- length floors are a real
    minimum bar, not full policy, matching the scale of this deployment."""
    username = (username or "").strip()
    if len(username) < USERNAME_MIN_LEN:
        return f"Username must be at least {USERNAME_MIN_LEN} characters."
    if not all(c.isalnum() or c in "._-" for c in username):
        return "Username may only contain letters, numbers, '.', '_', and '-'."
    if len(password or "") < PASSWORD_MIN_LEN:
        return f"Password must be at least {PASSWORD_MIN_LEN} characters."
    return None


def verify_login(username: str, password: str) -> dict | None:
    """Returns {"id", "username", "role"} on success, None on any failure
    (unknown user, wrong password, or DB unreachable) -- deliberately the
    same shape of failure for "no such user" and "wrong password" so a
    login form never leaks which one it was."""
    if not _ensure_ready():
        return None
    rows = chat_db._query(
        "SELECT id, username, password_hash, salt, role FROM users WHERE username = %s",
        [username.strip()],
    )
    if not rows:
        return None
    user = rows[0]
    expected = _hash_password(password, user["salt"])
    if not hmac.compare_digest(expected, user["password_hash"]):
        return None
    return {"id": user["id"], "username": user["username"], "role": user["role"]}


def create_session_token(user_id: int) -> str | None:
    if not _ensure_ready():
        return None
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)
    try:
        chat_db._query(
            "INSERT INTO auth_sessions (token, user_id, expires_at) VALUES (%s, %s, %s)",
            [token, user_id, expires_at],
            fetch=False,
        )
        return token
    except Exception:
        logger.warning("create_session_token failed", exc_info=True)
        return None


def resolve_session_token(token: str) -> dict | None:
    """Returns {"id", "username", "role"} for a live, unexpired token, else
    None (missing, expired, or revoked -- all the same outcome to a caller:
    treat the request as unauthenticated)."""
    if not token or not _ensure_ready():
        return None
    rows = chat_db._query(
        """
        SELECT u.id, u.username, u.role
        FROM auth_sessions s JOIN users u ON u.id = s.user_id
        WHERE s.token = %s AND s.expires_at > now()
        """,
        [token],
    )
    return rows[0] if rows else None


def revoke_session_token(token: str) -> None:
    if not token or not _ensure_ready():
        return
    try:
        chat_db._query("DELETE FROM auth_sessions WHERE token = %s", [token], fetch=False)
    except Exception:
        logger.warning("revoke_session_token failed", exc_info=True)


def list_users() -> list[dict]:
    if not _ensure_ready():
        return []
    try:
        return chat_db._query("SELECT id, username, role, created_at FROM users ORDER BY created_at ASC")
    except Exception:
        logger.warning("list_users failed", exc_info=True)
        return []


def set_role(user_id: int, role: str) -> bool:
    """Returns True only if a row with this id actually existed and was
    updated -- same RETURNING-based existence check as delete_user, and
    for the same reason (a stale id would otherwise silently report "ok")."""
    if role not in ("admin", "user") or not _ensure_ready():
        return False
    try:
        rows = chat_db._query("UPDATE users SET role = %s WHERE id = %s RETURNING id", [role, user_id])
        return bool(rows)
    except Exception:
        logger.warning("set_role failed for user_id=%s", user_id, exc_info=True)
        return False


def delete_user(user_id: int) -> bool:
    """auth_sessions cascades (ON DELETE CASCADE, so this also logs the
    user out everywhere); chat_sessions.user_id has no cascade (see
    chat_db.py's DDL -- deliberate, chat history outlives the account that
    made it), so their past sessions survive as unowned/admin-visible
    history rather than being deleted along with the account.

    Returns True only if a row with this id actually existed and was
    removed -- confirmed live as a real gap otherwise: DELETE ... WHERE id
    = <nonexistent> succeeds with 0 rows affected and raises nothing, so a
    caller passing a stale/wrong id (a typo, a race with another delete)
    would silently get back "ok" for a no-op. Using RETURNING id makes the
    "did anything actually happen" check explicit instead of assumed."""
    if not _ensure_ready():
        return False
    try:
        chat_db._query("UPDATE chat_sessions SET user_id = NULL WHERE user_id = %s", [user_id], fetch=False)
        rows = chat_db._query("DELETE FROM users WHERE id = %s RETURNING id", [user_id])
        return bool(rows)
    except Exception:
        logger.warning("delete_user failed for user_id=%s", user_id, exc_info=True)
        return False
