"""
db_gateway.py -- the one place a database connection pool is held, used and repaired.

The four corpus clients (ragcore, standards, envaudit, working groups) each used to carry their own copy of this logic, and the
copies drifted: three rebuilt their pool when a pooled connection had gone stale, the working-groups client never did,
so after one dropped connection every later query on it failed until the process was restarted. Now they all hold a
ResilientPool and differ only in how they build the pool and which per-query session settings they need.

Behaviour of run():
  * a busy pool (PoolError) is retried a few times with a short pause -- contention clears in milliseconds;
  * a dead connection (OperationalError or InterfaceError) closes that connection, swaps in a freshly built pool (never closeall(): that
    kills connections other threads are reading from), and retries ONCE on the new pool;
  * if that still fails, raise turn_ledger.StageFailure("database:<corpus>", ..., retryable=True) -- the turn fails
    visibly or the caller records the corpus as unavailable; nothing returns an empty list to stand in for an error;
  * errors that are not connection problems (bad SQL, missing table) propagate unchanged.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Sequence

import psycopg2
import psycopg2.extras
import psycopg2.pool

from ragcore.db import chunk_tables
from ragcore.core import turn_ledger

logger = logging.getLogger(__name__)

POOL_BUSY_RETRIES = 3
POOL_BUSY_DELAY = 0.2

# A server that dropped the connection raises OperationalError; a connection that was closed on this side (idle
# timeout, another thread's close) raises InterfaceError("connection already closed"). Both mean "this connection is
# dead", and both are recovered the same way.
DEAD_CONNECTION = (psycopg2.OperationalError, psycopg2.InterfaceError)


# An HNSW index returns at most hnsw.ef_search rows (default 40) however many the query asks for, silently; and a search
# narrowed by a filter can return far fewer still. Measured on the _v2 chunk tables with real questions: at the default an
# unfiltered top-100 came back with ~40 rows and 40% overlap with the exact scan, and a document-filtered one with as few
# as 7 rows. With ef_search = 4 x the candidates wanted and iterative scanning on, overlap is 99%+ and filtered searches
# return their full count. Every vector search against an indexed table must run with these settings.
HNSW_EF_MAX = 1000


def ann_settings(candidates: int) -> list[tuple[str, list]]:
    ef = min(max(4 * int(candidates), 100), HNSW_EF_MAX)
    return [("SET LOCAL hnsw.ef_search = %s", [ef]), ("SET LOCAL hnsw.iterative_scan = 'strict_order'", [])]


class ResilientPool:
    def __init__(self, corpus: str, make_pool: Callable[[], "psycopg2.pool.AbstractConnectionPool"]):
        self.corpus = corpus
        self._make_pool = make_pool
        self._pool = None
        self._lock = threading.Lock()

    # -- pool lifecycle ------------------------------------------------------------------------------------------
    def _current(self):
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = self._make_pool()
        return self._pool

    def _swap_if_stale(self, stale) -> None:
        """Replace the pool once per incident: threads that hit the same stale pool together share one rebuild."""
        with self._lock:
            if self._pool is stale:
                logger.warning("database (%s): connection is dead -- rebuilding the pool", self.corpus)
                self._pool = self._make_pool()

    def reset(self) -> None:
        """Drop the pool; the next query builds a fresh one (used by long batch jobs between phases)."""
        with self._lock:
            self._pool = None

    # -- one attempt ---------------------------------------------------------------------------------------------
    def _once(self, sql: str, params, session_sets: Sequence[tuple[str, list]]) -> list[dict]:
        pool = self._current()                     # bound once: the connection goes back to the pool it came from
        conn = None
        for attempt in range(POOL_BUSY_RETRIES + 1):
            try:
                conn = pool.getconn()
                break
            except psycopg2.pool.PoolError:
                if attempt == POOL_BUSY_RETRIES:
                    raise
                time.sleep(POOL_BUSY_DELAY)
        is_dead = False
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                for set_sql, set_params in session_sets:
                    cur.execute(set_sql, set_params)
                cur.execute(chunk_tables.resolve(sql), params)
                return [dict(r) for r in cur.fetchall()]
        except DEAD_CONNECTION:
            is_dead = True
            raise
        finally:
            try:
                pool.putconn(conn, close=is_dead)
            except Exception:  # fallback-ok: handing the connection back is cleanup and must not mask the query's own result or error
                pass

    # -- public --------------------------------------------------------------------------------------------------
    def run(self, sql: str, params: list | tuple = (), *, session_sets: Sequence[tuple[str, list]] = ()) -> list[dict]:
        stale = self._pool
        try:
            return self._once(sql, params, session_sets)
        except (*DEAD_CONNECTION, psycopg2.pool.PoolError) as first:
            self._swap_if_stale(stale if stale is not None else self._pool)
            try:
                rows = self._once(sql, params, session_sets)
            except (*DEAD_CONNECTION, psycopg2.pool.PoolError) as second:
                raise turn_ledger.StageFailure(
                    f"database:{self.corpus}", f"the {self.corpus} database could not be reached ({type(second).__name__})",
                    retryable=True, cause=second) from first
            turn_ledger.record(f"database:{self.corpus}", turn_ledger.RETRIED,
                               f"the {self.corpus} connection was replaced and the query repeated")
            return rows
