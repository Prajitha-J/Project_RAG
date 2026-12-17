"""
purge.py -- removing an uploaded document from every store that holds a piece of it.

WHY one place: a document lives in the chat database (rows, cascading), the corpus database (vectors), object storage (page images, assets,
the staged source PDF) and, when enabled, Elasticsearch. No foreign key spans them, so each caller must clean all four; the delete route,
the per-user eviction and the retention sweep all do, and they must do it the same way. It lives here, not in live_routes, because the
ingestion worker runs the retention sweep and must not import the web layer.

Two faults this replaces (found 2026-11-12): the per-user eviction deleted the database row first and then asked the purge to look the
storage prefix up from that same row, so an evicted document's files were never removed; and the staged source PDF
(live/_staging/<doc_id>.pdf), a different key from the document's prefix, was never removed for a failed or deleted document.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def _es_enabled() -> bool:
    return os.getenv("RAGCORE_LIVE_ES", "0").strip().lower() in ("1", "true", "yes", "on")


def staging_key(doc_id: str) -> str:
    return f"live/_staging/{doc_id}.pdf"


def purge_document_everywhere(doc_id: str, user_id: int | None = None, minio_prefix: str | None = None) -> None:
    """Remove `doc_id` from every store. `minio_prefix` and `user_id` are looked up from the document's row when not given; a caller whose
    row is already deleted (the eviction) must pass the prefix it got back. Each store is attempted even when an earlier one fails, and the
    first failure is raised at the end, so a half-cleaned document is never reported as clean."""
    from ragcore.live import live_db, live_vectors
    from ragcore.pipeline import ragcore_tools

    row = live_db._query("SELECT minio_prefix, user_id FROM live_documents WHERE doc_id = %s", [doc_id]) if live_db._ensure_ready() else []
    prefix = minio_prefix or (row[0]["minio_prefix"] if row else None)
    owner = user_id if user_id is not None else (row[0]["user_id"] if row else None)

    failures: list[BaseException] = []

    def attempt(label, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- every store is attempted; the first failure is re-raised below
            logger.warning("purge %s: %s failed", doc_id, label, exc_info=True)
            failures.append(exc)

    if owner is not None:
        attempt("database rows", lambda: live_db.delete_document(doc_id, owner))
    attempt("vectors", lambda: live_vectors.delete_document_vectors(doc_id))
    if prefix:
        attempt("stored files", lambda: ragcore_tools.remove_minio_prefix(prefix))
    attempt("staged source PDF", lambda: ragcore_tools.remove_minio_prefix(staging_key(doc_id)))
    if _es_enabled():
        from ragcore.live import live_es
        attempt("search index", lambda: live_es.delete_document(doc_id))   # last, so the other stores are already clean if the search service is down
    if failures:
        raise failures[0]
