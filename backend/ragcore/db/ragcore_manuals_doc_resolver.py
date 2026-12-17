"""
ragcore_manuals_doc_resolver.py — Resolves a RAGCORE_manuals doc_id (e.g.
"RAGCORE-M-01") -> its real MinIO source-PDF key, for the webapp's "open
source document" click-through on the Sources/evidence panel. Same
basename-matching pattern as ragcore_doc_resolver.py, against this table's
own (doc_id, source_file) pairs and MinIO's pdfs/RAGCORE_manuals/ prefix
(a dedicated prefix, not the main corpus's flat pdfs/ -- this table has no
document_metadata row there and its own basename namespace).

source_file records the original ingestion filename as a .md stem (e.g.
"CAG_Civil_Audit_Manual_2023.md"); the real PDF uploaded under
pdfs/RAGCORE_manuals/ is the same stem with a .pdf extension.

Index is built lazily on first call and cached in-memory, refreshed at
most once every _REFRESH_SECONDS -- same rationale as ragcore_doc_resolver.
"""
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_doc_id_to_key: dict[str, str] | None = None
_built_at: float = 0.0
_REFRESH_SECONDS = 600


def _build_index() -> dict[str, str]:
    from ragcore.db import ragcore_manuals_db_client
    from ragcore.pipeline import ragcore_tools

    rows = ragcore_manuals_db_client.get_doc_id_to_source_file()
    pdf_objects = ragcore_tools.list_minio_files(prefix="pdfs/RAGCORE_manuals/")

    by_basename: dict[str, str] = {}
    for obj in pdf_objects:
        key = obj.get("name") or ""
        if not key:
            continue
        stem = os.path.splitext(os.path.basename(key))[0].strip().lower()
        by_basename.setdefault(stem, key)

    index: dict[str, str] = {}
    for r in rows:
        doc_id = r.get("doc_id")
        source_file = (r.get("source_file") or "").replace("\\", "/")
        if not doc_id or not source_file:
            continue
        stem = os.path.splitext(os.path.basename(source_file))[0].strip().lower()
        key = by_basename.get(stem)
        if key:
            index[doc_id] = key

    logger.info(
        "ragcore_manuals_doc_resolver: resolved %d/%d doc rows to a MinIO source PDF",
        len(index), len(rows),
    )
    return index


def get_pdf_key(doc_id: str) -> str | None:
    """The MinIO object key for doc_id's source PDF, or None if it couldn't
    be resolved (e.g. no matching PDF ever uploaded)."""
    global _doc_id_to_key, _built_at
    if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
        with _lock:
            if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
                try:
                    _doc_id_to_key = _build_index()
                except Exception as exc:
                    logger.error("ragcore_manuals_doc_resolver: failed to build index: %s", exc)
                finally:
                    _built_at = time.monotonic()
    if _doc_id_to_key is None:
        return None
    return _doc_id_to_key.get(doc_id)


def has_pdf(doc_id: str) -> bool:
    return get_pdf_key(doc_id) is not None
