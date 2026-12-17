"""
ragcore_doc_resolver.py — Resolves document_metadata.doc_id -> the real MinIO
PDF key for that document's original source file, for the webapp's
"open source document" click-through on the Sources/evidence panel.

document_metadata.source_file records the original ingestion filename (e.g.
"...<stem>.jsonl"), and MinIO's pdfs/ prefix holds the real PDFs as
pdfs/<country>/<filename>.pdf. A naive country+stem lookup (join on the
country document_metadata itself records) only matched 155/202 (77%) of
documents -- confirmed live against the real MinIO object list. Matching by
basename ACROSS ALL country folders instead (ignoring the recorded country)
resolved 202/202: it turns out the gap wasn't ambiguous filenames, it was
that at least one document's recorded country is simply wrong (a known
pre-existing mislabeling), which breaks any lookup that trusts it. Basename
alone is unique enough in this corpus (verified: no collisions), so the
country column isn't needed for this join at all.

Index is built lazily on first call and cached in-memory, refreshed at most
once every _REFRESH_SECONDS -- document_metadata and the MinIO pdfs/ prefix
are NOT static while this process runs (the ingestion pipeline adds new
documents continuously), so a build-once-forever cache left any doc
uploaded after this process started permanently unresolvable (has_pdf()
-> False, its citations un-clickable) until the next restart -- confirmed
live for RAGCORE-04, whose PDF had already been in MinIO for hours before a
query cited it and got back has_source_pdf:false. A bounded refresh keeps
the common case (cache hit) exactly as cheap as before while letting a
miss self-heal within one interval instead of needing a manual restart.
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
    from ragcore.db import ragcore_db_client
    from ragcore.pipeline import ragcore_tools

    rows = ragcore_db_client.get_doc_id_to_source_file()
    pdf_objects = ragcore_tools.list_minio_files(prefix="pdfs/")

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
        "ragcore_doc_resolver: resolved %d/%d document_metadata rows to a MinIO source PDF",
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
                    logger.error("ragcore_doc_resolver: failed to build index: %s", exc)
                finally:
                    _built_at = time.monotonic()
    if _doc_id_to_key is None:
        return None
    return _doc_id_to_key.get(doc_id)


def has_pdf(doc_id: str) -> bool:
    return get_pdf_key(doc_id) is not None
