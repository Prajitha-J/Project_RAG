"""
standards_doc_resolver.py — Resolves standards_doc_metadata.doc_id -> the real
MinIO PDF key for that document's original source file, for the webapp's
"open source document" click-through on the Sources/evidence panel. Same
role as ragcore_doc_resolver.py, mirrored for the STANDARDS corpus -- see that
module's docstring for the general approach.

Unlike RAGCORE (where document_metadata.source_file records the original
ingestion filename and a basename join against it is needed), STANDARDS's
doc_name IS the real PDF filename stem directly for every document in this
corpus -- confirmed live: standards_doc_metadata.doc_name values like
"GUID-5090-Audit-of-International-Institutions" and "ISSAI-100-EN-rev"
match their real source PDFs' basenames exactly, both for the legacy
ISSAI/IAASB set (already uploaded under pdfs/ISSAI/ in the ragcore-issai
bucket before this project cycle) and the 32 GUID/STANDARDS-P documents
uploaded this cycle under pdfs/GUID/ and pdfs/STANDARDS-P/. So the join here
is doc_name -> PDF basename directly, no source_file indirection needed.

Looks in config.RAGCORE_MINIO_ISSAI_BUCKET (the ragcore-issai bucket), NOT the
RAGCORE bucket ragcore_doc_resolver uses -- webapp/server.py tries both
resolvers and downloads from the bucket whichever one actually resolved.

Index is built lazily on first call and cached in-memory, refreshed at most
once every _REFRESH_SECONDS -- same reasoning as ragcore_doc_resolver's own
refresh (new PDFs can be uploaded while this process keeps running; a
build-once-forever cache left them permanently unresolvable until a
manual restart).
"""
import logging
import os
import threading
import time

from ragcore.core import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_doc_id_to_key: dict[str, str] | None = None
_built_at: float = 0.0
_REFRESH_SECONDS = 600


def _build_index() -> dict[str, str]:
    from ragcore.db import standards_db_client
    from ragcore.pipeline import ragcore_tools

    rows = standards_db_client.get_doc_id_to_doc_name()
    pdf_objects = ragcore_tools.list_minio_files(prefix="pdfs/", bucket=config.RAGCORE_MINIO_ISSAI_BUCKET)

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
        doc_name = (r.get("doc_name") or "").strip().lower()
        if not doc_id or not doc_name:
            continue
        key = by_basename.get(doc_name)
        if key:
            index[doc_id] = key

    logger.info(
        "standards_doc_resolver: resolved %d/%d standards_doc_metadata rows to a MinIO source PDF",
        len(index), len(rows),
    )
    return index


def get_pdf_key(doc_id: str) -> str | None:
    """The MinIO object key (in config.RAGCORE_MINIO_ISSAI_BUCKET) for
    doc_id's source PDF, or None if it couldn't be resolved."""
    global _doc_id_to_key, _built_at
    if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
        with _lock:
            if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
                try:
                    _doc_id_to_key = _build_index()
                except Exception as exc:
                    logger.error("standards_doc_resolver: failed to build index: %s", exc)
                finally:
                    _built_at = time.monotonic()
    if _doc_id_to_key is None:
        return None
    return _doc_id_to_key.get(doc_id)


def has_pdf(doc_id: str) -> bool:
    return get_pdf_key(doc_id) is not None
