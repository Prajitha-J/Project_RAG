"""
working_groups_doc_resolver.py — resolves a working-group doc_id (e.g.
"GROUPF-02") -> its real MinIO source-PDF key, for the webapp's "open source
document" click-through on the Sources panel. Same basename-matching
pattern as ragcore_doc_resolver.py, just against every "<GROUP>_doc_metadata"
table (discovered live via working_groups_db_client.discover_group_tables,
never a hardcoded group list) and MinIO's pdfs/<GROUP>/ prefixes (see
scripts/ingest_working_group_assets.py's sibling upload step -- these 7
groups' source PDFs were never in MinIO at all before this).

Index is built lazily on first call and cached in-memory, refreshed at most
once every _REFRESH_SECONDS, same as ragcore_doc_resolver -- a
build-once-forever cache left a newly-ingested group's (or newly-added
doc's) PDFs permanently unresolvable until a manual restart.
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
    from ragcore.core import config
    from ragcore.pipeline import ragcore_tools
    from ragcore.db.working_groups_db_client import discover_group_tables, _query

    index: dict[str, str] = {}
    total_rows = 0
    for group, chunk_table in discover_group_tables().items():
        prefix = chunk_table[: -len("_chunks")]
        meta_table = f"{prefix}_doc_metadata"
        try:
            rows = _query(f'SELECT doc_id, doc_name, source_file FROM "{meta_table}"')
        except Exception:
            logger.warning("working_groups_doc_resolver: no %s table for group %s -- skipping", meta_table, group)
            continue
        total_rows += len(rows)

        pdf_objects = ragcore_tools.list_minio_files(prefix=f"pdfs/{group}/")
        by_basename: dict[str, str] = {}
        for obj in pdf_objects:
            key = obj.get("name") or ""
            if not key:
                continue
            stem = os.path.splitext(os.path.basename(key))[0].strip().lower()
            by_basename.setdefault(stem, key)

        for r in rows:
            doc_id = r.get("doc_id")
            name = (r.get("source_file") or r.get("doc_name") or "").replace("\\", "/")
            if not doc_id or not name:
                continue
            stem = os.path.splitext(os.path.basename(name))[0].strip().lower()
            key = by_basename.get(stem)
            if key:
                index[doc_id] = key

    logger.info(
        "working_groups_doc_resolver: resolved %d/%d doc_metadata rows across all groups to a MinIO source PDF",
        len(index), total_rows,
    )
    return index


def get_pdf_key(doc_id: str) -> str | None:
    global _doc_id_to_key, _built_at
    if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
        with _lock:
            if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
                try:
                    _doc_id_to_key = _build_index()
                except Exception as exc:
                    logger.error("working_groups_doc_resolver: failed to build index: %s", exc)
                finally:
                    _built_at = time.monotonic()
    if _doc_id_to_key is None:
        return None
    return _doc_id_to_key.get(doc_id)


def has_pdf(doc_id: str) -> bool:
    return get_pdf_key(doc_id) is not None
