"""
envaudit_doc_resolver.py — Resolves ENVAUDIT_document_metadata.doc_id -> the real
MinIO PDF key for that document's original source file, for the webapp's
"open source document" click-through. Same role as ragcore_doc_resolver.py/
standards_doc_resolver.py, mirrored for the ENVAUDIT corpus -- see those modules'
docstrings for the general approach.

Unlike both of those, ENVAUDIT's source PDFs (Documents_WG/ENVAUDIT/<Country>/*.pdf,
uploaded this session to MinIO under pdfs/ENVAUDIT/<Country>/<filename>.pdf,
bucket config.RAGCORE_MINIO_BUCKET -- the same bucket RAGCORE's own source
PDFs live in, namespaced under a ENVAUDIT/ prefix since these are a genuinely
different corpus with different doc_ids even though country folder names
overlap) carry a "NN - YYYY - " numbering/year prefix the DB's doc_title
never had (e.g. PDF "01 - 2026 - Abatement Crediting and Purchasing under
the Emissions Reduction Fund.pdf" vs doc_title "Abatement Crediting and
Purchasing under the Emissions Reduction Fund") -- confirmed live that once
that prefix is stripped, the remaining title matches doc_title EXACTLY,
character-for-character (including non-ASCII punctuation like the curly
apostrophe in "Department of Agriculture, Fisheries and Forestry's cultural
reform"). So the join here is doc_title -> (PDF basename with its leading
"NN - YYYY - " stripped), not a plain basename match.

One real, confirmed gap: USA_05's source PDF is missing from the uploaded
set entirely (61 PDFs uploaded, 62 ENVAUDIT_document_metadata rows) -- that one
doc_id will correctly resolve to None / has_pdf=False, degrading exactly
the way an unresolvable doc_id already does for the other two corpora,
rather than erroring.

Index is built lazily on first call and cached in-memory, refreshed at most
once every _REFRESH_SECONDS -- same reasoning as ragcore_doc_resolver's own
refresh (the corpus grows continuously while this process runs; a
build-once-forever cache left newly-uploaded docs permanently unresolvable
until a manual restart).
"""
import logging
import os
import re
import threading
import time

from ragcore.core import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_doc_id_to_key: dict[str, str] | None = None
_built_at: float = 0.0
_REFRESH_SECONDS = 600

# Matches a leading "<number> - <4-digit year or blank> - " prefix, e.g.
# "01 - 2026 - ", "08 - - " (a few filenames have no year between the
# dashes) -- non-greedy on the middle segment so it only ever eats the
# number/year prefix, never part of the real title itself.
#
# Requires actual whitespace around each dash (\s+, not \s*) -- confirmed
# live as a real bug: a filename with NO spaced "NN - YYYY - " prefix at
# all, just plain hyphens throughout (e.g. "2016-Auditing-Waste-
# Management", one of the 25 thematic ENVAUDIT guidance PDFs that don't follow
# the per-country numbered convention this regex was written for), still
# matched \s*-\s* against its first two hyphens with zero actual
# whitespace consumed, and \S* silently absorbed "Auditing-Waste" as the
# "year" segment -- stripping the prefix down to just "Management" instead
# of leaving the title untouched, so doc_title (the real, full title) could
# never match it and that whole document's PDF was permanently
# unresolvable. \s+ requires the pattern to actually contain the documented
# " - " spacing before it strips anything.
_PREFIX_RE = re.compile(r"^\d+\s+-\s+\S*\s*-\s+")


def _normalize(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip().lower()


def _build_index() -> dict[str, str]:
    from ragcore.db import envaudit_db_client
    from ragcore.pipeline import ragcore_tools

    rows = envaudit_db_client._query('SELECT doc_id, doc_title FROM "ENVAUDIT_document_metadata"')
    pdf_objects = ragcore_tools.list_minio_files(prefix="pdfs/ENVAUDIT/", bucket=config.RAGCORE_MINIO_BUCKET)

    by_title: dict[str, str] = {}
    for obj in pdf_objects:
        key = obj.get("name") or ""
        if not key:
            continue
        stem = os.path.splitext(os.path.basename(key))[0]
        title = _PREFIX_RE.sub("", stem)
        by_title.setdefault(_normalize(title), key)

    index: dict[str, str] = {}
    for r in rows:
        doc_id = r.get("doc_id")
        doc_title = r.get("doc_title") or ""
        if not doc_id or not doc_title:
            continue
        key = by_title.get(_normalize(doc_title))
        if key:
            index[doc_id] = key

    logger.info(
        "envaudit_doc_resolver: resolved %d/%d ENVAUDIT_document_metadata rows to a MinIO source PDF",
        len(index), len(rows),
    )
    return index


def get_pdf_key(doc_id: str) -> str | None:
    """The MinIO object key (in config.RAGCORE_MINIO_BUCKET) for doc_id's
    source PDF, or None if it couldn't be resolved."""
    global _doc_id_to_key, _built_at
    if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
        with _lock:
            if _doc_id_to_key is None or (time.monotonic() - _built_at) > _REFRESH_SECONDS:
                try:
                    _doc_id_to_key = _build_index()
                except Exception as exc:
                    logger.error("envaudit_doc_resolver: failed to build index: %s", exc)
                finally:
                    _built_at = time.monotonic()
    if _doc_id_to_key is None:
        return None
    return _doc_id_to_key.get(doc_id)


def has_pdf(doc_id: str) -> bool:
    return get_pdf_key(doc_id) is not None
