"""
ingestion/worker.py — the live-ingestion worker process. Polls
live_documents for queued rows and runs every stage in order:

    render -> precheck -> preprocess -> convert -> chunk -> requirements
    -> identify -> describe (VLM) -> embed -> emit

Runs as its OWN process (see the plan's "Docling runs in a separate
ingestion worker process" decision) — never imported by webapp/server.py.
Start it with:

    ragcore_venv/Scripts/python.exe -m ingestion.worker

It communicates with the webapp ONLY through live_documents.status
(claimed via live_db.claim_next_queued's SELECT ... FOR UPDATE SKIP LOCKED)
-- no new network protocol, per the plan.

A document's ORIGINAL PDF bytes are never persisted anywhere past this
function returning -- consistent with the finance-LLM design's "the
original PDF itself is never stored" rule, ported here for the same
reason (only the extracted result needs to outlive the ingestion job).
The bytes live in MinIO only transiently if VLM_KEEP_SOURCE_PDF is set
(off by default) for debugging; page images and asset crops (the
DERIVED artifacts) are what persist.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load .env BEFORE anything reads an env var -- config.py's module-level
# load_dotenv() is what actually populates os.environ from .env, and
# nothing else in this file imported config until now. Without this,
# live_db.claim_next_queued() (called from the main loop below, before any
# lazy `import ragcore_tools`/`import config` inside process_document ever
# runs) would be the first thing to touch CHAT_DB_* and would see only
# os.getenv's bare defaults instead of the real .env values -- confirmed
# live as a real failure mode during development (a wrong-password
# connection error) before this line was added. server.py avoids this only
# because it happens to `import config` directly at module scope; this file
# didn't, so it needs the same import for the same reason.
from ragcore.core import config  # noqa: F401  (imported for its load_dotenv() side effect)
from ragcore.live import limits

logging.basicConfig(level=os.getenv("RAGCORE_LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = float(os.getenv("RAGCORE_LIVE_WORKER_POLL_SECONDS", "3.0"))
KEEP_SOURCE_PDF = os.getenv("RAGCORE_LIVE_KEEP_SOURCE_PDF", "false").lower() == "true"

# Housekeeping (retention and recovery of stranded documents). On unless switched off.
HOUSEKEEPING = os.getenv("RAGCORE_LIVE_HOUSEKEEPING", "1").strip().lower() in ("1", "true", "yes", "on")
HEARTBEAT_SECONDS = float(os.getenv("RAGCORE_LIVE_HEARTBEAT_SECONDS", "30"))          # a worker holding a document says so this often
STALE_MINUTES = int(os.getenv("RAGCORE_LIVE_STALE_MINUTES", "15"))                    # no heartbeat for this long = the worker is gone
MAX_ATTEMPTS = int(os.getenv("RAGCORE_LIVE_MAX_ATTEMPTS", "2"))                       # times a document is processed before it is failed
SWEEP_INTERVAL_SECONDS = float(os.getenv("RAGCORE_LIVE_SWEEP_INTERVAL_SECONDS", "3600"))   # how often retention is applied
RECOVERY_INTERVAL_SECONDS = float(os.getenv("RAGCORE_LIVE_RECOVERY_INTERVAL_SECONDS", "120"))


class _Heartbeat:
    """While a document is being processed, a background thread marks it alive every HEARTBEAT_SECONDS. A long stage (describing hundreds of
    figures) therefore never looks like a dead worker, and a dead worker is recognised by the silence alone."""

    def __init__(self, doc_id: str):
        self.doc_id = doc_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"heartbeat-{doc_id[:8]}", daemon=True)

    def _run(self) -> None:
        from ragcore.live import live_db
        while not self._stop.wait(HEARTBEAT_SECONDS):
            try:
                live_db.touch_heartbeat(self.doc_id)
            except Exception:
                logger.warning("worker: heartbeat for doc_id=%s failed", self.doc_id, exc_info=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)
        return False
# Tri-state: unset (default) lets build_requirement_inventory auto-run the
# LLM pass only when the regex pass found nothing; "true"/"false" forces it
# on/off regardless of what the regex pass found. See requirements.py's
# build_requirement_inventory docstring for why "off by default" silently
# broke on real (non-tagged-ID) documents.
_REQUIRE_LLM_REQUIREMENTS_PASS_RAW = os.getenv("RAGCORE_LIVE_LLM_REQUIREMENTS_PASS")
REQUIRE_LLM_REQUIREMENTS_PASS = (
    _REQUIRE_LLM_REQUIREMENTS_PASS_RAW.lower() == "true"
    if _REQUIRE_LLM_REQUIREMENTS_PASS_RAW is not None else None
)


def _pdf_page_count(pdf_bytes: bytes) -> int:
    """The PDF's own page count, read without rendering a page."""
    import pypdfium2 as pdfium
    return len(pdfium.PdfDocument(pdf_bytes))


def _ensure_embeddings(chunks: list[dict], deadline: "limits.Deadline | None" = None) -> list[dict]:
    """Passages whose embedding batch failed are tried once more; a document still below the coverage floor is failed with a message (it used
    to be accepted as ready and silently searchable by keyword only for the missing stretch)."""
    from ingestion.embed import embed_chunks
    missing = [c for c in chunks if c.get("embedding") is None]
    if missing:
        logger.warning("worker: %d of %d passages have no embedding; trying them once more", len(missing), len(chunks))
        embed_chunks(missing, deadline=deadline)         # fills the same dicts in place
    limits.check_embedding(sum(1 for c in chunks if c.get("embedding") is not None), len(chunks))
    return chunks


def _minio_prefix(user_id: int, doc_id: str) -> str:
    return f"live/{user_id}/{doc_id}/"


def process_document(doc_row: dict) -> None:
    """Runs _process_document with a heartbeat, so a stopped worker can be told from a slow stage."""
    with _Heartbeat(str(doc_row["doc_id"])):
        _process_document(doc_row)


def _process_document(doc_row: dict) -> None:
    """Runs the full pipeline for one live_documents row already claimed
    (status='rendering') by live_db.claim_next_queued(). Any exception at
    any stage lands the document in status='failed' with the exception
    message as status_detail -- ingestion failing a document must never
    crash the worker loop itself (see run_forever's own try/except, which
    is the second, outer safety net for anything that escapes this
    function regardless)."""
    from ragcore.live import live_db
    from ragcore.pipeline import ragcore_tools  # for upload_minio_file / download_minio_file is not used here (webapp fetches; worker gets bytes from the caller)

    doc_id = str(doc_row["doc_id"])
    user_id = doc_row["user_id"]
    session_id = doc_row.get("session_id")
    prefix = doc_row["minio_prefix"]

    deadline = limits.Deadline()
    try:
        pdf_bytes = _fetch_pending_pdf_bytes(doc_id)
        if pdf_bytes is None:
            live_db.set_status(doc_id, "failed", "source PDF bytes not found in the staging area")
            return

        # The PDF's own page count, read before anything is rendered.
        limits.check_pages(_pdf_page_count(pdf_bytes))

        # ── render ──────────────────────────────────────────────────────
        from ingestion.render import image_to_webp_bytes, render_pdf_to_images
        images = render_pdf_to_images(pdf_bytes)
        live_db.set_page_count(doc_id, len(images))
        deadline.check("rendering the pages")

        # ── precheck / preprocess ──────────────────────────────────────
        from ingestion.precheck import precheck_document
        from ingestion.preprocess import preprocess_document
        qualities = precheck_document(images)
        preprocessed = preprocess_document(images, qualities)

        for result in preprocessed:
            webp = image_to_webp_bytes(result.image)
            image_key = f"{prefix}pages/p{result.page:04d}.webp"
            ragcore_tools.upload_minio_file(image_key, webp, content_type="image/webp")
            live_db.upsert_page(
                doc_id, result.page, user_id, session_id,
                minio_image_key=image_key, precheck=result.to_report_dict(),
            )

        # ── convert (Docling) ───────────────────────────────────────────
        deadline.check("preparing the pages")
        live_db.set_status(doc_id, "converting")
        from ingestion.convert import convert_document
        converted = convert_document(pdf_bytes, [r.image for r in preprocessed])

        for page, text in converted.page_texts.items():
            live_db.upsert_page(doc_id, page, user_id, session_id, page_text=text)

        # ── label review (Gemma second opinion on ambiguous Docling
        # classifications, both heading and table) -- BEFORE chunking, so
        # chunk_document() always sees an already-reviewed element stream.
        # See ingestion/label_review.py's own docstring for why this
        # exists and what it can/can't correct.
        from ingestion.label_review import review_labels
        deadline.check("converting the layout")
        reviewed_elements, label_review_report = review_labels(converted.elements)
        deadline.check("reviewing the labels")

        # ── chunk ────────────────────────────────────────────────────────
        from ingestion.chunker import chunk_document
        chunks = chunk_document(reviewed_elements)
        limits.check_chunks(len(chunks))

        # ── coverage check (soft warning -- see ingestion/qa_checks.py's
        # own docstring for why this doesn't block ingestion on a miss).
        from ingestion.qa_checks import check_coverage
        coverage_report = check_coverage(reviewed_elements, chunks)
        if not coverage_report["passed"]:
            logger.warning(
                "worker: coverage check found %d/%d source elements missing from chunk output for doc_id=%s (sample: %r)",
                coverage_report["missing_count"], coverage_report["total_checked"], doc_id, coverage_report["missing"][:3],
            )

        # ── clean (corpus_clean.py: the same deterministic, code-only rules
        # used to clean the v2 corpus -- contents/index pages, page furniture,
        # running titles, logo/blank-page descriptions, footnote links into
        # metadata, word-per-line re-flow, heading-path clean-up, tiny-fragment
        # merge). AFTER the coverage check (which measures conversion, so it
        # must see the raw chunks), BEFORE requirements/identify/embed so
        # nothing downstream sees the noise. No model call; every change is
        # listed in clean_report and kept in the document's quality record.
        from ragcore.corpus.corpus_clean import clean_document
        chunks, clean_report = clean_document(chunks)

        # ── requirements ─────────────────────────────────────────────────
        from ingestion.requirements import build_requirement_inventory
        requirements = build_requirement_inventory(chunks, require_llm_pass=REQUIRE_LLM_REQUIREMENTS_PASS)

        # ── identify ────────────────────────────────────────────────────
        from ingestion.identify import identify_document
        identification = identify_document(doc_row["filename"], chunks, [r["requirement_id"] for r in requirements])
        live_db.set_identification(doc_id, identification)

        # ── describe (VLM) — main pass + one retry pass ────────────────
        live_db.set_status(doc_id, "describing")
        from ingestion.describe import describe_assets
        asset_ids: list[int] = []
        image_bytes_by_asset: dict[int, bytes] = {}
        for asset in converted.assets:
            key = f"{prefix}assets/{asset.kind}s/{len(asset_ids)+1:04d}.webp"
            if asset.image_bytes:
                ragcore_tools.upload_minio_file(key, asset.image_bytes, content_type="image/webp")
            asset_id = live_db.insert_asset(
                doc_id, user_id, session_id, chunk_id=None, asset_type=asset.kind,
                caption=asset.caption, minio_bucket=_minio_bucket(), minio_image_key=key,
                table_markdown=asset.table_markdown, page=asset.page, bbox=asset.bbox,
            )
            if asset_id is not None:
                asset_ids.append(asset_id)
                image_bytes_by_asset[asset_id] = asset.image_bytes
                if asset.kind == "table" and asset.table_markdown:
                    live_db.insert_table(
                        doc_id, user_id, session_id, asset_id, chunk_id=None,
                        page=asset.page, caption=asset.caption,
                        markdown=asset.table_markdown, structure=asset.table_structure,
                    )

        asset_rows = [{"asset_id": aid, "asset_type": a.kind, "caption": a.caption}
                      for aid, a in zip(asset_ids, converted.assets)]
        results = describe_assets(asset_rows, image_bytes_by_asset, deadline=deadline) if asset_rows else {}

        from ingestion.embed import embed_narrations
        results = embed_narrations(results)
        for asset_id, r in results.items():
            live_db.upsert_narration(
                asset_id, doc_id, user_id, session_id, chunk_id=None,
                narration=r.get("narration"), table_markdown=None,
                narration_embedding=r.get("narration_embedding"),
                vlm_model=None, status=r["status"],
            )

        # Retry pass for anything that failed the first time -- per the
        # plan's VLM resilience requirement (this endpoint has a documented
        # flake; see llm_client.get_vlm_description's docstring).
        missing = live_db.get_assets_missing_narration(doc_id)
        if missing:
            logger.info("worker: retry pass for %d assets missing narration on doc_id=%s", len(missing), doc_id)
            retry_bytes = {m["asset_id"]: image_bytes_by_asset.get(m["asset_id"]) for m in missing}
            retry_results = describe_assets(missing, {k: v for k, v in retry_bytes.items() if v}, deadline=deadline)
            retry_results = embed_narrations(retry_results)
            for asset_id, r in retry_results.items():
                live_db.upsert_narration(
                    asset_id, doc_id, user_id, session_id, chunk_id=None,
                    narration=r.get("narration"), table_markdown=None,
                    narration_embedding=r.get("narration_embedding"),
                    vlm_model=None, status=r["status"],
                )

        # ── embed chunks ────────────────────────────────────────────────
        live_db.set_status(doc_id, "embedding")
        from ingestion.embed import embed_chunks
        chunks = embed_chunks(chunks, deadline=deadline)
        chunks = _ensure_embeddings(chunks, deadline)

        # ── emit ────────────────────────────────────────────────────────
        n_chunks = live_db.insert_chunks(doc_id, user_id, session_id, chunks)
        import os as _os
        if _os.getenv("RAGCORE_LIVE_ES", "0").strip().lower() in ("1", "true", "yes", "on"):
            # The Elasticsearch keyword leg of live search (webapp/live_es.py): a failure here fails the document with a named detail,
            # not a document that looks ready and is silently missing from one search leg.
            from ragcore.live import live_es
            live_es.index_chunks(doc_id, user_id, session_id, chunks)
        n_reqs = live_db.insert_requirements(doc_id, user_id, session_id, requirements)

        # If this upload supersedes a prior ready FRS with the same filename,
        # persist an ID-based requirement diff for the version-comparison UI.
        previous_doc_id = doc_row.get("supersedes_doc_id")
        if previous_doc_id:
            live_db.compute_requirement_diff(doc_id, str(previous_doc_id), user_id)

        still_missing = live_db.get_assets_missing_narration(doc_id)
        quality = {
            "pages": len(images),
            "precheck_flags": {q.page: q.flags for q in qualities if q.flags},
            "chunks_extracted": n_chunks,
            "requirements_extracted": n_reqs,
            "assets_extracted": len(asset_ids),
            "assets_missing_narration": [m["asset_id"] for m in still_missing],
            "embedding_coverage": sum(1 for c in chunks if c.get("embedding")) / max(len(chunks), 1),
            "label_review": label_review_report,
            "coverage_check": coverage_report,
            "clean": clean_report["counts"],
        }
        live_db.set_quality(doc_id, quality)

        if not KEEP_SOURCE_PDF:
            _discard_pending_pdf_bytes(doc_id)

        live_db.set_status(doc_id, "ready")
        logger.info("worker: doc_id=%s ready (%d chunks, %d requirements, %d assets)", doc_id, n_chunks, n_reqs, len(asset_ids))

    except limits.LimitExceeded as exc:
        logger.warning("worker: doc_id=%s stopped by a limit: %s", doc_id, exc)
        live_db.set_status(doc_id, "failed", str(exc)[:2000])        # the message is for the user as it stands
    except Exception as exc:
        logger.exception("worker: ingestion failed for doc_id=%s", doc_id)
        live_db.set_status(doc_id, "failed", repr(exc)[:2000])


def _minio_bucket() -> str:
    from ragcore.core import config
    return config.RAGCORE_MINIO_BUCKET


# ── Staging area for source PDF bytes between upload and worker pickup ────
# The upload route (server.py) writes the raw bytes here (a MinIO staging
# key, not a local file -- so the webapp and worker never need to share a
# filesystem, which matters once they're different containers/hosts) and
# this reads + deletes them. Nothing else references this key.

def _staging_key(doc_id: str) -> str:
    return f"live/_staging/{doc_id}.pdf"


def _fetch_pending_pdf_bytes(doc_id: str) -> bytes | None:
    from ragcore.pipeline import ragcore_tools
    return ragcore_tools.download_minio_file(_staging_key(doc_id))


def _discard_pending_pdf_bytes(doc_id: str) -> None:
    """Original PDF bytes are dropped once ingestion finishes -- see this
    module's docstring."""
    from ragcore.pipeline import ragcore_tools
    try:
        client = ragcore_tools.get_minio_client()
        if client:
            client.remove_object(_minio_bucket(), _staging_key(doc_id))
    except Exception:
        logger.warning("worker: could not remove staged PDF for doc_id=%s (non-fatal)", doc_id, exc_info=True)


def _clear_stopped_attempt(row: dict) -> None:
    """Remove what a stopped attempt left, in every store, but keep the document row, its pages and the staged source PDF (the next
    attempt needs it). Raises if a store cannot be cleaned, so the document is not queued over a half-cleared attempt."""
    from ragcore.live import live_db, live_vectors
    from ragcore.pipeline import ragcore_tools
    doc_id = str(row["doc_id"])
    live_db.clear_ingest_output(doc_id)
    live_vectors.delete_document_vectors(doc_id)
    if row.get("minio_prefix"):
        ragcore_tools.remove_minio_prefix(row["minio_prefix"])
    if os.getenv("RAGCORE_LIVE_ES", "0").strip().lower() in ("1", "true", "yes", "on"):
        from ragcore.live import live_es
        live_es.delete_document(doc_id)


def recover_stranded_documents() -> None:
    """Documents a worker stopped on are started again (up to MAX_ATTEMPTS) or failed with a plain message."""
    from ragcore.live import live_db
    found = live_db.recover_stranded(STALE_MINUTES, MAX_ATTEMPTS)
    for row in found["failed"]:
        logger.warning("worker: doc_id=%s failed -- processing did not finish (attempt %s)", row["doc_id"], row["attempts"])
    for row in found["recovering"]:
        try:
            _clear_stopped_attempt(row)
            live_db.finish_recovery(str(row["doc_id"]))
            logger.warning("worker: doc_id=%s stopped part-way (attempt %s); cleared and queued again", row["doc_id"], row["attempts"])
        except Exception:
            # left in 'recovering': the next pass finds its heartbeat stale and fails it, so it cannot loop
            logger.exception("worker: could not clear the stopped attempt of doc_id=%s", row["doc_id"])


def apply_retention() -> int:
    """Remove every document whose retention has passed from every store. Returns how many were removed."""
    from ragcore.live import live_db
    from ragcore.live.purge import purge_document_everywhere
    removed = 0
    while True:
        batch = live_db.expired_documents(limit=50)
        if not batch:
            return removed
        for row in batch:
            try:
                purge_document_everywhere(str(row["doc_id"]), row["user_id"], row.get("minio_prefix"))
                removed += 1
            except Exception:
                logger.exception("worker: retention could not remove doc_id=%s fully", row["doc_id"])
                return removed       # its row may remain; stop this pass and try again at the next one rather than loop on it
        logger.info("worker: retention removed %d expired document(s) so far", removed)


def run_forever() -> None:
    logger.info("ingestion worker started, polling every %.1fs", POLL_INTERVAL_SECONDS)
    from ragcore.live import live_db
    last_recovery = last_sweep = 0.0          # both run at start, then on their intervals
    while True:
        try:
            if HOUSEKEEPING:
                now = time.monotonic()
                if now - last_recovery >= RECOVERY_INTERVAL_SECONDS:
                    last_recovery = now
                    recover_stranded_documents()
                if now - last_sweep >= SWEEP_INTERVAL_SECONDS:
                    last_sweep = now
                    n = apply_retention()
                    if n:
                        logger.warning("worker: retention removed %d expired document(s)", n)
            doc_row = live_db.claim_next_queued()
            if doc_row is None:
                time.sleep(POLL_INTERVAL_SECONDS)
                continue
            logger.info("worker: claimed doc_id=%s (%s)", doc_row["doc_id"], doc_row["filename"])
            process_document(doc_row)
        except Exception:
            logger.exception("worker: unexpected error in main loop -- continuing")
            time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_forever()
