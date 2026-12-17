"""
live_routes.py — Starlette route handlers for the live-ingestion feature
(upload an FRS, poll its status, view it page-by-page, list/delete it,
read its ADM). Kept in its own module rather than inline in server.py --
server.py just imports these handlers and adds them to its routes list,
same "thin wrapper, real logic elsewhere" principle server.py's own module
docstring states for ragcore_pipeline.

SECURITY: every handler below takes user_id from request.state.user (set
by server.py's AuthMiddleware after verifying the session cookie) -- NEVER
from the request body or a path parameter alone. A doc_id in the URL is
just a lookup key; live_db.get_document(doc_id, user_id) is what actually
enforces that the doc belongs to the requesting user, exactly the same
"identity via closure/verified session, never via arguments" rule
ragcore_tools.py's live bag follows for the LLM tool layer (see that
module's docstring) -- this is the same rule applied to the HTTP layer.

Upload is async by design (see api_live_upload) -- Docling + OCR + VLM on a
real document is a minutes-scale job, and /api/chat's blocking
run_in_threadpool pattern isn't a fit for that. The POST here only stages
the bytes and enqueues a live_documents row; ingestion/worker.py (a
separate process) does the actual work and the client polls /status.
"""
import logging
import uuid

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ragcore.live import limits

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50MB -- generous for a text-heavy FRS with diagrams
MAX_CONCURRENT_INGESTIONS_PER_USER = 3
PDF_MAGIC = b"%PDF-"


def _bad_request(msg: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"ok": False, "error": msg}, status_code=status)


async def api_live_upload(request: Request):
    """POST /api/live/upload (multipart/form-data: file=<pdf>, session_id=<int, optional>)

    v1 accepts PDF only (see the plan's "Uploads accept PDF only" decision
    -- the docling format-office extra IS installed, but only because the
    ADM export needs python-docx/openpyxl; enabling .docx input later is a
    mime-allowlist change here, not a new dependency).

    session_id is now ALWAYS resolved to a real chat_sessions row before
    the document is created -- if the client didn't send one (uploading
    is the very first thing in a brand-new chat, before any message has
    created a session), one is created here, mirroring api_chat's own
    lazy session creation. This closes a real gap confirmed live during
    testing: EVERY live_* row (live_chunks, live_requirements, and
    critically live_vectors.live_chunk_vectors/live_narration_vectors on
    the CORPUS DB) is stamped with whatever session_id existed at
    ingestion time, across several separate INSERT statements in several
    different tables/databases -- there is no single "re-scope this
    document to a session" operation. A document ingested with
    session_id=NULL therefore becomes permanently unreachable by
    search_live_chunks/search_live_asset_narrations for ANY session
    (those queries filter `session_id = %s`, and NULL never equals a real
    id) unless every one of those tables is patched by hand, which is
    exactly what a live debugging session had to do to recover from this.
    Creating the session up front removes the NULL case at its source
    instead of requiring a rescue path after the fact.
    """
    from ragcore.web import chat_db
    from ragcore.live import live_db
    from ragcore.pipeline import ragcore_tools

    user = request.state.user
    user_id = user["id"]

    try:
        form = await request.form()
    except Exception:
        return _bad_request("could not parse multipart form")

    upload = form.get("file")
    if upload is None:
        return _bad_request("missing 'file' field")

    session_id_raw = form.get("session_id")
    session_id = int(session_id_raw) if session_id_raw else None
    if session_id:
        # Same "never trust a client-supplied session_id you don't own"
        # rule api_chat already follows (server.py) -- a stale or
        # someone-else's id is treated exactly like none at all, so it
        # can only ever create a fresh session below, never attach to
        # another user's chat.
        owner = await run_in_threadpool(chat_db.get_session_owner, session_id)
        if owner is not None and owner != user_id:
            session_id = None
    if not session_id:
        session_id = await run_in_threadpool(chat_db.create_session, f"Uploaded: {upload.filename or 'document'}"[:80], user_id)

    data = await upload.read()
    if not data:
        return _bad_request("empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        return _bad_request(f"file exceeds the {MAX_UPLOAD_BYTES // (1024*1024)}MB limit", status=413)
    if not data.startswith(PDF_MAGIC):
        # Magic-byte check, not just the browser-supplied content-type --
        # a content-type header is client-asserted and trivially wrong/
        # spoofable; the actual file header is not.
        return _bad_request("only PDF files are accepted in this version", status=415)

    pages = await run_in_threadpool(_pdf_page_count, data)
    if pages is not None and pages > limits.MAX_PAGES:
        return _bad_request(limits.pages_message(pages), status=413)

    in_flight = await run_in_threadpool(
        live_db._query,
        "SELECT count(*) AS n FROM live_documents WHERE user_id = %s AND status NOT IN ('ready','failed')",
        [user_id],
    ) if await run_in_threadpool(live_db._ensure_ready) else []
    if in_flight and in_flight[0]["n"] >= MAX_CONCURRENT_INGESTIONS_PER_USER:
        return _bad_request(
            f"you already have {MAX_CONCURRENT_INGESTIONS_PER_USER} documents ingesting — wait for one to finish",
            status_code=429,
        )

    sha256 = __import__("hashlib").sha256(data).hexdigest()
    filename = upload.filename or "upload.pdf"

    # A re-upload of the same bytes IN THE SAME SESSION (e.g. a double-
    # click or a network retry) resolves to that EXISTING ready doc_id --
    # staging/re-queueing would be wasted work in that case, so check
    # BEFORE we touch MinIO or create any row at all. Scoped by session_id
    # (matches live_db.create_document's own dedup check, fixed to do the
    # same earlier) -- NOT scoped by session_id used to return a match
    # from a DIFFERENT, older session as "reused": true with a 200 OK, a
    # confirmed live bug: live_chunks/live_vectors are ALSO stamped with
    # the session_id they were first ingested under (see this function's
    # own docstring on why session_id is resolved up front), so handing
    # back that old doc_id here made the upload look successful to the
    # user (the session even got titled "Uploaded: <filename>") while the
    # document stayed invisible to every live-document check scoped to
    # THIS session -- a same-session follow-up then couldn't find it and
    # asked "which document?" despite the user having just "uploaded" it.
    # A cross-session match now falls through to a genuine fresh ingestion
    # instead, scoped to this session from the start.
    dedup = await run_in_threadpool(
        live_db._query,
        "SELECT doc_id FROM live_documents WHERE user_id = %s AND session_id = %s AND sha256 = %s AND status = 'ready' ORDER BY created_at DESC LIMIT 1",
        [user_id, session_id, sha256],
    ) if await run_in_threadpool(live_db._ensure_ready) else []
    if dedup:
        return JSONResponse({"ok": True, "doc_id": str(dedup[0]["doc_id"]), "status": "ready", "reused": True, "session_id": session_id})

    previous = await run_in_threadpool(
        live_db._query,
        "SELECT doc_id FROM live_documents WHERE user_id = %s AND lower(filename) = lower(%s) AND status = 'ready' ORDER BY created_at DESC LIMIT 1",
        [user_id, filename],
    ) if await run_in_threadpool(live_db._ensure_ready) else []
    supersedes_doc_id = str(previous[0]["doc_id"]) if previous else None

    # Stage the bytes in MinIO BEFORE creating the live_documents row --
    # a live_documents row is what makes the worker claim and process a
    # doc_id, so a row must never exist without its staged bytes already
    # sitting there. Doing this the other way around (row first, stage
    # second) left a real gap: if the webapp process is killed between
    # those two steps (e.g. a hard restart while an upload is in flight),
    # the row is left permanently 'queued' with nothing for the worker to
    # read, and it fails with "source PDF bytes not found in the staging
    # area" -- confirmed live. Staging first means the worst case of that
    # same interruption is an orphaned MinIO object with no row pointing
    # at it (harmless), never a row with nothing behind it.
    doc_id = str(__import__("uuid").uuid4())
    staged = await run_in_threadpool(
        ragcore_tools.upload_minio_file, f"live/_staging/{doc_id}.pdf", data, None, "application/pdf",
    )
    if not staged:
        return JSONResponse({"ok": False, "error": "upload storage failed"}, status_code=503)

    prefix = f"live/{user_id}/{doc_id}/"
    created = await run_in_threadpool(
        live_db.create_document, user_id, session_id, filename, "application/pdf", sha256,
        prefix, supersedes_doc_id, doc_id,
    )
    if not created:
        await run_in_threadpool(ragcore_tools.remove_minio_prefix, f"live/_staging/{doc_id}.pdf")
        return JSONResponse({"ok": False, "error": "could not create document record"}, status_code=503)
    if created != doc_id:
        # A concurrent upload with the identical sha256 won the dedup race
        # between our check above and this insert -- create_document
        # returned that OTHER, already-ready doc_id instead of inserting
        # ours. Our staged object is now orphaned (harmless); tell the
        # client about the doc that actually exists.
        await run_in_threadpool(ragcore_tools.remove_minio_prefix, f"live/_staging/{doc_id}.pdf")
        return JSONResponse({"ok": True, "doc_id": created, "status": "ready", "reused": True, "session_id": session_id})

    evicted = await run_in_threadpool(live_db.enforce_user_cap, user_id)
    for row in evicted or []:
        await run_in_threadpool(_purge_document_everywhere, str(row["doc_id"]), None, row.get("minio_prefix"))

    return JSONResponse({"ok": True, "doc_id": doc_id, "status": "queued", "session_id": session_id})


def _pdf_page_count(data: bytes) -> int | None:
    """Pages in the uploaded PDF, so an oversized one is refused at upload with a reason. None when the count cannot be read: the worker
    counts again before it renders anything and that check is the authoritative one, so an unreadable file is not turned away here."""
    try:
        import io
        from pypdf import PdfReader
        return len(PdfReader(io.BytesIO(data)).pages)
    except Exception:
        logger.warning("upload: could not read the page count; the worker will check", exc_info=True)
        return None


def _purge_document_everywhere(doc_id: str, user_id: int | None = None, minio_prefix: str | None = None) -> None:
    """See ragcore.live.purge -- shared with the ingestion worker's retention sweep."""
    from ragcore.live.purge import purge_document_everywhere
    purge_document_everywhere(doc_id, user_id, minio_prefix)


async def api_live_documents(request: Request):
    """GET /api/live/documents?session_id=<int>"""
    from ragcore.live import live_db
    user = request.state.user
    session_id_raw = request.query_params.get("session_id")
    session_id = int(session_id_raw) if session_id_raw else None
    docs = await run_in_threadpool(live_db.list_documents, user["id"], session_id)
    return _date_aware({"ok": True, "documents": docs})


def _date_aware(payload: dict) -> Response:
    import json
    return Response(json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8"), media_type="application/json")


async def api_live_status(request: Request):
    """GET /api/live/{doc_id}/status"""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    return _date_aware({
        "ok": True, "doc_id": doc_id, "status": doc["status"], "status_detail": doc["status_detail"],
        "page_count": doc["page_count"], "filename": doc["filename"],
        "identification": doc.get("identification"), "quality": doc.get("quality"),
    })


async def api_live_page_image(request: Request):
    """GET /api/live/{doc_id}/page/{n}.webp — streamed through this server,
    same reasoning as server.py's existing api_get_document (the browser
    can't reach MinIO's private-network address directly)."""
    from ragcore.live import live_db
    from ragcore.pipeline import ragcore_tools
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    page = int(request.path_params["page"])

    page_row = await run_in_threadpool(live_db.get_page, doc_id, user["id"], page)
    if not page_row or not page_row.get("minio_image_key"):
        return JSONResponse({"ok": False, "error": "page image not found"}, status_code=404)
    data = await run_in_threadpool(ragcore_tools.download_minio_file, page_row["minio_image_key"])
    if not data:
        return JSONResponse({"ok": False, "error": "page image not found in storage"}, status_code=404)
    return Response(content=data, media_type="image/webp")


async def api_live_page_text(request: Request):
    """GET /api/live/{doc_id}/page/{n}/text — extracted text plus that
    page's assets (with narrations) for the Text side of the split viewer."""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    page = int(request.path_params["page"])

    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    page_row = await run_in_threadpool(live_db.get_page, doc_id, user["id"], page)
    assets = await run_in_threadpool(live_db.get_page_assets, doc_id, user["id"], page)
    return _date_aware({
        "ok": True, "doc_id": doc_id, "page": page,
        "text": (page_row or {}).get("page_text"),
        "ocr_confidence": (page_row or {}).get("ocr_confidence"),
        "assets": assets,
    })


async def api_live_requirements(request: Request):
    """GET /api/live/{doc_id}/requirements"""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    reqs = await run_in_threadpool(live_db.list_requirements, doc_id, user["id"])
    return _date_aware({"ok": True, "requirements": reqs})


async def api_live_adm(request: Request):
    """GET /api/live/{doc_id}/adm — persisted ADM matrix + test cases +
    coverage gaps. Returns an empty matrix (not 404) if generate_adm
    hasn't run yet for this doc -- distinguishing "no ADM generated yet"
    from "doc doesn't exist" is the caller's job via /status."""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    adm = await run_in_threadpool(live_db.get_adm, doc_id, user["id"])
    return _date_aware({"ok": True, **adm})


async def _adm_inputs(request: Request):
    """Shared loader for the read-only ADM views (summary, trace). Returns
    (doc, adm, requirements, user) or a JSONResponse error."""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    adm = await run_in_threadpool(live_db.get_adm, doc_id, user["id"])
    if not adm.get("rows"):
        return JSONResponse({"ok": False, "error": "no ADM generated yet -- generate it first"}, status_code=409)
    requirements = await run_in_threadpool(live_db.list_requirements, doc_id, user["id"])
    return doc, adm, requirements, user


async def api_live_summary(request: Request):
    """GET /api/live/{doc_id}/summary -- executive summary computed from the
    persisted ADM (no LLM call)."""
    from ragcore.live import live_db
    from adm.insights import build_summary
    loaded = await _adm_inputs(request)
    if isinstance(loaded, JSONResponse):
        return loaded
    doc, adm, requirements, user = loaded
    doc_id = request.path_params["doc_id"]
    assets = await run_in_threadpool(live_db.list_document_assets, doc_id, user["id"])
    tables = await run_in_threadpool(live_db.list_document_tables, doc_id, user["id"])
    summary = await run_in_threadpool(build_summary, doc, adm, requirements, assets, len(tables))
    return _date_aware({"ok": True, **summary})


async def api_live_trace(request: Request):
    """GET /api/live/{doc_id}/trace -- requirement -> test -> standards
    graph from verified links only."""
    from adm.insights import build_trace
    loaded = await _adm_inputs(request)
    if isinstance(loaded, JSONResponse):
        return loaded
    _doc, adm, requirements, _user = loaded
    trace = await run_in_threadpool(build_trace, adm, requirements)
    return _date_aware({"ok": True, **trace})


async def api_live_generate_adm(request: Request):
    """POST /api/live/{doc_id}/adm/generate — runs the full ADM pipeline
    (adm.orchestrate.run_adm_generation) synchronously and returns the
    result. Bounded (per-area LLM calls, not per-page), unlike ingestion
    itself, so unlike upload this does NOT need an async enqueue/poll
    pattern -- still run in a threadpool since it's a blocking call, same
    as /api/chat's own _run_query."""
    from ragcore.live import live_db
    from adm.orchestrate import run_adm_generation, run_adm_area_generation

    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    try:
        session_id_raw = None
        area = None
        body = await request.json() if request.headers.get("content-length") not in (None, "0") else {}
        session_id_raw = body.get("session_id")
        area = body.get("area")
    except Exception:
        session_id_raw = None

    try:
        if area:
            adm = await run_in_threadpool(run_adm_area_generation, doc_id, user["id"], session_id_raw, area, int(doc.get("adm_version") or 0) + 1)
        else:
            adm = await run_in_threadpool(run_adm_generation, doc_id, user["id"], session_id_raw, int(doc.get("adm_version") or 0) + 1)
        await run_in_threadpool(_persist_adm_exports, doc_id, user["id"], adm)
    except ValueError as exc:
        return _bad_request(str(exc))
    except Exception:
        logger.exception("api_live_generate_adm failed for doc_id=%s", doc_id)
        return JSONResponse({"ok": False, "error": "ADM generation failed"}, status_code=500)
    return _date_aware({"ok": True, **adm, "export_urls": {
        "xlsx": f"/api/live/{doc_id}/adm.xlsx",
        "docx": f"/api/live/{doc_id}/adm.docx",
    }})


def _persist_adm_exports(doc_id: str, user_id: int, adm: dict) -> None:
    """Materialize reproducible exports under the document's MinIO prefix."""
    from ragcore.live import live_db
    from ragcore.pipeline import ragcore_tools
    from adm.export_docx import export_adm_to_docx
    from adm.export_xlsx import export_adm_to_xlsx

    doc = live_db.get_document(doc_id, user_id)
    if not doc:
        return
    requirements = live_db.list_requirements(doc_id, user_id)
    assets = live_db.list_document_assets(doc_id, user_id)
    version = int(doc.get("adm_version") or 0) + 1
    prefix = doc.get("minio_prefix") or f"live/{user_id}/{doc_id}/"
    xlsx_key = f"{prefix}adm/ADM_v{version}.xlsx"
    docx_key = f"{prefix}adm/ADM_v{version}.docx"
    ragcore_tools.upload_minio_file(xlsx_key, export_adm_to_xlsx(doc, adm, requirements, assets), content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    ragcore_tools.upload_minio_file(docx_key, export_adm_to_docx(doc, adm, requirements, assets), content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    live_db.set_adm_artifacts(doc_id, version, xlsx_key, docx_key)


async def api_live_adm_export_xlsx(request: Request):
    """GET /api/live/{doc_id}/adm.xlsx — always regenerated from persisted
    rows, never re-runs the LLM (see adm/export_xlsx.py's docstring)."""
    from ragcore.live import live_db
    from adm.export_xlsx import export_adm_to_xlsx

    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    from ragcore.pipeline import ragcore_tools
    data = await run_in_threadpool(ragcore_tools.download_minio_file, doc.get("adm_xlsx_key")) if doc.get("adm_xlsx_key") else None
    if not data:
        adm = await run_in_threadpool(live_db.get_adm, doc_id, user["id"])
        requirements = await run_in_threadpool(live_db.list_requirements, doc_id, user["id"])
        assets = await run_in_threadpool(live_db.list_document_assets, doc_id, user["id"])
        data = await run_in_threadpool(export_adm_to_xlsx, doc, adm, requirements, assets)
    filename = f"ADM_{(doc.get('filename') or doc_id).rsplit('.', 1)[0]}.xlsx"
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def api_live_adm_export_docx(request: Request):
    """GET /api/live/{doc_id}/adm.docx"""
    from ragcore.live import live_db
    from adm.export_docx import export_adm_to_docx

    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    from ragcore.pipeline import ragcore_tools
    data = await run_in_threadpool(ragcore_tools.download_minio_file, doc.get("adm_docx_key")) if doc.get("adm_docx_key") else None
    if not data:
        adm = await run_in_threadpool(live_db.get_adm, doc_id, user["id"])
        requirements = await run_in_threadpool(live_db.list_requirements, doc_id, user["id"])
        assets = await run_in_threadpool(live_db.list_document_assets, doc_id, user["id"])
        data = await run_in_threadpool(export_adm_to_docx, doc, adm, requirements, assets)
    filename = f"ADM_{(doc.get('filename') or doc_id).rsplit('.', 1)[0]}.docx"
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def api_live_requirement_diff(request: Request):
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    if not await run_in_threadpool(live_db.get_document, doc_id, user["id"]):
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    diffs = await run_in_threadpool(live_db.list_requirement_diffs, doc_id, user["id"])
    return _date_aware({"ok": True, "diffs": diffs})


async def api_live_interfaces(request: Request):
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    if not await run_in_threadpool(live_db.get_document, doc_id, user["id"]):
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    findings = await run_in_threadpool(live_db.list_interface_findings, doc_id, user["id"])
    return _date_aware({"ok": True, "findings": findings})


async def api_live_adm_audit(request: Request):
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    if not await run_in_threadpool(live_db.get_document, doc_id, user["id"]):
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    rows = await run_in_threadpool(live_db.list_adm_audit_log, doc_id, user["id"])
    return _date_aware({"ok": True, "audit_log": rows})


async def api_live_adm_row_update(request: Request):
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    if not await run_in_threadpool(live_db.get_document, doc_id, user["id"]):
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return _bad_request("invalid JSON body")
    row = await run_in_threadpool(live_db.update_adm_row, int(request.path_params["row_id"]), doc_id, user["id"], body)
    return _date_aware({"ok": bool(row), "row": row}) if row else _bad_request("ADM row not found", 404)


async def api_live_test_case_update(request: Request):
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    if not await run_in_threadpool(live_db.get_document, doc_id, user["id"]):
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return _bad_request("invalid JSON body")
    tc = await run_in_threadpool(live_db.update_test_case, int(request.path_params["test_id"]), doc_id, user["id"], body)
    return _date_aware({"ok": bool(tc), "test_case": tc}) if tc else _bad_request("test case not found", 404)


async def api_live_delete(request: Request):
    """DELETE /api/live/{doc_id} — full cross-store purge."""
    from ragcore.live import live_db
    user = request.state.user
    doc_id = request.path_params["doc_id"]
    doc = await run_in_threadpool(live_db.get_document, doc_id, user["id"])
    if not doc:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    await run_in_threadpool(_purge_document_everywhere, doc_id, user["id"])
    return JSONResponse({"ok": True})
