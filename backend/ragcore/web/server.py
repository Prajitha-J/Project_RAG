"""
webapp/server.py — ASGI chat backend for the RAGCORE audit-report RAG pipeline.

Replaces the old streamlit_app.py (which imported the pre-rewrite `pipeline`
module and its `_router`/`_interpret`/`_strategy` result shape -- stale
against the current ragcore_pipeline.py understander/executor/synthesizer
pipeline and was never actually wired up, per that file's own docstring).

Thin JSON wrapper around ragcore_pipeline.run_pipeline -- no pipeline logic
duplicated here, same principle the old Streamlit file followed. Runs the
(blocking) pipeline call in a thread so the event loop stays responsive.

Usage:
    cd RAGCORE_RAG/webapp
    ../ragcore_venv/Scripts/python.exe -m uvicorn server:app --host 0.0.0.0 --port 8600
Then open http://localhost:8600
"""
import asyncio
import contextlib
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

WEBAPP_DIR = Path(__file__).resolve().parent            # backend/ragcore/web
PROJECT_DIR = WEBAPP_DIR.parents[1]                     # backend/
# React + Vite frontend (<repo>/frontend), built with `npm run build`. The same relative position holds in the image
# (/app/RAGCORE_RAG/frontend/dist); RAGCORE_FRONTEND_DIST overrides it.
FRONTEND_DIST = Path(os.environ.get("RAGCORE_FRONTEND_DIST") or PROJECT_DIR.parent / "frontend" / "dist")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
os.chdir(PROJECT_DIR)

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from ragcore.core import Token_tracker
from ragcore.core import config
from ragcore.pipeline import ragcore_pipeline
from ragcore.db import ragcore_doc_resolver
from ragcore.db import standards_doc_resolver
from ragcore.db import envaudit_doc_resolver
from ragcore.db import working_groups_doc_resolver
from ragcore.db import ragcore_manuals_doc_resolver
from ragcore.web import chat_db
from ragcore.web import auth
from ragcore.live import live_routes

_query_counter = {"n": 0}
# _run_query runs in a real OS thread per request (run_in_threadpool) --
# "n += 1" on a shared dict is a load/add/store that can interleave across
# threads, letting two concurrent requests read the same qnum. Same class of
# bug as the Token_tracker._current race (see Token_tracker.py's docstring);
# this one only risks a cosmetic duplicate query_num, but the lock is cheap.
_query_counter_lock = threading.Lock()

_VALID_RETRIEVAL_MODES = ("key_summary", "full_content")


def _set_retrieval_mode(mode: str) -> None:
    """
    Live mode switch, no restart needed: ragcore_tools.search_chunks reads
    config.RAGCORE_RETRIEVAL_MODE fresh on every call (`mode or
    config.RAGCORE_RETRIEVAL_MODE`, not a value captured once at import time),
    so mutating this module attribute at runtime actually takes effect on
    the very next query -- confirmed against ragcore_tools.py/ragcore_db_client.
    py's mode resolution, not assumed.
    """
    config.RAGCORE_RETRIEVAL_MODE = mode


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null"))


def _clean_dict(d: dict) -> dict:
    """Recursive: a tool call's arguments can carry a nested dict (e.g.
    plan_execution's norm_filters) whose own unset fields need the same
    null-stripping, not just the top-level arguments dict. See
    ragcore_pipeline._clean_dict_deep -- same fix, mirrored here since the
    webapp doesn't share that module's print-oriented helpers."""
    if not isinstance(d, dict):
        return d
    out = {}
    for k, v in (d or {}).items():
        if k.startswith("_") or _is_empty(v):
            continue
        out[k] = _clean_dict(v) if isinstance(v, dict) else v
    return out


def _build_sources(exec_results: dict, tool_calls: list[dict]) -> list[dict]:
    """
    Every real chunk actually retrieved (doc_id/chunk_id), deduped, for the
    UI's "Sources" panel -- distinct from evidence_summary's bare counts.
    Flags which ones the synthesizer diverted to full text via
    get_chunk_content (the "switch diversion" pattern -- see ragcore_tools.
    search_chunks/get_chunk_content), since that's a meaningful distinction
    for a reader deciding how much to trust a given citation.
    """
    diverted: set[tuple] = set()
    for call in tool_calls or []:
        if call.get("tool") != "get_chunk_content" or not call.get("success"):
            continue
        args = call.get("arguments") or {}
        if args.get("doc_id") is not None and args.get("chunk_id") is not None:
            diverted.add((args["doc_id"], args["chunk_id"]))

    seen: dict[tuple, dict] = {}
    for hit in exec_results.get("chunks", []) or []:
        key = (hit.get("doc_id"), hit.get("chunk_id"))
        if key in seen:
            continue
        doc_id = hit.get("doc_id")
        seen[key] = {
            # Assigned once by ragcore_pipeline._assign_citation_indices,
            # BEFORE this function's own dedup/sort below -- that's what
            # makes an inline [N] citation in the answer text (see
            # _SYNTHESIZER_PROMPT's CITATIONS section) resolve to the
            # right entry here: same list, same ordering, one shared index.
            "citation_index": hit.get("_citation_index"),
            "doc_id": doc_id,
            "chunk_id": hit.get("chunk_id"),
            "title": hit.get("title") or hit.get("subtitle"),
            "doc_title": hit.get("doc_title"),
            # The exact place in the source (document, paragraph, page), built in code -- None on the original tables.
            "citation": hit.get("citation"),
            # Which corpus this hit came from (ragcore / standards / envaudit /
            # ragcore_manuals / a working-group key) -- the UI colour-codes
            # sources by it. Set on hits by ragcore_pipeline (_corpus) or
            # search_all_corpora_chunks (source_corpus).
            "corpus": hit.get("_corpus") or hit.get("source_corpus"),
            "country": hit.get("country"),
            "score": round(hit["score"], 4) if isinstance(hit.get("score"), (int, float)) else None,
            "has_key_summary": hit.get("has_key_summary"),
            "diverted_to_full_text": key in diverted,
            # The actual retrieved text (key-summary, or full text if this
            # hit was diverted via get_chunk_content) -- not previously
            # forwarded to the UI at all, so a reader could see a source was
            # cited but never what it actually said. Frontend truncates for
            # display; kept untruncated here so nothing is lost server-side.
            "content": hit.get("content"),
            # First PDF page this chunk's text actually came from. RAGCORE
            # chunks carry this as source_pages (an array, backfilled from
            # the original chunk-extraction JSONL -- see WGTA_pipeline/
            # RAGCORE_metadata_rl_pipeline/backfill_source_pages.py); STANDARDS
            # chunks carry it directly as page_start (a plain int column on
            # standards_chunks). Checking both means the doc viewer opens at
            # the right page for either corpus's hits, falling back to page
            # 1 only when genuinely neither is available.
            "page": (hit.get("source_pages") or [None])[0] or hit.get("page_start"),
            # Whether this doc_id has a real MinIO source PDF resolved --
            # tries all four resolvers (doc_ids never collide across these
            # corpora, so exactly one of these calls can ever return true
            # for a given doc_id). working_groups_doc_resolver covers the 7
            # newer groups (GROUPA/GROUPB/GROUPC/GROUPD/GROUPE/GROUPF/GROUPG) -- it
            # was already used by the PDF-download endpoint below but was
            # missing here, so those groups' sources never got the
            # clickable open-document link even when a PDF did resolve.
            # The UI only renders the source as a clickable open-document
            # link when this is true, degrading gracefully to plain text
            # for any document neither resolver could match, rather than
            # showing a broken link.
            "has_source_pdf": bool(doc_id) and (
                ragcore_doc_resolver.has_pdf(doc_id) or standards_doc_resolver.has_pdf(doc_id)
                or envaudit_doc_resolver.has_pdf(doc_id) or working_groups_doc_resolver.has_pdf(doc_id)
                or ragcore_manuals_doc_resolver.has_pdf(doc_id)
            ),
        }
    # Highest similarity first -- same ordering the synthesizer itself saw.
    return sorted(seen.values(), key=lambda s: -(s["score"] or 0))


def _bag_usage_to_dict(bu) -> dict:
    return {
        "prompt_tokens": bu.prompt_tokens,
        "completion_tokens": bu.completion_tokens,
        "total_tokens": bu.total_tokens,
        "elapsed_seconds": round(bu.elapsed_seconds, 3),
        "context_pct": round(bu.total_tokens / Token_tracker.MODEL_CONTEXT_TOKENS * 100, 1),
    }


def _stage_steps(usage) -> dict:
    """The token panel's rows, one per pipeline stage (understand, execute, synthesize, verify, other). A stage's tokens are every
    call made while it ran -- its own agent and the single-shot checks it runs -- so its tokens and seconds describe the same work;
    the calls behind the tokens are listed in `calls`, and `share_pct` is the stage's share of the whole answer's tokens."""
    steps = {}
    if usage is None:
        return steps
    total = max(1, usage.total_tokens)
    for stage in ("understand", "execute", "synthesize", "verify", "other"):
        su = usage.stages.get(stage)
        seconds = usage.bags[stage].elapsed_seconds if stage in usage.bags else 0.0
        if su is None and not seconds:
            continue
        su = su or Token_tracker.StageUsage(stage=stage)
        steps[stage] = {
            "prompt_tokens": su.prompt_tokens,
            "completion_tokens": su.completion_tokens,
            "total_tokens": su.total_tokens,
            "elapsed_seconds": round(seconds, 3),
            "share_pct": round(su.total_tokens / total * 100, 1),
            "context_pct": round(su.total_tokens / Token_tracker.MODEL_CONTEXT_TOKENS * 100, 1),
            "calls": [{"label": k, "total_tokens": v} for k, v in sorted(su.labels.items(), key=lambda kv: -kv[1])],
        }
    return steps


def _load_conversation_history(session_id: int | None, max_messages: int = 16) -> list[dict]:
    """
    Prior turns of THIS chat session ONLY, oldest first, as the {"role",
    "content"} shape ragcore_agents._format_conversation_history expects --
    built straight from chat_db's persisted chat_messages, scoped strictly
    by session_id (a different session_id, or None for a brand-new chat,
    never sees these rows). One chat = one self-contained conversation;
    a "New chat" never inherits a previous one's history -- app.js resets
    currentSessionId to null on New Chat, which lands here as session_id=
    None and returns [] before any DB lookup even happens.
    """
    if not session_id:
        return []
    rows = [r for r in chat_db.get_session_messages(session_id) if not _is_failed_turn(r)]
    trimmed = rows[-max_messages:] if len(rows) > max_messages else rows
    return [{"role": r["role"], "content": r["content"]} for r in trimmed]


def _is_failed_turn(row: dict) -> bool:
    """A saved assistant message that records a failure ("Error: ..."), not a reply. Kept in the chat for the user to see,
    but never fed back to the pipeline as something the assistant said."""
    return row.get("role") == "assistant" and (row.get("meta") or {}).get("ok") is False


def _last_referenced_docs(session_id: int | None, max_docs: int = 8) -> list[dict]:
    """
    Real doc_id/doc_title pairs actually cited in the MOST RECENT assistant
    turn of this session -- pulled from chat_messages.meta.sources, which
    was already being saved on every assistant message (see save_message's
    payload argument) but never read back. Exists to resolve a follow-up
    like "summarize the report mentioned above"/"that document" without
    relying purely on the LLM re-reading conversation_history's plain text
    and guessing -- confirmed live as a real gap: RAGCORE citations in the
    answer text itself only ever show country/sai_name/doc_type, never
    doc_id, and a document's own TITLE can be shared by more than one real
    document (e.g. the same EUROSAI cooperative-audit title published
    separately by Poland and Finland), so text alone is not always enough
    to re-resolve which specific document a vague follow-up means. This
    hands the executor the literal, structured answer instead.
    """
    if not session_id:
        return []
    rows = chat_db.get_session_messages(session_id)
    for r in reversed(rows):
        if r["role"] != "assistant" or _is_failed_turn(r):
            continue
        meta = r.get("meta") or {}
        sources = meta.get("sources") or []
        seen: set[str] = set()
        out = []
        for s in sources:
            doc_id = s.get("doc_id")
            if not doc_id or doc_id in seen:
                continue
            seen.add(doc_id)
            out.append({
                "doc_id": doc_id, "doc_title": s.get("doc_title"), "country": s.get("country"),
            })
            if len(out) >= max_docs:
                break
        return out
    return []


def _run_query(
    user_query: str, conversation_history: list[dict] | None = None, session_id: int | None = None,
    user_id: int | None = None, on_event=None,
) -> dict:
    """Blocking: runs the full pipeline and shapes a JSON-friendly result.
    Mirrors ragcore_pipeline.handle()'s logic but returns data instead of
    printing it.

    session_id is passed straight through to ragcore_pipeline.run_pipeline so
    every turn of one chat_db conversation lands under the same Phoenix
    session.id -- see run_pipeline's docstring.

    user_id (added for live ingestion): the authenticated user, from
    request.state.user via api_chat -- NEVER from the request body. Passed
    through so run_pipeline can register that user's live-uploaded
    document(s) as searchable this turn, if any are ready. See
    ragcore_pipeline.run_pipeline's docstring and the live-ingestion plan's
    SECURITY section.

    on_event (optional, added for live progress streaming): forwarded
    straight to ragcore_pipeline.run_pipeline -- see its own docstring. None
    (the default) keeps this function's behavior identical to before for
    the plain /api/chat caller; api_chat_stream is the only caller that
    passes one."""
    with _query_counter_lock:
        _query_counter["n"] += 1
        qnum = _query_counter["n"]

    Token_tracker.new_query(qnum, user_query)
    t0 = time.time()
    try:
        last_referenced_docs = _last_referenced_docs(session_id)
        result, exec_results = ragcore_pipeline.run_pipeline(
            user_query, conversation_history=conversation_history, session_id=session_id,
            last_referenced_docs=last_referenced_docs, user_id=user_id, on_event=on_event,
        )
    except Exception as exc:
        Token_tracker.finalize_query()
        return {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    elapsed = time.time() - t0
    usage = Token_tracker.finalize_query()

    # A turn that failed at a named stage is an error, not an answer: it goes out through the same ok=False path as any
    # other failure so the client shows it as one, and it is never mistaken for a reply (see _load_conversation_history).
    if result.get("_outcome") == "failed":
        return {
            "ok": False,
            "error": result.get("answer") or "The request could not be completed.",
            "outcome": "failed",
            "failed_stage": result.get("_failed_stage"),
            "failure_reason": result.get("_failure_reason"),
            "retryable": bool(result.get("_retryable")),
            "ledger": result.get("_ledger") or [],
            "query_num": qnum,
            "elapsed_seconds": round(elapsed, 3),
        }

    tool_calls = []
    for call in result.get("_tool_calls", []):
        ok = (call.get("result") or {}).get("success")
        tool_calls.append({
            "tool": call.get("tool"),
            "success": bool(ok),
            "arguments": _clean_dict(call.get("arguments")),
        })

    # Token panel rows: see _stage_steps.
    steps = _stage_steps(usage)

    token_summary = {
        "context_window": Token_tracker.MODEL_CONTEXT_TOKENS,
        "steps": steps,
        "total_prompt_tokens": usage.total_prompt if usage else 0,
        "total_completion_tokens": usage.total_completion if usage else 0,
        "total_tokens": usage.total_tokens if usage else 0,
        "total_elapsed_seconds": round(usage.total_elapsed_seconds, 3) if usage else round(elapsed, 3),
    }

    return {
        "ok": True,
        "query_num": qnum,
        "answer": result.get("answer", ""),
        # How the turn went, derived from the turn ledger: "answered" | "answered_with_gaps" (something was done without
        # and the answer says so; `ledger` lists what) -- a failed turn never reaches here, see above.
        "outcome": result.get("_outcome") or "answered",
        "ledger": result.get("_ledger") or [],
        "guardrail": result.get("_guardrail"),  # None | "out_of_scope" | "needs_clarification"
        # True when ragcore_pipeline._citation_diversity_gap caught the first
        # synthesis pass underusing the retrieved evidence and a second,
        # targeted revision pass fixed it -- see that function's docstring.
        "completeness_revised": bool(result.get("_completeness_revised")),
        # True when ragcore_pipeline._revise_output_leak fixed an
        # incomplete/placeholder gap or leaked HTML/markup that
        # detect_output_leak_llm caught in the answer -- see that
        # function's docstring.
        "output_leak_revised": bool(result.get("_output_leak_revised")),
        # True when ragcore_pipeline._voice_problems found internal wording or a gap-first opening and
        # _revise_voice rewrote the answer.
        "voice_revised": bool(result.get("_voice_revised")),
        # Numbers gate (ragcore_pipeline, answer_numbers.py): True when figures the sources don't state were fixed by
        # _revise_numbers; numbers_unsupported lists any that remain (figure, its sentence, the sources it cites).
        "numbers_revised": bool(result.get("_numbers_revised")),
        "numbers_unsupported": result.get("_numbers_unsupported") or [],
        # Suggested next questions (the UI shows them as clickable chips under the answer).
        "followups": result.get("_followups") or [],
        "query_type": result.get("_query_type_hint"),
        "understanding": _clean_dict(result.get("_understood")),
        "generated_queries": (result.get("_iterated") or {}).get("generated_queries") or [],
        "norm_filters": _clean_dict(result.get("_norm_filters")),
        "tool_calls": tool_calls,
        "sources": _build_sources(exec_results, tool_calls),
        "evidence_summary": {
            "chunks": len(exec_results.get("chunks", [])),
            "assets": len(exec_results.get("assets", [])),
            "document_count": exec_results.get("document_count"),
            "document_counts": exec_results.get("document_counts") or [],
            "calculations": len(exec_results.get("calculation_results", [])),
            "errors": len(exec_results.get("tool_errors", [])),
        },
        "retrieval_mode": config.RAGCORE_RETRIEVAL_MODE,
        "token_summary": token_summary,
        "elapsed_seconds": round(elapsed, 3),
    }


def _spa_index() -> FileResponse:
    """The React app's shell page. Never cached, so a new build is picked up
    immediately; its hashed /assets/* files can be cached freely."""
    return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})


async def index(request: Request):
    return _spa_index()


async def login_page(request: Request):
    # Already logged in (valid cookie) -- no reason to show the login form
    # again, straight to the app. AuthMiddleware already lets this path
    # through unauthenticated, so this is the ONE place that has to check
    # the cookie itself rather than relying on request.state.user.
    token = request.cookies.get(auth.SESSION_COOKIE_NAME)
    user = await run_in_threadpool(auth.resolve_session_token, token) if token else None
    if user:
        return RedirectResponse("/", status_code=302)
    return _spa_index()


async def api_login(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    if not username or not password:
        return JSONResponse({"ok": False, "error": "Username and password are required"}, status_code=400)

    user = await run_in_threadpool(auth.verify_login, username, password)
    if not user:
        # Same message for "no such user" and "wrong password" -- see
        # auth.verify_login's docstring on why those two cases are
        # deliberately indistinguishable from the outside.
        return JSONResponse({"ok": False, "error": "Invalid username or password"}, status_code=401)

    token = await run_in_threadpool(auth.create_session_token, user["id"])
    if not token:
        return JSONResponse({"ok": False, "error": "Could not start a session (auth store unreachable)"}, status_code=503)

    resp = JSONResponse({"ok": True, "user": {"username": user["username"], "role": user["role"]}})
    resp.set_cookie(
        auth.SESSION_COOKIE_NAME, token,
        httponly=True, samesite="lax", max_age=auth.SESSION_TTL_DAYS * 86400,
        # secure=True would also block the cookie over plain http, which is
        # how this is reached today (behind an internal IP, no TLS
        # terminated in front of it yet) -- flip this on once it is.
        secure=False, path="/",
    )
    return resp


async def signup_page(request: Request):
    token = request.cookies.get(auth.SESSION_COOKIE_NAME)
    user = await run_in_threadpool(auth.resolve_session_token, token) if token else None
    if user:
        return RedirectResponse("/", status_code=302)
    return _spa_index()


async def api_signup(request: Request):
    """Self-service account creation -- always role='user' (an account
    created through this public form can never grant itself admin; the
    only way to get an admin account is the ADMIN_USERNAME/ADMIN_PASSWORD
    seed, or an existing admin promoting one via /api/admin/users)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    username = (body.get("username") or "").strip()
    password = body.get("password") or ""

    error = await run_in_threadpool(auth.validate_new_credentials, username, password)
    if error:
        return JSONResponse({"ok": False, "error": error}, status_code=400)

    if await run_in_threadpool(auth.username_exists, username):
        return JSONResponse({"ok": False, "error": "That username is already taken."}, status_code=409)

    user_id = await run_in_threadpool(auth.create_user, username, password, "user")
    if not user_id:
        return JSONResponse({"ok": False, "error": "Could not create the account. Try again."}, status_code=503)

    token = await run_in_threadpool(auth.create_session_token, user_id)
    resp = JSONResponse({"ok": True, "user": {"username": username, "role": "user"}})
    if token:
        # Sign the new account straight in, same cookie shape as api_login
        # -- no reason to make someone log in a second time immediately
        # after they just created the account.
        resp.set_cookie(
            auth.SESSION_COOKIE_NAME, token,
            httponly=True, samesite="lax", max_age=auth.SESSION_TTL_DAYS * 86400,
            secure=False, path="/",
        )
    return resp


async def api_logout(request: Request):
    token = request.cookies.get(auth.SESSION_COOKIE_NAME)
    if token:
        await run_in_threadpool(auth.revoke_session_token, token)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.SESSION_COOKIE_NAME, path="/")
    return resp


async def api_me(request: Request):
    user = request.state.user
    return JSONResponse({"ok": True, "user": {"id": user["id"], "username": user["username"], "role": user["role"]}})


async def admin_page(request: Request):
    # AuthMiddleware already enforces role == "admin" for the /api/admin/*
    # calls this page makes, but the PAGE route itself isn't under that
    # prefix -- check role here too so a non-admin hitting /admin directly
    # gets bounced to the ordinary app instead of an empty/broken panel
    # that just 403s on every fetch. The page itself is the React app's
    # /admin route (frontend/src/pages/AdminPage.tsx).
    if request.state.user["role"] != "admin":
        return RedirectResponse("/", status_code=302)
    return _spa_index()


async def _bootstrap_chat_turn(request: Request, body: dict):
    """Shared by api_chat and api_chat_stream: validates the message, resolves/
    creates the session, loads history, and saves the user's own turn -- every
    step that has to happen BEFORE the pipeline runs, regardless of whether
    the response that follows is a single JSON blob or an SSE stream.

    Returns (message, session_id, conversation_history, user) on success, or
    a JSONResponse to return immediately on validation failure."""
    message = (body.get("message") or "").strip()
    if not message:
        return JSONResponse({"ok": False, "error": "Empty message"}, status_code=400)

    user = request.state.user
    session_id = body.get("session_id")
    if session_id:
        # A session_id the client sent but that doesn't belong to this
        # user (someone else's chat, or a stale id) is never trusted --
        # treated exactly like no session_id at all, so it can only ever
        # start a fresh chat, never read or append to another user's.
        owner = await run_in_threadpool(chat_db.get_session_owner, session_id)
        if owner is not None and owner != user["id"]:
            session_id = None
    # Load prior turns of THIS session BEFORE creating it (a genuinely new
    # session has none yet) and BEFORE saving the current message (so
    # history reflects only what came before it, not itself).
    conversation_history = await run_in_threadpool(_load_conversation_history, session_id)

    # No session yet (first message of a new chat) -- create one now, titled
    # from the message itself, before the pipeline even runs. If chat_db is
    # unreachable this just comes back None and the query still runs
    # untouched -- see chat_db's module docstring on that guarantee.
    if not session_id:
        session_id = await run_in_threadpool(chat_db.create_session, message[:80], user["id"])

    # user_message_id lets the frontend edit this exact turn later (see
    # api_delete_messages_from) -- truncating the session back to it before
    # resending the corrected text, rather than leaving the wrong turn
    # sitting in history alongside the correction.
    user_message_id = None
    if session_id:
        user_message_id = await run_in_threadpool(chat_db.save_message, session_id, "user", message)

    return message, session_id, conversation_history, user, user_message_id


async def api_chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    bootstrapped = await _bootstrap_chat_turn(request, body)
    if isinstance(bootstrapped, JSONResponse):
        return bootstrapped
    message, session_id, conversation_history, user, user_message_id = bootstrapped

    def run_and_save():
        # Runs the pipeline AND saves its answer in the same threadpool job,
        # not as two separate awaited steps -- if the client disconnects
        # mid-request, the coroutine awaiting run_in_threadpool can be torn
        # down by asyncio before it ever resumes to a later "await" line,
        # but a job already handed to the threadpool executor keeps running
        # to completion regardless of what happens to the coroutine that
        # submitted it. Saving from inside that same job means the answer
        # is written to chat_db whenever the pipeline actually finishes,
        # never silently dropped just because nobody stayed to watch it.
        payload = _run_query(message, conversation_history, session_id, user["id"])
        if session_id:
            assistant_text = payload.get("answer") if payload.get("ok") else f"Error: {payload.get('error')}"
            chat_db.save_message(session_id, "assistant", assistant_text or "", payload)
        return payload

    payload = await run_in_threadpool(run_and_save)
    status = 200 if payload.get("ok") else 500

    payload["session_id"] = session_id
    payload["user_message_id"] = user_message_id
    return JSONResponse(payload, status_code=status)


async def api_chat_stream(request: Request):
    """Same pipeline as api_chat, but pushed to the browser as Server-Sent
    Events as it actually happens instead of one JSON blob at the end --
    live progress ("Understanding your question" / a tool call succeeding /
    "Writing the answer"), the Claude-Code-style trace the frontend renders
    (see static/app.js's submitQuery). The last event, "done", carries the
    exact same payload shape api_chat's single JSON response always has --
    the frontend renders that identically either way.

    Runs _run_query in a plain background thread (not run_in_threadpool,
    which is Starlette's own shared executor for one-shot request handling)
    because this needs to keep pulling events off a queue WHILE that thread
    is still running, not just await its final result."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    bootstrapped = await _bootstrap_chat_turn(request, body)
    if isinstance(bootstrapped, JSONResponse):
        return bootstrapped
    message, session_id, conversation_history, user, user_message_id = bootstrapped

    async def event_stream():
        event_queue: queue.Queue = queue.Queue()
        DONE = object()  # sentinel distinct from any real event dict

        def worker():
            try:
                payload = _run_query(message, conversation_history, session_id, user["id"], on_event=event_queue.put)
            except Exception as exc:  # pipeline bugs must still reach the client, not hang it forever
                payload = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
            # Saved HERE, from this plain daemon thread, not from
            # event_stream() after its drain loop below -- this thread is
            # not tied to the request/response lifecycle at all, so it runs
            # to completion (and now always saves) even if the browser has
            # since disconnected (switched chats, closed the tab, hit Stop).
            # Saving only after the drain loop meant a disconnect tore the
            # async generator down via GeneratorExit before it ever reached
            # that line -- the pipeline still spent real tokens computing
            # an answer that then silently vanished, never written to
            # chat_db and never visible again even if the user came back to
            # this chat later. This is the actual fix for that gap.
            if session_id:
                assistant_text = payload.get("answer") if payload.get("ok") else f"Error: {payload.get('error')}"
                chat_db.save_message(session_id, "assistant", assistant_text or "", payload)
            event_queue.put((DONE, payload))

        threading.Thread(target=worker, daemon=True).start()

        yield f"event: session\ndata: {json.dumps({'session_id': session_id, 'user_message_id': user_message_id})}\n\n"

        final_payload = None
        while final_payload is None:
            try:
                item = event_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            if isinstance(item, tuple) and item[0] is DONE:
                final_payload = item[1]
                break
            yield f"data: {json.dumps(item)}\n\n"

        # (worker() above already saved the assistant turn -- see its own
        # comment for why that, not here, is the one place this can't be
        # skipped by a disconnect.)
        final_payload["session_id"] = session_id
        # SSE has no separate status-code channel (the response itself is
        # always 200) -- the frontend reads final_payload.ok to tell success
        # from failure, same field api_chat's JSON response already used.
        yield f"event: done\ndata: {json.dumps(final_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def api_health(request: Request):
    return JSONResponse({
        "ok": True,
        "retrieval_mode": config.RAGCORE_RETRIEVAL_MODE,
        "llm_model": config.LLM_MODEL,
    })


# Home-screen corpus counters. Document counts change only on ingestion, so a
# short in-process cache keeps every page load from hitting four tables.
_CORPUS_STATS_TTL = 600
_corpus_stats_cache: tuple[float, dict] | None = None


def _corpus_stats() -> dict:
    global _corpus_stats_cache
    if _corpus_stats_cache and time.time() - _corpus_stats_cache[0] < _CORPUS_STATS_TTL:
        return _corpus_stats_cache[1]
    from ragcore.db import ragcore_db_client
    from ragcore.db import standards_db_client
    from ragcore.db import envaudit_db_client
    from ragcore.db import ragcore_manuals_db_client
    counters = {
        "ragcore": ragcore_db_client.get_document_count,
        "standards": standards_db_client.get_standards_document_count,
        "envaudit": envaudit_db_client.get_envaudit_document_count,
        "ragcore_manuals": ragcore_manuals_db_client.get_ragcore_manuals_document_count,
    }
    stats = {}
    for corpus, count in counters.items():
        try:
            r = count()
            stats[corpus] = {"documents": r.get("unique_document_count"), "countries": r.get("unique_country_count")}
        except Exception as e:  # one corpus being down shouldn't blank the others
            print(f"[corpus-stats] {corpus}: {e}", file=sys.stderr)
    if len(stats) == len(counters):
        _corpus_stats_cache = (time.time(), stats)
    return stats


async def api_corpus_stats(request: Request):
    return JSONResponse({"ok": True, "corpora": await run_in_threadpool(_corpus_stats)})


async def api_get_mode(request: Request):
    return JSONResponse({"ok": True, "mode": config.RAGCORE_RETRIEVAL_MODE, "options": _VALID_RETRIEVAL_MODES})


async def api_set_mode(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    mode = (body.get("mode") or "").strip().lower()
    if mode not in _VALID_RETRIEVAL_MODES:
        return JSONResponse(
            {"ok": False, "error": f"mode must be one of {_VALID_RETRIEVAL_MODES}, got '{mode}'"},
            status_code=400,
        )
    _set_retrieval_mode(mode)
    return JSONResponse({"ok": True, "mode": config.RAGCORE_RETRIEVAL_MODE})


class _DateAwareJSONResponse(JSONResponse):
    """Starlette's JSONResponse doesn't take a `default=` kwarg -- datetimes
    from psycopg2 (created_at/updated_at) aren't JSON-serializable by
    default, so this subclass routes through json.dumps(default=str)."""
    def render(self, content) -> bytes:
        import json
        return json.dumps(content, default=str, ensure_ascii=False).encode("utf-8")


def _fetch_document_pdf(doc_id: str) -> tuple[bytes, str] | None:
    """
    Fetches doc_id's source PDF bytes SERVER-SIDE from MinIO and returns
    (bytes, filename), or None if it can't be resolved / MinIO is
    unreachable.

    Deliberately NOT a redirect to a presigned MinIO URL anymore (the
    earlier approach) -- confirmed live that the presigned-URL mechanism
    itself works fine (server-side fetch of a real generated presigned URL
    returned a real 611KB PDF, 200 OK), yet the click-to-view still failed
    for real use. The presigned URL points the BROWSER directly at MinIO's
    raw internal address (config.RAGCORE_MINIO_ENDPOINT, a private-network
    IP) -- reachable from wherever this webapp process itself runs, but not
    necessarily from wherever a user's browser is (a very ordinary split:
    the webapp host is reachable, its backing MinIO isn't, by design).
    Streaming the bytes through this server instead means the browser only
    ever talks to the webapp's own host -- the same host it already
    reached to load the page -- never to MinIO directly.
    """
    from ragcore.pipeline import ragcore_tools

    key = ragcore_doc_resolver.get_pdf_key(doc_id)
    bucket = config.RAGCORE_MINIO_BUCKET
    if not key:
        # Not a RAGCORE doc_id -- try the STANDARDS resolver/bucket instead
        # (doc_ids never collide across the three corpora, so this is a
        # clean either/or/or, never a wrong-corpus false match).
        key = standards_doc_resolver.get_pdf_key(doc_id)
        bucket = config.RAGCORE_MINIO_ISSAI_BUCKET
    if not key:
        # Not STANDARDS either -- try ENVAUDIT (same bucket as RAGCORE, its PDFs
        # just live under a pdfs/ENVAUDIT/ prefix instead of pdfs/<Country>/).
        key = envaudit_doc_resolver.get_pdf_key(doc_id)
        bucket = config.RAGCORE_MINIO_BUCKET
    if not key:
        # Not ENVAUDIT either -- try the 7 working groups (GROUPA/GROUPB/GROUPC/
        # GROUPD/GROUPE/GROUPF/GROUPG), same bucket as RAGCORE, pdfs/<GROUP>/
        # prefix per group (see working_groups_doc_resolver.py).
        key = working_groups_doc_resolver.get_pdf_key(doc_id)
        bucket = config.RAGCORE_MINIO_BUCKET
    if not key:
        # Not a working group either -- try RAGCORE_manuals (same bucket,
        # pdfs/RAGCORE_manuals/ prefix -- see ragcore_manuals_doc_resolver.py).
        key = ragcore_manuals_doc_resolver.get_pdf_key(doc_id)
        bucket = config.RAGCORE_MINIO_BUCKET
    if not key:
        return None
    data = ragcore_tools.download_minio_file(key, bucket=bucket)
    if not data:
        return None
    filename = key.rsplit("/", 1)[-1] or f"{doc_id}.pdf"
    return data, filename


async def api_get_document(request: Request):
    """GET /api/document/{doc_id} -- streams that document's source PDF
    directly from this server (see _fetch_document_pdf's docstring for why
    this isn't a redirect to MinIO). 404 if no PDF could be resolved or
    fetched for this doc_id."""
    from starlette.responses import Response

    doc_id = request.path_params["doc_id"]
    fetched = await run_in_threadpool(_fetch_document_pdf, doc_id)
    if not fetched:
        return JSONResponse({"ok": False, "error": f"No source PDF found for doc_id '{doc_id}'"}, status_code=404)
    data, filename = fetched
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


async def api_list_sessions(request: Request):
    # Own sessions only, always -- even for an admin. An admin sees every
    # user's sessions through the separate /api/admin/sessions view instead
    # (a deliberately distinct page, not a toggle here), so this endpoint's
    # meaning never depends on who's asking.
    user = request.state.user
    sessions = await run_in_threadpool(chat_db.list_sessions, 100, user["id"])
    return _DateAwareJSONResponse({"ok": True, "sessions": sessions})


async def _check_session_access(request: Request, session_id: int) -> JSONResponse | None:
    """None means access is allowed; otherwise the 403/404 response to
    return as-is. Shared by api_get_session/api_delete_session so both
    enforce the exact same rule: your own session, or any session if
    you're an admin."""
    user = request.state.user
    if user["role"] == "admin":
        return None
    owner = await run_in_threadpool(chat_db.get_session_owner, session_id)
    if owner is None or owner != user["id"]:
        return JSONResponse({"ok": False, "error": "Not found"}, status_code=404)
    return None


async def api_get_session(request: Request):
    session_id = request.path_params["session_id"]
    denied = await _check_session_access(request, session_id)
    if denied:
        return denied
    messages = await run_in_threadpool(chat_db.get_session_messages, session_id)
    return _DateAwareJSONResponse({"ok": True, "messages": messages})


async def api_delete_session(request: Request):
    session_id = request.path_params["session_id"]
    denied = await _check_session_access(request, session_id)
    if denied:
        return denied
    ok = await run_in_threadpool(chat_db.delete_session, session_id)
    return JSONResponse({"ok": ok})


async def api_delete_messages_from(request: Request):
    """DELETE /api/sessions/{session_id}/messages/{message_id} -- backs the
    webapp's edit-message feature: deletes that message and everything
    after it in the session (see chat_db.delete_messages_from), so an
    edited question can be resent as a clean new turn instead of leaving
    the wrong original sitting in history next to its correction."""
    session_id = request.path_params["session_id"]
    message_id = request.path_params["message_id"]
    denied = await _check_session_access(request, session_id)
    if denied:
        return denied
    ok = await run_in_threadpool(chat_db.delete_messages_from, session_id, message_id)
    return JSONResponse({"ok": ok})


async def api_admin_sessions(request: Request):
    """Admin-only (enforced by AuthMiddleware on the /api/admin/ prefix):
    every user's sessions, with the owning username attached."""
    sessions = await run_in_threadpool(chat_db.list_all_sessions_with_owner)
    return _DateAwareJSONResponse({"ok": True, "sessions": sessions})


async def api_admin_users(request: Request):
    users = await run_in_threadpool(auth.list_users)
    return _DateAwareJSONResponse({"ok": True, "users": users})


async def api_admin_create_user(request: Request):
    """Admin-provisioned account, role chosen explicitly (unlike public
    signup, which is always 'user') -- lets an admin hand out admin access
    itself without ever touching the DB directly."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    role = body.get("role") or "user"
    if role not in ("admin", "user"):
        return JSONResponse({"ok": False, "error": "role must be 'admin' or 'user'"}, status_code=400)

    error = await run_in_threadpool(auth.validate_new_credentials, username, password)
    if error:
        return JSONResponse({"ok": False, "error": error}, status_code=400)
    if await run_in_threadpool(auth.username_exists, username):
        return JSONResponse({"ok": False, "error": "That username is already taken."}, status_code=409)

    user_id = await run_in_threadpool(auth.create_user, username, password, role)
    if not user_id:
        return JSONResponse({"ok": False, "error": "Could not create the account."}, status_code=503)
    return JSONResponse({"ok": True, "user": {"id": user_id, "username": username, "role": role}})


async def api_admin_update_user(request: Request):
    user_id = request.path_params["user_id"]
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)
    role = body.get("role")
    if role not in ("admin", "user"):
        return JSONResponse({"ok": False, "error": "role must be 'admin' or 'user'"}, status_code=400)
    if user_id == request.state.user["id"] and role != "admin":
        # An admin demoting THEMSELVES could lock every admin out at once
        # if they're the only one -- rather than tracking "am I the last
        # admin" against a live table, just never allow self-demotion; a
        # second admin can always demote the first one instead.
        return JSONResponse({"ok": False, "error": "You can't change your own role."}, status_code=400)
    ok = await run_in_threadpool(auth.set_role, user_id, role)
    return JSONResponse({"ok": ok})


async def api_admin_delete_user(request: Request):
    user_id = request.path_params["user_id"]
    if user_id == request.state.user["id"]:
        return JSONResponse({"ok": False, "error": "You can't delete your own account."}, status_code=400)
    ok = await run_in_threadpool(auth.delete_user, user_id)
    return JSONResponse({"ok": ok})


routes = [
    Route("/", index),
    Route("/login", login_page),
    Route("/signup", signup_page),
    Route("/api/login", api_login, methods=["POST"]),
    Route("/api/signup", api_signup, methods=["POST"]),
    Route("/api/logout", api_logout, methods=["POST"]),
    Route("/api/me", api_me, methods=["GET"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/corpus-stats", api_corpus_stats, methods=["GET"]),
    Route("/api/mode", api_get_mode, methods=["GET"]),
    Route("/api/mode", api_set_mode, methods=["POST"]),
    Route("/api/document/{doc_id}", api_get_document, methods=["GET"]),
    # ── Live ingestion (uploaded FRS documents) — handlers in live_routes.py ──
    Route("/api/live/upload", live_routes.api_live_upload, methods=["POST"]),
    Route("/api/live/documents", live_routes.api_live_documents, methods=["GET"]),
    Route("/api/live/{doc_id}/status", live_routes.api_live_status, methods=["GET"]),
    Route("/api/live/{doc_id}/page/{page:int}.webp", live_routes.api_live_page_image, methods=["GET"]),
    Route("/api/live/{doc_id}/page/{page:int}/text", live_routes.api_live_page_text, methods=["GET"]),
    Route("/api/live/{doc_id}/requirements", live_routes.api_live_requirements, methods=["GET"]),
    Route("/api/live/{doc_id}/adm", live_routes.api_live_adm, methods=["GET"]),
    Route("/api/live/{doc_id}/adm/generate", live_routes.api_live_generate_adm, methods=["POST"]),
    Route("/api/live/{doc_id}/summary", live_routes.api_live_summary, methods=["GET"]),
    Route("/api/live/{doc_id}/trace", live_routes.api_live_trace, methods=["GET"]),
    Route("/api/live/{doc_id}/adm.xlsx", live_routes.api_live_adm_export_xlsx, methods=["GET"]),
    Route("/api/live/{doc_id}/adm.docx", live_routes.api_live_adm_export_docx, methods=["GET"]),
    Route("/api/live/{doc_id}/requirement-diff", live_routes.api_live_requirement_diff, methods=["GET"]),
    Route("/api/live/{doc_id}/interfaces", live_routes.api_live_interfaces, methods=["GET"]),
    Route("/api/live/{doc_id}/adm/audit", live_routes.api_live_adm_audit, methods=["GET"]),
    Route("/api/live/{doc_id}/adm/rows/{row_id:int}", live_routes.api_live_adm_row_update, methods=["PATCH"]),
    Route("/api/live/{doc_id}/adm/test-cases/{test_id:int}", live_routes.api_live_test_case_update, methods=["PATCH"]),
    Route("/api/live/{doc_id}", live_routes.api_live_delete, methods=["DELETE"]),
    Route("/api/sessions", api_list_sessions, methods=["GET"]),
    Route("/api/sessions/{session_id:int}", api_get_session, methods=["GET"]),
    Route("/api/sessions/{session_id:int}", api_delete_session, methods=["DELETE"]),
    Route("/api/sessions/{session_id:int}/messages/{message_id:int}", api_delete_messages_from, methods=["DELETE"]),
    Route("/admin", admin_page),
    Route("/api/admin/sessions", api_admin_sessions, methods=["GET"]),
    Route("/api/admin/sessions/{session_id:int}", api_get_session, methods=["GET"]),
    Route("/api/admin/users", api_admin_users, methods=["GET"]),
    Route("/api/admin/users", api_admin_create_user, methods=["POST"]),
    Route("/api/admin/users/{user_id:int}", api_admin_update_user, methods=["PATCH"]),
    Route("/api/admin/users/{user_id:int}", api_admin_delete_user, methods=["DELETE"]),
    Mount("/static", StaticFiles(directory=str(WEBAPP_DIR / "static")), name="static"),
    Mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets"), check_dir=False), name="assets"),
]


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Gates every route except the login page/API and /static/* behind a
    valid session cookie (see auth.py). Runs BEFORE routing (raw ASGI
    dispatch order: middleware wraps the whole app, same as
    _NoCacheStaticMiddleware below), so an unauthenticated request never
    reaches a handler at all -- request.state.user is guaranteed set in
    every route function above that reads it.

    /api/* requests that fail auth get a 401 JSON body (so app.js's fetch()
    calls can detect it and redirect client-side); a plain page request
    (index.html itself) gets a real 302 to /login instead, since a browser
    navigation can't parse a JSON 401 into anything useful.

    /api/admin/* additionally requires role == "admin" -- a logged-in
    ordinary user gets a 403 there, not a redirect (they ARE authenticated,
    just not authorized for that one prefix).
    """
    PUBLIC_PATHS = {"/login", "/api/login", "/signup", "/api/signup"}
    PUBLIC_PREFIXES = ("/static/", "/assets/")

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in self.PUBLIC_PATHS or path.startswith(self.PUBLIC_PREFIXES):
            return await call_next(request)

        token = request.cookies.get(auth.SESSION_COOKIE_NAME)
        user = await run_in_threadpool(auth.resolve_session_token, token) if token else None
        if not user:
            if path.startswith("/api/"):
                return JSONResponse({"ok": False, "error": "Not authenticated"}, status_code=401)
            return RedirectResponse("/login", status_code=302)

        if path.startswith("/api/admin/") and user["role"] != "admin":
            return JSONResponse({"ok": False, "error": "Admin access required"}, status_code=403)

        request.state.user = user
        return await call_next(request)

class _NoCacheStaticMiddleware:
    """
    Forces revalidation (ETag/Last-Modified 304 check) on every /static/
    request instead of letting the browser skip the request entirely via
    RFC 7234 heuristic freshness -- Starlette's StaticFiles sends
    Last-Modified/ETag but no Cache-Control, and browsers then apply their
    own heuristic (often ~10% of the file's age since Last-Modified) and
    serve a stale copy WITHOUT even asking the server. Confirmed as a real,
    live-editing-session risk here: app.js/style.css get edited repeatedly
    while a browser tab stays open, and a heuristic-cached copy would keep
    silently serving old JS (e.g. missing the has_source_pdf click-through)
    indefinitely without a hard refresh. no-cache still allows a fast 304
    when nothing changed -- this isn't disabling caching, just forcing a
    check on every load.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope.get("path", "").startswith("/static/"):
            return await self.app(scope, receive, send)

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"cache-control", b"no-cache"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapper)


middleware = [
    Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
    Middleware(AuthMiddleware),
]

# Secrets the server cannot run without. None has a default in the code; each comes from the environment (or backend/.env).
_REQUIRED_SECRETS = ("RAGCORE_DB_PASSWORD", "RAGCORE_MINIO_ACCESS_KEY", "RAGCORE_MINIO_SECRET_KEY", "CHAT_DB_PASSWORD", "ADMIN_PASSWORD")


@contextlib.asynccontextmanager
async def _lifespan(_app):
    """Refuses to start unless RAGCORE_STRICT_STAGES is on. Several handlers in the pipeline retry a failed model call and rely on
    that flag to end the turn with a named failure after the last attempt; with it off they would quietly continue on a default.
    Also refuses to start when a required secret is missing, naming the variables (never their values)."""
    missing = [n for n in _REQUIRED_SECRETS if not os.getenv(n)]
    if missing:
        raise RuntimeError("missing required environment variables: " + ", ".join(missing))
    if not config.RAGCORE_STRICT_STAGES:
        raise RuntimeError("RAGCORE_STRICT_STAGES must be on: the pipeline relies on it to end a turn visibly when a step keeps failing "
                           "(set RAGCORE_STRICT_STAGES=1 and start again)")
    yield


app = Starlette(routes=routes, middleware=middleware, lifespan=_lifespan)
app.add_middleware(_NoCacheStaticMiddleware)
