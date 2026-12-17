"""
llm_client.py — Wrappers around the vLLM OpenAI-compatible endpoints.

  get_completion()  → parsed JSON dict OR raw string
  get_embedding()   → float list

Both functions retry up to 3 times on timeout/connection errors.
Timeouts are set explicitly to avoid hanging indefinitely.

Token tracking
--------------
Pass `bag="interpret"` (or "router" / "strategize" / "synthesize") to
get_completion() and every successful call automatically records prompt +
completion token counts in token_tracker. This adds zero overhead and
requires no changes to the return type.

Context window management
-------------------------
max_tokens is automatically capped to ensure it never exceeds the model's
remaining context capacity. This prevents "max_tokens must be at least 1"
errors when prompts are too large.
"""
import json
import re
import time
import logging
import requests
from openai import OpenAI
from ragcore.core.config import (
    LLM_BASE_URL, LLM_MODEL, LLM_API_KEY,
    QWEN_BASE_URL, QWEN_MODEL, QWEN_API_KEY,
    VLM_BASE_URL, VLM_MODEL, VLM_API_KEY,
    EMBED_BASE_URL, EMBED_MODEL,
    RERANK_BASE_URL, RERANK_MODEL,
)
from ragcore.core import Token_tracker

logger = logging.getLogger(__name__)

# ── Per-query raw completion store ────────────────────────────────────────────
# Collects (bag, raw_text, elapsed_secs) for every get_completion() call.
# pipeline.py reads this at the end of each query to print the thinking trace.
_raw_completions: list[dict] = []


def clear_raw_completions() -> None:
    """Reset the store at the start of each new query."""
    _raw_completions.clear()


def get_raw_completions() -> list[dict]:
    """Return all raw completions captured since the last clear."""
    return list(_raw_completions)


def extract_thinking(raw: str) -> tuple[str, str]:
    """
    Split <think>...</think> block from the rest of the LLM response.
    Returns (thinking_text, cleaned_response).

    Handles four cases:
    1. Proper <think>...</think> with content after it — extract block, keep rest.
    2. Proper <think>...</think> but nothing after (model answered inside think) —
       rescue "Answer:" content from inside the think block.
    3. Unclosed <think> before "Answer:" or a JSON "{" — extract up to that boundary.
    4. Lone <think> tag with no boundary — strip the tag and return rest as cleaned.
    """
    # Case 1 & 2: properly closed tag
    m = re.search(r"<think>(.*?)</think>", raw, re.DOTALL | re.IGNORECASE)
    if m:
        thinking = m.group(1).strip()
        cleaned  = (raw[: m.start()] + raw[m.end() :]).strip()
        # Case 2: model put "Answer:" inside think block — rescue it
        if not cleaned:
            answer_match = re.search(r"(?:^|\n)\s*(Answer:.*)", thinking, re.DOTALL | re.IGNORECASE)
            if answer_match:
                cleaned = answer_match.group(1).strip()
                thinking = thinking[: answer_match.start()].strip()
            else:
                # No "Answer:" found — return full think content as the response
                cleaned = thinking
                thinking = ""
        return thinking, cleaned

    # Case 3: unclosed <think> — look for "Answer:" or JSON "{" as the boundary
    m_open = re.search(r"<think>(.*?)(?=\n\s*(?:Answer:|{))", raw, re.DOTALL | re.IGNORECASE)
    if m_open:
        thinking = m_open.group(1).strip()
        cleaned  = raw[m_open.end():].strip()
        return thinking, cleaned

    # Case 4: bare <think> tag with no recognisable boundary — just strip the tag
    if re.search(r"<think>", raw, re.IGNORECASE):
        cleaned = re.sub(r"<think>", "", raw, flags=re.IGNORECASE).strip()
        return "", cleaned

    return "", raw

# ── Timeouts (seconds) ────────────────────────────────────────────────────────
LLM_TIMEOUT   = 120   # LLM responses can be slow for long answers
EMBED_TIMEOUT = 120   # Embeddings should be fast

# ── Retry config ──────────────────────────────────────────────────────────────
MAX_RETRIES   = 3
RETRY_DELAY   = 5     # seconds between retries

# ── Context window management ──────────────────────────────────────────────────
# Estimated tokens per character for rough token counting
# (average for English text with typical tokenization)
TOKENS_PER_CHAR = 0.25

# Context window limits for different model families
MODEL_CONTEXT_WINDOWS = {
    "gemma": 131072,       # Gemma 4 (128k context)
    "mistral": 32768,      # Mistral-Small-3.2 default
    "llama": 8192,         # Conservative LLaMA
    "gpt": 4096,           # Conservative GPT-3.5
}

def _estimate_tokens(text: str) -> int:
    """
    Rough estimate of token count from text length.
    Uses character-to-token ratio (approximately 0.25 tokens per character).
    This is a fast approximation; for exact counts, vLLM will report in response.
    """
    return max(1, int(len(text) * TOKENS_PER_CHAR))

def _get_context_window() -> int:
    """
    Infer context window based on model name.
    Falls back to conservative estimate if model unknown.
    """
    model_lower = LLM_MODEL.lower()
    for family, window in MODEL_CONTEXT_WINDOWS.items():
        if family in model_lower:
            return window
    # Conservative default
    return 8192

def _safe_max_tokens(system_prompt: str, user_prompt: str, requested_max: int) -> int:
    """
    Calculate a safe max_tokens value that never exceeds remaining context.
    
    Returns the minimum of:
      1. Requested max_tokens
      2. Remaining context (context_window - prompt_tokens - safety_margin)
    
    Always ensures max_tokens >= 1 to prevent vLLM errors.
    """
    context_window = _get_context_window()
    prompt_estimate = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
    
    # Reserve 10% of context as safety margin (vLLM may count differently)
    safety_margin = int(context_window * 0.1)
    available = context_window - prompt_estimate - safety_margin
    
    # Never return negative or zero
    safe_max = max(1, min(requested_max, available))
    
    if safe_max < requested_max:
        logger.debug(
            "Capping max_tokens: requested=%d, available=%d (context=%d, prompt~%d)",
            requested_max, safe_max, context_window, prompt_estimate
        )
    
    return safe_max

# ── Clients ───────────────────────────────────────────────────────────────────
_llm_client = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    timeout=LLM_TIMEOUT,
)
_emb_client = OpenAI(
    base_url=EMBED_BASE_URL,
    api_key=LLM_API_KEY,   # fixed: was hardcoded "EMPTY" — now uses config
    timeout=EMBED_TIMEOUT,
)

# ── Qwen Client ──────────────────────────────────────────────────────────────
_qwen_client = OpenAI(
    base_url=QWEN_BASE_URL,
    api_key=QWEN_API_KEY,
    timeout=LLM_TIMEOUT,
)


def get_completion(
    system_prompt: str,
    user_prompt:   str,
    temperature:   float = 0.0,
    max_tokens:    int   = 2048,
    bag:           str   = "unknown",   # ← NEW: label for token tracking
) -> dict | str:
    """
    Call the LLM with retry on timeout.
    Returns parsed dict (JSON) or raw string (plain text).

    The `bag` parameter is a short label used only for token tracking:
      "router", "interpret", "strategize", "synthesize"
    It does not affect the LLM call itself.
    
    Note: max_tokens is automatically capped to remaining context capacity
    to prevent vLLM "max_tokens must be at least 1" errors.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    
    # Ensure max_tokens never exceeds remaining context
    safe_max = _safe_max_tokens(system_prompt, user_prompt, max_tokens)

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            _t0 = time.time()
            response = _llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=safe_max,
            )
            _elapsed = round(time.time() - _t0, 2)

            # ── Token tracking ────────────────────────────────────────────────
            usage = response.usage
            if usage:
                Token_tracker.record(
                    bag=bag,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                )
                logger.debug(
                    "[tokens] bag=%-12s  prompt=%d  completion=%d  total=%d",
                    bag, usage.prompt_tokens, usage.completion_tokens,
                    usage.prompt_tokens + usage.completion_tokens,
                )
            # ─────────────────────────────────────────────────────────────────

            raw = response.choices[0].message.content.strip()

            # ── Extract <think> block before any further processing ────────────
            thinking, raw = extract_thinking(raw)

            # ── Store raw completion for thinking trace ────────────────────────
            _raw_completions.append({
                "bag":     bag,
                "raw":     raw,
                "elapsed": _elapsed,
                "thinking": thinking,
            })
            # ─────────────────────────────────────────────────────────────────

            # Strip markdown fences if present
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else raw
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            # Return parsed JSON or raw string
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw

        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s — retrying in %ds",
                    attempt, MAX_RETRIES, exc, RETRY_DELAY,
                )
                time.sleep(RETRY_DELAY)
            else:
                logger.error(
                    "LLM call failed after %d attempts: %s", MAX_RETRIES, exc
                )

    raise last_exc


def get_qwen_completion(
    system_prompt: str,
    user_prompt:   str,
    temperature:   float = 0.0,
    max_tokens:    int   = 2048,
    bag:           str   = "unknown",
) -> dict | str:
    """
    Call the Qwen LLM with retry on timeout.
    Same signature as get_completion() but targets the Qwen endpoint.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]

    safe_max = _safe_max_tokens(system_prompt, user_prompt, max_tokens)

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _qwen_client.chat.completions.create(
                model=QWEN_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=safe_max,
            )

            usage = response.usage
            if usage:
                Token_tracker.record(
                    bag=bag,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                )
                logger.debug(
                    "[tokens] bag=%-12s  prompt=%d  completion=%d  total=%d",
                    bag, usage.prompt_tokens, usage.completion_tokens,
                    usage.prompt_tokens + usage.completion_tokens,
                )

            raw = response.choices[0].message.content.strip()

            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else raw
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw

        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                logger.warning(
                    "Qwen call failed (attempt %d/%d): %s — retrying in %ds",
                    attempt, MAX_RETRIES, exc, RETRY_DELAY,
                )
                time.sleep(RETRY_DELAY)
            else:
                logger.error(
                    "Qwen call failed after %d attempts: %s", MAX_RETRIES, exc
                )

    raise last_exc


def rerank(query: str, documents: list[str], max_doc_chars: int = 1800) -> list[float]:
    """
    Real cross-encoder relevance scoring (BAAI/bge-reranker-large, served at
    RERANK_BASE_URL) -- scores the ACTUAL (query, document) pair jointly,
    unlike cosine similarity between two independently-embedded vectors.
    This is the fix for a real, confirmed-live retrieval-ranking gap plain
    vector search can't solve on its own: many documents in this corpus
    share similar vocabulary describing their own DIFFERENT subject matter
    (e.g. ~20 GUID documents all open with "this GUID may be used to
    conduct Performance and/or Compliance Audits on..." about their own
    different topic), so no single one has a strong cosine-similarity edge
    even when only one of them is actually on-topic. A cross-encoder reads
    query and document TOGETHER and doesn't share that blind spot --
    confirmed live: reranking the real on-topic GUID-5100 passage against a
    clearly off-topic competitor scored 0.98 vs 0.00007, a wide, decisive
    margin cosine similarity alone never produced for the same pair.

    Returns relevance scores in the SAME ORDER as `documents` (the /rerank
    endpoint itself returns results re-sorted by score with an `index`
    back-reference -- this function undoes that sort so callers can zip
    the scores straight back against their own candidate list). Returns an
    empty list (never raises) if RERANK_BASE_URL isn't configured or the
    call fails -- callers should treat that as "no rerank signal available
    this call" and fall back to their existing cosine-based ranking, not
    as a hard failure that should break retrieval.

    max_doc_chars caps each document before sending -- the underlying model
    has a 512-TOKEN combined query+document window (confirmed via its own
    /v1/models response); truncating avoids the model silently cutting off
    an arbitrary tail mid-sentence in a way that changes what it actually
    scores.
    """
    if not RERANK_BASE_URL or not documents:
        return []
    try:
        resp = requests.post(
            f"{RERANK_BASE_URL.rstrip('/')}/rerank",
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": [(d or "")[:max_doc_chars] for d in documents],
            },
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        scores = [0.0] * len(documents)
        for r in results:
            idx = r.get("index")
            if idx is not None and 0 <= idx < len(scores):
                scores[idx] = float(r.get("relevance_score", 0.0))
        return scores
    except Exception as exc:
        logger.warning("rerank() failed -- falling back to cosine-only ranking: %s", exc)
        return []


def get_embedding(text: str) -> list[float]:
    """
    Embed text with retry on timeout.
    Embeddings do not consume LLM tokens — not tracked in token_tracker.
    """
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _emb_client.embeddings.create(
                model=EMBED_MODEL,
                input=text,
            )
            return response.data[0].embedding

        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                logger.warning(
                    "Embedding failed (attempt %d/%d): %s — retrying in %ds",
                    attempt, MAX_RETRIES, exc, RETRY_DELAY,
                )
                time.sleep(RETRY_DELAY)
            else:
                logger.error(
                    "Embedding failed after %d attempts: %s", MAX_RETRIES, exc
                )

    raise last_exc


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed many texts in one request instead of one get_embedding() call per
    text -- the OpenAI-compatible embeddings endpoint already accepts a list
    for `input`, get_embedding() just never exercised that path. Exists for
    live ingestion: a single FRS can produce hundreds of chunks + narrations,
    and hundreds of sequential round-trips (each with its own retry/backoff
    window) would make ingestion unusably slow.

    Returns embeddings in the SAME ORDER as `texts`. Empty input returns [].
    Raises on failure (same posture as get_embedding) after MAX_RETRIES —
    callers doing best-effort embedding of many independent items should
    catch per-batch, not assume this always succeeds.
    """
    if not texts:
        return []
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _emb_client.embeddings.create(
                model=EMBED_MODEL,
                input=texts,
            )
            # The API guarantees `data` is returned in request order, but
            # each item also carries its own `index` -- sort by it rather
            # than trusting list order blindly, cheap insurance against a
            # server that doesn't honor the guarantee.
            ordered = sorted(response.data, key=lambda d: d.index)
            return [d.embedding for d in ordered]
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                logger.warning(
                    "Batch embedding failed (attempt %d/%d, %d texts): %s — retrying in %ds",
                    attempt, MAX_RETRIES, len(texts), exc, RETRY_DELAY,
                )
                time.sleep(RETRY_DELAY)
            else:
                logger.error(
                    "Batch embedding failed after %d attempts (%d texts): %s",
                    MAX_RETRIES, len(texts), exc,
                )
    raise last_exc


# ── Vision (VLM) client — live-ingestion figure/diagram/photo narration ───────
# See config.py's VLM_* docstring: defaults to the same endpoint as the main
# agent LLM (LLM_BASE_URL/LLM_MODEL), overridable independently via .env.
_vlm_client = OpenAI(
    base_url=VLM_BASE_URL,
    api_key=VLM_API_KEY,
    timeout=LLM_TIMEOUT,
)


def _image_data_uri(image_bytes: bytes, mime: str = "image/webp") -> str:
    import base64
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def check_vision_support() -> dict:
    """
    Live probe confirming VLM_BASE_URL/VLM_MODEL actually accepts image
    input and returns a coherent answer -- mirrors ragcore_llm_client.
    check_tool_calling_support()'s precedent (a live capability check
    instead of an assumption). Sends one tiny synthetic image (a solid red
    square, generated in-memory, no test-asset file needed) and asks the
    model to name the color.

    Returns {"supported": bool, "detail": str}. Never raises -- a
    misconfigured/non-multimodal endpoint should fail this check loudly
    (logged, and gate the describe stage) rather than crash whatever calls
    this at startup.
    """
    try:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(220, 20, 20)).save(buf, format="PNG")
        data_uri = _image_data_uri(buf.getvalue(), mime="image/png")

        response = _vlm_client.chat.completions.create(
            model=VLM_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single color is this square? Answer with one word."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }],
            temperature=0.0,
            max_tokens=16,
        )
        answer = (response.choices[0].message.content or "").strip().lower()
        supported = "red" in answer
        detail = f"model answered {answer!r}" if supported else f"unexpected answer {answer!r} — endpoint may not be multimodal"
        return {"supported": supported, "detail": detail}
    except Exception as exc:
        logger.warning("check_vision_support() failed: %s", exc)
        return {"supported": False, "detail": f"probe call failed: {exc!r}"}


def get_vlm_description(
    image_bytes: bytes,
    prompt: str,
    mime: str = "image/webp",
    temperature: float = 0.0,
    max_tokens: int = 512,
    bag: str = "live_describe",
) -> str:
    """
    One VLM call describing a single image (a cropped table/graph/photo from
    a live-uploaded document). Returns the narration text, or raises after
    exhausting retries.

    IMPORTANT — per the live-ingestion plan's "retry hard on this endpoint"
    note: this exact backend (see RAGCORE_YUKTA_MIGRATION.md §5) has shown a
    live, confirmed infra-side flake where roughly half of requests
    intermittently 404 with an unrelated model name, consistent with
    requests occasionally being routed to a replica that doesn't have this
    model loaded. Ingestion makes ONE call per figure -- dozens per document
    -- so at that failure rate a document would routinely finish with
    missing narrations if this only retried once or twice. MAX_RETRIES
    (module-level, currently 3) is deliberately NOT overridden higher here;
    instead callers (ingestion/describe.py) are expected to run a post-pass
    over any asset still lacking a narration after the main pass, using
    live_db.get_assets_missing_narration -- a second independent attempt
    window rather than one attempt with more internal retries, since the
    flake is about WHICH replica answers, not a transient network blip a
    tight retry loop reliably dodges.
    """
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _image_data_uri(image_bytes, mime=mime)}},
        ],
    }]

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _vlm_client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            usage = response.usage
            if usage:
                Token_tracker.record(
                    bag=bag,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                logger.warning(
                    "VLM description failed (attempt %d/%d): %s — retrying in %ds",
                    attempt, MAX_RETRIES, exc, RETRY_DELAY,
                )
                time.sleep(RETRY_DELAY)
            else:
                logger.error("VLM description failed after %d attempts: %s", MAX_RETRIES, exc)
    raise last_exc


