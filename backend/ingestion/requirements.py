"""
ingestion/requirements.py — builds the normalized requirement inventory
(live_requirements) that the rest of the pipeline is built on: it is what
makes forward/reverse traceability and coverage-gap analysis possible (ADM
stage A in the plan), and per that plan it is "the backbone of the ADM's
credibility" — so this module is deliberately conservative: it never
INVENTS a requirement ID, and it never silently drops a chunk-tagged one.

Two passes:

  1. Deterministic — every requirement_id chunker.py already tagged onto a
     chunk (via _extract_requirement_ids) is promoted to a requirement row,
     with its first full sentence/line as `text`. This covers the common
     case where the FRS uses a consistent ID scheme (FR-001, REQ-12, ...).

  2. LLM-assisted (optional, off by default via require_llm_pass=False) —
     for FRS documents that describe requirements in prose without a formal
     ID scheme ("The system must allow a user to reset their password"),
     one LLM call per chunk with no requirement_ids asks whether that chunk
     states a testable requirement, and if so proposes a synthetic ID
     (module prefix + running counter, e.g. "AUTH-01") and a normalized
     `text`. This pass is opt-in and its output is tagged req_type="inferred"
     (vs. "explicit" for pass 1) precisely so a consumer (the ADM generator,
     the coverage report) can tell the difference between "the FRS declared
     this" and "the model inferred this reads like a requirement" — the
     same "never silently blur provenance" principle the corpus's own
     has_key_summary / diverted_to_full_text flags follow.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# A capitalized module-ish word run near the start of a requirement's own
# heading_path entry, used as a cheap default `module` when nothing more
# specific is known -- e.g. heading_path ["Functional Requirements",
# "Login Module", "Session Handling"] -> module="Login Module" (the
# deepest non-generic breadcrumb entry). Deliberately simple: this is a
# fallback grouping key for ADM stage B, not a claim of deep understanding.
_GENERIC_HEADING_WORDS = {
    "functional requirements", "requirements", "introduction", "overview",
    "appendix", "non-functional requirements", "scope", "purpose",
}


def _infer_module(heading_path: list[str] | None) -> str | None:
    if not heading_path:
        return None
    for entry in reversed(heading_path):
        if entry.strip().lower() not in _GENERIC_HEADING_WORDS:
            return entry.strip()
    return heading_path[-1] if heading_path else None


def _req_type_from_id(requirement_id: str) -> str:
    prefix = re.match(r"[A-Za-z]+", requirement_id)
    if not prefix:
        return "functional"
    p = prefix.group(0).upper()
    return {
        "NFR": "non_functional", "BR": "business", "UC": "use_case",
        "SRS": "specification", "SYS": "system",
    }.get(p, "functional")


def _first_sentence(text: str, requirement_id: str) -> str:
    """Extracts the sentence/line actually containing the requirement_id,
    not the whole (possibly multi-requirement) chunk -- a chunk can mention
    several IDs (e.g. "See also FR-001"), and each requirement row should
    carry only the text that's actually about IT."""
    for line in re.split(r"(?<=[.!?])\s+|\n", text):
        if requirement_id.lower() in line.lower():
            return line.strip()
    return text.strip()[:500]


def extract_explicit_requirements(chunks: list[dict]) -> list[dict]:
    """Pass 1 (deterministic). One row per (requirement_id, first chunk it
    appears in) -- if the same ID legitimately recurs in multiple chunks
    (a cross-reference, e.g. "FR-001" mentioned again in a later section),
    only its FIRST/declaring occurrence becomes the canonical row; later
    mentions are what makes forward-traceability from chunk search
    meaningful but don't duplicate the inventory. live_db.insert_requirements
    already no-ops on a duplicate (doc_id, requirement_id) via ON CONFLICT
    DO NOTHING, so this function doesn't need to dedupe defensively itself,
    but does so anyway to keep its own output well-formed independent of
    that DB-level backstop.
    """
    seen: dict[str, dict] = {}
    for chunk in chunks:
        for req_id in chunk.get("requirement_ids") or []:
            if req_id in seen:
                continue
            seen[req_id] = {
                "requirement_id": req_id,
                "text": _first_sentence(chunk["content"], req_id),
                "module": _infer_module(chunk.get("heading_path")),
                "req_type": _req_type_from_id(req_id),
                "source_page": (chunk.get("source_pages") or [None])[0],
                "chunk_id": chunk["chunk_id"],
                "provenance": "explicit",
            }
    ordered = sorted(seen.values(), key=lambda r: r["requirement_id"])
    logger.info("extract_explicit_requirements: %d requirement IDs found across %d chunks", len(ordered), len(chunks))
    return ordered


# ── Pass 2: LLM-assisted inference for unlabeled prose requirements ────────
# Off by default (require_llm_pass=False at the call site in emit.py/
# worker.py) -- this doubles the number of LLM calls ingestion makes (one
# per chunk with zero requirement_ids), which matters given the endpoint's
# documented flakiness (see llm_client.get_vlm_description's docstring).
# It is here so an FRS with no formal ID scheme still produces SOME
# inventory, once explicitly opted into for a given document.

_INFERENCE_PROMPT = """You are extracting a single testable requirement from one paragraph of a Functional Requirements Specification.

Paragraph:
\"\"\"{content}\"\"\"

If this paragraph states a testable functional or non-functional requirement (something the system MUST or SHALL do, or a constraint it must meet), respond with JSON:
{{"is_requirement": true, "text": "<normalized one-sentence requirement statement>", "req_type": "functional" | "non_functional" | "business"}}

If it does NOT state a testable requirement (it's background, an example, a heading restatement, etc.), respond with:
{{"is_requirement": false}}

Respond with JSON only, no other text."""


def _parse_llm_json(raw) -> dict:
    """The model sometimes wraps the JSON in a code fence or a sentence of
    prose, or returns nothing at all (seen live: 18 chunks on one real SRS
    failed a strict json.loads). Accepts a dict as-is, otherwise extracts
    the first {...} object from the text; raises ValueError if there is
    none, so the caller's one retry kicks in."""
    import json as _json
    if isinstance(raw, dict):
        return raw
    text = (raw or "").strip()
    try:
        return _json.loads(text)
    except ValueError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in LLM response")
    return _json.loads(match.group(0))


def infer_requirements_llm(
    chunks: list[dict], module_counters: dict[str, int] | None = None,
) -> list[dict]:
    """Pass 2 (opt-in). Only examines chunks with an EMPTY requirement_ids
    list (chunks pass 1 already covered are left alone — never re-labels an
    explicit requirement as inferred). Synthetic IDs are
    "<MODULE_PREFIX>-<NN>", module_counters tracks the running counter per
    module across the whole document so IDs don't collide.

    Import of llm_client is deferred to call time (same lazy-import
    convention ragcore_db_client.py uses for get_embedding) so this module
    stays importable — and its pure logic testable — without a live LLM
    endpoint configured.
    """
    import json as _json
    from ragcore.core import llm_client

    counters = module_counters if module_counters is not None else {}
    inferred: list[dict] = []

    for chunk in chunks:
        if chunk.get("requirement_ids"):
            continue
        if chunk.get("chunk_kind") not in ("text", "list"):
            continue
        content = chunk.get("content", "").strip()
        if len(content) < 20:
            continue

        parsed = None
        for attempt in range(2):
            try:
                raw = llm_client.get_completion(
                    system_prompt="You extract structured requirements from specification documents. Always respond with valid JSON only.",
                    user_prompt=_INFERENCE_PROMPT.format(content=content[:1500]),
                    temperature=0.0,
                    max_tokens=256,
                    bag="live_requirements_infer",
                )
                parsed = _parse_llm_json(raw)
                break
            except Exception:
                if attempt == 1:
                    logger.warning("infer_requirements_llm: LLM call/parse failed twice for chunk_id=%s", chunk.get("chunk_id"), exc_info=True)
        if parsed is None:
            continue

        if not parsed.get("is_requirement"):
            continue

        module = _infer_module(chunk.get("heading_path")) or "GEN"
        prefix = re.sub(r"[^A-Za-z]", "", module).upper()[:4] or "GEN"
        counters[prefix] = counters.get(prefix, 0) + 1
        synthetic_id = f"{prefix}-{counters[prefix]:02d}"

        inferred.append({
            "requirement_id": synthetic_id,
            "text": parsed.get("text", content[:300]),
            "module": module,
            "req_type": parsed.get("req_type", "functional"),
            "source_page": (chunk.get("source_pages") or [None])[0],
            "chunk_id": chunk["chunk_id"],
            "provenance": "inferred",
        })

    logger.info("infer_requirements_llm: %d requirements inferred from unlabeled chunks", len(inferred))
    return inferred


def build_requirement_inventory(chunks: list[dict], require_llm_pass: bool | None = None) -> list[dict]:
    """Convenience entry point combining both passes.

    require_llm_pass=None (the default) auto-runs pass 2 only when pass 1
    found NOTHING -- most real-world FRS/SRS docs don't use a tagged ID
    scheme (FR-001 etc.) at all, so requiring an explicit opt-in per
    document silently produced an empty requirement inventory for nearly
    every real upload (confirmed live: 0 requirement IDs found across
    485/434/80 chunks on three different real documents), which then
    made every downstream consumer -- ADM area derivation, coverage/gap
    analysis, requirement diffing -- silently degrade to "nothing to
    report" instead of failing loudly. Auto-running the LLM pass only when
    pass 1 is empty keeps the common formal-ID-scheme case at its original
    zero extra LLM calls, while giving prose-only docs SOME inventory
    instead of none. Pass True/False explicitly to force the LLM pass on
    or fully disable it regardless of what pass 1 found."""
    explicit = extract_explicit_requirements(chunks)
    run_llm = require_llm_pass if require_llm_pass is not None else not explicit
    if not run_llm:
        return explicit
    inferred = infer_requirements_llm(chunks)
    return explicit + inferred
