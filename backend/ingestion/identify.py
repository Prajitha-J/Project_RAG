"""
ingestion/identify.py — extracts document-level identification from an
already-chunked FRS: system name, version, modules, the requirement-ID
scheme in use, and a document-type guess. This is what ADM stage B ("audit
area derivation") uses as its FRS-side input for area candidates, and what
live_documents.identification stores for display in the UI.

One LLM call over a bounded sample of the document (title-page-ish chunks +
every distinct heading_path entry seen) rather than the whole document —
identification is metadata extraction, not content synthesis, so it doesn't
need full-document context, and keeping the prompt small keeps this stage
fast and cheap relative to the per-figure VLM calls and per-area ADM calls
that dominate ingestion's real cost.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

_IDENTIFY_PROMPT = """You are identifying metadata about an uploaded document from a sample of its content. Live-ingested uploads in this system are NOT always a Functional Requirements Specification -- they range from FRS/SRS/BRD requirements documents to audit standards handbooks, guidance documents, audit reports, and policies. Judge document_type from what the content actually is; do not assume it's a requirements document by default.

Document filename: {filename}

Distinct section headings found in the document:
{headings}

Sample text from the first few chunks:
\"\"\"{sample_text}\"\"\"

Requirement ID prefixes actually found in the document (empty if none -- a genuine signal this ISN'T a requirements-style document): {id_prefixes}

Respond with JSON only, in exactly this shape:
{{
  "system_name": "<if this document describes a specific IT system (e.g. an FRS/SRS), that system's name -- null if this isn't that kind of document, or the name is unclear>",
  "system_version": "<version string if stated, else null>",
  "modules": ["<distinct functional modules/subsystems described, ONLY if this is a requirements-style document -- empty list otherwise>"],
  "requirement_id_scheme": "<short description of the ID convention used (e.g. 'FR-NNN for functional, NFR-N for non-functional'), ONLY if the document actually uses one -- null otherwise, which is the common/expected case for a handbook, standard, or report>",
  "document_type": "FRS" | "SRS" | "BRD" | "Handbook" | "Standard/Guidance" | "Audit Report" | "Policy" | "other",
  "summary": "<one or two sentence summary of what this document actually is and covers -- do not describe it as requirements/system documentation unless it genuinely is>"
}}"""


def _default_identification(filename: str) -> dict:
    """Fallback used when the LLM call fails outright -- ingestion must
    still reach 'ready' with a best-effort identification rather than
    failing the whole document over one metadata call, per this project's
    general posture (see ragcore_agents.py's retry/fallback handling for the
    main pipeline's own agents).

    document_type="other" (not "FRS") -- this fallback fires for ANY
    upload the identification call failed on, regardless of what it
    actually is (a handbook, a report, a genuine FRS, anything). Defaulting
    to "FRS" here previously meant every failed identification silently
    mislabeled the document, and that label then reached the synthesizer's
    own context -- confirmed live as a real bug: a non-FRS live document
    (e.g. an uploaded RAGCORE handbook) got described as "the above FRS/SRS
    document" in chat answers regardless of what was actually uploaded,
    traced back to this exact hardcoded fallback (and the prompt above's
    own FRS-first framing, also fixed here) stamping a wrong document_type
    onto it during ingestion. "other" is neutral -- it doesn't claim to
    know what the document is, which is the honest state after a failed
    identification call."""
    return {
        "system_name": None, "system_version": None, "modules": [],
        "requirement_id_scheme": None, "document_type": "other",
        "summary": None, "identification_source": "fallback",
        "note": f"LLM identification failed; defaults used for {filename}",
    }


def identify_document(filename: str, chunks: list[dict], requirement_ids: list[str]) -> dict:
    from ragcore.core import llm_client

    headings = sorted({
        " > ".join(c["heading_path"]) for c in chunks if c.get("heading_path")
    })[:60]
    sample_text = "\n\n".join(
        c["content"][:400] for c in chunks[:12] if c.get("chunk_kind") in ("text", "list")
    )[:4000]
    id_prefixes = sorted({re.match(r"[A-Za-z]+", rid).group(0).upper() for rid in requirement_ids if re.match(r"[A-Za-z]+", rid)})

    try:
        raw = llm_client.get_completion(
            system_prompt="You extract structured document metadata. Always respond with valid JSON only, matching the exact schema requested.",
            user_prompt=_IDENTIFY_PROMPT.format(
                filename=filename,
                headings="\n".join(f"- {h}" for h in headings) or "(none detected)",
                sample_text=sample_text or "(no narrative text found)",
                id_prefixes=", ".join(id_prefixes) or "(none)",
            ),
            temperature=0.0,
            max_tokens=800,
            bag="live_identify",
        )
        parsed = raw if isinstance(raw, dict) else json.loads(raw)
        parsed["identification_source"] = "llm"
        return parsed
    except Exception:
        logger.warning("identify_document: LLM call/parse failed for %s", filename, exc_info=True)
        return _default_identification(filename)
