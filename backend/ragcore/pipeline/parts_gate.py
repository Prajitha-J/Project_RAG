"""
parts_gate.py -- checks that the answer addresses every part of the question.

WHY: a question that asks two things ("what is X, and is it applicable to Y") was answered with the first only; the second was
dropped without a word (confirmed 2026-11-11, a user's manual test). The writer is told never to drop an asked item silently, but
nothing checked it, and on a question that names a document the writer does not even produce its Asked/Findings sections (3 of
3 such questions, against 2 of 2 that name none), so the answer cannot be compared with a list the writer wrote. The check
therefore reads the question and the final answer on their own.

HOW (only for a content answer): (1) one small call lists the distinct things the question asks and says, for each, whether the
answer addresses it -- by stating something about it, or by saying plainly that the sources do not state it. All addressed ->
done. (2) otherwise one targeted rewrite adds, for each unaddressed part, what the passages given to the writer state about it,
with their citation numbers; a part no passage states gets one plain sentence saying so. Nothing is concluded beyond what a
passage says. A failure of either call is written to the turn ledger and the answer stays as written.
"""
from __future__ import annotations

import logging
import re

from ragcore.core import config, turn_ledger

logger = logging.getLogger(__name__)

_DETECT_PROMPT = """You read a question and an answer to it. List the distinct things the question asks for, as short phrases in the
question's own terms (a question with a single point has one). A figure, date or claim that the question itself states as fact is
not something it asks for. For each, decide whether the answer addresses it: true if the answer states something about that point,
or says plainly that the sources do not state it; false if the answer says nothing about that point, or answers a different point
instead. Respond with ONLY JSON: {"parts": [{"part": "...", "addressed": true | false}]}"""

_REVISE_PROMPT = """You are revising your own previous answer to an audit-research question. A check found that the answer does not
address the parts of the question listed below. Numbered passages follow; they are the only material you may use.
Rewrite the FULL answer: keep every existing statement and its citation as it is, and add, for each listed part, what the passages
state about it, with their numbers in square brackets. State only what a passage says; do not conclude, infer or generalise beyond
it. If no passage states anything on a listed part, say so in one plain sentence (the retrieved sources do not state it) and add
nothing more about that part. The opening sentence must still agree with everything that follows. Plain text output, same format as
before: an "Answer:" line, optionally followed by a "Key Insights:" section."""

_MAX_PASSAGES = 10
_PASSAGE_CHARS = 900
_STOP = frozenset("a an and are as at be by for from how in is it its of on or that the this to was what when where which who why with does do can may".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower()) if w not in _STOP and len(w) > 2}


def _json(raw):
    if isinstance(raw, dict):
        return raw
    from ragcore.pipeline.ragcore_agents import parse_json_response
    return parse_json_response(raw if isinstance(raw, str) else "")


def _ask(system: str, user: str, max_tokens: int):
    from ragcore.core import llm_client
    return llm_client.get_completion(system_prompt=system, user_prompt=user, temperature=0.0, max_tokens=max_tokens, bag="parts_gate")


def missing_parts(question: str, answer: str) -> list[str]:
    """The parts of the question the answer does not address (empty when it addresses all of them)."""
    parsed = _json(_ask(_DETECT_PROMPT, f"Question: {question}\n\nAnswer:\n{answer[:6000]}", 500)) or {}
    parts = parsed.get("parts")
    if not isinstance(parts, list):
        raise ValueError("the parts check returned no list")
    return [str(p.get("part")).strip() for p in parts if isinstance(p, dict) and p.get("addressed") is False and str(p.get("part") or "").strip()]


def passages_for(parts: list[str], chunks: list[dict]) -> list[dict]:
    """The passages most likely to bear on the unaddressed parts: ranked by shared words with the parts, best first."""
    want = set().union(*[_words(p) for p in parts]) if parts else set()
    scored = []
    for h in chunks:
        if h.get("_citation_index") is None:
            continue
        overlap = len(want & _words(f"{h.get('doc_title') or ''} {h.get('content') or ''}"))
        scored.append((overlap, h))
    scored.sort(key=lambda t: -t[0])
    return [h for _, h in scored[:_MAX_PASSAGES]]


def revise(question: str, answer: str, parts: list[str], chunks: list[dict]) -> str | None:
    block = "\n\n".join(
        f"[{h['_citation_index']}] {h.get('doc_title') or h.get('doc_id')}: {str(h.get('content') or '')[:_PASSAGE_CHARS]}"
        for h in passages_for(parts, chunks))
    user = (f"Question: {question}\n\nYour previous answer:\n{answer}\n\nParts of the question the answer does not address:\n"
            + "\n".join(f"- {p}" for p in parts) + f"\n\nPassages:\n{block}\n\nRevise the answer now.")
    raw = _ask(_REVISE_PROMPT, user, 1800)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def run(question: str, answer: str, chunks: list[dict]) -> tuple[str | None, dict]:
    """(revised answer or None, what happened). A failure is written to the turn ledger and leaves the answer as written."""
    info = {"missing": [], "revised": False}
    try:
        parts = missing_parts(question, answer)
        info["missing"] = parts
        if not parts:
            return None, info
        logger.warning("parts gate: %d part(s) of the question not addressed: %s", len(parts), parts)
        revised = revise(question, answer, parts, chunks)
        info["revised"] = bool(revised)
        return revised, info
    except Exception as exc:
        logger.warning("parts gate failed -- answer kept as written", exc_info=True)
        turn_ledger.degrade("parts_gate", f"the check that every part of the question is answered failed ({type(exc).__name__})",
                            "the answer was not checked for parts of the question it leaves out")
        return None, info
