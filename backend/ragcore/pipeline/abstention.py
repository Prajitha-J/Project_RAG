"""
abstention.py -- when the answer's own opening says that the SOURCE the question asks about is not in the library, the answer is that
statement and nothing more.

WHY: for a question about a report (or a country's audit of a topic) that the library does not hold, the writer states the absence and
then goes on to summarise whatever else was retrieved, which reads as the answer to the question (measured 2026-11-06: the writer was told
in its prompt to stop after the statement and did not). A format instruction is not enough, so the shape is enforced after writing.

HOW: one small call reads the question and the answer's first paragraph and says whether that paragraph states that the specific source the
question names (a report, an institution's audit, a country's audit of a topic) is not in the collection. A question about content that a
document does not state explicitly is not an absent source and is left alone. If yes, the answer keeps its first paragraph. The text is only
ever cut, never rewritten, so nothing is added that the sources do not support.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_PROMPT = ('You read a question to a document library and the first paragraph of the answer. Say whether that paragraph states that the '
           'SPECIFIC SOURCE the question asks about (a named report, an institution\'s audit, or a country\'s audit of a topic) is not in the '
           'collection or could not be found. A paragraph that says a document does not state some point, or that guidance is not detailed, '
           'is NOT such a statement: the source exists there. Reply ONLY JSON {"source_absent": true|false}.')


def first_paragraph(answer: str) -> tuple[str, str]:
    parts = re.split(r"\n\s*\n", (answer or "").strip(), maxsplit=1)
    return parts[0].strip(), (parts[1] if len(parts) > 1 else "")


def source_absent(question: str, paragraph: str) -> bool:
    from ragcore.core import llm_client
    from ragcore.pipeline.ragcore_agents import parse_json_response
    try:
        raw = llm_client.get_completion(system_prompt=_PROMPT, user_prompt=f"Question: {question}\n\nAnswer's first paragraph: {paragraph[:900]}",
                                        temperature=0.0, max_tokens=30, bag="abstention_shape")
        d = raw if isinstance(raw, dict) else (parse_json_response(raw if isinstance(raw, str) else "") or {})
        return bool(d.get("source_absent"))
    except Exception:
        logger.warning("abstention shape check failed -- answer kept as written", exc_info=True)
        return False


def shape(question: str, answer: str) -> tuple[str, bool]:
    """(answer, whether it was cut). Only a long answer whose first paragraph states an absent source is cut."""
    head, rest = first_paragraph(answer)
    if not rest.strip() or not head:
        return answer, False
    if source_absent(question, head):
        return head, True
    return answer, False
