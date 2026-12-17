"""
decline.py -- does an answer decline to answer (say the information is not available), as opposed to answering?

Used by the decline retry (config.RAGCORE_DECLINE_RETRY): the same question can be answered on one run and declined on the next, because the
early stages' choices vary a little from run to run; a decline is therefore worth one more try. Only the opening sentence is read: a
decline says so first, and an answer that reports a negative finding ("the audit found no weaknesses") is not a decline.
"""
from __future__ import annotations

import re

_FIRST = re.compile(r"^[\s>*#\-]*(?P<s>[^\n]{1,400}?)(?:(?<=[.!?])\s|\n|$)")
_SUBJECT = r"(?:i|we|the (?:sources?|documents?|library|retrieved (?:\w+ ){0,2}(?:passages?|evidence|material|sources?)|provided (?:\w+ ){0,2}(?:documentation|documents?|text|sources?)|available (?:\w+ ){0,2}(?:sources?|evidence|documents?)|evidence|passages?|corpus|guidelines?))"
_NEG = r"(?:do not|don't|does not|doesn't|did not|didn't|cannot|can't|could not|couldn't|am unable to|is unable to|are unable to|have no|has no|had no)"
_VERB = r"(?:have|find|locate|specify|state|provide|contain|mention|include|identify|address|cover|offer|see|give|list|define|describe|show|say|record|report|set out|detail|explain)"
PATTERNS = (
    re.compile(rf"^{_SUBJECT}\W+(?:\w+\W+){{0,3}}{_NEG}\W+(?:\w+\W+){{0,5}}{_VERB}\b", re.I),
    re.compile(rf"^(?:there is|there are|there was|there were) (?:no|not any|nothing)\b", re.I),
    re.compile(r"^(?:no|none|nothing)\b.{0,60}\b(?:is|are|was|were) (?:stated|specified|provided|available|found|mentioned|given)\b", re.I),
    re.compile(r"^(?:the|this|that)\b[^.]{0,120}\b(?:is|are|was|were) not (?:stated|specified|provided|available|found|mentioned|given|covered|addressed|in the (?:library|sources|documents))\b", re.I),
    re.compile(rf"^(?:the )?[^.]{{0,100}}\b{_NEG}\W+(?:\w+\W+){{0,4}}(?:contain|include|specify|state|provide|mention)\W+(?:any |the |a |an )?(?:\w+\W+){{0,3}}(?:information|details?|figure|text|conclusion|data|content|recommendations?)\b", re.I),
    # any short subject: "ISSAI 9999 is not available in the documentation", "X is not covered by the retrieved sources"
    re.compile(r"^[^.]{1,90}?\b(?:is|are|was|were) not (?:available|found|stated|specified|provided|mentioned|covered|addressed|included|documented)\b", re.I),
    # a false premise or an absent subject, stated as such: "... does not state that ...", "... does not say ..."
    re.compile(rf"^[^.]{{1,80}}?\b{_NEG}\W+(?:state|say|mention|report|claim|indicate|confirm|reference)\W+(?:that|any|anything|whether)\b", re.I),
)


def opening(answer: str) -> str:
    m = _FIRST.match(answer or "")
    return (m.group("s") if m else (answer or "")[:240]).strip()


def is_decline(answer: str | None) -> bool:
    s = opening(answer or "")
    if not s or s.lower().startswith(("counted:", "clarification")):
        return False
    return any(p.search(s) for p in PATTERNS)
