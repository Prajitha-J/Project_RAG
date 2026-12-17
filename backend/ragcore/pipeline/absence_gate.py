"""
absence_gate.py -- checks the answer's own claims of absence against the evidence the writer was given.

WHY: a recurring defect (confirmed 2026-11-04 on the reviewer's questions and on a 20-question set): the answer says
the documents contain nothing on the point asked ("no specific guidance", "no criteria", "no evidence", "the tables do
not agree") while the passages given to the writer do state related material -- or while its own body then lists it.
Prompt rules against it were measured and did not hold, so the claim is checked against the sources in code.

HOW (only for a content answer): (1) one small call lists the answer's absence / disagreement claims; none -> done.
(2) one call is given the claims and the sources -- the passages that share words with the claims shown in full, the rest by their
opening lines -- and must name, for each claim a source contradicts, a verbatim quote; a source contradicts a claim only when it is
about the same specific thing the claim names, not another item of the same kind (measured 2026-11-12: a quote about one indicator
was accepted as proof that another indicator's dimensions exist). (3) each quote is checked in code to occur in the source it names
-- a quote that does not is dropped, so a made-up support never triggers anything. (4) each contradicted statement, and only that
statement, is replaced in the answer by a sentence of what the quoted source states; the rest of the answer is left exactly as
written (rewriting the whole answer changed adequate answers 4 times in 6, measured 2026-11-12). A claim no verified quote
contradicts stands: a real absence is left alone. The check sees only the evidence the writer was given: a passage that never
reached the writer cannot be found here.
"""
from __future__ import annotations

import logging
import re

from ragcore.core import config

logger = logging.getLogger(__name__)

_DETECT_PROMPT = """You read an answer to a question about a collection of documents. List every statement in it that says
something the question asks about is absent, missing, not found, not covered, not specified or does not exist, and every
statement that says two sources or records disagree or do not match. Copy each statement as written. Do not list
statements about what is present. At most 5. Respond with ONLY JSON: {"claims": ["...", "..."]}; an empty list when there
are none."""

_VERIFY_PROMPT = """You are given claims made in an answer -- each says something is absent, or that things disagree -- and a
set of numbered sources. For each claim decide whether any source contradicts it: a source contradicts a claim when it
states material that supplies, even in part, what the claim says is absent, or shows the things agree. Permissive wording
("may", "should consider") still counts as stating it. The source must be about the same specific thing the claim names -- the same
document, indicator, section, topic or event; a source about a different item of the same kind, or only on the same general topic,
does not contradict a claim about a specific point. Prefer the passage that states what the source says about the point over an
index, contents list or bare mention (page numbers after a term only show that the topic is covered, not what is said); use such an
entry only when nothing better exists. For every contradicted claim give the source id and a quote copied EXACTLY, word for word,
from that source (at most 40 words). Leave out claims no source contradicts. Respond with ONLY JSON:
{"results": [{"claim": <number>, "source": "<id>", "quote": "<exact words>"}]}; an empty list when none are contradicted."""

_PATCH_PROMPT = """You are given statements from an answer to an audit-research question, each of which says something is absent or that
sources disagree, and for each the source that contradicts it, with an exact quote. For each statement write the sentence or two that
should replace it in the answer: say what the quoted source states about the point, in the answer's own register, and say plainly what
it still leaves unsettled. Use only what the quote says -- add no other fact, and conclude nothing beyond it. Do not repeat the
statement's wording of absence. Respond with ONLY JSON: {"replacements": [{"claim": <number>, "text": "<replacement>"}]}"""

_MAX_SOURCE_CHARS = 40000
_FULL_PASSAGES = 16        # the passages sharing the most words with the claims are shown whole
_FULL_CHARS = 2400
_REST_CHARS = 450
_STOP = frozenset("""the and are was were that this with from have has had for not but also than then them they their there which what when
where who whom whose will would should could may might can does did done into onto over under about above below between within without
any all some such each other more most less least very just only both either neither one two three its our your yours his her you
audit audits report reports source sources document documents provide provides provided state states stated mention mentions
mentioned contain contains contained specific information regarding""".split())



def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text or "").lower())).strip()


def _json(raw):
    if isinstance(raw, dict):
        return raw
    from ragcore.pipeline.ragcore_agents import parse_json_response
    return parse_json_response(raw if isinstance(raw, str) else "")


def _ask(system: str, user: str, bag: str, max_tokens: int):
    from ragcore.core import llm_client
    try:
        return llm_client.get_completion(system_prompt=system, user_prompt=user, temperature=0.0, max_tokens=max_tokens, bag=bag)
    except Exception:
        logger.warning("absence gate call %s failed", bag, exc_info=True)
        return None


def detect_claims(answer: str) -> list[str]:
    parsed = _json(_ask(_DETECT_PROMPT, answer[:12000], "absence_detect", 400)) or {}
    claims = parsed.get("claims") if isinstance(parsed, dict) else None
    return [str(c).strip() for c in (claims or []) if str(c).strip()][:5]


def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ing", "es", "s"):
        if len(w) > 5 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[A-Za-z0-9]+", str(text or "")) if len(w) > 3 and w.lower() not in _STOP}


def _sources(chunks: list[dict], notes: list[str], claims: list[str] | None = None) -> dict[str, str]:
    """The passages the verifier reads, by citation number. Those sharing the most words with the claims come first and are shown whole
    (up to _FULL_CHARS); the rest follow by their opening lines. Showing only the first 900 characters of each passage hid facts that sit
    later in a long passage."""
    want = set().union(*[_content_words(c) for c in (claims or [])]) if claims else set()
    cand = []
    for order, h in enumerate(chunks):
        idx = h.get("_citation_index")
        text = " ".join(str(h.get(k) or "") for k in ("content", "text") if h.get(k))
        if idx is None or not text:
            continue
        cand.append((len(want & _content_words(f"{h.get('doc_title') or ''} {text}")), order, str(idx), h, text))
    cand.sort(key=lambda t: (-t[0], t[1]))
    out: dict[str, str] = {}
    used = 0
    for rank, (_, _, idx, h, text) in enumerate(cand):
        piece = text[: (_FULL_CHARS if rank < _FULL_PASSAGES else _REST_CHARS)]
        if used + len(piece) > _MAX_SOURCE_CHARS:
            break
        out[idx] = f'{h.get("doc_title") or h.get("doc_id") or ""}: {piece}'
        used += len(piece)
    for i, n in enumerate(notes or [], 1):
        out[f"R{i}"] = f"registry record note: {str(n)[:1500]}"
    return out


def _claim_number(value, claims: list[str]) -> int | None:
    """Which claim (1-based) a verifier result refers to. A model returns the number, "1", "1. <the claim's words>", or the words alone;
    a result that could not be read used to be dropped without a word, so a contradiction the verifier had found counted for nothing."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    m = re.match(r"^\s*(\d+)\b", text)
    if m:
        return int(m.group(1))
    key = _norm(text)
    if key:
        for i, c in enumerate(claims, 1):
            if _norm(c) == key or (len(key) > 20 and (key in _norm(c) or _norm(c) in key)):
                return i
    return None


def verify_claims(claims: list[str], sources: dict[str, str]) -> list[dict]:
    listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    body = "\n\n".join(f"[{k}] {v}" for k, v in sources.items())
    parsed = _json(_ask(_VERIFY_PROMPT, f"Claims:\n{listing}\n\nSources:\n{body}", "absence_verify", 700)) or {}
    verified = []
    for r in (parsed.get("results") if isinstance(parsed, dict) else None) or []:
        n = _claim_number(r.get("claim"), claims)
        sid, quote = str(r.get("source")).strip("[] "), str(r.get("quote") or "")
        if n is None:
            logger.warning("absence gate: could not tell which claim %r refers to -- result dropped", str(r.get("claim"))[:60])
            continue
        src = sources.get(sid)
        parts = [p for p in re.split(r"\.\.\.|…", quote) if len(_norm(p)) >= 12]
        if not (1 <= n <= len(claims)) or not src or not parts or not all(_norm(p) in _norm(src) for p in parts):
            logger.warning("absence gate: quote for claim %s dropped (not found in source %s)", r.get("claim"), sid)
            continue
        verified.append({"claim": claims[n - 1], "source": sid, "quote": quote.strip()})
    return verified


def _locate(answer: str, claim: str) -> tuple[int, int] | None:
    """Where the claim (copied from the answer, so normally verbatim) sits in the answer."""
    k = answer.find(claim)
    if k >= 0:
        return k, k + len(claim)
    m = re.search(r"\s+".join(re.escape(t) for t in claim.split()), answer)
    return (m.start(), m.end()) if m else None


def patch(answer: str, verified: list[dict], info: dict | None = None) -> str | None:
    """The answer with each contradicted statement replaced by what its quoted source states; everything else untouched. None when no
    statement could be replaced. A statement that is not found verbatim in the answer, or sits in a table row, is left as it is and
    counted in info['unmatched']."""
    listing = "\n".join(f'{i}. Statement: "{v["claim"]}"\n   Source [{v["source"]}] says: "{v["quote"]}"' for i, v in enumerate(verified, 1))
    parsed = _json(_ask(_PATCH_PROMPT, listing, "absence_patch", 1200)) or {}
    reps = {}
    for r in (parsed.get("replacements") if isinstance(parsed, dict) else None) or []:
        try:
            n, text = int(r.get("claim")), str(r.get("text") or "").strip()
        except (TypeError, ValueError):
            continue
        if 1 <= n <= len(verified) and text:
            reps[n] = text if f"[{verified[n - 1]['source']}]" in text else f"{text} [{verified[n - 1]['source']}]"
    spans = []
    for n, text in reps.items():
        where = _locate(answer, verified[n - 1]["claim"])
        line_start = answer.rfind("\n", 0, where[0]) + 1 if where else 0
        if where is None or answer[line_start:].lstrip().startswith("|"):
            if info is not None:
                info["unmatched"] = info.get("unmatched", 0) + 1
            continue
        spans.append((where[0], where[1], text))
    if not spans:
        return None
    out = answer
    for a, b, text in sorted(spans, reverse=True):
        out = out[:a] + text + out[b:]
    if info is not None:
        info["patched"] = len(spans)
    return out


def run(user_query: str, answer: str, chunks: list[dict], notes: list[str]) -> tuple[str | None, dict]:
    """(patched answer or None, what happened). Never raises: any failure leaves the answer as written."""
    info = {"claims": 0, "verified": 0, "revised": False, "patched": 0, "unmatched": 0, "quotes": []}
    try:
        claims = detect_claims(answer)
        info["claims"] = len(claims)
        if not claims:
            return None, info
        verified = verify_claims(claims, _sources(chunks, notes, claims))
        info["verified"] = len(verified)
        info["quotes"] = [{"claim": v["claim"][:140], "source": v["source"], "quote": v["quote"][:160]} for v in verified]
        logger.warning("absence gate: %d claim(s), %d contradicted by a verified quote", len(claims), len(verified))
        if not verified:
            return None, info
        patched = patch(answer, verified, info)
        info["revised"] = bool(patched)
        return patched, info
    except Exception:
        logger.warning("absence gate failed -- answer kept as written", exc_info=True)
        return None, info
