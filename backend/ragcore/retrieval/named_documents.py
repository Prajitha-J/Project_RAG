"""
named_documents.py -- which documents does a question name?

A question that names a document ("explain GUID 1951", "what does ISSAI 140 say about ...") is answered by looking
the document up in the canonical registry, in code, before any LLM step reads the question. Nothing is guessed:

    find(text)  ->  [{doc_id, corpus, title, matched}, ...]   (empty when the question names no document we hold)

A document is named when its identifier -- doc_id, the standard's own number ("GUID 1951", "ISSAI 140"), or its full
title -- appears in the question as whole words. Spacing, hyphens, underscores and case do not matter ("GUID-1951",
"guid1951", "GUID 1951" are one key); a number never matches inside a longer one ("ISSAI 1" is not "ISSAI 140").

Why it exists: the chunks of a document almost never carry the document's own name (2026-11-02: GUID 5260 -- 1 chunk of
90 mentions its number, none its title), so a name searched as text finds it about half the time, and the LLM rewrite
in front of search sometimes turned "explain X" into "existence of X", which the classifier read as a count question.
The registry lookup is exact and has no model in it.

The registry rows are read once and kept for registry.REFRESH_SECONDS. If they cannot be read the lookup finds nothing
and the question takes the ordinary path -- this step only ever adds a certain answer, it never blocks one.
"""
from __future__ import annotations

import logging
import re
import threading
import time

from ragcore.db import registry

logger = logging.getLogger(__name__)

# corpora whose documents can be pinned (their searches take doc_ids); working-group documents take the ordinary path
PIN_CORPORA = ("ragcore", "standards", "envaudit")
FILTER_KEY = {"ragcore": "norm_filters", "standards": "standards_norm_filters", "envaudit": "envaudit_norm_filters"}

_STANDARD_NUMBER_RE = re.compile(r"^(GUID|ISSAI|STANDARDS[-_ ]?P)[-_ ]?(\d{1,5})(?!\d)", re.IGNORECASE)
_MIN_TITLE_WORDS = 3          # a shorter title is a word or two a question may use without naming the document

_lock = threading.Lock()
_index: dict[str, list[dict]] | None = None     # key (words joined by a space) -> documents
_index_at = 0.0


def _words(text) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in str(text or "")).split())


def _keys(doc: dict) -> set[str]:
    keys = set()
    doc_id, title = doc["doc_id"] or "", doc["title"] or ""
    w = _words(doc_id)
    if w:
        keys.add(w)
        keys.add(w.replace(" ", ""))
        # "GUID1951" is one token in the registry and two in a question
        m = re.match(r"^([a-z]+)(\d+)$", w)
        if m:
            keys.add(f"{m.group(1)} {m.group(2)}")
    # the standard's own number as the title or doc_id writes it ("GUID-1951-Guidance on ...", "EN_ISSAI_140")
    for source in (title, doc_id):
        s = re.sub(r"^(?:en|EN)[-_ ]", "", source)
        m = _STANDARD_NUMBER_RE.match(s)
        if m:
            fam_words = _words(m.group(1))                       # "standards p": how a question's words read
            fam = fam_words.replace(" ", "")                     # "standardsp": how a one-word spelling reads
            for f in {fam_words, fam}:
                keys.add(f"{f} {m.group(2)}")
            keys.add(f"{fam}{m.group(2)}")
    t = _words(title)
    title_only = set()
    if len(t.split()) >= _MIN_TITLE_WORDS and t not in keys:
        keys.add(t)
        title_only.add(t)
    return {k for k in keys if k}, title_only


def _load() -> dict[str, list[dict]]:
    rows = registry._query(
        "SELECT doc_id, corpus, title FROM registry_documents WHERE duplicate_of IS NULL AND corpus = ANY(%s)",
        [list(PIN_CORPORA)])
    index: dict[str, list[dict]] = {}
    for r in rows:
        keys, title_only = _keys(r)
        for k in keys:
            index.setdefault(k, []).append({"doc_id": r["doc_id"], "corpus": r["corpus"], "title": r["title"],
                                            "by": "title" if k in title_only else "id"})
    return index


def _data() -> dict[str, list[dict]]:
    global _index, _index_at
    if _index is None or time.monotonic() - _index_at > registry.REFRESH_SECONDS:
        with _lock:
            if _index is None or time.monotonic() - _index_at > registry.REFRESH_SECONDS:
                try:
                    _index = _load()
                except Exception:
                    logger.exception("named_documents: could not read the registry -- no document will be pinned by name")
                    if _index is None:
                        _index = {}
                _index_at = time.monotonic()
    return _index


def find(text) -> list[dict]:
    """The documents `text` names, each once, in the order the question names them."""
    q = f" {_words(text)} "
    if len(q) < 4:
        return []
    found: dict[str, tuple[int, dict]] = {}
    for key, docs in _data().items():
        pos = q.find(f" {key} ")
        if pos < 0:
            continue
        for d in docs:
            if d["doc_id"] not in found or pos < found[d["doc_id"]][0]:
                found[d["doc_id"]] = (pos, {**d, "matched": key})
    return [d for _, d in sorted(found.values(), key=lambda x: x[0])]


_IDENTIFIER_RE = re.compile(r"(?<![A-Za-z])(GUID|ISSAI|STANDARDS[-_ ]?P)[-_ ]?(\d{1,5})(?!\d)", re.IGNORECASE)


def missing_identifiers(text) -> list[str]:
    """Standards the question names by number ("ISSAI 140", "GUID 1951") that the registry does not hold, as the question writes
    them. Empty when every named number is a document we hold, and also when the registry could not be read -- an empty index
    says nothing about what exists, so nothing is reported missing."""
    index = _data()
    if not index:
        return []
    out: list[str] = []
    for m in _IDENTIFIER_RE.finditer(str(text or "")):
        family = _words(m.group(1)).replace(" ", "")
        number = m.group(2)
        keys = {f"{family} {number}", f"{family}{number}"} | ({f"standards p {number}"} if family == "standardsp" else set())
        if not any(k in index for k in keys):
            label = f"{m.group(1).upper().replace('_', ' ')} {number}"
            if label not in out:
                out.append(label)
    return out


def corpora_of(docs: list[dict]) -> list[str]:
    """The corpus names the router uses, for the documents pinned."""
    return sorted({d["corpus"] for d in docs}, key=PIN_CORPORA.index)


def pin_filters(understood: dict, docs: list[dict]) -> None:
    """Each pinned corpus is searched inside the named documents only. The registry is the authority: whatever an LLM
    step guessed for that corpus's filters is replaced. A single document is also given as `doc_id`, the form the
    pipeline's pinned-document handling looks for."""
    for corpus in corpora_of(docs):
        ids = [d["doc_id"] for d in docs if d["corpus"] == corpus]
        filters = {"doc_ids": ids}
        if len(ids) == 1:
            filters["doc_id"] = ids[0]
        understood[FILTER_KEY[corpus]] = filters


def understood_for(question: str, iterated: dict | None, query_type: str = "content") -> dict:
    """What the understander agent would hand on for a question that names ONE document, without calling it: nothing
    to extract (the registry already named the document) and nothing to match against the corpora's filter lists
    (pin_filters sets the scope). The same shape as the understander's own no-entities result; the search width stays
    at the default ("broad"). Saves the understander and the three filter matchers (about 20k tokens, measured
    2026-11-02)."""
    queries = (iterated or {}).get("generated_queries") or [question]
    return {
        "summary": question, "query_type": query_type, "intent": question, "claims_to_verify": [],
        "entities": {}, "norm_filters": {}, "standards_entities": {}, "standards_norm_filters": {},
        "envaudit_entities": {}, "envaudit_norm_filters": {}, "comparison_entities": [], "comparison_mode": None,
        "breakdown_dimension": None, "answer_scope": "broad", "semantic_queries": queries, "_tool_calls": [],
        "registry_notes": [],
    }
