"""
ragcore_pipeline.py — top-level orchestrator for the RAGCORE audit-report RAG
pipeline, built on the Yukta agent framework.

Confirmed flow -- nothing after query understanding is deterministic Python
glue between agent stages anymore; every remaining decision is a real tool
call an agent makes itself:

  1. query iterator        (iterate_query_llm, single-shot LLM call) --
                            ALWAYS runs first now (not conditional), so
                            EVERY downstream step reads the cleaned-up,
                            conversation-resolved semantic_query, never the
                            raw one. Moved here (was step 3, conditional)
                            specifically so a genuinely unclear or
                            conversationally-elliptical raw query (a short
                            pronoun-based follow-up, filler-heavy wording)
                            can't misclassify query_type, misroute between
                            the RAGCORE/STANDARDS tool bags, or get wrongly
                            rejected by the guardrail before it's ever
                            cleaned up.
  2. query_type classifier (classify_query_type_llm, single-shot LLM call,
                            reads semantic_query)
  3. corpus router         (classify_corpus_llm, single-shot LLM call,
                            reads semantic_query) -- decides whether this
                            query needs the RAGCORE tool bag, the STANDARDS
                            tool bag, the ENVAUDIT tool bag, or any combination
                            (see ragcore_tools.build_executor_tool_processor's
                            corpora= param).
  4. guardrail              (assess_query_llm, single-shot, reads
                            semantic_query -- rejects out-of-scope
                            questions before any retrieval)
  5. understander_agent     — entity extraction (its own reasoning) for ALL
                              THREE corpora + up to three real tool calls,
                              normalize_filters / normalize_standards_filters /
                              normalize_envaudit_filters, that match those raw
                              entities against actual DB values. Its JSON
                              output's norm_filters/standards_norm_filters/
                              envaudit_norm_filters come straight from those
                              tools' responses -- no separate filter-
                              normalization step exists anymore.
  6. executor_agent         — CARRIES OUT retrieval with
                              whichever tool bag(s) step 3 selected:
                              search_chunks / search_standards_chunks /
                              search_envaudit_chunks (cosine-similarity ranked),
                              get_chunk_content (the key-summary -> full-
                              text switch diversion, RAGCORE/ENVAUDIT), get_chunk_
                              assets, search_asset_narrations (+ standards/
                              envaudit variants), get_document_count (+ standards/
                              envaudit variants), get_related_pronouncements
                              (STANDARDS citation-graph traversal), calculate_*.
  7. synthesizer_agent      — NO TOOLS. Receives the executor's fully
                              assembled evidence directly in its prompt and
                              writes the final answer from it in one
                              completion -- pure summarization.

Steps 1-4 are single-shot LLM calls (no tools, no loop -- see
ragcore_agents.py's module docstring on why); steps 5-7 are real Yukta
agents, and 5 and 6 do real tool-calling.

Exercised via the webapp (webapp/server.py) or the terminal --
`python ragcore_pipeline.py "<query>"` at the bottom of this file.
"""
import contextvars
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

# Windows consoles often default to cp1252, which can't encode the box-
# drawing characters (─) used in the decision-log headers below -- crashed
# with UnicodeEncodeError on a real run. Force UTF-8 output so this always
# prints regardless of the host console's codepage.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from openinference.semconv.trace import SpanAttributes
from openinference.instrumentation import using_session

from ragcore.core import config
from ragcore.core import Token_tracker
from ragcore.core import turn_ledger
from ragcore.core import ragcore_tracing  # registers the Phoenix/OTel tracer provider on import -- do this before any spans are created
from ragcore.pipeline.ragcore_agents import (
    get_understander_agent, run_understander,
    get_executor_agent, run_executor,
    get_synthesizer_agent, run_synthesizer,
    classify_query_type_llm, classify_answer_scope_llm, classify_corpus_llm, classify_live_intent_llm, classify_live_reference_llm,
    classify_full_document_intent_llm, classify_retrieval_followup_llm, classify_subject_llm,
    iterate_query_llm,
    resolve_followup_query,
    assess_query_llm,
    detect_output_leak_llm,
)
from ragcore.core.ragcore_callbacks import RagcoreTrackerCallback

logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)-7s | %(name)s — %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

_INLINE_CITATION_RE = re.compile(r"\s*\[[^\[\]]{1,200}\]")

# Matches a bare reference to a real STANDARDS-corpus standard by its own
# identifier -- "GUID 5259", "GUID5259", "GUID-5259", "ISSAI 100",
# "STANDARDS-P 1" -- used to override classify_live_intent_llm's own
# judgment when a live document is active (see its call site below).
_NAMED_STANDARD_RE = re.compile(r"\b(?:GUID|ISSAI|STANDARDS-?P)[\s-]?\d{1,5}\b", re.IGNORECASE)

_SEARCH_TOOL_NAMES = {"search_chunks", "search_standards_chunks", "search_envaudit_chunks", "search_ragcore_manuals_chunks", "search_all_corpora_chunks"}


def _norm_query_text(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _used_generated_query(tool_calls: list[dict], generated_queries: list[str] | None) -> bool:
    """True when at least one search call in this turn already used a
    properly generated query verbatim -- the exact condition under which
    _drop_redundant_raw_query_calls discards every raw-user-message search.
    Shared so _fill_retrieval_gaps can skip a gap-fill whose result would
    only be thrown away again (see its Gap 1 comment)."""
    if not generated_queries:
        return False
    generated_norm = {_norm_query_text(q) for q in generated_queries}
    return any(
        c.get("tool") in _SEARCH_TOOL_NAMES
        and _norm_query_text((c.get("arguments") or {}).get("query_text")) in generated_norm
        for c in tool_calls
    )


def _drop_redundant_raw_query_calls(tool_calls: list[dict], user_query: str, generated_queries: list[str]) -> list[dict]:
    """Drops a search-tool call whose query_text is the raw, unmodified
    user message when a SIBLING call in the same turn already searched
    with a properly generated query. A prompt instruction telling the
    executor never to do this was tried first and didn't hold -- confirmed
    live, twice, on the exact same query: it called search_all_corpora_
    chunks once with the correctly generated query ("audit reports on
    broadband network of other countries or SAI") and a second time with
    the user's raw words ("is there similar audit reports of other
    countries or SAI") -- losing the one word ("broadband") the entire
    question depended on, and polluting evidence with an unrelated second
    result set. This is a deterministic backstop instead: only fires when
    the query_text is essentially IDENTICAL to the raw user message (not
    just similar), so it never touches a genuinely different additional
    search -- comparison_entities/breakdown_dimension calls, or a second
    GENERATED query exploring a different angle, all use their own
    distinct query text and are left untouched."""
    if not _used_generated_query(tool_calls, generated_queries):
        return tool_calls  # nothing in this batch used an approved query -- don't second-guess it, just pass through
    raw_norm = _norm_query_text(user_query)
    generated_norm = {_norm_query_text(q) for q in generated_queries}

    cleaned = []
    for call in tool_calls:
        # A doc-scoped gap-fill whose hits already passed the similarity
        # floor (see _fill_retrieval_gaps Gap 2) isn't the broad,
        # key-word-losing raw-query search this function exists to drop.
        if call.get("tool") in _SEARCH_TOOL_NAMES and not call.get("_relevance_gated") and not call.get("_raw_supplement"):
            qtext = (call.get("arguments") or {}).get("query_text")
            qtext_norm = _norm_query_text(qtext)
            if qtext_norm and qtext_norm == raw_norm and qtext_norm not in generated_norm:
                logger.warning(
                    "dropping redundant %s call using the raw user message as query_text (%r) -- "
                    "a properly generated query already covered this turn's search",
                    call.get("tool"), qtext,
                )
                continue
        cleaned.append(call)
    return cleaned


def _fused_call_scores(tool_calls: list[dict] | None) -> dict:
    """Reciprocal-rank fusion over the ranked result lists of this turn's search calls: a passage's score is the sum of 1/(60+rank) over the
    calls that returned it. Each call scores its own results on its own scale, and merging by those scores lets a passage that ranks high in
    one call lose to passages that merely appear in several; fusing the ranks keeps a passage that one search put near the top (measured on 179
    questions: reference passage in the evidence 80.6%/86.1% -> 88.9%/91.1% on two halves, with about 25% fewer passages)."""
    sc: dict = {}
    for c in tool_calls or []:
        res = (c.get("result") or {}).get("result")
        if isinstance(res, list):
            for rank, h in enumerate(res):
                if isinstance(h, dict) and h.get("doc_id") is not None:
                    key = (h.get("doc_id"), str(h.get("chunk_id")))
                    sc[key] = sc.get(key, 0.0) + 1.0 / (60 + rank)
    return sc


def _cap_evidence_for_writer(chunks: list[dict], tool_calls: list[dict] | None = None) -> None:
    """Keeps at most RAGCORE_WRITER_MAX_CHUNKS search hits for the answer step (0 = all), in place. Only hits that came out of a
    ranked search carry the two retrieval scores (vector_similarity, text_rank) and count against the cap; a passage the
    executor fetched on purpose (a whole document, a full-text switch) or one with no search score is kept as it is.
    RAGCORE_WRITER_KEEP_BY decides which hits survive: "score" keeps the top of the pipeline's own order; "either" keeps a hit
    that ranks high on EITHER the vector or the keyword score (each rank taken over the whole union of this turn's hits), so
    a passage the keyword leg found at the top is not lost because the vector leg put it lower. Both use scores the search
    already computed -- no further model."""
    cap = config.RAGCORE_WRITER_MAX_CHUNKS
    if not cap or len(chunks) <= cap:
        return
    num = lambda v: isinstance(v, (int, float))
    searched = [h for h in chunks if not h.get("_diverted_to_full_text") and (num(h.get("vector_similarity")) or num(h.get("text_rank")))]
    if len(searched) <= cap:
        return
    if config.RAGCORE_WRITER_KEEP_BY == "fused" and tool_calls:
        fused = _fused_call_scores(tool_calls)
        for h in searched:
            f = fused.get((h.get("doc_id"), str(h.get("chunk_id"))))
            if f is not None:
                h["_call_score"] = h.get("score")
                h["score"] = f                      # the citation order follows the same ranking
        order = sorted(searched, key=lambda h: -(h.get("score") or 0))
    elif config.RAGCORE_WRITER_KEEP_BY == "either":
        by_vec = {id(h): r for r, h in enumerate(sorted(searched, key=lambda h: -(h.get("vector_similarity") or 0)))}
        by_txt = {id(h): r for r, h in enumerate(sorted(searched, key=lambda h: -(h.get("text_rank") or 0)))}
        order = sorted(searched, key=lambda h: (min(by_vec[id(h)], by_txt[id(h)]), -(h.get("score") or 0)))
    else:
        order = sorted(searched, key=lambda h: -(h.get("score") or 0))
    if config.RAGCORE_WRITER_DOC_RESERVE_DOCS and config.RAGCORE_WRITER_KEEP_BY == "fused":
        # The documents the searches ranked highest (summed fused score) each keep their best passages whatever the global order, so the
        # cut cannot remove one side of a question that compares or combines documents (measured 2026-11-11: both ISSAI 300 materiality
        # passages were in the evidence at 39 and cut at 36 while the ISSAI 200 ones survived). Offline on 179 saved pools: all sources
        # reached 78.6% -> 85.7% and facts in hand 89.3% -> 92.9% on the holdout half, gold passage 88.9% -> 90.3% / 91.1% -> 92.4%,
        # never lower; reserving a slot for EVERY document lowered both.
        by_doc: dict = {}
        for h in order:
            by_doc.setdefault(h.get("doc_id"), []).append(h)
        top_docs = sorted(by_doc, key=lambda d: -sum(x.get("score") or 0 for x in by_doc[d]))[: config.RAGCORE_WRITER_DOC_RESERVE_DOCS]
        protected = [h for d in top_docs for h in by_doc[d][: config.RAGCORE_WRITER_DOC_RESERVE_PASSAGES]]
        protected_ids = {id(h) for h in protected}
        order = protected + [h for h in order if id(h) not in protected_ids]
    if (config.RAGCORE_WRITER_CALL_TOP_RESERVE or config.RAGCORE_RAW_LEG_PROTECT) and tool_calls:
        # The fused order rewards a passage that several searches return. A passage that ONE search put first can still lose to a
        # document the other searches all happen to return (S03, 2026-11-13: the passage ranked first in its search, the other
        # queries kept returning one large document, and it was cut). The best hit of each search call therefore keeps its place.
        by_key = {(h.get("doc_id"), str(h.get("chunk_id"))): h for h in order}
        top = []
        for c in tool_calls:
            res = (c.get("result") or {}).get("result")
            if isinstance(res, list):
                # the raw-question leg keeps its own, larger share (RAGCORE_RAW_LEG_PROTECT); every other call keeps its best hit(s)
                keep = config.RAGCORE_RAW_LEG_PROTECT if c.get("_raw_leg") else config.RAGCORE_WRITER_CALL_TOP_RESERVE
                firsts = [h for h in res if isinstance(h, dict) and h.get("doc_id") is not None][: keep]
                top += [by_key[k] for k in ((h.get("doc_id"), str(h.get("chunk_id"))) for h in firsts) if k in by_key]
        seen_top: set = set()
        top = [h for h in top if not (id(h) in seen_top or seen_top.add(id(h)))]
        top_ids = {id(h) for h in top}
        order = top + [h for h in order if id(h) not in top_ids]
    dropped = {id(h) for h in order[cap:]}
    chunks[:] = [h for h in chunks if id(h) not in dropped]


def _cap_fetched_documents(chunks: list[dict], query: str) -> list[str]:
    """A document the executor fetched whole reaches the answer step as every one of its passages (GUID 1900: 70 passages, 96K
    characters, for a question about its status). Keeps the RAGCORE_WRITER_DOC_CHUNKS passages of each such document that rank
    highest for the question under the pipeline's own hybrid search (vector + keyword, rank-fused) run inside that document --
    no new ranking method and no model. Returns a note per document that was cut, for the answer step. A ranking that cannot be
    computed fails the turn: sending the whole document silently would hide that the cap did not apply."""
    cap = config.RAGCORE_WRITER_DOC_CHUNKS
    if not cap:
        return []
    num = lambda v: isinstance(v, (int, float))
    by_doc: dict[str, list[dict]] = {}
    for h in chunks:
        if h.get("_live"):
            continue      # an uploaded document is bounded and scored by its own read (live_db.read_within_budget), not by the corpus tables
        if not h.get("_diverted_to_full_text") and not (num(h.get("vector_similarity")) or num(h.get("text_rank"))) and h.get("doc_id"):
            by_doc.setdefault(h["doc_id"], []).append(h)
    notes, drop = [], set()
    for doc_id, group in by_doc.items():
        if len(group) <= cap:
            continue
        from ragcore.retrieval import unified_search
        from ragcore.core.llm_client import get_embedding
        try:
            hits = unified_search.search(query, get_embedding(query), {"doc_ids": [doc_id]}, len(group) + 5)
        except Exception as exc:
            raise turn_ledger.StageFailure("retrieval", f"the passages of {doc_id} could not be ranked ({type(exc).__name__})", retryable=True, cause=exc) from exc
        rank = {str(h.get("chunk_id")): (i, h.get("score")) for i, h in enumerate(h for h in hits if h.get("doc_id") == doc_id and not h.get("_outside_scope"))}
        ordered = sorted(group, key=lambda h: rank.get(str(h.get("chunk_id")), (10**9, None))[0])
        for h in ordered[:cap]:
            sc = rank.get(str(h.get("chunk_id")), (None, None))[1]
            if num(sc):
                h["score"] = sc
        drop |= {id(h) for h in ordered[cap:]}
        notes.append(f"The document {doc_id} was read in full, but only its {cap} passages most relevant to the question (of {len(group)}) are shown below; "
                     "do not say anything about it that is not in the passages shown, and say when part of it is not shown.")
    # An overall limit on what was not found by a ranked search. The per-document limit above keeps up to `cap` passages of EACH
    # document, so a grouped search over dozens of documents (measured 2026-11-10: 531 and 541 passages, 1.2 and 1.8 million
    # characters, for questions about a report that does not exist) reaches the writer almost whole and the writer has to cut
    # it itself. Here the most relevant `limit` of them are kept, ranked by the same hybrid search, run once over those documents.
    limit = config.RAGCORE_WRITER_MAX_FETCHED
    if limit:
        pool = [h for g in by_doc.values() for h in g if id(h) not in drop]
        if len(pool) > limit:
            from ragcore.retrieval import unified_search
            from ragcore.core.llm_client import get_embedding
            try:
                hits = unified_search.search(query, get_embedding(query), {"doc_ids": sorted({h["doc_id"] for h in pool})}, len(pool) + 50)
            except Exception as exc:
                raise turn_ledger.StageFailure("retrieval", f"the fetched passages could not be ranked ({type(exc).__name__})", retryable=True, cause=exc) from exc
            rank = {(h.get("doc_id"), str(h.get("chunk_id"))): (i, h.get("score")) for i, h in enumerate(h for h in hits if not h.get("_outside_scope"))}
            ordered = sorted(pool, key=lambda h: rank.get((h.get("doc_id"), str(h.get("chunk_id"))), (10**9, None))[0])
            for h in ordered[:limit]:
                sc = rank.get((h.get("doc_id"), str(h.get("chunk_id"))), (None, None))[1]
                if num(sc):
                    h["score"] = sc
            drop |= {id(h) for h in ordered[limit:]}
            notes.append(f"{len(pool)} passages were fetched from {len({h['doc_id'] for h in pool})} documents, but only the {limit} most relevant to the question "
                         "are shown below; do not say anything about the rest, and say when part of what was retrieved is not shown.")
    chunks[:] = [h for h in chunks if id(h) not in drop]
    return notes


def _cap_assets_for_writer(assets: list[dict]) -> None:
    """Keeps at most RAGCORE_WRITER_MAX_ASSETS standalone table/figure hits (0 = all), the best-scored first; those with no score
    keep their place after the scored ones."""
    cap = config.RAGCORE_WRITER_MAX_ASSETS
    if not cap or len(assets) <= cap:
        return
    num = lambda v: isinstance(v, (int, float))
    scored = sorted([a for a in assets if num(a.get("score"))], key=lambda a: -a["score"])
    keep = {id(a) for a in (scored + [a for a in assets if not num(a.get("score"))])[:cap]}
    assets[:] = [a for a in assets if id(a) in keep]


def _assign_citation_indices(chunks: list[dict]) -> None:
    """Sorts `chunks` in place by score desc -- the SAME ordering webapp/
    server.py's _build_sources independently applies when building the
    UI's Sources panel from this exact list (exec_results["chunks"] IS
    evidence["chunks"], the same object, not a recomputed copy -- see
    _run_pipeline_inner) -- and stamps a 1-based _citation_index on each.

    This is what makes an inline [N] citation the synthesizer writes
    actually mean "source #N in the Sources panel/clickable citation chip
    in the UI": both sides read off the same index assigned here ONCE,
    rather than two independently-sorted/deduped orderings (one for the
    prompt, one for the UI) that could silently drift apart and point a
    citation at the wrong source. Called before the synthesizer ever sees
    the evidence -- see run_synthesizer's own use of it via
    _serialize_evidence_for_synthesizer's citation_index field."""
    chunks.sort(key=lambda h: -(h.get("score") or 0))
    for i, h in enumerate(chunks, start=1):
        h["_citation_index"] = i


def _clean_citations(answer: str, chunks: list[dict] | None = None) -> str:
    """Deterministic safety net, same spirit as this function's predecessor
    (_strip_inline_citation_brackets): _SYNTHESIZER_PROMPT's CITATIONS
    section now asks for a bare numeric marker, [3], referencing a hit's
    own citation_index (see _assign_citation_indices) -- a single integer
    is far harder for the model to garble than the old multi-field
    "[doc_id | doc_title | doc_type]" bracket ever was (which repeatedly,
    confirmed live, came out with literal "null" fields or leaked into
    sentences it was told not to appear in), but "harder to garble" isn't
    "impossible" -- this keeps a real [N] citation intact while stripping
    anything else bracket-shaped as a malformed leftover. This corpus's
    answers never legitimately use square brackets for anything else, and
    the old trailing "Evidence References:" section no longer exists in
    the prompt's expected format at all -- if the model still produces one
    out of old habit, it gets cut entirely rather than partially cleaned,
    since nothing downstream expects or renders it anymore.
    """
    marker = "Evidence References:"
    idx = answer.find(marker)
    body = answer if idx == -1 else answer[:idx]

    # Recover real citations written in a form other than [N] before
    # anything gets stripped -- confirmed live: the synthesizer wrote
    # "[62, 59, 61]" and doc_id brackets like "[CAN_01]", and both were
    # deleted outright as "malformed", losing real attributions and leaving
    # stray ",,." behind. A comma list becomes stacked markers; a bracket
    # that names a doc_id present in this turn's evidence becomes that
    # document's own (best-ranked) citation index. Anything that matches
    # nothing real is still dropped below, as before.
    body = re.sub(
        r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})+)\s*\]",
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")),
        body,
    )
    doc_index: dict[str, int] = {}
    for h in chunks or []:
        i = h.get("_citation_index")
        if not isinstance(i, int):
            continue
        for ident in (h.get("doc_id"), h.get("chunk_id")):
            key = str(ident).lower() if ident else None
            if key and (key not in doc_index or i < doc_index[key]):
                doc_index[key] = i
    if doc_index:
        def _to_index(m: re.Match) -> str:
            ident = re.sub(r"^(?:doc_id|chunk_id|doc|source)\s*[:=]\s*", "", m.group(1).strip(), flags=re.I).lower()
            return f"[{doc_index[ident]}]" if ident in doc_index else m.group(0)
        body = re.sub(r"\[\s*([^\[\]\d][^\[\]]{0,80}?)\s*\]", _to_index, body)
    # A bracketed list of document ids ("[UK-DFCMS-102983777, UK-GPIAR2-...]", confirmed live 2026-10-30, too long for
    # the malformed-bracket clean-up below) becomes the citation numbers of the ids that are sources; raw ids mean
    # nothing to a reader, so a list with none is dropped.
    def _id_list(m: re.Match) -> str:
        items = [re.sub(r"^(?:doc_id|chunk_id|doc|source)\s*[:=]\s*", "", x.strip(), flags=re.I).lower() for x in m.group(1).split(",")]
        if len(items) < 2 or any(" " in i or not i for i in items):
            return m.group(0)
        cited = "".join(f"[{n}]" for n in sorted({doc_index[i] for i in items if i in doc_index}))
        return f" {cited}" if cited else ""
    body = re.sub(r"\s*\[\s*([^\[\]]*,[^\[\]]*)\]", _id_list, body)

    # A bracket that repeats the figure just before it ("22 reports [22]") while source N does not state that figure is
    # the model formatting a count, not a citation -- confirmed live 2026-10-30: it put unrelated documents into the
    # references list. A source that does state the figure keeps its bracket: measured on 321 saved answers, most
    # "N ... [N]" matches were real citations ("22 months later [22]" from a source stating 22 months).
    by_index = {h["_citation_index"]: h for h in chunks or [] if isinstance(h.get("_citation_index"), int)}

    def _echo(m: re.Match) -> str:
        from ragcore.core.answer_numbers import evidence_numbers, normalize
        h = by_index.get(int(m.group(1)))
        if h is not None and normalize(m.group(1)) in evidence_numbers(_hit_texts(h)):
            return m.group(0)
        return m.group(1) + m.group(2)
    body = re.sub(r"(?<![\d.,])\b(\d{1,3})\b([^\[\]\n.]{0,40}?)\s*\[\1\]", _echo, body)
    # ...and a bracket naming no source at all ([0], or past the last source) cites nothing.
    real = set(by_index)
    if real:
        body = re.sub(r"\s*\[(\d{1,3})\]", lambda m: m.group(0) if int(m.group(1)) in real else "", body)

    def _clean_bracket(m: re.Match) -> str:
        inner = m.group(0).strip()
        if re.fullmatch(r"\[\d{1,3}\]", inner):
            return m.group(0)  # a real [N] citation -- keep it, including any leading whitespace this match captured
        return ""  # anything else bracket-shaped is a leftover malformed citation

    cleaned = _INLINE_CITATION_RE.sub(_clean_bracket, body)
    # A long run of stacked markers on one spot buries the grounding instead
    # of showing it -- confirmed live: "What does ISSAI stand for" came back
    # with 8 markers on one sentence because every retrieved passage repeated
    # the same definition, and a prompt rule against it didn't hold. Citation
    # numbers are assigned in relevance order (_assign_citation_indices), so
    # keeping the lowest numbers keeps the most relevant; every source is
    # still listed in the Sources panel.
    limit = config.RAGCORE_MAX_CITATIONS_PER_SPOT
    if limit > 0:
        def _trim_run(m: re.Match) -> str:
            nums = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d{1,3})\]", m.group(0))))
            return "".join(f"[{n}]" for n in sorted(nums)[:limit])
        cleaned = re.sub(r"(?:\[\d{1,3}\]){2,}", _trim_run, cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # stray space before punctuation left by a removed bracket
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.rstrip()


_CITE_NUM_RE = re.compile(r"\[(\d{1,3})\]")


def _citation_diversity_gap(
    answer_text: str, chunks: list[dict],
    top_pool: int = 20, min_available_docs: int = 4, min_ratio: float = 0.3,
) -> list[dict] | None:
    """
    A distinct failure mode from a retrieval/classification bug: retrieval
    can come back with excellent, directly relevant evidence spanning many
    distinct documents, and the synthesizer can still write an answer that
    only draws on one or two of them, falling back to an abstract
    restatement of a category/structure instead of actually populating it
    from what was retrieved. Confirmed live: "what Standards, Guidance
    should I read" retrieved 70 chunks across ISSAI-100/200/300/400/3000/
    4000 and a dozen+ GUID documents, but the actual answer named exactly
    one of them, spending the rest of the answer restating what each
    category abstractly "represents." A prompt instruction alone can't
    reliably guard against this -- it's a single LLM call's own judgment
    about how much of the evidence to use, and that judgment can go wrong
    even with a clear instruction telling it not to. This is a
    deterministic, measurable check instead: how many of the distinct
    documents in the top of the evidence pool did the answer actually
    cite (via its own [N] markers -- see _assign_citation_indices), vs how
    many were available.

    Only meaningful when the evidence itself is genuinely diverse (>=
    min_available_docs distinct documents in the top pool) -- a narrow
    query where the top evidence is legitimately 1-2 documents shouldn't
    be flagged just because there's nothing more to cite; that's a
    correct, complete answer, not an incomplete one.

    Returns None when there's no real gap (either not enough distinct docs
    available to expect more, or the answer already covers a healthy
    fraction of what's available), otherwise the list of NOT-yet-cited
    chunk dicts (one representative -- the highest-scored -- chunk per
    missing doc_id) for _revise_for_completeness to work from.
    """
    pool = [h for h in chunks if isinstance(h.get("_citation_index"), int) and h["_citation_index"] <= top_pool]
    if not pool:
        return None
    by_doc: dict[str, dict] = {}
    for h in pool:  # pool is already score-sorted (citation indices were assigned in score order)
        doc_id = h.get("doc_id")
        if doc_id and doc_id not in by_doc:
            by_doc[doc_id] = h
    if len(by_doc) < min_available_docs:
        return None

    cited_indices = {int(n) for n in _CITE_NUM_RE.findall(answer_text)}
    index_to_doc = {h["_citation_index"]: h.get("doc_id") for h in pool}
    cited_docs = {index_to_doc[i] for i in cited_indices if i in index_to_doc}

    if len(cited_docs) / len(by_doc) >= min_ratio:
        return None

    missing = [h for doc_id, h in by_doc.items() if doc_id not in cited_docs]
    return missing[:8]  # cap -- keeps the revision prompt compact; 8 fresh documents is plenty to fix a genuinely thin answer


_REVISION_SYSTEM_PROMPT = """You are revising your own previous answer to an audit-research question. The evidence you were given contained several directly relevant documents your previous answer never actually used -- it stayed abstract/generic instead of naming them and drawing on their content.

Revise the answer to substantively incorporate the specific documents listed below, citing each one by its own bracketed number exactly as shown (write it as a bare [N] inline after the sentence it supports -- never a doc_id or title in brackets). Keep everything in the previous answer that was already correct and well-supported; ADD to it, don't discard or rewrite what already worked. Do not pad -- every addition must be a real, concrete use of one of these documents (what it actually says, why it's relevant to the question), never just a restated list of titles or categories.

Plain text output, same format as before: an "Answer:" line, optionally followed by a "Key Insights:" section."""


def _revise_for_completeness(user_query: str, previous_answer: str, missing: list[dict]) -> str | None:
    """One extra, targeted completion -- not a fresh synthesis, not new
    retrieval (same evidence already fetched this turn) -- asking the
    model to go back and actually use the specific documents its first
    pass skipped. Returns None (caller keeps the original answer
    untouched) on any failure; this is a quality improvement on top of an
    already-valid answer, never something the user should be left with no
    answer over if it fails."""
    from ragcore.core import llm_client
    docs_block = "\n\n".join(
        f"[{h['_citation_index']}] {h.get('doc_title') or h.get('doc_id')} ({h.get('doc_id')}): "
        f"{(h.get('content') or '')[:600]}"
        for h in missing
    )
    user_prompt = (
        f"Original question: {user_query}\n\n"
        f"Your previous answer:\n{previous_answer}\n\n"
        f"Relevant documents your previous answer never used:\n{docs_block}\n\n"
        "Revise the answer now."
    )
    try:
        raw = llm_client.get_completion(
            system_prompt=_REVISION_SYSTEM_PROMPT, user_prompt=user_prompt,
            temperature=0.0, max_tokens=1800, bag="synthesize_revision",
        )
        return raw if isinstance(raw, str) and raw.strip() else None
    except Exception:
        logger.warning("_revise_for_completeness failed", exc_info=True)
        return None


_OUTPUT_LEAK_REVISION_PROMPT = """You are revising your own previous answer to an audit-research question. A review pass found specific problems in it: either a part of a drafted artifact (a matrix row, a list item, a section) that was left empty or filled with a placeholder when the evidence already given to you could have supplied real content, or markup that leaked through broken, unsafe, or malformed instead of rendering as intended.

Rewrite the FULL answer, fixing every problem listed below using the SAME evidence you already had (no new facts, nothing invented) -- fill any flagged gap with real, specific content drawn from that evidence.

For any flagged markup problem: a plain, well-formed, safe HTML tag (e.g. a line-break tag inside a table cell, the standard workaround for a cell that can't otherwise contain a line break) is fine and renders correctly here -- do not strip or avoid that kind of tag on its own account. Only remove or replace what was actually flagged: an unsafe/dangerous tag or attribute, a malformed or incomplete tag, or a stray internal-looking artifact that isn't meant for the reader. Replace it with either plain text, correct Markdown, or (if a line break inside a table cell is genuinely needed) the same safe line-break tag used correctly.

Keep everything else that was already correct and well-supported; this is a targeted fix, not a fresh rewrite from scratch.

Plain text output, same format as before: an "Answer:" line, optionally followed by a "Key Insights:" section."""


_SCOPE_OVERRULE_SIMILARITY = 0.60   # in-corpus test questions never scored below 0.595; off-topic ones had a median of 0.52


def _corpus_scope_probe(query: str) -> tuple[float, str] | None:
    """(best similarity, its document title) when the corpus holds a close match for the query, else None."""
    try:
        from ragcore.pipeline.ragcore_tools import search_all_corpora_chunks
        hits = search_all_corpora_chunks(query_text=query, top_k=5) or []
    except Exception:
        logger.warning("_corpus_scope_probe failed -- keeping the guardrail's verdict", exc_info=True)
        turn_ledger.degrade("corpus_scope_check", "the check of whether the corpus covers the question could not run",
                            "the out-of-scope verdict was not double-checked against the corpus")
        return None
    best = max(hits, key=lambda h: h.get("vector_similarity") or 0.0, default=None)
    if best and (best.get("vector_similarity") or 0.0) >= _SCOPE_OVERRULE_SIMILARITY:
        return best["vector_similarity"], best.get("doc_title") or best.get("doc_id") or ""
    return None


_FOLLOWUP_HEAD_RE = re.compile(r"\n+\s*\**follow[- ]up questions?\**:?\**\s*\n", re.IGNORECASE)


def _split_followups(answer: str) -> tuple[str, list[str]]:
    """The synthesizer ends with a "Follow-up questions:" list; the UI shows those as clickable suggestions,
    so they come out of the answer text (taken before any revision pass, which would not keep them)."""
    m = _FOLLOWUP_HEAD_RE.search(answer or "")
    if not m:
        return answer, []
    qs = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in answer[m.end():].splitlines()]
    qs = [q for q in qs if q.endswith("?") and 8 <= len(q) <= 200][:3]
    return answer[: m.start()].rstrip(), qs


# Things a reader should never see: how the system works inside, and answers that open with what is
# missing although they go on to cite real material. Deterministic, so a model's slip cannot pass unnoticed.
_INTERNAL_TERMS_RE = re.compile(
    r"\b(?:the |this )?(?:provided|retrieved|available|given|supplied) (?:evidence|documents?|context|information|"
    r"chunks?|passages?|search results?)\b|\bretrieved (?:evidence|chunks?|passages?|documents?)\b|\bchunks?\b|"
    r"\b(?:the |these )?(?:provided|retrieved|given|supplied) (?:sources?|counts?)\b|"
    r"\bdoc_id\b|\bNON_IFPP\b|\bframework_scope\b|\bifpp_category\b|\bcitation_index\b|\bkey[- ]summar(?:y|ies)\b",
    re.IGNORECASE)
_GAP_OPENING_RE = re.compile(r"^\W*(?:i (?:do not|don't|cannot|can't|could not|couldn't) (?:have|find|locate)|"
                             r"there (?:is|are) no (?:information|details|mention)|unfortunately|the (?:provided|available) )",
                             re.IGNORECASE)


def _voice_sentences(answer: str) -> list[str]:
    """The sentences of the answer that contain internal wording -- what a second, more specific revision quotes."""
    found = []
    for line in (answer or "").splitlines():
        for sent in re.split(r"(?<=[.!?])\s+", line):
            if _INTERNAL_TERMS_RE.search(sent) and sent.strip() not in found:
                found.append(sent.strip())
    return found[:5]


def _voice_problems(answer: str) -> list[str]:
    problems = sorted({m.group(0).strip() for m in _INTERNAL_TERMS_RE.finditer(answer or "")})
    out = [f"uses the system's internal wording {p!r} -- say it in the reader's terms or leave it out" for p in problems]
    if _GAP_OPENING_RE.match(answer or "") and len(set(_CITE_NUM_RE.findall(answer or ""))) >= 3:
        out.append("opens with what is missing although the answer goes on to give cited material -- open with "
                   "that material's direct answer and move the gap to one plain sentence at the end")
    return out


_VOICE_REVISION_PROMPT = """You are revising your own previous answer to an audit question for a working auditor. A check found the problems listed below. Rewrite the FULL answer fixing every one:
- the first sentence answers the question directly;
- nothing in the answer describes how the system found or holds its material -- state what the sources say, in the reader's own terms;
- anything missing is said once, plainly, at the end.
Keep every fact, figure and bracketed citation exactly as they are; add nothing new; do not shorten the substance.
Plain text output, same format as before: an "Answer:" line, optionally followed by a "Key Insights:" section."""


def _revise_voice(user_query: str, previous_answer: str, problems: list[str]) -> str | None:
    """One targeted rewrite, same shape as _revise_output_leak: None (keep the original) on any failure."""
    from ragcore.core import llm_client
    user_prompt = (f"Original question: {user_query}\n\nYour previous answer:\n{previous_answer}\n\n"
                   "Problems found:\n" + "\n".join(f"- {p}" for p in problems) + "\n\nRevise the answer now.")
    try:
        raw = llm_client.get_completion(system_prompt=_VOICE_REVISION_PROMPT, user_prompt=user_prompt,
                                        temperature=0.0, max_tokens=2400, bag="synthesize_revision")
        return raw if isinstance(raw, str) and raw.strip() else None
    except Exception:
        logger.warning("_revise_voice failed", exc_info=True)
        turn_ledger.degrade("voice_gate", "the rewrite that fixes wording problems could not run",
                            "the answer may still contain wording the voice check flagged")
        return None


# ── Numbers gate (see answer_numbers.py): every figure in the answer must be one its sources state. ──
_HIT_TEXT_FIELDS = ("content", "title", "subtitle", "heading_path", "doc_title", "country", "sai_name", "issai_number")
_ASSET_TEXT_FIELDS = ("caption", "table_markdown", "narration")
_COUNT_KEYS = ("document_count", "document_counts", "document_count_groups", "calculations")


def _hit_texts(h: dict) -> list:
    return [h.get(k) for k in _HIT_TEXT_FIELDS] + [a.get(k) for a in (h.get("assets") or []) for k in _ASSET_TEXT_FIELDS]


def _computed_results(strategy: dict, evidence: dict) -> dict:
    """The counts and calculations the answer step was given, as computed (strategy first, as run_synthesizer reads them)."""
    return {k: strategy.get(k) or evidence.get(k) for k in _COUNT_KEYS if strategy.get(k) or evidence.get(k)}


_FIELD_NAME_RE = re.compile(r"^[a-z][a-z_]*$")


def _labelled_figures(value, label: str | None = None, out: dict | None = None) -> dict:
    """Tallies in computed results that hold only for a label: a group entry's counts (its "value"), and numbers
    filed under a data key such as a year or a country name rather than a field name. {figure: {labels}}."""
    from ragcore.core.answer_numbers import normalize
    out = {} if out is None else out
    if isinstance(value, dict):
        own = str(value["value"]) if "value" in value and value["value"] is not None else label
        for k, v in value.items():
            key_label = own if _FIELD_NAME_RE.match(str(k)) else str(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if key_label is not None and (n := normalize(str(v))) is not None:
                    out.setdefault(n, set()).add(key_label)
            else:
                _labelled_figures(v, key_label, out)
    elif isinstance(value, list):
        for v in value:
            _labelled_figures(v, label, out)
    return out


def _computed_figures(value, label: str | None = None) -> list:
    """The figures in computed counts/calculations: numeric values, and the keys they are tallied under (a year, a
    country). Never the ids or titles listed beside them -- those name documents, they are not results, and their
    digits would let almost any small number pass as computed."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [] if label is not None else [str(value)]
    if isinstance(value, dict):
        own = str(value["value"]) if "value" in value and value["value"] is not None else label
        return [f for k, v in value.items() for f in _computed_figures(v, own if _FIELD_NAME_RE.match(str(k)) else str(k))]
    if isinstance(value, list):
        return [f for v in value for f in _computed_figures(v, label)]
    return []


_QUOTED_RE = re.compile(r'["\u201c\u201d]([^"\u201c\u201d]{12,200})["\u201c\u201d]')
_DOC_WORD_RE = re.compile(r"\b(report|audit|document|paper|study|review|handbook|guidance|guideline|standard|publication|manual)\b", re.I)


def _unmatched_quoted_titles(user_query: str, evidence: dict) -> list[str]:
    """Quoted strings of three or more words that read as a document title (the question speaks of a report, audit, document...)
    and match neither any retrieved document's title nor any retrieved passage's text. A title the question puts in quotes and the
    retrieval cannot find is a document the collection does not hold; without being told, the answer step answers with the nearest
    other document. A quoted phrase that occurs in a retrieved passage is a quotation, not a title, and is left alone."""
    if not config.RAGCORE_QUOTED_TITLE_CHECK:
        return []
    outside = _QUOTED_RE.sub(" ", user_query or "")
    if not _DOC_WORD_RE.search(outside):
        return []
    norm = lambda t: re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()
    chunks = evidence.get("chunks") or []
    titles = [set(norm(h.get("doc_title")).split()) for h in chunks]
    text = " ".join(norm(h.get("content")) for h in chunks)
    missing = []
    for q in _QUOTED_RE.findall(user_query or ""):
        words = norm(q).split()
        if len(words) < 3:
            continue
        w = set(words)
        if any(t and len(w & t) / len(w) >= 0.75 for t in titles) or norm(q) in text:
            continue
        missing.append(q.strip())
    return missing


def _weak_evidence_note(evidence: dict) -> str:
    """When even the closest retrieved passage is only loosely related to the question (best vector similarity under
    RAGCORE_WEAK_EVIDENCE_SIM), say so to the answer step so it states what the passages do and do not cover instead of
    building a confident answer on the nearest unrelated text. Measured: unanswerable questions (a country or report the
    corpus does not hold) sit mostly under 0.60, answerable ones mostly above. Off when the flag is off or when no hit
    carries a similarity (live-document or registry-only evidence)."""
    if not config.RAGCORE_WEAK_EVIDENCE_HEDGE:
        return ""
    sims = [h.get("vector_similarity") for h in (evidence.get("chunks") or []) if isinstance(h.get("vector_similarity"), (int, float))]
    if not sims or max(sims) >= config.RAGCORE_WEAK_EVIDENCE_SIM:
        return ""
    return ("The retrieved passages are only loosely related to the question (the closest match is weak). Say first what the "
            "question asks about and whether these passages actually address it; state only what they support, name what is "
            "missing, and do not fill the gap from general knowledge or from a different document, country or topic.")


def _registry_flag_note(user_query: str, evidence: dict) -> str:
    """The registry's own data flags (duplicate_of, needs_review, supersedes) for the documents the answer rests on and
    for the other documents of the same countries. Retrieval never returns a duplicate's or an excluded document's text,
    so questions about duplicates, mislabeled reports or renumbered standards otherwise get "no evidence"."""
    if not config.RAGCORE_REGISTRY_FLAG_NOTES:
        return ""
    from ragcore.db import registry
    ids = {h.get("doc_id") for h in (evidence.get("chunks") or []) if h.get("doc_id")}
    ids |= set(re.findall(r"\b[A-Z]{2,6}[-_ ]?\d{1,4}\b", user_query or ""))
    ids = {i.replace(" ", "").replace("-", "") if re.fullmatch(r"(GUID|ISSAI)[-_ ]?\d+", i) else i for i in ids}
    words = re.findall(r"[A-Za-z]+", user_query or "")
    named = {registry.resolve_country(" ".join(words[i:i + n])) for n in (1, 2, 3) for i in range(len(words) - n + 1)} - {None}
    try:
        rows = registry.flagged_documents(ids, countries=named)
    except Exception as exc:
        logger.warning("registry flag note skipped: %s", exc)
        turn_ledger.degrade("registry_notes", "the registry could not be read for duplicate, excluded or renamed documents",
                            "notes about duplicate, excluded or renamed documents are missing from the answer")
        return ""
    named_rows = []
    try:
        named_rows = registry.documents_named_in(user_query)
    except Exception as exc:
        logger.warning("registry named-document lookup skipped: %s", exc)
        turn_ledger.degrade("registry_named_documents", "the registry lookup of documents named in the question could not run",
                            "documents the question names may not have been identified from the registry")
    named_note = ""
    if named_rows:
        named_note = ("Registry records of documents the question names (the registry table's own values; a value the passages show "
                      "for the same document comes from the document metadata, so compare the two instead of calling either absent): "
                      + "\n" + "\n".join(f'- {r["doc_id"]} -- country {r.get("country") or "none recorded"}; collection {r.get("corpus")}; '
                                   f'year {r.get("publication_year") or "none recorded"}; kind {r.get("document_kind") or "none recorded"}; '
                                   f'title "{str(r.get("title") or "")[:90]}"' for r in named_rows) + "\n")
    if not rows:
        return named_note.strip()
    lines = []
    for r in rows:
        who = f'{r["doc_id"]} ({r.get("country") or "no country"}; "{str(r.get("title") or "")[:70]}")'
        facts = []
        if r.get("duplicate_of"):
            facts.append(f'{r["doc_id"]} is the COPY; the document it copies (the one kept and counted) is {r["duplicate_of"]}')
        if r.get("needs_review"):
            facts.append(f'review remark: {r["needs_review"]}')
        if r.get("supersedes"):
            facts.append(f'{r["doc_id"]} supersedes / renumbers: {r["supersedes"]}')
        lines.append(f"- {who}: " + "; ".join(facts))
    return named_note + ("Registry data flags for the documents involved (the corpus's own records; they are not in the retrieved passages). "
            "One record per line; read each line on its own, and keep the copy and the original apart:\n" + "\n".join(lines)
            + "\nUse them when the question is about duplicates, mislabeled or wrongly attributed reports, or renumbered/superseded "
            "standards, and say they come from the registry. A document recorded as a copy is not a separate report, and one whose "
            "review remark says its text belongs to another report is not that country's report.")


def _split_findings(text: str) -> tuple[str, str | None]:
    """(answer, findings). With facts-first on, the writer's reply is "Findings: ... Answer: ..."; only the answer is shown.
    A reply that opens with Findings but never reaches "Answer:" is a failed writing step, not something to show."""
    if not re.match(r"(?is)^\W*(findings|asked)\W*:", text or ""):
        return text, None
    m = re.search(r"(?im)^\W*answer\W*:\s*", text)
    if not m:
        # The writer is told that for a source that is not in the library its "not found" statement IS the answer and is shown instead
        # of the Answer section, so a reply that ends at that Source line is complete, not a failed writing step.
        sm = re.search(r"(?im)^\W*source\W*:\s*not found\s*[-\u2013\u2014:]\s*(.+)$", text)
        if sm and len(sm.group(1).strip()) > 20:
            return sm.group(1).strip(), text.strip()
        raise turn_ledger.StageFailure("synthesize", "the written reply had its working sections but no answer", retryable=True)
    return text[m.end():].strip(), text[:m.start()].strip()


def _apply_source_line(answer: str, findings: str | None) -> tuple[str, str | None]:
    """The writer's own declaration of the named source's status (first line of its Findings). "not found - <statement>" makes the
    statement the whole answer (a report that is not in the library must not be answered with other documents' content);
    "found but attributed differently - <correction>" puts the correction first. Anything else leaves the answer as written."""
    m = re.search(r"(?im)^\W*source\W*:\s*(.*)$", findings or "")
    if not m:
        return answer, None
    line = m.group(1).strip()
    stmt = re.split(r"\s[-\u2013\u2014:]\s|[\u2013\u2014]", line, maxsplit=1)
    stmt = stmt[1].strip() if len(stmt) > 1 else ""
    low = line.lower()
    if low.startswith("not found") and len(stmt) > 20:
        return stmt, "not_found"
    if low.startswith("found but") and len(stmt) > 20:      # attributed differently, or the question's own claim differs from the sources
        return stmt + "\n\n" + answer, "found_but_differs"
    return answer, None


def _numbers_evidence(user_query: str, evidence: dict, strategy: dict, conversation_history) -> tuple:
    """(figures per citation index, figures always allowed), from what the answer step read: each passage's text,
    tables and titles; the computed counts/calculations, the question and the conversation."""
    from ragcore.core.answer_numbers import evidence_numbers
    chunks = evidence.get("chunks") or []
    by_citation = {h["_citation_index"]: evidence_numbers(_hit_texts(h)) for h in chunks if isinstance(h.get("_citation_index"), int)}
    computed = _computed_results(strategy, evidence)
    counted = {k: v for k, v in computed.items() if k != "calculations"}
    always = evidence_numbers([user_query, *_computed_figures(counted), *_combined_figures(computed)]
                              + [m.get("content") for m in (conversation_history or []) if isinstance(m, dict)])
    # A calculation tool computes from whatever inputs the model hands it, so its result is evidence only when those
    # inputs are themselves supported -- confirmed live 2026-10-30: an unsupported "11" (the count was 7) went in and
    # an unsupported percentage came out looking computed.
    stated = always.union(*by_citation.values())
    for calc in computed.get("calculations") or []:
        inputs = evidence_numbers(_computed_figures(calc.get("arguments") or {}))
        if inputs <= stated:
            always |= evidence_numbers(_computed_figures(calc.get("result")))
        else:
            logger.warning("numbers gate: %s inputs %s are not stated by any source -- its result is not evidence",
                           calc.get("tool"), sorted(inputs - stated))
    labelled = _labelled_figures(counted)
    for figure, labels in _year_labels(computed).items():
        labelled.setdefault(figure, set()).update(labels)
    return by_citation, always, _document_names(evidence, strategy), labelled


def _year_labels(computed: dict) -> dict:
    """Cumulative year tallies hold only for their year: "in or after Y" also reads as "after Y-1", "in or before Y"
    as "before Y+1", so each tally is bound to both spellings of its boundary. Left unbound, dozens of tallies made
    almost any figure look computed (confirmed live 2026-10-30: a wrong sum of country counts passed)."""
    from ragcore.core.answer_numbers import normalize
    from ragcore.pipeline.ragcore_agents import year_cumulatives
    counted = [dc for dc in (computed.get("document_counts") or []) if isinstance(dc, dict)]
    out: dict = {}
    for yc in year_cumulatives(counted):
        for y, n in yc["from"].items():
            out.setdefault(normalize(str(n)), set()).update({str(y), str(y - 1)})
        for y, n in yc["until"].items():
            out.setdefault(normalize(str(n)), set()).update({str(y), str(y + 1)})
    return out


def _combined_figures(computed: dict) -> list[str]:
    """The combined total and country union the answer step is given for a count over several corpora
    (ragcore_agents._combined_count_line) -- computed results too, so the numbers check must accept them."""
    counted = [dc for dc in (computed.get("document_counts") or [])
               if isinstance(dc, dict) and isinstance(dc.get("unique_document_count"), int)]
    from ragcore.pipeline.ragcore_agents import count_shares, year_cumulatives
    shares = [f for sh in count_shares(counted) for f in (str(sh["part"]), str(sh["whole"]), str(sh["percent"]))]
    shares += [str(yc["no_year"]) for yc in year_cumulatives(counted) if yc["no_year"]]  # year tallies are label-bound, see _year_labels
    if len(counted) < 2 or len({dc.get("corpus") for dc in counted}) < len(counted):
        return shares
    countries = {c for dc in counted for c in (dc.get("unique_countries") or []) if c}
    return [str(sum(dc["unique_document_count"] for dc in counted)), str(len(countries))] + shares


def _document_names(evidence: dict, strategy: dict) -> list[str]:
    """Titles and ids of every document the answer step was given -- the passages' and those listed in computed
    count results -- so the numbers check can tell a name that contains digits from a figure."""
    names = []
    for h in evidence.get("chunks") or []:
        names += [str(h.get(k)) for k in ("doc_title", "doc_id", "title") if h.get(k)]

    def walk(value):
        if isinstance(value, dict):
            names.extend(str(value.get(k)) for k in ("doc_title", "doc_id", "doc_name") if value.get(k))
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                if isinstance(v, str):
                    names.append(v)  # document_ids lists
                else:
                    walk(v)
    walk(_computed_results(strategy, evidence))
    return names


_NUMBERS_REVISION_PROMPT = """You are revising your own previous answer to an audit question. A check compared every figure in the answer with the sources it was written from and found the figures listed below that those sources do not state as written. For each one, using only the source text shown with it:
- if a source states the right figure, write exactly that figure as the source gives it;
- if the figure is the result of a calculation on source figures, keep the figure and show the calculation with the exact source figures beside it, so the reader sees both the result and how it was reached;
- if the figure is right but the source cited for that sentence does not state it, cite the source that does;
- if the source figure counts or measures something other than what the sentence says, correct the sentence so it says what the source figure counts or measures;
- if no source supports it, remove the figure or the claim that depends on it.
Change nothing beyond what these corrections need: keep every other sentence, figure and bracketed citation exactly as it is, and add nothing new.
Output only the corrected answer as the reader will see it -- no notes about what was changed or why.
Plain text output, same format as before: an "Answer:" line, optionally followed by a "Key Insights:" section."""


def _revise_numbers(user_query: str, previous_answer: str, problems: list[dict], evidence: dict, strategy: dict) -> str | None:
    """One targeted rewrite with, for each unsupported figure, the source text that bears on it: the passages its
    sentence cites, any passage that states that value, and the computed counts/calculations. Same shape as the
    other revision gates: None (keep the original) on any failure."""
    from ragcore.core import llm_client
    from ragcore.core.answer_numbers import evidence_numbers, figures_near, normalize
    by_index = {h["_citation_index"]: h for h in (evidence.get("chunks") or []) if isinstance(h.get("_citation_index"), int)}
    values_of = {i: evidence_numbers(_hit_texts(h)) for i, h in by_index.items()}

    def label(i: int) -> str:
        h = by_index[i]
        return f"[{i}] {h.get('doc_title') or h.get('doc_id')}"

    def source_text(h: dict) -> str:
        return "\n".join(str(t) for t in _hit_texts(h) if t)

    blocks = []
    for p in problems[:8]:
        value = normalize(p["number"])
        lines = [f'Figure "{p["number"]}" in: "{p["sentence"][:400]}"']
        for i in [i for i in p.get("cited") or [] if i in by_index][:3]:
            figs = figures_near(source_text(by_index[i]))
            lines.append(f"  Cited source {label(i)} states: " + (" | ".join(figs) if figs else "(no figures)"))
        stating = [i for i, vals in values_of.items() if value in vals][:3]
        for i in stating:
            lines.append(f"  Source {label(i)} states this value: " + " | ".join(figures_near(source_text(by_index[i]), {value}, limit=3)))
        if not stating and not p.get("cited"):
            lines.append("  No source states this value.")
        blocks.append("\n".join(lines))
    computed = _computed_results(strategy, evidence)
    if computed:
        trimmed = json.loads(json.dumps(computed, default=str))
        for entry in (trimmed if isinstance(trimmed, list) else [trimmed]):
            for v in (entry.values() if isinstance(entry, dict) else []):
                for item in (v if isinstance(v, list) else [v]):
                    if isinstance(item, dict):
                        item.pop("documents", None)
                        item.pop("document_ids", None)
        blocks.append("Computed counts and calculations (exact):\n" + json.dumps(trimmed, ensure_ascii=False, default=str)[:3000])
    user_prompt = (f"Original question: {user_query}\n\nYour previous answer:\n{previous_answer}\n\n"
                   "Figures the sources do not state as written:\n" + "\n\n".join(blocks) + "\n\nRevise the answer now.")
    try:
        raw = llm_client.get_completion(system_prompt=_NUMBERS_REVISION_PROMPT, user_prompt=user_prompt,
                                        temperature=0.0, max_tokens=2400, bag="synthesize_revision")
        return raw if isinstance(raw, str) and raw.strip() else None
    except Exception:
        logger.warning("_revise_numbers failed", exc_info=True)
        turn_ledger.degrade("numbers_gate", "the rewrite that fixes unsupported figures could not run",
                            "some figures in the answer may not be stated by the sources")
        return None


def _revise_output_leak(user_query: str, previous_answer: str, problems: list[str]) -> str | None:
    """One extra, targeted completion -- same shape and same reasoning as
    _revise_for_completeness above (not a fresh synthesis, not new
    retrieval -- the same evidence already fetched this turn is implicitly
    still what the model draws on, since this is a revision of its own
    prior answer, not a new question). Returns None (caller keeps the
    original answer untouched) on any failure -- this is a quality
    improvement on top of an already-valid answer, never something the
    user should be left with no answer over if it fails."""
    from ragcore.core import llm_client
    problems_block = "\n".join(f"- {p}" for p in problems)
    user_prompt = (
        f"Original question: {user_query}\n\n"
        f"Your previous answer:\n{previous_answer}\n\n"
        f"Problems found in that answer:\n{problems_block}\n\n"
        "Revise the answer now."
    )
    try:
        raw = llm_client.get_completion(
            system_prompt=_OUTPUT_LEAK_REVISION_PROMPT, user_prompt=user_prompt,
            temperature=0.0, max_tokens=1800, bag="synthesize_revision",
        )
        return raw if isinstance(raw, str) and raw.strip() else None
    except Exception:
        logger.warning("_revise_output_leak failed", exc_info=True)
        return None


def _init_filter_metadata_cache() -> None:
    """
    ragcore_filter_normalizer.normalize_filters() fuzzy-matches extracted
    entities (e.g. "ANAO" -> "Australian National Audit Office") against
    real DB values, but only once its module-level MetadataCache is
    populated via initialize_metadata_cache(). Nothing in the live pipeline
    called that before -- confirmed as the root cause of a real zero-result
    run: build_filters passed "ANAO" straight through unmatched, and
    ragcore_db_client's exact `sai_name = %s` comparison against
    "Australian National Audit Office" never matched anything. One-time
    startup cost (5 DISTINCT queries); failures are logged and swallowed --
    normalize_filters already degrades gracefully to raw-value passthrough
    if the cache stays empty, same as before this fix existed.
    """
    try:
        from ragcore.db import ragcore_db_client
        from ragcore.retrieval.ragcore_filter_normalizer import initialize_metadata_cache
        initialize_metadata_cache(ragcore_db_client)
        logger.info("Filter metadata cache initialized (country/sai_name/doc_type/audit_type/language fuzzy-matching now live)")
    except Exception:
        logger.exception("Failed to initialize filter metadata cache -- filters will pass through unmatched")

    try:
        from ragcore.db import standards_db_client
        from ragcore.retrieval.ragcore_filter_normalizer import initialize_standards_metadata_cache
        initialize_standards_metadata_cache(standards_db_client)
        logger.info("STANDARDS filter metadata cache initialized (document_type/issai_number/layer/audit_type fuzzy-matching now live)")
    except Exception:
        logger.exception("Failed to initialize STANDARDS filter metadata cache -- standards filters will pass through unmatched")

    try:
        from ragcore.db import envaudit_db_client
        from ragcore.retrieval.ragcore_filter_normalizer import initialize_envaudit_metadata_cache
        initialize_envaudit_metadata_cache(envaudit_db_client)
        logger.info("ENVAUDIT filter metadata cache initialized (country/sai_name/doc_type/audit_type/domain/domain_code fuzzy-matching now live)")
    except Exception:
        logger.exception("Failed to initialize ENVAUDIT filter metadata cache -- envaudit filters will pass through unmatched")

    try:
        from ragcore.db import ragcore_manuals_db_client
        from ragcore.retrieval.ragcore_filter_normalizer import initialize_ragcore_manuals_metadata_cache
        initialize_ragcore_manuals_metadata_cache(ragcore_manuals_db_client)
        logger.info("RAGCORE_manuals filter metadata cache initialized (doc_id/doc_title/published_on/section_level fuzzy-matching now live)")
    except Exception:  # fallback-ok: the failed load leaves the cache marked not loaded, and every manuals filter match then records a degraded turn event
        logger.exception("Failed to initialize RAGCORE_manuals filter metadata cache -- ragcore_manuals filters will pass through unmatched")


_init_filter_metadata_cache()

_CYAN, _GREEN, _YELLOW, _BOLD, _RESET = "\033[96m", "\033[92m", "\033[93m", "\033[1m", "\033[0m"


def _collect_strategy_from_tool_calls(tool_calls: list[dict]) -> dict:
    """
    Walks executor_agent's tool_calls (get_document_count,
    calculate_*) and assembles the planning output the synthesizer stage
    needs. build_filters/generate_search_queries no longer run here -- they
    happen as deterministic pre-steps before the executor even starts (see
    run_pipeline) -- so norm_filters/generated_queries are seeded by the
    caller, not extracted from these tool_calls.
    """
    document_count: dict | None = None
    document_counts: list[dict] = []
    document_count_groups: list[dict] = []
    calculations: list[dict] = []
    errors: list[dict] = []

    for call in tool_calls or []:
        tool_name = call.get("tool")
        outcome = call.get("result") or {}
        if not outcome.get("success"):
            errors.append({"tool": tool_name, "error": outcome.get("error")})
            continue
        value = outcome.get("result")

        if tool_name == "get_document_count" and isinstance(value, dict):
            # A mixed-corpus count question (e.g. "how many audit reports
            # from the US" with no corpus named) legitimately makes the
            # executor call this once PER corpus -- confirmed live not to
            # be rare (see ragcore_agents._EXECUTOR_PROMPT's own instruction
            # to do exactly that). Keep every call, not just the last one
            # -- collapsing to a single dict here silently dropped every
            # corpus but the last-called one from the synthesizer's view.
            document_count = value
            document_counts.append(value)
        elif tool_name == "get_document_count_by_group" and isinstance(value, dict):
            document_count_groups.append(value)
        elif tool_name and tool_name.startswith(("calculate_", "apply_")):
            calculations.append({"tool": tool_name, "result": value, "arguments": call.get("arguments")})

    return {
        "document_count": document_count,
        "document_counts": document_counts,
        "document_count_groups": document_count_groups,
        "calculations": calculations,
        "errors": errors,
    }


# search_chunks/search_standards_chunks/search_envaudit_chunks are each scoped to
# one corpus already, so their own hits never carry source_corpus (only
# search_all_corpora_chunks's pooled merge sets that per-hit) -- this is
# the same mapping used to infer it for those three instead.
_SINGLE_CORPUS_TOOL_CORPUS = {
    "search_chunks": "ragcore",
    "search_standards_chunks": "standards",
    "search_envaudit_chunks": "envaudit",
    "search_ragcore_manuals_chunks": "ragcore_manuals",
}


def _collect_evidence_from_tool_calls(tool_calls: list[dict]) -> dict:
    """
    Walks the EXECUTOR agent's tool_calls -- the RAGCORE retrieval tools
    (search_chunks, search_chunks_by_group, search_asset_narrations,
    list_minio_files), the STANDARDS ones (search_standards_chunks,
    search_standards_chunks_by_group, search_standards_asset_narrations,
    get_related_pronouncements), the ENVAUDIT ones (search_envaudit_chunks,
    search_envaudit_asset_narrations), the corpus-agnostic get_document_count
    (takes corpus="ragcore"/"standards"/"envaudit"), and the corpus-agnostic
    get_chunk_content (auto-routes by doc_id across every corpus, incl.
    the 7 working groups -- see ragcore_tools.py's own docstring on it) --
    all retrieval tools now live on the executor; the synthesizer has none)
    and assembles the evidence bundle the synthesizer stage summarizes from.

    Chunks from every corpus share one chunks_by_key/chunk_order structure,
    deduped by (doc_id, chunk_id) -- doc_ids are disjoint across all of them
    (RAGCORE doc_ids never collide with STANDARDS ones like "GUID5100"/
    "issai300", ENVAUDIT ones like "IND_01", or any working group's), so this
    is safe without a separate namespace. A get_chunk_content result MERGES
    into its matching search hit (replacing the key-summary with the real
    full text and flagging _diverted_to_full_text=True) rather than
    appearing as a separate entry -- the "switch diversion" pattern's
    evidence-assembly side, now happening once here instead of being
    re-read by the synthesizer's own tool-calling loop every turn.

    related_pronouncements is a genuinely new evidence type (no RAGCORE
    equivalent) -- the real citation-graph chain get_related_pronouncements
    found, kept as its own list so the synthesizer can cite it explicitly
    (see _serialize_evidence_for_synthesizer) rather than losing it by
    trying to force it into the chunk shape.
    """
    chunks_by_key: dict[tuple, dict] = {}
    chunk_order: list[tuple] = []
    assets: list[dict] = []
    minio_files: list[dict] = []
    document_count: dict | None = None
    document_counts: list[dict] = []
    document_count_groups: list[dict] = []
    related_pronouncements: list[dict] = []
    available_live_documents: list[dict] = []
    errors: list[dict] = []

    def _attach_asset_refs(hit: dict) -> None:
        for a in hit.get("assets") or []:
            assets.append({**a, "doc_id": hit.get("doc_id"), "chunk_id": hit.get("chunk_id")})

    for call in tool_calls or []:
        tool_name = call.get("tool")
        outcome = call.get("result") or {}
        if not outcome.get("success"):
            errors.append({"tool": tool_name, "error": outcome.get("error")})
            continue
        value = outcome.get("result")

        if tool_name in ("search_chunks", "search_standards_chunks", "search_envaudit_chunks", "search_ragcore_manuals_chunks", "search_all_corpora_chunks", "search_live_chunks", "get_full_live_document") and isinstance(value, list):
            for hit in value:
                key = (hit.get("doc_id"), hit.get("chunk_id"))
                if key not in chunks_by_key:
                    chunk_order.append(key)
                    chunks_by_key[key] = hit
                    # source_corpus is only set by search_all_corpora_chunks's
                    # own merge (it pools all three); a single-corpus tool's
                    # hits don't carry it, so it's inferred from which tool
                    # produced them instead. Used by
                    # _downgrade_low_rank_full_content_hits to know which
                    # hits have a real key_summary fallback to downgrade to
                    # (RAGCORE only, for now -- see that function's docstring).
                    hit["_corpus"] = hit.get("source_corpus") or _SINGLE_CORPUS_TOOL_CORPUS.get(tool_name)
                    if tool_name in ("search_live_chunks", "get_full_live_document"):
                        hit["_live"] = True
                # Every hit already carries its real table/figure content
                # under "assets" (see ragcore_db_client._attach_assets /
                # standards_db_client._attach_assets).
                _attach_asset_refs(hit)
        elif tool_name in ("search_chunks_by_group", "search_standards_chunks_by_group") and isinstance(value, dict):
            # Different shape from a flat search -- {"groups": [{"hits": [...]}, ...]}
            # -- flatten into the same chunks_by_key/chunk_order structure so
            # downstream synthesis and the UI's sources list treat a
            # by_group hit identically to an ordinary search hit (same
            # dedup-by-(doc_id,chunk_id), same asset extraction).
            for group in value.get("groups") or []:
                for hit in group.get("hits") or []:
                    key = (hit.get("doc_id"), hit.get("chunk_id"))
                    if key not in chunks_by_key:
                        chunk_order.append(key)
                        chunks_by_key[key] = hit
                    _attach_asset_refs(hit)
        elif tool_name in ("get_chunk_content", "get_live_chunk_content") and isinstance(value, dict):
            key = (value.get("doc_id"), value.get("chunk_id"))
            if key in chunks_by_key:
                chunks_by_key[key] = {**chunks_by_key[key], **value, "_diverted_to_full_text": True}
            else:
                chunk_order.append(key)
                chunks_by_key[key] = {**value, "_diverted_to_full_text": True}
            _attach_asset_refs(value)
        elif tool_name == "get_full_document" and isinstance(value, dict):
            # {"doc_id", <doc-level fields>, "chunks": [...], "total_chunks",
            # "truncated"} -- see ragcore_tools.get_full_document's docstring.
            # Doc-level fields (doc_title/country/etc.) live ONCE at the top
            # of `value`, not repeated on every chunk (see ragcore_db_client.
            # _hoist_doc_level_fields's docstring for why -- cuts what this
            # tool costs the executor's own LLM call by well over half for a
            # large document). Re-spread them onto each chunk here, in pure
            # Python, AFTER the LLM has already seen and paid for only the
            # compact form -- so every hit still merges into chunks_by_key/
            # chunk_order exactly like a search hit would (identical dedup,
            # identical asset extraction, fully populated for the
            # synthesizer/citation machinery downstream). total_chunks/
            # truncated aren't per-chunk, so they're not carried through
            # here -- get_full_document no longer caps the chunk count at
            # all (see its own docstring), so "truncated" is always False.
            doc_meta = {k: v for k, v in value.items() if k not in ("chunks", "total_chunks", "truncated")}
            for raw_hit in value.get("chunks") or []:
                hit = {**doc_meta, **raw_hit}
                key = (hit.get("doc_id"), hit.get("chunk_id"))
                if key not in chunks_by_key:
                    chunk_order.append(key)
                    chunks_by_key[key] = hit
                _attach_asset_refs(hit)
        elif tool_name == "get_chunk_assets" and isinstance(value, list):
            assets.extend(value)
        elif tool_name == "list_live_documents" and isinstance(value, list):
            # Never a chunk hit -- {doc_id, filename, status, in_this_session,
            # ...} shape (see ragcore_tools._build_live_tools). Kept as its own
            # evidence field so the synthesizer can actually tell the user
            # what documents exist and ask them to pick, instead of this
            # silently vanishing the way it did before this field existed
            # (confirmed live: a real gap-filler call to list_live_documents
            # produced zero visible effect on the synthesized answer, because
            # nothing downstream ever looked at this tool's result shape).
            available_live_documents.extend(value)
        elif tool_name == "attach_live_document" and isinstance(value, dict) and value.get("success"):
            available_live_documents.append({
                "doc_id": value.get("doc_id"), "filename": value.get("filename"),
                "status": "ready", "in_this_session": True, "just_attached": True,
            })
        elif tool_name in ("search_asset_narrations", "search_standards_asset_narrations", "search_envaudit_asset_narrations", "search_live_asset_narrations") and isinstance(value, list):
            assets.extend(value)
        elif tool_name == "get_document_count" and isinstance(value, dict):
            # get_document_count is now ONE tool for all three corpora
            # (corpus="ragcore"/"standards"/"envaudit" argument -- see ragcore_tools.
            # get_document_count's docstring for why this was merged from
            # three separately-named tools: name drift between this
            # function and _collect_strategy_from_tool_calls's own,
            # separate tool-name matching was a real, confirmed-live bug).
            # A mixed-corpus count question makes the executor call this
            # once PER corpus (see ragcore_agents._EXECUTOR_PROMPT) --
            # confirmed live via a real query ("how many audit reports come
            # from the United States") that this is NOT rare: the executor
            # correctly called get_document_count for ragcore AND envaudit, but
            # keeping only "whichever came back most recently" silently
            # dropped the ragcore count from the synthesizer's view entirely,
            # so the final answer only ever reported envaudit's number. Keep
            # every call now (document_counts), not just the last one.
            document_count = value
            document_counts.append(value)
        elif tool_name == "get_document_count_by_group" and isinstance(value, dict):
            # Same "keep every call, tool name matched exactly once" rule
            # as get_document_count just above -- see ragcore_tools.
            # get_document_count's own docstring for why relying on this
            # exact tool-name match (not e.g. a generic "*count*" pattern)
            # is what closes the name-drift bug class this collector
            # exists to avoid.
            document_count_groups.append(value)
        elif tool_name == "list_minio_files" and isinstance(value, list):
            minio_files.extend(value)
        elif tool_name == "get_related_pronouncements" and isinstance(value, dict):
            related_pronouncements.append(value)

    return {
        "chunks": [chunks_by_key[k] for k in chunk_order],
        "assets": assets,
        "document_count": document_count,
        "document_counts": document_counts,
        "document_count_groups": document_count_groups,
        "minio_files": minio_files,
        "related_pronouncements": related_pronouncements,
        "available_live_documents": available_live_documents,
        "errors": errors,
    }


def _downgrade_low_rank_full_content_hits(chunks: list[dict]) -> None:
    """
    "full_content" mode's own cost control -- mutates `chunks` in place.
    Confirmed live as a real problem: a turn with two search calls (one per
    generated-query variant) merged up to ~100 distinct hits, and full_content
    mode gave every single one its raw chunk content regardless of rank,
    costing ~138K characters (~38K tokens) of synthesizer input for a query
    whose real answer lived in 4 documents. The fix isn't a blind top_k cut
    (risks silently losing a genuinely relevant but lower-ranked hit -- the
    exact failure key_summary mode's unreliable "should I divert to full
    content" judgment call already causes) and isn't a flat total-character
    budget either (same silent-loss risk, just relocated). Instead: every
    hit still reaches the synthesizer with real, on-topic text -- only the
    top config.RAGCORE_FULL_CONTENT_TOP_N (by score, across the whole turn's
    merged evidence, not per search call) keep their full raw content; every
    hit below that gets downgraded to its key_summary (the same real,
    accurate text key_summary mode already relies on for everything) rather
    than dropped or blanked.

    RAGCORE-only for now: key_audit_chunks is the one summary table that's
    actually populated (ENVAUDIT's own equivalent exists but is still empty --
    see envaudit_db_client.py's module docstring -- and STANDARDS has no
    key_summary table at all), so an STANDARDS/ENVAUDIT hit ranked below the
    cutoff keeps its full content untouched rather than being downgraded to
    a summary that doesn't exist. This also means _corpus (set during
    merge in _collect_evidence_from_tool_calls) must be present -- a hit
    from any other source (a get_full_document spread, a live-document
    hit) has no _corpus and is left untouched.

    Never touches a hit the executor itself already fetched full content
    for via get_chunk_content (_diverted_to_full_text=True) -- that was a
    deliberate, already-paid-for decision, not something this should undo.

    This is the same downgrade ragcore_tools.search_chunks/
    search_all_corpora_chunks already apply to their OWN result, once each
    -- reused here (via ragcore_tools.downgrade_low_rank_hits_to_key_summary)
    as the stricter, FINAL pass across a whole turn's merged evidence. That
    per-call pass alone isn't enough on its own: two calls in one turn (one
    per generated-query variant, say) would each keep their own top N in
    full, letting up to 2*N full-text hits reach the synthesizer even
    though only the true top N across BOTH calls should. This composes
    safely with hits a per-call pass already downgraded -- re-fetching an
    already-downgraded hit's key_summary is idempotent, just a redundant
    lookup.
    """
    if config.RAGCORE_RETRIEVAL_MODE != "full_content":
        return
    from ragcore.pipeline.ragcore_tools import downgrade_low_rank_hits_to_key_summary
    downgraded = downgrade_low_rank_hits_to_key_summary(chunks, config.RAGCORE_FULL_CONTENT_TOP_N)
    if downgraded:
        logger.debug(
            "full_content mode: downgraded %d low-rank RAGCORE hits to key_summary (final cross-call pass, top %d kept in full)",
            downgraded, config.RAGCORE_FULL_CONTENT_TOP_N,
        )


_SEARCH_TOOL_NAMES = {"search_all_corpora_chunks", "search_chunks", "search_standards_chunks", "search_envaudit_chunks", "search_ragcore_manuals_chunks"}


def _make_tool_call_entry(tool_name: str, func, kwargs: dict) -> dict:
    """Same {"tool", "arguments", "result": {"success", "result"|"error"}}
    shape a real Agent-produced tool_calls entry has, so a deterministically
    -injected call downstream code (_collect_evidence_from_tool_calls,
    Phoenix tracing, the
    webapp's tool-calls panel) can't tell apart from one the executor
    actually chose to make itself."""
    try:
        result = func(**kwargs)
        return {"tool": tool_name, "arguments": kwargs, "result": {"success": True, "result": result}}
    except Exception as exc:  # noqa: BLE001
        return {"tool": tool_name, "arguments": kwargs, "result": {"success": False, "error": repr(exc)}}


def _run_comparison_entities_split(
    comparison_entities: list[dict], corpora: list[str], query_type: str | None,
    generated_queries, live_scope, restrict_to_live: bool, on_event,
) -> dict:
    """
    Split an N-way comparison OR any N-part query the understander marked as
    independently retrievable (comparison_entities now covers both -- see
    _UNDERSTANDER_PROMPT's COMPARISONS AND MULTI-PART QUERIES section) into N
    parallel, single-part executor calls instead of one executor handling
    every part in one growing conversation. Confirmed live as the fix for
    two compounding bugs a 6-country comparison hit: the executor's own
    context blew the model's 131K-token window (all 6 entities' tool
    results piling into one shared conversation), and wall-clock time scaled
    with N since a single executor's tool calls run sequentially. Each
    sub-call here only ever holds ONE part's evidence, so its own context
    stays bounded regardless of N, and running the N calls concurrently
    keeps wall-clock time from scaling with N either -- the same fix, from
    two different angles. The same mechanism generalizes cleanly to a
    multi-part (not literally comparative) query for the same reason: each
    part's retrieval is independent of the others', so splitting it off into
    its own bounded sub-conversation costs nothing and the merged tool_calls
    still all reach the ONE synthesis call with full raw evidence -- unlike
    a design that has each part's mini-agent hand back only a condensed
    summary, this never gives synthesis less than the real underlying
    evidence to check its answer against.

    Each sub-call gets the plain, unscaled max_iter default (it's doing one
    entity's worth of work now, not N's) and is told to keep its own
    retrieval width modest, since its evidence still gets merged with every
    other entity's before the one final synthesis call -- splitting the
    EXECUTOR'S OWN context doesn't shrink the total evidence volume that
    step receives on its own; N entities each requesting the widest
    possible top_k would still risk overflowing that combined step even
    though no single sub-call's own context does.

    Downstream code (_fill_retrieval_gaps, _collect_evidence_from_tool_calls,
    _assign_citation_indices, run_synthesizer) is untouched -- it already
    only ever consumes a flat tool_calls list, however it was produced.
    """
    def _run_one(entity: dict) -> dict:
        label = entity.get("label") or str(entity.get("entities") or entity)
        entity_filters = entity.get("norm_filters") or {}
        # Same real-world value, resolved separately per corpus (see
        # ragcore_agents._resolve_side_cross_corpus_filters) -- confirmed
        # live as a real bug without this: a "United Kingdom" side's
        # RAGCORE-resolved filter (country="UK", RAGCORE's own real spelling)
        # was being applied to EVERY corpus this call searches, silently
        # matching nothing in ENVAUDIT, whose own real value for the same
        # country is spelled "United Kingdom". Only threaded into the task
        # text when non-empty, so an ordinary comparison with nothing ENVAUDIT-
        # specific to add reads exactly as before.
        entity_envaudit_filters = entity.get("envaudit_norm_filters") or {}
        # Per-part search phrasing when the understander gave one (a
        # multi-part query's parts can need entirely different phrasing,
        # unlike literal comparison sides which usually share the query's
        # overall generated queries) -- falls back to the shared list
        # otherwise, so plain comparisons are unaffected.
        own_query = entity.get("semantic_query")
        queries_for_part = [own_query] if own_query else generated_queries
        sub_executor = get_executor_agent(
            callbacks=RagcoreTrackerCallback("execute", on_event=on_event), query_type=query_type,
            corpora=corpora, live_scope=live_scope, restrict_to_live=restrict_to_live,
        )
        sub_task = (
            f"This call covers ONE independent part of a {len(comparison_entities)}-way split -- the "
            f"part labeled '{label}'. Every other part is being searched in its own parallel call just "
            f"like this one; your job is only to gather THIS part's evidence, not to compare, relate, "
            f"or judge between parts (that happens once, later, after every part's evidence is in).\n"
            f"Corpus/corpora this query needs (your tool bag was already scoped to this): {corpora}\n"
            + (_working_group_names_line() if "ragcore" in corpora else "")
            + f"Normalized filters for THIS part ('{label}') only -- do not use any other part's: "
            f"{entity_filters}\n"
            + (
                f"ENVAUDIT's OWN separately-resolved filters for THIS SAME part -- pass THESE as "
                f"envaudit_norm_filters (not the filters above) on any call that searches the ENVAUDIT corpus, "
                f"since a value's real spelling can differ by corpus: {entity_envaudit_filters}\n"
                if entity_envaudit_filters else ""
            )
            + (
                f"STANDARDS's OWN filters for THIS SAME part -- pass THESE as standards_norm_filters on any call that searches the "
                f"STANDARDS corpus: {entity.get('standards_norm_filters')}\n"
                if entity.get("standards_norm_filters") else ""
            )
            + (
                f"RAGCORE_manuals' OWN filters for THIS SAME part -- pass THESE as ragcore_manuals_norm_filters on any call that "
                f"searches that corpus: {entity.get('ragcore_manuals_norm_filters')}\n"
                if entity.get("ragcore_manuals_norm_filters") else ""
            )
            + f"Generated search queries for THIS part: {queries_for_part}\n"
            f"Query type: {query_type}\n"
            "This part's evidence will be merged with every other part's before the final answer is "
            "written, so if a search tool is what this part actually needs, keep its width at the "
            "default rather than requesting the maximum -- every part asking for the widest possible "
            "top_k risks the combined total overflowing what that final step can read. This doesn't "
            "change which TOOL is right for this part, only how wide a search call should be if you "
            "do end up making one -- judge that the same way you would for any other turn."
        )
        return run_executor(sub_executor, sub_task)

    # Token_tracker's "current query" lives in a contextvars.ContextVar
    # (deliberately, per its own module docstring, for concurrency safety
    # across overlapping /api/chat requests) -- but a raw ThreadPoolExecutor
    # worker thread does NOT automatically inherit the submitting thread's
    # context the way anyio's run_in_threadpool does, so record()/
    # start_stage()/end_stage() called from inside _run_one on a worker
    # thread would silently see current=None and no-op (confirmed live:
    # this is exactly why the execute stage showed all-zero tokens the
    # first time this ran, even though the query's real total_tokens was
    # correct via a different code path). Explicitly copying the current
    # context once here and running every submission through it fixes
    # this -- record()'s own internal _lock already makes concurrent
    # mutation of the same QueryUsage object from multiple threads safe.
    # One fresh copy PER submission: a single Context can't be entered by
    # two threads at once -- confirmed live, sharing one copy raised
    # "cannot enter context ... already entered" for every side but the
    # first, silently dropping those sides. Each copy still holds the same
    # QueryUsage object reference, so token tracking is unaffected.
    results: list[dict | None] = [None] * len(comparison_entities)
    workers = max(1, min(config.RAGCORE_PARALLEL_TOOL_WORKERS, len(comparison_entities)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(contextvars.copy_context().run, _run_one, entity): i
            for i, entity in enumerate(comparison_entities)
        }
        for future, i in futures.items():
            try:
                results[i] = future.result()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "comparison split: side %r failed -- its evidence will be missing from the answer: %r",
                    comparison_entities[i].get("label"), exc, exc_info=True,
                )
                results[i] = {"success": False, "error": repr(exc), "tool_calls": []}

    merged_tool_calls = []
    for r in results:
        merged_tool_calls.extend((r or {}).get("tool_calls") or [])
    return {"success": True, "tool_calls": merged_tool_calls}


def _run_comparison_entities_prefetch(comparison_entities: list[dict], corpora: list[str], generated_queries) -> dict | None:
    """The comparison's sides searched in plain code, one deterministic search per side with that side's own queries and filters, in
    place of one executor agent per side. Measured 2026-11-14: each side's agent made exactly one search and then read its own 25k-token
    result back (about 30k tokens per side) for a call whose choice of tool was never in doubt. None when any side retrieved nothing --
    the caller then runs the agents, exactly as without this."""
    merged: list[dict] = []
    for entity in comparison_entities:
        own_query = entity.get("semantic_query")
        queries = [own_query] if own_query else list(generated_queries or [])
        if not queries:
            return None
        label = str(entity.get("label") or "").strip()
        if config.RAGCORE_COMPARISON_PREFETCH_LABEL and label:
            # The per-side agent used to write a query about its own side ("How does ISSAI 130 describe ..."); the shared question names
            # both sides, so a side's search must lead with its own name or it returns the other side's passages (I11, 2026-11-16).
            queries = [f"{label}: {q}" for q in queries]
        calls = _run_deterministic_multi_search(queries, corpora, entity.get("norm_filters") or {}, entity.get("standards_norm_filters") or {},
                                                entity.get("envaudit_norm_filters") or {}, entity.get("ragcore_manuals_norm_filters") or {})
        if not _prefetch_found_anything(calls):
            logger.warning("comparison prefetch: side %r retrieved nothing -- the per-side agents will run instead", entity.get("label"))
            return None
        merged.extend(calls)
    return {"success": True, "tool_calls": merged}


# Withheld from the executor's own tool bag (via exclude_tools) whenever
# _run_deterministic_multi_search already ran -- a prompt instruction not
# to repeat these exact calls was confirmed live NOT to hold (see
# build_executor_tool_processor's exclude_tools docstring).
_MULTI_SEARCH_TOOL_NAMES = ("search_chunks", "search_all_corpora_chunks", "search_standards_chunks", "search_envaudit_chunks", "search_ragcore_manuals_chunks")


def _prefetch_found_anything(prefetched_tool_calls: list[dict]) -> bool:
    """Whether the deterministic pre-fetch actually retrieved evidence --
    the condition for withholding the executor's own search tools. Gating
    on "the pre-fetch RAN" instead was a real trap: a pre-fetch that failed
    or came back empty still took the search tools away and told the
    executor its searches were done, leaving it no way to recover (see the
    2026-09-28 connection-pool exhaustion case)."""
    for tc in prefetched_tool_calls or []:
        res = tc.get("result") or {}
        if tc.get("tool") in _MULTI_SEARCH_TOOL_NAMES and res.get("success") and res.get("result"):
            return True
    return False


def _prefetch_evidence_digest(prefetched_tool_calls: list[dict], limit: int) -> str:
    """The pre-fetched passages, best first and de-duplicated, one line each: document, section, opening text.
    What the skip check (classify_retrieval_followup_llm) reads to judge whether search already found the point."""
    lines: list[str] = []
    seen: set[tuple] = set()
    for tc in prefetched_tool_calls or []:
        res = tc.get("result") or {}
        if tc.get("tool") not in _MULTI_SEARCH_TOOL_NAMES or not res.get("success"):
            continue
        for h in res.get("result") or []:
            if not isinstance(h, dict):
                continue
            key = (h.get("doc_id"), h.get("chunk_id"))
            if key in seen:
                continue
            seen.add(key)
            section = " > ".join(str(x) for x in (h.get("title"), h.get("subtitle")) if x)
            text = " ".join(str(h.get("content") or h.get("key_summary") or "").split())[:240]
            lines.append(f"- {h.get('doc_title') or h.get('doc_id')}" + (f" | {section}" if section else "") + f": {text}")
            if len(lines) >= limit:
                return "\n".join(lines)
    return "\n".join(lines)


def _run_deterministic_multi_search(
    generated_queries: list[str], corpora: list[str],
    norm_filters: dict | None, standards_norm_filters: dict | None, envaudit_norm_filters: dict | None,
    ragcore_manuals_norm_filters: dict | None = None,
) -> list[dict]:
    """
    Deterministic pre-fetch for the dominant multi-topic content shape: the
    query iterator (iterate_query_llm) already decided, reliably, that this
    query has 2+ genuinely distinct search angles worth searching separately
    (see _QUERY_ITERATOR_PROMPT -- "only add a second variant when the query
    genuinely has two distinct angles worth searching separately") -- there
    is no real judgment left about WHETHER to run these searches, only
    whether to run them one at a time in the executor's own growing,
    resent-every-turn conversation, or all at once in plain Python. Confirmed
    live as the dominant remaining cost for exactly this query shape: two
    sequential search_all_corpora_chunks calls inside one executor cost
    ~42K tokens across 3 iterations, because each iteration resends every
    prior tool result -- neither search needs the other's result to run, so
    nothing about that growing conversation was buying anything.

    Runs one search_all_corpora_chunks call per generated query, concurrently
    (pure DB/network I/O, no LLM call involved, so this costs zero tokens on
    its own) -- same threading + contextvars-copy pattern as
    _run_comparison_entities_split, for the same Token_tracker
    thread-safety reason (see that function's own docstring). The caller
    still runs the executor afterward, told these specific searches are
    already done, so it only spends its own turns on genuinely
    unpredictable residual work (a whole-document fetch, a related-
    pronouncements lookup, an asset search) -- never re-deciding something
    already settled.

    Only called when len(generated_queries) > 1, so the ordinary single-
    topic case (the large majority of queries) never reaches this function
    or changes behavior at all.
    """
    from ragcore.pipeline.ragcore_tools import search_all_corpora_chunks

    def _run_one(query_text: str) -> dict:
        return _make_tool_call_entry(
            "search_all_corpora_chunks", search_all_corpora_chunks,
            {"query_text": query_text, "norm_filters": norm_filters,
             "standards_norm_filters": standards_norm_filters, "envaudit_norm_filters": envaudit_norm_filters,
             "ragcore_manuals_norm_filters": ragcore_manuals_norm_filters},
        )

    workers = max(1, min(config.RAGCORE_PARALLEL_TOOL_WORKERS, len(generated_queries)))
    entries: list[dict | None] = [None] * len(generated_queries)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(contextvars.copy_context().run, _run_one, q): i
            for i, q in enumerate(generated_queries)
        }
        for future, i in futures.items():
            try:
                entries[i] = future.result()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "deterministic multi-search: query %r failed -- its evidence will be missing: %r",
                    generated_queries[i], exc, exc_info=True,
                )
    return [e for e in entries if e is not None]


def _divert_top_prefetched_chunks(prefetched_tool_calls: list[dict], top_n: int = 20) -> list[dict]:
    """
    Deterministic backstop for "key_summary" mode specifically (the
    default): in that mode, a search hit's content is a compressed
    key_summary, not the real chunk text -- only a follow-up
    get_chunk_content call promotes a specific hit to full text (the
    "switch diversion" pattern). That decision is normally the executor's
    own judgment call, already confirmed unreliable earlier this session --
    and _run_deterministic_multi_search's own task text ("these searches
    are already done, only act if something else is needed") makes it
    structurally worse by giving the executor a reason to believe its job
    is finished before it ever gets to that follow-up step.

    Confirmed live: a real turn pre-fetched 89 well-scored, genuinely
    relevant chunks (an AI-auditing question, top score 0.97) and reached
    the synthesizer with ZERO get_chunk_content calls -- it read only their
    compressed summaries, which didn't read as clearly on-topic even
    though the real underlying text (the GAO AI Accountability Framework)
    was a strong, direct match, and it declined a question the corpus
    could actually answer.

    This removes the dependency on the executor remembering to divert
    anything itself: deterministically calls get_chunk_content for the top
    `top_n` distinct (doc_id, chunk_id) pairs across every pre-fetched hit,
    by score -- exactly the divert step the executor would ideally have
    done, just no longer optional. Only meaningful in "key_summary" mode
    (see the caller) -- in "full_content" mode these hits already carry
    full text directly from the search itself, and the existing top-N-by-
    score downgrade (_downgrade_low_rank_full_content_hits) already governs
    that mode's own cost/completeness tradeoff.
    """
    from ragcore.pipeline.ragcore_tools import get_chunk_content
    all_hits = []
    for tc in prefetched_tool_calls:
        value = (tc.get("result") or {}).get("result")
        if isinstance(value, list):
            all_hits.extend(value)
    ranked = sorted(all_hits, key=lambda h: h.get("score") or 0, reverse=True)

    seen: set[tuple] = set()
    diversions = []
    for h in ranked:
        if len(diversions) >= top_n:
            break
        doc_id, chunk_id = h.get("doc_id"), h.get("chunk_id")
        key = (doc_id, chunk_id)
        if not doc_id or chunk_id is None or key in seen or h.get("_diverted_to_full_text"):
            continue
        seen.add(key)
        entry = _make_tool_call_entry("get_chunk_content", get_chunk_content, {"doc_id": doc_id, "chunk_id": chunk_id})
        if entry["result"]["success"] and entry["result"]["result"]:
            diversions.append(entry)
    return diversions


def _working_group_names_line() -> str:
    """One line for the executor's task text, naming every working-group code the 'ragcore' scope
    actually bundles together with its real full name -- see working_groups_db_client.
    get_group_full_names's own docstring for why this exists: 'ragcore' scope grants tools that
    accept any working group's code (not just RAGCORE itself), and nothing elsewhere ever shows the
    executor which code belongs to which group, so it otherwise has to guess that mapping from its
    own training knowledge alone. Queried live, never hardcoded, so a renamed or newly-ingested
    group is reflected without touching this prompt. Empty string (contributes nothing to the task
    text) if the lookup fails or finds nothing, rather than ever blocking the turn over it."""
    try:
        from ragcore.db.working_groups_db_client import get_group_full_names
        names = get_group_full_names()
    except Exception:
        turn_ledger.degrade("working_group_names", "the working-group names could not be read",
                            "the search step was not given the working-group name list")
        return ""
    if not names:
        return ""
    listing = ", ".join(f"{code} = {name}" for code, name in sorted(names.items()))
    return (
        "The 'ragcore' scope's tools accept any of these working-group codes as corpus=/doc_id "
        f"filters -- match the group the query actually names to ITS code, don't guess: {listing}\n"
    )


def _fill_full_document_gap(
    exec_result: dict, comparison_entities: list[dict], user_query: str, corpora: list[str],
) -> dict:
    """
    Deterministic backstop for a confirmed-unreliable in-context judgment
    call: whether a query naming specific documents wants their FULL
    content (a genuine summary, or a full comparison between them) rather
    than just what they say about some narrower topic. The executor's own
    system prompt already states the general rule (a similarity search
    ranks by relevance and will silently drop real content that isn't
    keyword-distinctive), but confirmed live across repeated tests that
    this judgment isn't reliably applied on its own even after two rounds
    of prompt-wording fixes -- the same failure class _fill_retrieval_gaps
    already exists to patch for other known-unreliable judgment calls.

    Gated behind classify_full_document_intent_llm -- a small, focused
    classifier, not a blanket "always fetch everything" -- specifically so
    this only fires when the query genuinely wants the document(s) as
    wholes; an ordinary "what does X say about topic T" comparison is
    untouched and only pays for one cheap classification call to confirm
    that's what it is.
    """
    # Prefer the validated norm_filters doc_id, but fall back to the raw
    # extracted entities.doc_id when normalization didn't carry it through
    # -- confirmed live as a real, separate normalize_standards_filters gap:
    # a doc_id that IS a genuine, exact match in the live DB (e.g.
    # "GUID5100") still came back null in norm_filters, even though the raw
    # extraction had it correctly. That's its own bug worth fixing on its
    # own terms, but this gap-fill shouldn't be silently defeated by it in
    # the meantime -- the raw value is right there and already confirmed
    # real often enough to be worth trying directly.
    doc_ids = [
        (e.get("norm_filters") or {}).get("doc_id") or (e.get("entities") or {}).get("doc_id")
        for e in comparison_entities
    ]
    doc_ids = [d for d in doc_ids if d]
    if not doc_ids:
        return exec_result
    if not classify_full_document_intent_llm(user_query):
        return exec_result

    from ragcore.pipeline.ragcore_tools import get_full_document
    already_fetched = {
        tc.get("arguments", {}).get("doc_id")
        for tc in exec_result.get("tool_calls", [])
        if tc.get("tool") == "get_full_document" and (tc.get("result") or {}).get("success")
    }
    tool_calls = exec_result.setdefault("tool_calls", [])
    for doc_id in doc_ids:
        if doc_id in already_fetched:
            continue  # the executor already made this exact call itself
        for corpus in corpora:
            entry = _make_tool_call_entry("get_full_document", get_full_document, {"doc_id": doc_id, "corpus": corpus})
            if entry["result"]["success"] and (entry["result"]["result"] or {}).get("chunks"):
                tool_calls.append(entry)
                break
    return exec_result


def _understood_count_fields(understood: dict, corpus: str) -> tuple[dict, dict]:
    """
    ragcore is the one corpus whose entities/norm_filters keys in `understood`
    carry no corpus prefix (see _UNDERSTANDER_PROMPT's JSON schema) --
    every other corpus follows the plain "{corpus}_entities"/
    "{corpus}_norm_filters" naming already used consistently everywhere
    else in this file, so it's derived rather than listed.
    """
    if corpus == "ragcore":
        return understood.get("entities") or {}, understood.get("norm_filters") or {}
    return understood.get(f"{corpus}_entities") or {}, understood.get(f"{corpus}_norm_filters") or {}


_SMALL_WORDS = {"of", "the", "and", "for", "in"}


def _word_tokens(value) -> list[str]:
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in str(value)).split() if t]


def _mapped_value_is_faithful(raw_value, norm_value) -> bool:
    """True when a normalized filter value is really the entity the user named, and not just the nearest
    category the normalizer could find for it. A value the corpus doesn't have (a topic, a subject-matter
    audit kind) gets mapped onto some existing value that shares nothing with it -- and then acts as a hard
    filter for something the user never asked for. Faithful means: the two share a word, one contains the
    other, or the raw value is the initials of the mapped one (an abbreviation). Non-text values are compared
    as text."""
    raw_t, norm_t = _word_tokens(raw_value), _word_tokens(norm_value)
    if not raw_t or not norm_t:
        return True
    raw_s, norm_s = "".join(raw_t), "".join(norm_t)
    if raw_s in norm_s or norm_s in raw_s or set(raw_t) & set(norm_t):
        return True
    initials = "".join(t[0] for t in norm_t if t not in _SMALL_WORDS)
    return len(raw_s) >= 2 and raw_s == initials


def _entity_is_stated(raw_value, typed_query: str) -> bool:
    """True when the user's own words this turn contain the entity (every word of it, or every word of what it
    normalized to). False means it came from earlier in the conversation."""
    typed = set(_word_tokens(typed_query))
    tokens = _word_tokens(raw_value)
    return not tokens or all(t in typed for t in tokens)


_FILTER_SETS = (("ragcore", "entities", "norm_filters"), ("standards", "standards_entities", "standards_norm_filters"),
                ("envaudit", "envaudit_entities", "envaudit_norm_filters"),
                ("ragcore_manuals", "ragcore_manuals_entities", "ragcore_manuals_norm_filters"))


def _sanitize_understood_filters(understood: dict, typed_query: str, is_followup: bool) -> dict[str, dict]:
    """Two general safeguards on the filters the understander produced, applied before any retrieval:
      1. A filter whose value is only the nearest existing category for what the user named (see
         _mapped_value_is_faithful) is removed -- the entity stays, so the count gate sees it as unresolved
         and the question goes to a real search instead of being answered from a substitute category.
      2. Entities that came from earlier in the conversation, not this message, are recorded per corpus so a
         search that comes back empty can retry without them (ragcore_tools.CARRIED_FILTERS).
    Returns {corpus: {carried filter key: what replaces it when relaxed (None = removed)}}."""
    carried: dict[str, dict] = {}
    removed = {}
    for corpus, ent_key, filt_key in _FILTER_SETS:
        entities, filters = understood.get(ent_key) or {}, understood.get(filt_key) or {}
        for key, raw_value in list(entities.items()):
            if raw_value in (None, "", [], {}) or key not in filters or filters[key] in (None, "", [], {}):
                continue
            if isinstance(raw_value, str) and not _mapped_value_is_faithful(raw_value, filters[key]):
                removed[f"{corpus}.{key}"] = {"entity": raw_value, "mapped_to": filters.pop(key)}
                continue
            if is_followup and not _entity_is_stated(raw_value, typed_query):
                carried.setdefault(corpus, {})[key] = None
    if removed:
        logger.warning("understood filters removed: mapped to a value unrelated to what the user named: %s", removed)
        understood["filters_removed_unfaithful"] = removed
    _drop_contradicting_carried(understood, carried)
    return carried


_REGISTRY_ATTRS = ("country", "sai_name", "publication_year", "audit_type")          # the four the understander also produces
_ATTR_FILTER_KEYS = {"country": ("country",), "sai_name": ("sai_name",), "publication_year": ("publication_year",), "audit_type": ("audit_type",),
                     "document_kind": ("doc_type", "document_type"), "document_family": ("pronouncement_family",)}
_LABEL_FIELD_TO_ATTR = {"country": "country", "institution": "sai_name", "publication_year": "publication_year", "audit_type": "audit_type",
                        "document_kind": "document_kind", "document_family": "document_family"}


def _attributes_from_labels(entities: list[dict]) -> dict[str, tuple]:
    """{attribute: (value, text as written)} for the entities the labeller says SELECT documents. A reference to
    'one specific document' that is really an institution or a country in the registry is an attribute too. The first
    entity for an attribute wins and the rest are ignored -- except countries: a question naming several countries or
    regions ("reports from X vs Y") wants documents from any of them, so their values are kept together as a list."""
    from ragcore.db import registry
    out: dict[str, tuple] = {}
    for e in entities:
        attr = None
        if e["role"] == "document_attribute":
            attr = _LABEL_FIELD_TO_ATTR.get(e["field"])
        elif e["role"] == "document_reference":
            if registry.resolve_sai(e["text"]) or registry.resolve_sai(e["value"]):
                attr = "sai_name"
            elif registry.resolve_country(e["text"]) or registry.resolve_country(e["value"]):
                attr = "country"
        if attr and attr not in out:
            value = e["value"] or e["text"]
            if attr == "publication_year":
                digits = "".join(ch for ch in str(value) if ch.isdigit())
                value = int(digits[:4]) if len(digits) >= 4 else value
            out[attr] = (value, e["text"])
        elif attr == "country":
            prev, prev_text = out[attr]
            out[attr] = ([*(prev if isinstance(prev, list) else [prev]), e["value"] or e["text"]], f"{prev_text} {e['text']}")
    return out


def _expand_country_groups(values: dict, question: str | None = None) -> dict[str, list[str]]:
    """A country value that is not a country the registry knows may name a group of them (a continent, a region, a
    bloc): it is replaced by the registry's countries in that group, so the documents of all of them are selected.
    Returns {phrase: countries} for EVERY country value as the user named it (a single country maps to itself), so
    the answer can say which countries a group stood for, and each named value can be its own comparison side."""
    from ragcore.db import registry
    from ragcore.pipeline.ragcore_agents import expand_country_group_llm
    if "country" not in values:
        return {}
    v, text = values["country"]
    expanded, named = [], {}
    for x in (v if isinstance(v, list) else [v]):
        real = registry.resolve_country(x)
        members = [real] if real else expand_country_group_llm(str(x), registry.countries(), question)
        named[str(x)] = members
        expanded.extend(members or [x])     # neither a country nor a group: stays, and is reported as unresolved
    values["country"] = (expanded[0] if len(expanded) == 1 else expanded, text)
    return named


def _registry_comparison_sides(named: dict[str, list[str]], values: dict, args) -> list[dict]:
    """One comparison side per country or group the user named (two or more), each holding exactly the documents
    of its own countries under the question's other attributes. The understander's own sides cannot express a
    group of countries -- confirmed live 2026-11-01: "European SAIs vs Asia-Pacific SAIs" sides carried no filter,
    were dropped, and the counts were summed by the model from a per-country list (Europe 101; actually 120)."""
    from ragcore.db import registry
    sides = []
    for phrase, members in named.items():
        if not members:
            return []
        ids, _ = registry.documents_matching(**args({**values, "country": (members if len(members) > 1 else members[0], phrase)}))
        ids = sorted(ids)
        sides.append({"label": phrase, "entities": {"country": phrase}, "registry_side": True,
                      "norm_filters": {"doc_ids": ids}, "envaudit_norm_filters": {"doc_ids": ids}, "semantic_query": None})
    return sides if len(sides) >= 2 else []


def _apply_registry_filters(understood: dict, typed_query: str, is_followup: bool, carried: dict[str, dict],
                            resolved_query: str | None = None, history_block: str = "") -> None:
    """Country, institution, publication year, audit type (and document kind / family) are document attributes, and each
    corpus stores them in its own spelling (RAGCORE 'UK', ENVAUDIT 'United Kingdom', a SAI under three names). They are resolved
    ONCE against the canonical registry into the set of documents that satisfy them, and every corpus gets that set
    (`doc_ids`). What does not resolve is not guessed at: it is left out of the filter and recorded, so the answer can say so.

    Which words are attributes: with entity labelling on (config.RAGCORE_ENTITY_LABELLING) the labeller decides -- only
    entities that select documents count, and a date or name that describes CONTENT never becomes a filter. Its answer
    replaces the understander's own country / institution / year / audit-type filters entirely. With it off, the
    understander's entities are used as before. A failed labelling call raises (turn_ledger.StageFailure): the turn
    fails visibly, there is no fallback.

    Attributes that came from earlier in the conversation are marked so a search that finds nothing can retry with only
    what was typed this turn."""
    from ragcore.db import registry
    if not config.RAGCORE_REGISTRY_FILTERS:
        return
    labelled = config.RAGCORE_ENTITY_LABELLING
    values: dict[str, tuple] = {}
    if labelled:
        from ragcore.core import understanding
        entities = understanding.label_entities(resolved_query or typed_query, history_block)  # StageFailure propagates on purpose
        understood["entity_labels"] = entities
        values = _attributes_from_labels(entities)
        for _c, ent_key, filt_key in _FILTER_SETS:           # the labeller is the authority on the four core attributes
            for attr in _REGISTRY_ATTRS:
                (understood.get(ent_key) or {}).pop(attr, None)
                (understood.get(filt_key) or {}).pop(attr, None)
    else:
        for ent_key in ("entities", "envaudit_entities", "standards_entities"):
            for attr in _REGISTRY_ATTRS:
                v = (understood.get(ent_key) or {}).get(attr)
                if v not in (None, "", [], {}) and attr not in values:
                    values[attr] = (v, v)
    if not values:
        understood["registry_notes"] = understood.get("registry_notes") or []
        return
    named_countries = _expand_country_groups(values, resolved_query or typed_query)
    country_groups = {p: m for p, m in named_countries.items() if m and not registry.resolve_country(p)}
    stated = {a: vt for a, vt in values.items() if not is_followup or _entity_is_stated(vt[1], typed_query)}
    args = lambda vs: dict(country=(vs.get("country") or (None,))[0], sai=(vs.get("sai_name") or (None,))[0], publication_year=(vs.get("publication_year") or (None,))[0],
                           audit_type=(vs.get("audit_type") or (None,))[0], document_kind=(vs.get("document_kind") or (None,))[0],
                           document_family=(vs.get("document_family") or (None,))[0])
    ids_all, report = registry.documents_matching(**args(values))            # a database failure raises StageFailure("database:ragcore"); no fallback
    ids_typed, _ = registry.documents_matching(**args(stated)) if stated and len(stated) < len(values) else (None, None)
    notes = [f"'{phrase}' was taken to mean these countries with documents in the corpus: {', '.join(members)}."
             for phrase, members in country_groups.items()]
    if report["unresolved"]:
        notes.append("Not applied as filters (they match nothing the registry knows): "
                     + ", ".join(f"{k}={v!r}" for k, v in report["unresolved"].items()) + ". The search covered all documents for these.")
    if report["ambiguous"].get("sai"):
        a = report["ambiguous"]["sai"]
        notes.append(f"'{a['name']}' names an institution in several countries ({', '.join(a['countries'])}); documents of all of them were included.")
    applied = report["applied"]
    if applied and not ids_all:
        notes.append("No document in the registry matches " + ", ".join(f"{k}={v}" for k, v in applied.items()) + " together, so the document the "
                     "question describes is not in the library; the search was therefore not narrowed, and whatever it returns comes from other "
                     "documents. Say first that the document asked about is not in the library, and mention anything else only as different "
                     "documents, in one short sentence.")
    elif applied:
        for corpus, ent_key, filt_key in _FILTER_SETS:
            filters = understood.setdefault(filt_key, {})
            for attr, keys in _ATTR_FILTER_KEYS.items():
                reg_name = {"sai_name": "sai"}.get(attr, attr)
                if reg_name in applied:
                    for k in keys:
                        filters.pop(k, None)              # the per-corpus spelling is replaced by the resolved document set
                        (understood.get(ent_key) or {}).pop(k, None)   # resolved, so it no longer counts as an unmatched qualifier
            filters["doc_ids"] = sorted(ids_all)
            if is_followup and len(stated) < len(values):
                carried.setdefault(corpus, {})["doc_ids"] = sorted(ids_typed) if ids_typed else None
    sides = _registry_comparison_sides(named_countries, values, args) if len(named_countries) >= 2 else []
    if sides:
        understood["comparison_entities"] = sides
        understood["comparison_mode"] = understood.get("comparison_mode") or "contrast"
    understood["registry_report"] = {"applied": applied, "unresolved": report["unresolved"], "ambiguous": report["ambiguous"], "documents": len(ids_all)}
    understood["registry_notes"] = notes
    logger.warning("registry filters (%s): %s -> %d documents | unresolved=%s", "labelled" if labelled else "understander", applied, len(ids_all), report["unresolved"])


def _drop_contradicting_carried(understood: dict, carried: dict[str, dict]) -> None:
    """A filter carried over from an earlier turn must not contradict what the user asks THIS turn. Checked
    against the document inventory: when the filters the user stated now, together with the carried ones, match no
    document at all, the carried ones can't be part of what is being asked for (they name a different kind of
    document) and are dropped before any search or count. When they do match something, or nothing was stated
    this turn, they stay -- an ordinary follow-up keeps its scope."""
    from ragcore.pipeline.ragcore_tools import _get_document_count_strict
    empty = (None, "", [], {})
    dropped = {}
    for corpus, _ent_key, filt_key in _FILTER_SETS:
        keys = carried.get(corpus)
        filters = understood.get(filt_key) or {}
        if not keys or not filters:
            continue
        carried_applied = {k: filters[k] for k in keys if filters.get(k) not in empty}
        stated = {k: v for k, v in filters.items() if k not in keys and v not in empty}
        if not carried_applied or not stated:
            continue
        try:
            matches = _get_document_count_strict(norm_filters=filters, corpus=corpus).get("unique_document_count")
        except Exception:
            logger.warning("carried-filter compatibility check failed for %s", corpus, exc_info=True)
            continue
        if matches == 0:
            for k in carried_applied:
                filters.pop(k, None)
            dropped[corpus] = carried_applied
    if dropped:
        logger.warning("carried filters dropped -- together with this turn's own filters they match no document: %s", dropped)
        understood["carried_filters_dropped"] = dropped


def _count_filters_are_clean(raw_entities: dict, norm_filters: dict) -> bool:
    """
    True only when every qualifier the user actually named resolved to a
    real, validated filter value -- i.e. nothing got silently dropped. This
    is the one genuine judgment call the executor prompt's own COUNTS rule
    still leaves open ("a pure count needs nothing more, BUT only if
    norm_filters captures every qualifier the query named... a topic with no
    real filter column can't be counted by filter"). Computed here directly
    from data the pipeline already has, instead of paying a full agent run
    to reach the same yes/no.
    """
    for key, raw_value in raw_entities.items():
        if raw_value in (None, "", [], {}):
            continue
        if not norm_filters.get(key):
            return False
    return True


def _run_side_counts(comparison_entities: list[dict], corpora: list[str]) -> dict | None:
    """Counts for a comparison whose sides the registry resolved (one set of documents per country or group the user
    named): each side counted in each corpus that holds any of its documents, every result labelled with its side.
    A comparison of counts needs no search and no model judgement -- the model summing a per-country list itself was
    confirmed live to get the totals wrong (2026-11-01). None when any side is not registry-resolved."""
    if not comparison_entities or not all(e.get("registry_side") for e in comparison_entities):
        return None
    from ragcore.pipeline.ragcore_tools import get_document_count
    calls = []
    for side in comparison_entities:
        ids = (side.get("norm_filters") or {}).get("doc_ids") or []
        for corpus in corpora:
            entry = _make_tool_call_entry("get_document_count", get_document_count,
                                          {"norm_filters": {"doc_ids": ids}, "corpus": corpus})
            result = entry["result"].get("result") if isinstance(entry.get("result"), dict) else None
            if not entry["result"]["success"] or not isinstance(result, dict) or not result.get("unique_document_count"):
                continue
            result["comparison_side"] = side["label"]
            calls.append(entry)
    return {"success": True, "tool_calls": calls} if calls else None


def _run_deterministic_count(understood: dict, corpora: list[str], breakdown_dimension: str | None) -> dict | None:
    """
    Bypasses the iterative executor agent entirely for the dominant count
    shape: a single-corpus count, or count-by-group, where every named
    qualifier already resolved to a real filter. query_type == "count"
    already means "call get_document_count[_by_group], nothing else" --
    see _UNDERSTANDER_PROMPT's query_type rule and the executor prompt's own
    COUNTS section -- so running a 25-tool, multi-round-trip agent to reach
    that same, already-known conclusion is pure overhead: confirmed live at
    ~23K tokens across 3 round-trips (a planning call, then the real call,
    then a final "done" turn) for a query whose actual work is one DB call,
    because every round-trip resends the full executor prompt plus every
    registered tool's schema regardless of how little of it that round-trip
    uses.

    Returns None (caller falls back to the full executor, unchanged, no
    regression) whenever this isn't a case that can be answered this way:
    more than one corpus (a mixed-corpus count is rarer and not worth
    hardcoding here), a qualifier that didn't resolve to a real filter, or --
    confirmed live as a real bug this exact check first missed -- NOTHING
    resolving to a real filter at all and no breakdown_dimension either.
    That last shape is a pure free-text topic with no structured filter to
    even attempt ("which pronouncement deals with the independence of
    SAIs?"), not a gap in an otherwise-filtered count -- there's nothing to
    drop, so the "every named qualifier resolved" check passes vacuously,
    but an unfiltered get_document_count answers a different, wrong
    question ("how many documents exist at all") instead of the one asked.
    This is exactly the judgment call the executor prompt's own COUNTS rule
    still leaves open ("a topic with no real filter column can't be counted
    by filter... search for the topic instead"), so it must reach the full
    executor, not be silently answered here. Comparison-shaped counts are
    excluded by the caller before this is even reached -- see
    _run_pipeline_inner's own comment on why those stay on the full
    executor.
    """
    if len(corpora) != 1:
        return None
    corpus = corpora[0]
    raw_entities, norm_filters = _understood_count_fields(understood, corpus)
    if not _count_filters_are_clean(raw_entities, norm_filters):
        return None
    if not breakdown_dimension and not any(norm_filters.values()):
        return None

    from ragcore.pipeline.ragcore_tools import get_document_count, get_document_count_by_group
    if breakdown_dimension:
        entry = _make_tool_call_entry(
            "get_document_count_by_group", get_document_count_by_group,
            {"dimension": breakdown_dimension, "norm_filters": norm_filters, "corpus": corpus},
        )
    else:
        entry = _make_tool_call_entry(
            "get_document_count", get_document_count, {"norm_filters": norm_filters, "corpus": corpus},
        )
    if not entry["result"]["success"]:
        return None
    return {"success": True, "tool_calls": [entry]}


def _relevant_hits(hits, floor: float) -> list[dict]:
    return [h for h in (hits if isinstance(hits, list) else [])
            if isinstance(h, dict) and (h.get("vector_similarity") or 0.0) >= floor]


def _standards_first(
    tool_calls: list[dict], user_query: str, generated_queries: list[str] | None,
    standards_norm_filters: dict | None,
) -> list[dict]:
    """
    Standards-first retrieval, following how the corpus is structured: the
    STANDARDS pronouncements are the criteria audit reports are written
    against, layered from the founding principles (STANDARDS-P) through ISSAI
    100-level principles, audit-type principles and standards, to GUIDs.

    Measured (2026-09-29, 30-query benchmark): when standards and report
    passages competed in one merged ranking, the governing standard a
    question needed was missing from the evidence for 7 of 20 questions that
    named one -- mostly scenario questions, worded like report content, so
    reports and detailed GUIDs took the slots while the parent standard
    (worded as abstract requirements) lost them. The GUIDs that did come
    back cite that parent heavily in the stored citation graph.

    1. Standards shelf: one STANDARDS search per search query, fused across
       the queries, in its own slots (config.RAGCORE_STANDARDS_SHELF_TOP_K in
       total, passages already in evidence excluded), so standards never
       have to outrank reports to be seen.
    2. Walk up: every on-topic STANDARDS document now in evidence contributes its
       governing parents (standards_db_client.governing_pronouncements: cited,
       and in a more fundamental layer), strongest-cited first; the top
       config.RAGCORE_GOVERNING_PARENTS_MAX not already present are searched
       within that document. Replaces a gap-fill that pulled in one fixed
       document: the parents come from the graph, so whichever foundational
       pronouncement the retrieved guidance actually rests on is the one
       added.
    Every added hit must clear ragcore_tools.RELEVANT_HIT_SIMILARITY_FLOOR
    against at least one of the turn's queries -- a standard that isn't about
    the question isn't criteria for it. Returns the new tool-call entries.
    """
    from ragcore.pipeline.ragcore_tools import search_standards_chunks, RELEVANT_HIT_SIMILARITY_FLOOR
    from ragcore.db.standards_db_client import governing_pronouncements
    from ragcore.core.llm_client import get_embedding

    queries = list(dict.fromkeys([q for q in (generated_queries or []) if q] + [user_query]))
    vectors = {}
    for q in queries:
        try:
            vectors[q] = get_embedding(q)
        except Exception:
            logger.exception("_standards_first: embedding failed for %r -- that query's standards search embeds on its own", q)
            vectors[q] = None

    def _search(query: str, filters: dict | None, top_k: int) -> dict:
        vec = vectors.get(query)
        return _make_tool_call_entry(
            "search_standards_chunks",
            lambda **kw: search_standards_chunks(**kw, _query_vector=vec),
            {"query_text": query, "norm_filters": filters, "top_k": top_k},
        )

    added: list[dict] = []
    def _in_evidence(calls: list[dict]) -> set[tuple]:
        keys = set()
        for call in calls:
            hits = (call.get("result") or {}).get("result")
            for h in hits if isinstance(hits, list) else []:
                if isinstance(h, dict):
                    keys.add((h.get("doc_id"), h.get("chunk_id")))
        return keys

    def _entry(filters: dict | None, top_k: int, hits: list[dict]) -> dict:
        return {"tool": "search_standards_chunks",
                "arguments": {"query_text": queries[0], "norm_filters": filters, "top_k": top_k},
                "result": {"success": True, "result": hits}, "_relevance_gated": True}

    # 1. standards shelf: one STANDARDS search per query, RRF-fused across the
    # queries (a passage several queries find ranks first), minus passages
    # already in evidence, capped at one total -- the cap bounds what this
    # adds to the synthesizer's prompt whatever the number of queries.
    already = _in_evidence(tool_calls)
    shelf_queries = [q for q in queries if q != user_query] or [user_query]
    fused: dict[tuple, dict] = {}
    for q in shelf_queries:
        entry = _search(q, standards_norm_filters, config.RAGCORE_STANDARDS_SHELF_TOP_K)
        for pos, h in enumerate(_relevant_hits((entry.get("result") or {}).get("result"), RELEVANT_HIT_SIMILARITY_FLOOR), 1):
            k = (h.get("doc_id"), h.get("chunk_id"))
            slot = fused.setdefault(k, {"hit": h, "rrf": 0.0})
            slot["rrf"] += 1.0 / (60 + pos)
    shelf = [v["hit"] for k, v in sorted(fused.items(), key=lambda kv: -kv[1]["rrf"]) if k not in already]
    shelf = shelf[: config.RAGCORE_STANDARDS_SHELF_TOP_K]
    shelf_hits = len(shelf)
    if shelf:
        added.append(_entry(standards_norm_filters, config.RAGCORE_STANDARDS_SHELF_TOP_K, shelf))

    # 2. governing parents of every standard now in evidence
    present: set[str] = set()
    for call in tool_calls + added:
        corpus_of_tool = _SINGLE_CORPUS_TOOL_CORPUS.get(call.get("tool"))
        hits = (call.get("result") or {}).get("result")
        for h in hits if isinstance(hits, list) else []:
            # only standards that are themselves on-topic propose parents
            if (isinstance(h, dict) and h.get("doc_id") and (h.get("source_corpus") or corpus_of_tool) == "standards"
                    and (h.get("vector_similarity") or 0.0) >= RELEVANT_HIT_SIMILARITY_FLOOR):
                present.add(str(h["doc_id"]))
    try:
        parents = governing_pronouncements(sorted(present))
    except Exception:
        logger.exception("_standards_first: citation-graph lookup failed -- no governing standards added")
        parents = []
    pulled = []
    for parent in parents[: config.RAGCORE_GOVERNING_PARENTS_MAX]:
        best: dict[tuple, dict] = {}
        for q in queries:
            entry = _search(q, {"doc_id": parent["doc_id"]}, config.RAGCORE_GOVERNING_PARENT_TOP_K)
            for h in _relevant_hits((entry.get("result") or {}).get("result"), RELEVANT_HIT_SIMILARITY_FLOOR):
                k = (h.get("doc_id"), h.get("chunk_id"))
                if k not in best or h["vector_similarity"] > best[k]["vector_similarity"]:
                    best[k] = h
        already = _in_evidence(tool_calls + added)
        hits = sorted((h for k, h in best.items() if k not in already),
                      key=lambda h: h["vector_similarity"], reverse=True)[: config.RAGCORE_GOVERNING_PARENT_TOP_K]
        if hits:
            added.append(_entry({"doc_id": parent["doc_id"]}, config.RAGCORE_GOVERNING_PARENT_TOP_K, hits))
            pulled.append(parent["doc_id"])
    logger.warning(
        "standards first: shelf %d hit(s); %d standard document(s) in evidence; governing parents %s -> added %s",
        shelf_hits, len(present), [p["doc_id"] for p in parents[: config.RAGCORE_GOVERNING_PARENTS_MAX]], pulled,
    )
    return added


def _search_within_documents(tool_calls: list[dict], user_query: str, generated_queries: list[str] | None) -> list[dict]:
    """Two-stage retrieval: the corpus-wide searches find the documents, a second search ranks each found document's own passages.
    Measured 2026-11-11 on the reviewer's questions: passages that answer the question sit inside the right guidance document
    (GUID 5100 general/application controls, GUID 5101 follow-up and web-based systems) yet rank below the cut among every chunk of
    the corpus, while inside their own document they would rank near the top.
    A document counts as found by its reciprocal-rank score over this turn's search results (same 1/(60+rank) fusion as the rest of
    the pipeline) and needs RAGCORE_WITHIN_DOC_MIN_HITS passages in them; the best RAGCORE_WITHIN_DOC_DOCS are searched, each with the
    question and the turn's generated queries (the same hybrid ranking, scoped to the document, fused across the queries). The
    top RAGCORE_WITHIN_DOC_TOP_K passages that clear the usual similarity floor are added as one more ranked result list, so the
    fused ranking and the cap treat them like any other search. Nothing is added when no document qualifies. A failed search
    fails the turn."""
    from ragcore.retrieval import unified_search
    from ragcore.core.llm_client import get_embedding
    from ragcore.pipeline.ragcore_tools import RELEVANT_HIT_SIMILARITY_FLOOR
    score: dict[str, float] = {}
    count: dict[str, int] = {}
    present: set[tuple] = set()
    for c in tool_calls:
        res = (c.get("result") or {}).get("result")
        if c.get("tool") not in _SEARCH_TOOL_NAMES or c.get("_within_doc") or not isinstance(res, list):
            continue
        for rank, h in enumerate(res):
            if not isinstance(h, dict) or not h.get("doc_id") or h.get("_outside_scope") or h.get("_live"):
                continue
            score[h["doc_id"]] = score.get(h["doc_id"], 0.0) + 1.0 / (60 + rank)
            count[h["doc_id"]] = count.get(h["doc_id"], 0) + 1
            present.add((h["doc_id"], str(h.get("chunk_id"))))
    found = [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1]) if count[d] >= config.RAGCORE_WITHIN_DOC_MIN_HITS]
    found = found[: config.RAGCORE_WITHIN_DOC_DOCS]
    if not found:
        return tool_calls
    queries = list(dict.fromkeys([q for q in (generated_queries or []) if q] + [user_query]))
    added, taken = [], {}
    try:
        vectors = {q: get_embedding(q) for q in queries}
        for doc_id in found:
            fused: dict[tuple, dict] = {}
            for q in queries:
                hits = unified_search.search(q, vectors[q], {"doc_ids": [doc_id]}, config.RAGCORE_WITHIN_DOC_TOP_K * 3)
                for pos, h in enumerate(h for h in hits if h.get("doc_id") == doc_id and not h.get("_outside_scope")):
                    slot = fused.setdefault((h["doc_id"], str(h.get("chunk_id"))), {"hit": h, "rrf": 0.0})
                    slot["rrf"] += 1.0 / (60 + pos)
                    if (h.get("vector_similarity") or 0.0) > (slot["hit"].get("vector_similarity") or 0.0):
                        slot["hit"] = h
            ranked = [v["hit"] for _, v in sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])]
            ranked = [h for h in ranked if (h.get("vector_similarity") or 0.0) >= RELEVANT_HIT_SIMILARITY_FLOOR][: config.RAGCORE_WITHIN_DOC_TOP_K]
            taken[doc_id] = (len(ranked), sum(1 for h in ranked if (h["doc_id"], str(h.get("chunk_id"))) not in present))
            if ranked:
                added.append({"tool": "search_all_corpora_chunks",
                              "arguments": {"query_text": user_query, "doc_id": doc_id, "within_document": True},
                              "result": {"success": True, "result": ranked}, "_relevance_gated": True, "_within_doc": True})
    except Exception as exc:
        raise turn_ledger.StageFailure("retrieval", f"the passages of the found documents could not be ranked ({type(exc).__name__})", retryable=True, cause=exc) from exc
    logger.info("_search_within_documents: documents %s -> (passages returned, new to the evidence) %s", found, taken)
    return tool_calls + added


def _read_missing_parts(tool_calls: list[dict], user_query: str) -> list[dict]:
    """Questions that ask something of several documents: the searches found each document, but the passage holding what was
    asked of it can rank below the cut (measured 2026-11-08: a conclusion passage ranked 24th inside its own document, sharing none
    of the question's words). A document counts as found when it fills at least half of one search's hits; with two or more found, one
    short model call reads each one's section headings against the headings of the passages already retrieved and names the headings
    that would hold what is missing; those sections are then read. Nothing is added when every
    document looks covered. A failed call or read fails the turn."""
    from ragcore.pipeline.ragcore_tools import _heading_paths
    from ragcore.pipeline import ragcore_agents
    found: dict[str, str] = {}
    retrieved: dict[str, set] = {}
    titles: dict[str, str] = {}
    for c in tool_calls:
        res = (c.get("result") or {}).get("result")
        tool = c.get("tool")
        if tool not in _SEARCH_TOOL_NAMES or not isinstance(res, list):
            continue
        hits = [h for h in res if isinstance(h, dict) and h.get("doc_id") and not h.get("_outside_scope")]
        for h in hits:
            retrieved.setdefault(h["doc_id"], set()).add(str(h.get("chunk_id")))
            titles.setdefault(h["doc_id"], h.get("doc_title") or h.get("title") or "")
        if c.get("_raw_supplement") or c.get("_relevance_gated") or len(hits) < 3:
            continue
        ids = [h["doc_id"] for h in hits]
        top, n = max(((d, ids.count(d)) for d in set(ids)), key=lambda t: t[1])
        corpus = next((h.get("source_corpus") for h in hits if h["doc_id"] == top and h.get("source_corpus")), None) or _SINGLE_CORPUS_TOOL_CORPUS.get(tool)
        if n * 2 >= len(ids) and corpus and top not in found:
            found[top] = corpus
    if len(found) < 2:
        return tool_calls
    docs = []
    for doc_id, corpus in list(found.items())[:config.RAGCORE_PART_CHECK_DOCS]:
        paths = _heading_paths(doc_id, corpus)
        ordered = list(dict.fromkeys(p for p in paths.values() if p))
        docs.append({"doc_id": doc_id, "corpus": corpus, "title": titles.get(doc_id, ""), "headings": ordered,
                     "retrieved_headings": list(dict.fromkeys(paths.get(ch, "") for ch in retrieved.get(doc_id, ()) if paths.get(ch)))})
    wanted = ragcore_agents.select_missing_parts_llm(user_query, docs)
    by_doc = {d["doc_id"]: d for d in docs}
    added = []
    if wanted:
        from ragcore.retrieval import unified_search
        from ragcore.core.llm_client import get_embedding
        try:
            vec = get_embedding(user_query)
            for item in wanted:
                d = by_doc[item["doc_id"]]
                paths = _heading_paths(d["doc_id"], d["corpus"])
                pairs = [(d["doc_id"], cid) for cid, p in paths.items() if any(p == h or p.startswith(h + " >") for h in item["headings"])]
                got = unified_search._hydrate(d["corpus"], unified_search._all_corpora()[d["corpus"]], pairs, vec, user_query)
                chunks = []
                for key in pairs:
                    hit = got.get(key)
                    if hit is not None:
                        # A section read on purpose, not a ranked hit: it carries no search score, so it is not counted against the search cap.
                        hit = {k: v for k, v in hit.items() if k not in ("vector_similarity", "text_rank", "score")}
                        hit["source_corpus"] = d["corpus"]
                        chunks.append(hit)
                if chunks:
                    added.append({"tool": "get_full_document", "arguments": {"doc_id": d["doc_id"], "corpus": d["corpus"], "sections": item["headings"]},
                                  "result": {"success": True, "result": {"doc_id": d["doc_id"], "chunks": chunks, "total_chunks": len(chunks)}}})
        except Exception as exc:
            raise turn_ledger.StageFailure("retrieval", f"the sections chosen could not be read ({type(exc).__name__})", retryable=True, cause=exc) from exc
    logger.info("_read_missing_parts: %d document(s) checked, %d section(s) read: %s", len(docs), len(added), wanted)
    return tool_calls + added


def _fill_retrieval_gaps(
    exec_tool_calls: list[dict],
    user_query: str,
    query_type: str,
    corpora: list[str],
    norm_filters: dict | None,
    standards_norm_filters: dict | None,
    envaudit_norm_filters: dict | None,
    ragcore_manuals_norm_filters: dict | None = None,
    live_scope: tuple[int, int | None] | None = None,
    restrict_to_live: bool = False,
    generated_queries: list[str] | None = None,
) -> list[dict]:
    """
    Deterministic, always-runs step for two confirmed-live
    non-determinism gaps in what actually gets searched:

    1. The user's own EXACT wording is never guaranteed to be searched
       verbatim -- the executor only ever sees generated_queries (the
       query-iterator LLM's own paraphrase of it), and confirmed live that
       the SAME literal question found a real answer on one run and missed
       it on another, purely because the auto-generated paraphrase varied
       run to run. If none of the executor's own search calls used the raw
       user_query text (case/whitespace-insensitive match), this fires one
       more deterministic search_all_corpora_chunks call using it exactly
       as the user typed it.

    2. Standards first (see _standards_first): the STANDARDS standards are
       the criteria every audit report is written against, so a content
       question always gets its own relevance-gated standards passages, plus
       the governing pronouncements the retrieved standards cite -- instead
       of standards competing with report passages for the same slots.

    Both gaps are filled by APPENDING a synthetic tool_call entry (see
    _make_tool_call_entry) to the executor's own list -- downstream evidence
    collection treats it identically to a call the executor made itself.

    restrict_to_live=True disables BOTH corpus-search gaps entirely (gap 3,
    the live-doc backstop below, still runs) -- these two gaps exist
    specifically to guarantee the corpus actually gets searched, which is
    exactly the behavior "answer from the uploaded document only" is
    asking this turn NOT to have happen. Calling search_all_corpora_chunks/
    search_standards_chunks here directly (bypassing the executor's
    ToolProcessor) would otherwise silently defeat build_executor_tool_
    processor's restrict_to_live enforcement -- the whole point of making
    that a tool-registration-level restriction rather than a prompt
    instruction is undermined if a DIFFERENT code path can still call
    those functions regardless.
    """
    if query_type != "content":
        return exec_tool_calls  # a count/calculate turn doesn't need extra content search

    new_calls = list(exec_tool_calls)

    # ── Gap 1: raw user query verbatim, searched across ALL corpora ─────
    # Requires the UNION search specifically (search_all_corpora_chunks),
    # not just any single-corpus tool -- confirmed live as a real, separate
    # gap: the executor called search_standards_chunks with the raw query
    # text (satisfying a naive "was the raw text searched anywhere" check)
    # but never search_all_corpora_chunks, so a real, newly-ingested
    # working-group document (GROUPF) was never reached at all -- the
    # synthesizer answered from an unrelated STANDARDS GUID document instead
    # because that's all it ever saw. Only search_all_corpora_chunks
    # guarantees every corpus (including the 7 working-group ones) actually
    # gets searched, so it's the one tool this gap-filler accepts as
    # already satisfying the raw-query guarantee.
    norm_user_query = " ".join(user_query.lower().split())
    already_searched_raw = any(
        c.get("tool") == "search_all_corpora_chunks"
        and " ".join(str((c.get("arguments") or {}).get("query_text", "")).lower().split()) == norm_user_query
        for c in exec_tool_calls
    )
    # Skip the union backstop entirely when the query already confidently
    # named ONE specific real document (a validated doc_id/issai_number
    # actually resolved by normalize_filters/normalize_standards_filters/
    # normalize_envaudit_filters -- not a topic guess) AND a single-corpus
    # search using that exact scope already returned real content.
    # Confirmed live as a real, systemic token-cost bug: a completely
    # unambiguous question like "What is ISSAI 100?" still triggered this
    # gap (the executor's own search_standards_chunks call doesn't satisfy
    # "already_searched_raw" above, which only accepts search_all_corpora_
    # chunks specifically) and paid the full cost of searching all 3
    # corpora + all 7 working groups on top of an already-correct,
    # already-successful scoped search -- 41 pooled chunks and a much
    # larger synthesizer prompt for a question with one obvious answer.
    # A confirmed specific doc_id/issai_number can't ALSO live in a
    # different, unrelated corpus (corpus routing there is deterministic,
    # not a topical guess), so the original gap this backstop protects
    # against -- genuinely NOT knowing which corpus has the answer --
    # doesn't apply once one real document has already been pinned down
    # and searched successfully. Broad/ambiguous queries (no specific
    # doc_id resolved) still get the full guarantee below, unchanged.
    def _pinned_doc_id(filters: dict | None) -> str | None:
        f = filters or {}
        return f.get("doc_id") or f.get("issai_number")

    pinned = (_pinned_doc_id(norm_filters) or _pinned_doc_id(standards_norm_filters) or _pinned_doc_id(envaudit_norm_filters)
              or _pinned_doc_id(ragcore_manuals_norm_filters))
    already_scoped_hit = pinned and any(
        c.get("tool") in _SEARCH_TOOL_NAMES and c.get("tool") != "search_all_corpora_chunks"
        and isinstance((c.get("result") or {}).get("result"), list)
        and (c.get("result") or {}).get("result")
        for c in exec_tool_calls
    )
    # Skip when _drop_redundant_raw_query_calls would discard this call
    # anyway (the executor already searched with a generated query) --
    # confirmed live: this gap fired a full all-corpora fan-out search whose
    # result was then thrown away before synthesis, pure wasted work.
    # Evidence reaching the synthesizer is identical either way.
    would_be_dropped = _used_generated_query(exec_tool_calls, generated_queries)
    if not restrict_to_live and not already_searched_raw and not already_scoped_hit and not would_be_dropped and norm_user_query:
        from ragcore.pipeline.ragcore_tools import search_all_corpora_chunks
        logger.info("_fill_retrieval_gaps: raw user query never searched verbatim -- adding deterministic search_all_corpora_chunks call")
        new_calls.append(_make_tool_call_entry(
            "search_all_corpora_chunks", search_all_corpora_chunks,
            {"query_text": user_query, "norm_filters": norm_filters,
             "standards_norm_filters": standards_norm_filters, "envaudit_norm_filters": envaudit_norm_filters,
             "ragcore_manuals_norm_filters": ragcore_manuals_norm_filters},
        ))
    elif (config.RAGCORE_RAW_QUESTION_SUPPLEMENT and not restrict_to_live and not already_searched_raw and not already_scoped_hit
          and would_be_dropped and norm_user_query):
        # The rewrite was searched, and its wording drops detail the question had (measured 2026-11-03, see config): the
        # question itself is searched too -- its best hits only, so the evidence grows by a few passages -- and kept (the
        # entry is marked, _drop_redundant_raw_query_calls leaves a marked call alone).
        from ragcore.pipeline.ragcore_tools import search_all_corpora_chunks
        logger.info("_fill_retrieval_gaps: adding the user's own question as a supplementary search (top %d)", config.RAGCORE_RAW_SUPPLEMENT_TOP_K)
        # A title filter comes from matching the user's words to a document title approximately; a safety-net search that exists because
        # the rewrite lost detail must not inherit it (measured: "greening self-assessment" matched one document's title, the search was
        # confined to it, and the document that holds the answer was never searched). Exact filters (a resolved document id, a country, a
        # year) are kept.
        no_title = lambda f: {k: v for k, v in (f or {}).items() if k not in ("doc_title", "title")} if f else f
        entry = _make_tool_call_entry(
            "search_all_corpora_chunks", search_all_corpora_chunks,
            {"query_text": user_query, "top_k": config.RAGCORE_RAW_SUPPLEMENT_TOP_K, "norm_filters": no_title(norm_filters),
             "standards_norm_filters": no_title(standards_norm_filters), "envaudit_norm_filters": no_title(envaudit_norm_filters),
             "ragcore_manuals_norm_filters": no_title(ragcore_manuals_norm_filters)},
        )
        entry["_raw_supplement"] = True
        new_calls.append(entry)

    # ── Gap 2: standards first, then up their hierarchy ─────────────────
    # See _standards_first. Skipped when the turn is scoped to one specific
    # non-STANDARDS document (a report the user named): its criteria aren't
    # what was asked for, and its own evidence already came back scoped.
    pins_other_document = bool(
        ((norm_filters or {}).get("doc_id") or (envaudit_norm_filters or {}).get("doc_id"))
        and not ((standards_norm_filters or {}).get("doc_id") or (standards_norm_filters or {}).get("issai_number"))
    )
    if not restrict_to_live and not pins_other_document:
        new_calls += _standards_first(new_calls, user_query, generated_queries, standards_norm_filters)

    # ── Gap 2b: a search scoped ONLY by a pronouncement family ───────────────────────────────────
    # A family value (the corpus's top-level category of a pronouncement) is the shape of filter most likely to be a wrong
    # guess: an ordinary word of the question ("guidance", "standards") resembles a category name and is extracted as that
    # family, silently excluding the other tiers whose content actually answers a general question. When no document or
    # standard number is pinned, one relevance-gated search with the family filter lifted costs little and recovers the case
    # where the scoping was wrong; hits must clear the same similarity floor as the standards-first gap above. It adds
    # passages only; the filtered searches are untouched. Holds for whichever family the filter names.
    if not restrict_to_live and "standards" in corpora:
        family_only = (
            bool((standards_norm_filters or {}).get("pronouncement_family"))
            and not (standards_norm_filters or {}).get("doc_id")
            and not (standards_norm_filters or {}).get("issai_number")
        )
        if family_only:
            from ragcore.pipeline.ragcore_tools import search_standards_chunks, RELEVANT_HIT_SIMILARITY_FLOOR
            lifted_filters = {k: v for k, v in (standards_norm_filters or {}).items() if k != "pronouncement_family"}
            entry = _make_tool_call_entry(
                "search_standards_chunks", search_standards_chunks,
                {"query_text": user_query, "norm_filters": lifted_filters, "top_k": 5},
            )
            hits = (entry.get("result") or {}).get("result")
            relevant = [
                h for h in (hits if isinstance(hits, list) else [])
                if isinstance(h, dict) and (h.get("vector_similarity") or 0.0) >= RELEVANT_HIT_SIMILARITY_FLOOR
            ]
            if relevant:
                logger.info("_fill_retrieval_gaps: family-only filter -- adding %d relevance-gated hit(s) with the family filter lifted", len(relevant))
                entry["result"]["result"] = relevant
                entry["_relevance_gated"] = True
                new_calls.append(entry)
            else:
                logger.info("_fill_retrieval_gaps: family-only filter -- nothing relevant outside it, filter was likely correct")

    # ── Gap 3: an uploaded live document never actually gets searched ───
    # Whether this session has a ready live document is a FACT (checked
    # against live_db), not a topic guess -- so unlike gaps 1-2 above,
    # this doesn't depend on classify_corpus_llm's routing at all. Mirrors
    # gap 1's reasoning exactly: an executor that never happens to call
    # search_live_chunks would otherwise silently never search the very
    # document the user just uploaded, no matter how directly their
    # question was about it.
    if live_scope is not None:
        already_searched_live = any(c.get("tool") == "search_live_chunks" for c in exec_tool_calls)
        if not already_searched_live:
            try:
                from ragcore.live import live_db
                user_id, session_id = live_scope
                has_ready_doc = any(
                    d.get("status") == "ready"
                    for d in live_db.list_documents(user_id, session_id)
                )
            except Exception:
                logger.warning("_fill_retrieval_gaps: could not check for a ready live document", exc_info=True)
                has_ready_doc = False
            if has_ready_doc:
                from ragcore.pipeline.ragcore_tools import _build_live_tools
                logger.info("_fill_retrieval_gaps: session has a ready live document but it was never searched -- adding deterministic search_live_chunks call")
                live_tools = _build_live_tools(*live_scope)
                new_calls.append(_make_tool_call_entry(
                    "search_live_chunks", live_tools["search_live_chunks"].function,
                    {"query_text": user_query},
                ))
            elif not any(c.get("tool") in ("list_live_documents", "attach_live_document") for c in exec_tool_calls):
                # ── Gap 4: nothing ready in THIS session, but the executor
                # never even tried list_live_documents/attach_live_document
                # either -- confirmed live as a real, reproducible miss:
                # tool-description guidance alone ("call this when the user
                # refers to an earlier upload") was NOT reliably followed --
                # a real test with 2 documents uploaded in earlier sessions
                # went straight to corpus search and ended in a wrongly-
                # confused clarification response, never once calling
                # either live-doc discovery tool. Same class of gap as 1-3
                # above (an executor that never happens to call the right
                # tool silently loses the capability), same fix shape: a
                # deterministic call, not a stronger prompt (already tried
                # and confirmed insufficient on its own).
                #
                # If the user has EXACTLY ONE ready document from an
                # earlier session, auto-attach AND search it directly --
                # unambiguous, no guessing which document they mean. With
                # zero or multiple, deterministically list them instead so
                # the synthesizer sees the REAL set and can ask the user to
                # pick, rather than claiming no documents exist at all.
                try:
                    from ragcore.live import live_db
                    user_id, session_id = live_scope
                    other_ready = [d for d in live_db.list_documents(user_id, None) if d.get("status") == "ready"]
                except Exception:
                    logger.warning("_fill_retrieval_gaps: could not check for ready documents in other sessions", exc_info=True)
                    other_ready = []
                # Relevance gate -- confirmed live as a real, repeated bug
                # without this: an account with exactly one old ready
                # upload got that SAME unrelated document silently
                # attached and searched on every single ordinary corpus
                # question afterward, regardless of topic (e.g. an
                # STANDARDS-standards question with zero connection to a
                # long-forgotten SLA-template upload from a different
                # session), spending real tool calls and synthesizer
                # context on evidence that had nothing to do with what was
                # actually asked. Only reached when other_ready is
                # non-empty, so this extra LLM call never fires for an
                # account with no history at all.
                if other_ready and not classify_live_reference_llm(user_query):
                    other_ready = []
                if len(other_ready) == 1:
                    from ragcore.pipeline.ragcore_tools import _build_live_tools
                    logger.info("_fill_retrieval_gaps: exactly one ready live document exists in another session -- auto-attaching it")
                    live_tools = _build_live_tools(*live_scope)
                    attach_result = _make_tool_call_entry(
                        "attach_live_document", live_tools["attach_live_document"].function,
                        {"doc_id": str(other_ready[0]["doc_id"])},
                    )
                    new_calls.append(attach_result)
                    if (attach_result.get("result") or {}).get("success"):
                        new_calls.append(_make_tool_call_entry(
                            "search_live_chunks", live_tools["search_live_chunks"].function,
                            {"query_text": user_query},
                        ))
                elif other_ready:
                    from ragcore.pipeline.ragcore_tools import _build_live_tools
                    logger.info("_fill_retrieval_gaps: %d ready live documents exist in other sessions -- adding deterministic list_live_documents call", len(other_ready))
                    live_tools = _build_live_tools(*live_scope)
                    new_calls.append(_make_tool_call_entry(
                        "list_live_documents", live_tools["list_live_documents"].function, {},
                    ))

    return new_calls


def _worth_retrying(result: dict) -> bool:
    """A declined content answer to an ordinary question: not a count, a clarification request, a guardrail refusal, an uploaded-document turn
    or a failed turn."""
    from ragcore.pipeline import decline
    if not isinstance(result, dict) or result.get("_query_type_hint") != "content":
        return False
    if result.get("_guardrail") not in (None, "", "answerable") or result.get("_live_intent"):
        return False
    return decline.is_decline(result.get("answer"))


def run_pipeline(
    user_query: str, conversation_history: list[dict] | None = None, session_id: int | str | None = None,
    last_referenced_docs: list[dict] | None = None, user_id: int | None = None,
    on_event=None,
) -> tuple[dict, dict]:
    """
    on_event (optional, added for live progress streaming): a plain
    callable invoked synchronously, from whichever thread this function
    runs in, with a dict for each stage transition / tool call / error as
    the pipeline actually executes it -- see webapp/server.py's
    api_chat_stream, the only caller that passes this today. None (the
    default) makes this function behave exactly as before -- every other
    caller (benchmark scripts, the plain /api/chat route) is unaffected.

    user_id (optional, added for live ingestion): the authenticated
    chat_db user making this query, from request.state.user -- NEVER
    LLM-supplied. Passed straight through to _run_pipeline_inner as
    live_scope=(user_id, session_id), which registers the live-doc tools
    (search_live_chunks, generate_adm, etc.) for this identity if the
    session has at least one `ready` uploaded document. See ragcore_tools.
    build_executor_tool_processor's docstring and the live-ingestion
    plan's SECURITY section for why identity must flow this way rather
    than as a tool argument. webapp/server.py's _run_query is the only
    caller that needs to pass this.

    Runs the RAGCORE pipeline end-to-end, wrapped in one root Phoenix/OTel
    span (visible in the Phoenix UI at http://localhost:6006) covering the
    whole query -- every stage's own span (LLM calls, agent runs, tool
    calls) nests under this one. Returns (result, exec_results) — the same
    two-dict shape the old pipeline.run_pipeline had.

    conversation_history (optional): prior turns of the SAME chat session,
    oldest first, as [{"role": "user"|"assistant", "content": str}, ...] --
    see ragcore_agents._format_conversation_history for how it's rendered
    into prompts. Callers (webapp/server.py) build this straight from
    chat_db's persisted messages for the session; nothing in this module
    stores conversation state itself.

    last_referenced_docs (optional): real doc_id/doc_title/country pairs
    actually cited in the previous assistant turn of this session (see
    webapp/server.py's _last_referenced_docs) -- handed to the executor so
    a follow-up like "summarize the report mentioned above" can resolve to
    the actual document instead of the LLM guessing from prose alone.

    session_id (optional): the chat_db session this query belongs to.
    Propagated via openinference.instrumentation.using_session -- the
    sanctioned OpenInference context manager that stamps session.id onto
    every span created within it, which is what Phoenix's own Sessions
    view actually groups by (a plain one-off root_span.set_attribute call
    does NOT get picked up by that grouping -- confirmed live: two turns
    of one chat_db session still showed up as two separate, ungrouped
    auto-UUID sessions in Phoenix until this was switched to using_session).
    Without session_id, each call gets Phoenix's own default per-trace
    UUID, same as before this feature existed -- confirmed live as a real
    gap before this fix: session_id was tracked in chat_db for
    conversation-history purposes but never reached the tracing layer at
    all, so a multi-turn conversation (including a follow-up resolved via
    iterate_query_llm, see its own docstring) had no visible link between
    its turns in Phoenix.
    """
    # Fresh per-query cache for get_chunk_content's within-turn de-dup (see
    # ragcore_tools.reset_chunk_content_cache's own docstring -- confirmed
    # live as a real, expensive bug: the same (doc_id, chunk_id) pair was
    # re-fetched 5-6+ times in one turn with nothing new learned each time).
    # Reset here, not just once at import time, so a request that reuses
    # this thread (webapp/server.py's run_in_threadpool) never sees a
    # stale cache from a PREVIOUS user's query.
    from ragcore.pipeline.ragcore_tools import reset_chunk_content_cache, RETRIEVAL_FAILURES
    reset_chunk_content_cache()

    session_ctx = using_session(str(session_id)) if session_id is not None else nullcontext()
    with session_ctx, ragcore_tracing.chain_span("ragcore.query") as root_span:
        if session_id is not None:
            root_span.set_attribute(SpanAttributes.SESSION_ID, str(session_id))
        live_scope = (user_id, session_id) if user_id is not None else None
        # Corpus sub-searches that failed this turn (see ragcore_tools.
        # RETRIEVAL_FAILURES) -- merged into tool_errors so a failure is
        # visible in the server's error count and in tracing, instead of
        # only looking like "that corpus had nothing".
        retrieval_failures: list[str] = []
        _failures_token = RETRIEVAL_FAILURES.set(retrieval_failures)
        _ledger_token = turn_ledger.start_turn()
        failure: turn_ledger.StageFailure | None = None
        try:
            result, exec_results = _run_pipeline_inner(
                user_query, conversation_history, last_referenced_docs, live_scope=live_scope, on_event=on_event,
            )
            if config.RAGCORE_DECLINE_RETRY and _worth_retrying(result):
                # The same question can be answered on one run and declined on the next: the early stages' choices (rewrite, filters,
                # routing) vary a little, and a decline is the safe result when the evidence is missed. A declined answer therefore gets
                # one more run of the whole turn; the second answer replaces it only if it is not itself a decline.
                from ragcore.pipeline import decline
                turn_ledger.record("decline_retry", turn_ledger.RETRIED,
                                   "the first answer declined (said the information is not available), so the question was run once more",
                                   "the answer shown comes from the second run when that run found an answer")
                first = (result, exec_results)
                try:
                    second = _run_pipeline_inner(user_query, conversation_history, last_referenced_docs, live_scope=live_scope, on_event=on_event)
                except turn_ledger.StageFailure:  # fallback-ok: a failed second run leaves the first answer, and the ledger shows the retry
                    second = None
                if second is not None and not decline.is_decline(second[0].get("answer")):
                    result, exec_results = second
                    result["_decline_retry"] = "replaced"
                else:
                    result, exec_results = first
                    result["_decline_retry"] = "both_declined"
        except turn_ledger.StageFailure as exc:  # fallback-ok: converted to a failed turn that names the stage (_outcome='failed'), never to an answer
            failure = exc
            logger.error("turn failed at stage %s: %s", exc.stage, exc.reason)
            result, exec_results = _failed_turn(exc)
        finally:
            RETRIEVAL_FAILURES.reset(_failures_token)
            ledger = turn_ledger.end_turn(_ledger_token)
        # What happened this turn, derived from the ledger and never declared by a model: answered, answered with stated
        # gaps, or failed at a named stage.
        result["_outcome"] = "failed" if failure else ledger.outcome()
        result["_ledger"] = ledger.as_dicts()
        if retrieval_failures:
            exec_results.setdefault("tool_errors", []).extend(
                {"tool": "search_all_corpora_chunks", "error": msg} for msg in retrieval_failures
            )
        ragcore_tracing.set_io(root_span, input_value=user_query, output_value=result.get("answer"))
        # Structured, queryable metrics on the root span -- before this,
        # everything about a query's outcome (query_type, whether the
        # guardrail fired, how much evidence came back, retrieval mode) was
        # only readable by opening the free-text input/output JSON blob.
        # Phoenix can filter/aggregate/chart real attributes like these
        # across queries; it can't do that with unstructured text.
        root_span.set_attribute("ragcore.query_type", result.get("_query_type_hint") or "")
        root_span.set_attribute("ragcore.guardrail_verdict", result.get("_guardrail") or "none")
        root_span.set_attribute("ragcore.retrieval_mode", config.RAGCORE_RETRIEVAL_MODE)
        root_span.set_attribute("ragcore.executor_success", bool(result.get("_executor_success")))
        root_span.set_attribute("ragcore.executor_iterations", result.get("_executor_iterations") or 0)
        root_span.set_attribute("ragcore.evidence.chunk_count", len(exec_results.get("chunks") or []))
        root_span.set_attribute("ragcore.evidence.asset_count", len(exec_results.get("assets") or []))
        root_span.set_attribute("ragcore.evidence.tool_error_count", len(exec_results.get("tool_errors") or []))
        doc_count = exec_results.get("document_count")
        if isinstance(doc_count, dict) and doc_count.get("unique_document_count") is not None:
            root_span.set_attribute("ragcore.evidence.unique_document_count", doc_count["unique_document_count"])
        tool_calls = result.get("_tool_calls") or []
        root_span.set_attribute("ragcore.tool_call_count", len(tool_calls))
        root_span.set_attribute("ragcore.tool_call_failure_count", sum(1 for c in tool_calls if not (c.get("result") or {}).get("success")))
        usage_summary = Token_tracker.get_current_query_usage()
        if usage_summary:
            root_span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, usage_summary["prompt_tokens"])
            root_span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, usage_summary["completion_tokens"])
            root_span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_TOTAL, usage_summary["total_tokens"])
        return result, exec_results


def _account_for_retrieval(tool_calls: list[dict]) -> None:
    """Retrieval failures must reach the answer; they may never read as "the corpus has nothing on this".
    Every search failed  -> the turn fails, naming retrieval.
    Some part failed     -> the turn carries on and the ledger records what is missing (the answer must state it).
    A failed call that a later call of the same tool made good is not a loss."""
    from ragcore.pipeline.ragcore_tools import RETRIEVAL_FAILURES
    searches = [c for c in tool_calls if c.get("tool") in _SEARCH_TOOL_NAMES]
    ok_tools = {c["tool"] for c in searches if (c.get("result") or {}).get("success")}
    failed = [c for c in searches if not (c.get("result") or {}).get("success")]
    if searches and not ok_tools:
        reason = str((failed[0].get("result") or {}).get("error") or "unknown error")[:200]
        raise turn_ledger.StageFailure("retrieval", f"every search failed ({reason})", retryable=True)
    lost = list(RETRIEVAL_FAILURES.get() or []) + [
        f"{c['tool']}: {str((c.get('result') or {}).get('error'))[:160]}" for c in failed if c["tool"] not in ok_tools]
    for msg in dict.fromkeys(lost):
        turn_ledger.degrade("retrieval", f"Part of the search could not be run ({msg}).",
                            "the results are incomplete; do not conclude that a document or fact is absent from the corpus on the strength of them")


def _references_block(answer: str, chunks: list[dict] | None) -> str:
    """The exact place in its source for every [n] the answer cites, built in code from each passage's stored citation --
    the model is never asked to write one, so a page or paragraph here cannot be wrong or invented. A marker whose passage
    has no citation (original tables, live uploads) is simply not listed; with nothing to list there is no block."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,3})\]", answer or "")})
    by_index = {h.get("_citation_index"): h for h in chunks or [] if isinstance(h.get("_citation_index"), int)}
    lines = [f"[{n}] {by_index[n]['citation']}" for n in cited if n in by_index and by_index[n].get("citation")]
    return ("\n\n**Sources**\n" + "\n".join(lines)) if lines else ""


def _failed_turn(failure: turn_ledger.StageFailure) -> tuple[dict, dict]:
    """The result of a turn that could not be completed: it says which stage failed and why. No evidence, no guess."""
    result = {
        "answer": failure.user_message(), "_failed_stage": failure.stage, "_failure_reason": failure.reason,
        "_retryable": failure.retryable, "_tool_calls": [], "_guardrail": None,
    }
    exec_results = {"chunks": [], "assets": [], "tool_errors": [{"tool": failure.stage, "error": failure.reason}]}
    return result, exec_results


def _run_pipeline_inner(
    user_query: str, conversation_history: list[dict] | None = None,
    last_referenced_docs: list[dict] | None = None,
    live_scope: tuple[int, int | None] | None = None,
    on_event=None,
) -> tuple[dict, dict]:
    def _stage_event(stage: str, label: str) -> None:
        # Emits a stage-boundary event (distinct from RagcoreTrackerCallback's
        # own per-tool-call events, which only fire from inside an agent's
        # tool-calling loop) -- the UI needs "now understanding the query"/
        # "now searching"/"now writing the answer" even for the parts of a
        # stage (iterate_query_llm, assess_query_llm) that aren't
        # themselves an Agent with a callback attached.
        if on_event is None:
            return
        try:
            on_event({"type": "stage", "stage": stage, "label": label})
        except Exception:
            logger.debug("on_event stage callback failed", exc_info=True)

    # ── Step 1: query iterator (real LLM judgment, single-shot) -- ALWAYS
    # runs FIRST now, unconditionally, before classification/routing/
    # guardrail. Previously this ran conditionally (gated on a
    # needs_iteration verdict) and AFTER those three steps, which meant a
    # genuinely unclear or conversationally-elliptical raw query (a typo-
    # laden phrasing, a short follow-up relying on history, filler-heavy
    # wording) was what query-type classification, corpus routing, and the
    # guardrail actually saw and judged -- real risk of misclassifying,
    # misrouting between the RAGCORE/STANDARDS tool bags, or wrongly rejecting
    # a legitimate question, before the query was ever cleaned up. Moving
    # this first (per explicit direction) means every downstream judgment
    # call reads the resolved, cleaned-up semantic_query instead of the
    # raw one -- worth the fixed extra call this costs on every query now
    # (previously sometimes skipped) for that correctness gain. ──────────
    Token_tracker.start_stage("understand")
    _stage_event("understand", "Understanding your question")

    # ── Step 0: follow-up resolver (real LLM judgment, single-shot, ONE
    # job) -- runs BEFORE iterate_query_llm, and reassigns user_query to
    # its resolved output for the rest of this function. See ragcore_agents.
    # resolve_followup_query's own docstring for why this is a SEPARATE
    # call from iterate_query_llm rather than one more clause in that
    # prompt (confirmed live: the reference-resolution instruction already
    # in _QUERY_ITERATOR_PROMPT failed on two separate real cases despite
    # being explicit and having worked examples). Safe to reassign
    # user_query here -- callers (webapp/server.py) already persist the
    # raw, as-typed message to chat history independently of this
    # function/before calling it, so nothing downstream of this point
    # (executor prompt, synthesizer's "Original question", retrieval, the
    # tracing root span's own input_value in run_pipeline) losing the raw
    # fragment in favor of the resolved question is a regression -- it's
    # the whole fix. ───────────────────────────────────────────────────
    typed_query = user_query  # exactly what the user wrote this turn, before follow-up resolution folds context in
    followup = resolve_followup_query(user_query, conversation_history=conversation_history)
    user_query = followup.get("resolved_query") or user_query

    # ── Step 1a: documents the question names, found in the registry in code (named_documents.find) -- no model reads
    # the question for this. A named document is pinned: the question is about what it says, so the rewrite is not
    # asked for (its wording turned "explain X" into "existence of X", 18 of 50 on 2026-11-02; the question itself is
    # searched) and the type, the corpus and the scope below are decided by the lookup. Nothing named -> every step
    # below runs as before. ───────────────────────────────────────────────────────────────────────────────────────
    pinned_docs: list[dict] = []
    if config.RAGCORE_NAMED_DOC_LOOKUP:
        from ragcore.retrieval import named_documents
        pinned_docs = named_documents.find(user_query) or named_documents.find(typed_query)
        if not config.RAGCORE_PIN_BY_TITLE:
            # An identifier (a doc id, a standard's number) names a document exactly. A run of title words is only a phrase that
            # a question may use while naming another source as well, or while asking about the topic; pinning on it alone
            # drops everything else the question names (measured 2026-11-09: two comparison questions lost one side).
            pinned_docs = [d for d in pinned_docs if d.get("by") == "id"]
    if pinned_docs:
        iterated = {"original_query": user_query, "semantic_query": user_query, "generated_queries": [user_query]}
        turn_ledger.record("named_documents", turn_ledger.OK,
                           ("boosted by name: " if config.RAGCORE_NAMED_DOC_BOOST else "pinned by name: ") + ", ".join(f"{d['doc_id']} (matched '{d['matched']}')" for d in pinned_docs))
    else:
        iterated = iterate_query_llm(user_query, conversation_history=conversation_history)
    semantic_query = iterated.get("semantic_query") or user_query

    # ── Step 2: query_type classifier (real LLM judgment, single-shot) --
    # reads the CLEANED semantic_query, not the raw one. ─────────────────
    classification = {"query_type": "content", "needs_iteration": False} if pinned_docs else classify_query_type_llm(semantic_query)
    query_type_hint = classification["query_type"]

    # ── Step 3: corpus router (real LLM judgment, single-shot) -- decides
    # whether this query needs the RAGCORE audit-report tool bag, the
    # STANDARDS standards tool bag, or both, BEFORE the executor's tools are
    # registered (see ragcore_tools.build_executor_tool_processor's corpora=
    # param). Also reads the cleaned semantic_query. ─────────────────────
    if pinned_docs and config.RAGCORE_NAMED_DOC_BOOST:
        # A named document adds its corpus to the router's choice; it does not replace it (the question may need another corpus too).
        corpus_classification = classify_corpus_llm(semantic_query)
        corpus_classification["corpora"] = list(dict.fromkeys(
            [*corpus_classification["corpora"], *named_documents.corpora_of(pinned_docs)]))
    else:
        corpus_classification = {"corpora": named_documents.corpora_of(pinned_docs)} if pinned_docs else classify_corpus_llm(semantic_query)
    corpora = corpus_classification["corpora"]

    # ── Live-doc check moved HERE (was originally computed much later,
    # after the guardrail) -- confirmed live as a real bug: the guardrail
    # used to run completely blind to whether a live document was even
    # uploaded for this session, so an ordinary "give me the checklist for
    # the uploaded document"/"summarise this report" question -- clearly
    # answerable once a real ready document exists -- could get rejected
    # as out_of_scope purely because its phrasing doesn't obviously match
    # the guardrail's static RAGCORE/STANDARDS/ENVAUDIT framing. Same cheap check
    # _run_pipeline_inner used to do just before the executor step; moved
    # up so assess_query_llm can be told a live document exists BEFORE it
    # judges scope, not after. See that later comment (still there, just
    # now reusing this same computed value) for classify_live_intent_llm's
    # own reasoning, unaffected by this move. ─────────────────────────────
    # effective_live_scope gates TOOL REGISTRATION (list_live_documents,
    # attach_live_document, search_live_chunks, generate_adm, etc.) -- true
    # whenever the user has ANY ready document, in ANY of their past
    # sessions, not just this one. Widened from session-only after a
    # confirmed-live recurring bug across 3 different users: upload a
    # document, start a NEW chat, ask about "the report" -- with
    # session-only scoping, no live tool was ever registered for that turn
    # at all, so the executor had no way to even discover the document
    # existed, let alone offer to attach it (see ragcore_tools.
    # attach_live_document). session_has_ready_doc stays the narrower,
    # THIS-session-only check -- still what gates live_intent/
    # restrict_to_live below, since "answer from the document only" should
    # only ever activate once something is ACTUALLY attached here, not
    # merely discoverable.
    effective_live_scope = None
    session_has_ready_doc = False
    if live_scope is not None:
        try:
            from ragcore.live import live_db
            user_id, session_id = live_scope
            user_docs = live_db.list_documents(user_id, None)
            if any(d.get("status") == "ready" for d in user_docs):
                effective_live_scope = live_scope
                from ragcore.pipeline import ragcore_tools
                ragcore_tools.set_live_question(live_scope, user_query)
            session_has_ready_doc = any(
                d.get("status") == "ready" and d.get("session_id") == session_id for d in user_docs
            )
        except Exception:
            logger.warning("_run_pipeline_inner: could not check for a ready live document -- guardrail/live tools will treat this turn as if none exists", exc_info=True)

    # ── Count questions first (RAGCORE_COUNT_BEFORE_GUARDRAIL): the count route reads the question as a query over the
    # library's own metadata and only answers when it can, so a question it answers is in scope by construction -- the
    # guardrail's call (about 1.7K of the ~6K tokens a count answer used to cost) is not needed for it. A question with no
    # subject at all still gets the cheap subject check first; a question the route declines goes on to the guardrail below,
    # unchanged. ────────────────────────────────────────────────────────────────────────────────────────────────────────
    count_route_tried = False
    _subject_cache: dict = {}

    def _subject_named() -> bool:
        if "v" not in _subject_cache:
            _subject_cache["v"] = classify_subject_llm(user_query)
        return _subject_cache["v"]

    if (config.RAGCORE_COUNT_BEFORE_GUARDRAIL and config.RAGCORE_COUNT_ROUTE and query_type_hint in ("count", "calculate")
            and effective_live_scope is None and not pinned_docs
            and not (config.RAGCORE_SUBJECT_CHECK and not conversation_history and not _subject_named())):
        from ragcore.pipeline import count_route
        count_route_tried = True
        routed = count_route.answer(user_query, semantic_query, corpora_hint=corpora)
        if routed:
            Token_tracker.end_stage("understand")
            return ({
                "answer": routed["answer"], "_understood": {"count_route": routed["spec"]}, "_iterated": iterated,
                "_query_type_hint": query_type_hint, "_norm_filters": {}, "_corpora": corpora, "_live_intent": None,
                "_executor_success": True, "_executor_iterations": 0, "_tool_calls": [routed["tool_call"]],
                "_guardrail": None,
            }, {
                "chunks": [], "assets": [], "document_count": routed["result"],
                "calculation_results": [], "minio_files": [], "tool_errors": [],
            })
        if config.RAGCORE_RETYPE_DECLINED_COUNT and query_type_hint in ("count", "calculate"):
            turn_ledger.record("query_type", turn_ledger.OK, "the count route found the question needs the documents' content; treated as a content question")
            query_type_hint = "content"

    # ── Step 4: guardrail (real LLM judgment, single-shot) -- reject
    # out-of-scope questions and ask for clarification on vague ones,
    # BEFORE any retrieval work runs. Reads the cleaned semantic_query too
    # -- iterate_query_llm already resolved it against conversation_history,
    # so the guardrail no longer has to judge scope from an ambiguous raw
    # short reply on its own. Now also told whether a live document exists
    # for this session (see comment above) so it doesn't reject a
    # legitimate "the uploaded document" question just because it can't
    # see the document itself. ────────────────────────────────────────────
    assessment = {"verdict": "answerable", "message": ""} if pinned_docs else assess_query_llm(   # a document we hold, named, is in scope
        semantic_query, conversation_history=conversation_history,
        has_live_document=effective_live_scope is not None,
    )
    if assessment["verdict"] == "out_of_scope":
        # A model's sense of scope is never allowed to turn away a question the corpus can answer: when the
        # corpus holds a close match (cosine at or above the level every in-corpus test question reached, see
        # ragcore_tools.RETRY_SIMILARITY_FLOOR's calibration), the question goes ahead.
        probe = _corpus_scope_probe(semantic_query)
        if probe:
            logger.info("out_of_scope overruled by retrieval: best similarity %.3f (%s) for %r", probe[0], probe[1], semantic_query)
            assessment = {"verdict": "answerable", "message": ""}
    # A question that names nothing cannot be out of scope: the guardrail has no subject to judge, so its "out of scope" is as
    # unfounded as an "answerable" would be. Both verdicts therefore go through the subject check (the cached call).
    if (assessment["verdict"] in (("answerable", "out_of_scope") if config.RAGCORE_SUBJECT_CHECK else ("answerable",))
            and (config.RAGCORE_SUBJECT_CHECK or config.RAGCORE_REFERENT_GATE)
            and not pinned_docs and effective_live_scope is None and not conversation_history
            and (
                # the user's own words (not the rewrite, which can supply a subject the user never gave) say nothing about what is asked
                (not _subject_named()) if config.RAGCORE_SUBJECT_CHECK
                # earlier, weaker signal (kept for when the check is off): the router found nothing to look up and the corpus holds no close match
                else (corpus_classification.get("no_database") and not _corpus_scope_probe(semantic_query))
            )):
        # The router found nothing to look up, nothing is uploaded or named, and there is no earlier turn the question could refer to:
        # searching would only return the nearest unrelated passages for the writer to build an answer on.
        assessment = {"verdict": "needs_clarification", "message": (
            "I couldn't tell what this question refers to. Could you say which document, country, standard or topic you mean "
            "(for example a report title or document ID), or upload the document you are asking about?")}
    if assessment["verdict"] != "answerable":
        Token_tracker.end_stage("understand")
        result = {
            "answer": assessment["message"],
            "_understood": {},
            "_iterated": iterated,
            "_query_type_hint": None,
            "_norm_filters": {},
            "_corpora": corpora,
            "_live_intent": None,  # classify_live_intent_llm never runs on a rejected turn (still true -- only the EXISTENCE check moved earlier, not the intent classification)
            "_executor_success": None,
            "_executor_iterations": 0,
            "_tool_calls": [],
            "_guardrail": assessment["verdict"],
        }
        exec_results = {
            "chunks": [], "assets": [], "document_count": None,
            "calculation_results": [], "minio_files": [], "tool_errors": [],
        }
        return result, exec_results

    # ── Metadata questions (counts, breakdowns, shares, averages, per year): answered from the document registry by
    # count_route -- one call to read the question as a query, the counts computed, one call to word the answer --
    # instead of the full chain below (34-120K tokens for a number, measured 2026-11-01). Anything that needs what the
    # documents say goes on below, unchanged.
    if config.RAGCORE_COUNT_ROUTE and query_type_hint in ("count", "calculate") and effective_live_scope is None and not count_route_tried:
        from ragcore.pipeline import count_route
        routed = count_route.answer(user_query, semantic_query, corpora_hint=corpora)
        if routed:
            Token_tracker.end_stage("understand")
            result = {
                "answer": routed["answer"], "_understood": {"count_route": routed["spec"]}, "_iterated": iterated,
                "_query_type_hint": query_type_hint, "_norm_filters": {}, "_corpora": corpora, "_live_intent": None,
                "_executor_success": True, "_executor_iterations": 0, "_tool_calls": [routed["tool_call"]],
                "_guardrail": None,
            }
            exec_results = {
                "chunks": [], "assets": [], "document_count": routed["result"],
                "calculation_results": [], "minio_files": [], "tool_errors": [],
            }
            return result, exec_results
        if config.RAGCORE_RETYPE_DECLINED_COUNT and query_type_hint == "count":
            # The count route declined: the question needs what documents say, not a metadata count. Left typed "count" it
            # would take the no-search deterministic-count path and skip every content check (Q13, 2026-11-05).
            turn_ledger.record("query_type", turn_ledger.OK, "the count route found the question needs the documents' content; treated as a content question")
            query_type_hint = "content"

    # ── Step 5: understander_agent (entity extraction + intent) ─────────
    # one named document: nothing left for the understander to extract or match -- unless named documents only boost, when the
    # question's other references (a country, a report it describes) still have to be read (RAGCORE_NAMED_DOC_SKIP_UNDERSTANDER:
    # skipped anyway, the boost alone represents the named document)
    single_pinned = len(pinned_docs) == 1 and (not config.RAGCORE_NAMED_DOC_BOOST or config.RAGCORE_NAMED_DOC_SKIP_UNDERSTANDER)
    if single_pinned:
        understood = named_documents.understood_for(user_query, iterated, query_type_hint)
        understood["answer_scope"] = classify_answer_scope_llm(user_query)["answer_scope"]
    else:
        understander = get_understander_agent(callbacks=RagcoreTrackerCallback("understand", on_event=on_event))
        understood = run_understander(
            understander, user_query, iterated=iterated, query_type_hint=query_type_hint,
            conversation_history=conversation_history,
        )
    Token_tracker.end_stage("understand")
    turn_ledger.raise_if_deferred()      # a filter matcher that failed inside a tool call ends the turn here (no silent default)

    # norm_filters now comes straight from the understander's own
    # normalize_filters tool call (a real, DB-backed tool call it made
    # itself -- see run_understander/_ensure_norm_filters) -- no separate
    # deterministic filter-normalization step between agent stages anymore.
    carried_filters = _sanitize_understood_filters(understood, typed_query, bool(followup.get("is_followup")))
    from ragcore.pipeline.ragcore_agents import _format_conversation_history
    if not single_pinned:
        _apply_registry_filters(understood, typed_query, bool(followup.get("is_followup")), carried_filters,
                                resolved_query=user_query, history_block=_format_conversation_history(conversation_history))
    if pinned_docs and not config.RAGCORE_NAMED_DOC_BOOST:
        named_documents.pin_filters(understood, pinned_docs)      # the registry decides the scope, not an LLM's guess
    norm_filters = understood.get("norm_filters") or {}

    # ── Step 6: executor_agent -- finalizes the retrieval strategy AND
    # actually carries it out itself: search_chunks (cosine-similarity
    # ranked), the key-summary->full-text switch diversion, real
    # table/figure asset lookup for has_table/has_figure hits, etc. ──
    Token_tracker.start_stage("execute")
    _stage_event("execute", "Searching the corpus")
    generated_queries = understood.get("semantic_queries") or iterated.get("generated_queries") or [user_query]
    # One decision, made by the dedicated classifier. The understander is told to copy it; if it differs anyway, the
    # classifier's value stands and the difference is recorded -- two judgements of the same question must never route
    # one turn down two different paths (a "count" route never searches the passages, so a list question that went
    # that way came back with zero evidence).
    query_type = query_type_hint
    if understood.get("query_type") not in (None, query_type_hint):
        turn_ledger.record("query_type", turn_ledger.OK,
                           f"understander proposed '{understood.get('query_type')}'; the classifier's '{query_type_hint}' was kept")
    understood["query_type"] = query_type_hint
    # corpora decided in step 1 -- registers the RAGCORE tool bag, the
    # STANDARDS tool bag, or both (see get_executor_agent's docstring).
    #
    # effective_live_scope is now computed earlier (see the guardrail step
    # above, step 4) -- reused here as-is. live_scope is only actually
    # PASSED to the executor if this session has a `ready` live document;
    # a live_scope with nothing to search would just add dead tool
    # descriptions to every prompt for a user who never uploaded anything.
    # Mirrors _SHARED_EXECUTOR_TOOLS's own always-registered-when-relevant
    # reasoning (ragcore_tools.py's comment above that list), applied to a
    # scope that's sometimes not relevant at all rather than always is.

    # ── Live-doc intent: "answer from the uploaded document only" is the
    # DEFAULT once one exists, per an explicit product decision -- the
    # corpus is only searched when the user explicitly asks to compare/
    # audit/benchmark against it. Only meaningful (and only ever run) when
    # a ready live document actually exists this turn; a session with no
    # live document always behaves exactly as before (live_intent stays
    # None, restrict_to_live stays False, nothing about this feature
    # changes an ordinary corpus-only query). See classify_live_intent_llm
    # and build_executor_tool_processor's restrict_to_live docstring for
    # why this is enforced at tool-registration time, not just prompted.
    live_intent = None
    if session_has_ready_doc:
        live_intent = classify_live_intent_llm(semantic_query)["live_intent"]
        # Deterministic override: the query names a real standards document
        # by its own identifier (a GUID/ISSAI/STANDARDS-P number), not just a
        # generic "compare"/"benchmark" verb -- classify_live_intent_llm's
        # own prompt already SAYS this should mean compare_with_corpus, but
        # confirmed live as a real failure on exactly the short, low-signal
        # follow-up this rule is for: "I mean GUID 5259" has no comparison
        # verb at all, just a bare document reference, and the prompt's own
        # stated bias is to default to document_only "when genuinely
        # unsure" -- so a terse named-document follow-up kept losing to
        # that default and got answered (or refused) as if it were about
        # the uploaded document, when a real, named external standard can
        # never BE the uploaded document. A regex match on the document's
        # own identifier is far higher-confidence than asking the model to
        # read intent from three words, so it overrides the classifier
        # outright rather than just being one more thing the prompt hopes
        # gets weighted correctly.
        if live_intent == "document_only" and _NAMED_STANDARD_RE.search(semantic_query):
            live_intent = "compare_with_corpus"
    restrict_to_live = live_intent == "document_only"

    # Only present when the understander recognized an explicit comparison
    # (see _UNDERSTANDER_PROMPT's COMPARISON QUESTIONS section) -- empty
    # list for the ordinary, much more common single-topic case, so this
    # adds nothing to the task text for any query that isn't a comparison.
    comparison_entities = understood.get("comparison_entities") or []
    # A side with no real filter value can't scope a search, so a
    # "comparison" whose sides carry none isn't one the system can act on --
    # confirmed live: a which-entity-satisfies-both-conditions question was
    # split into two filterless "sides" (its two topics), bypassing the
    # intersection tool built for exactly that shape.
    if comparison_entities and not any(
        any(v not in (None, "", [], {}) for v in (e.get("norm_filters") or {}).values())
        for e in comparison_entities
    ):
        logger.warning("dropping comparison_entities: no side carries a real filter value")
        comparison_entities = []
    breakdown_dimension = understood.get("breakdown_dimension")

    standards_norm_filters = understood.get("standards_norm_filters") or {}
    envaudit_norm_filters = understood.get("envaudit_norm_filters") or {}
    ragcore_manuals_norm_filters = understood.get("ragcore_manuals_norm_filters") or {}

    # N-way comparisons are split into N parallel, single-entity executor
    # calls (see _run_comparison_entities_split's own docstring for why --
    # confirmed live as the fix for a 6-entity comparison that both blew the
    # executor's own context window and took 6x as long as it needed to,
    # since one executor was handling all 6 entities sequentially in one
    # growing conversation). The ordinary single-topic case (the large
    # majority of queries -- no comparison_entities at all) is completely
    # unaffected, still one executor, same flat RAGCORE_EXECUTOR_MAX_ITER as
    # before. COUNT comparisons also stay on the single executor: the
    # executor prompt answers "how many X vs Y" with ONE
    # get_document_count_by_group call covering every side -- confirmed
    # live that splitting a 3-country count comparison instead ran three
    # full executors (~144k tokens) for the same three numbers.
    from ragcore.pipeline.ragcore_tools import SEARCH_WIDTH_DIVISOR, CARRIED_FILTERS
    _carried_token = CARRIED_FILTERS.set(carried_filters)
    _width_divisor = max(1, len(comparison_entities))
    if understood.get("answer_scope") == "focused":
        _width_divisor *= config.RAGCORE_FOCUSED_WIDTH_DIVISOR
    _sides_token = SEARCH_WIDTH_DIVISOR.set(_width_divisor)
    from ragcore.retrieval import unified_search as _unified
    _per_doc_token = _unified.PER_DOC_LIMIT.set(config.RAGCORE_LISTING_PER_DOC if understood.get("lists_documents") is True else 0)
    _boost_token = _unified.BOOST_DOC_IDS.set(
        tuple(d["doc_id"] for d in pinned_docs) if config.RAGCORE_NAMED_DOC_BOOST else ())
    deterministic_count = (
        _run_deterministic_count(understood, corpora, breakdown_dimension)
        if query_type == "count" and not comparison_entities and not restrict_to_live
        else None
    )
    side_counts = (_run_side_counts(comparison_entities, corpora)
                   if query_type in ("count", "calculate") and not restrict_to_live else None)
    if side_counts is not None:
        exec_result = side_counts
    elif comparison_entities and query_type != "count":
        exec_result = (_run_comparison_entities_prefetch(comparison_entities, corpora, generated_queries)
                       if (config.RAGCORE_COMPARISON_PREFETCH and query_type == "content" and not restrict_to_live) else None)
        if exec_result is None:
            exec_result = _run_comparison_entities_split(
                comparison_entities, corpora, query_type, generated_queries,
                effective_live_scope, restrict_to_live, on_event,
            )
        exec_result = _fill_full_document_gap(exec_result, comparison_entities, user_query, corpora)
    elif deterministic_count is not None:
        exec_result = deterministic_count
    else:
        # Deterministic pre-fetch for the multi-topic content shape (see
        # _run_deterministic_multi_search's own docstring): the query
        # iterator already decided there are 2+ distinct search angles, so
        # there's no judgment left about whether to search them -- only
        # whether the executor spends 2-3 of its own growing-conversation
        # turns doing it one at a time, or it happens once, in parallel, for
        # free (no LLM call). Excluded for live-document flows (restrict_to_
        # live's tool bag doesn't include search_all_corpora_chunks at all;
        # compare_with_corpus wants a specific Handbook-priority search
        # order this generic pre-fetch doesn't know about) and for count/
        # comparison shapes already handled above. NOT gated on query_type
        # itself -- confirmed live that "count" vs "content" is genuinely
        # unstable for the exact shape this targets ("which reports relate
        # to X or Y" swung between the two across otherwise-identical runs),
        # and the pre-fetch is about search efficiency, not what label the
        # query happened to get; reaching this branch at all already means
        # neither the comparison split nor the clean deterministic count
        # applied, whatever query_type says.
        # topic_query: an additional search query, alongside (never instead
        # of) generated_queries -- see _QUERY_ITERATOR_PROMPT's own comment
        # block (ragcore_agents.py, "investigative/analytical framing in
        # generated_queries") for the confirmed live evidence behind this:
        # a real correct document scored ~0 against EVERY literal-question
        # phrasing iterate_query_llm produced for that turn -- semantic_
        # query, both generated_queries, the raw query -- yet 0.95-0.98
        # against the bare topic phrase with the auditor's own analytical
        # framing stripped out. Comes from the SAME iterate_query_llm call
        # already made this turn (one more field in its JSON response), so
        # this costs zero extra LLM calls -- only one extra deterministic
        # search alongside the existing pre-fetch ones. Added unconditionally
        # whenever this branch is reached (confirmed live that a shorter
        # generated_query variant failed exactly as badly as a longer one,
        # so query length/shape isn't a reliable signal to gate this on),
        # except where corpus search isn't even in play this turn.
        topic_query = (
            iterated.get("topic_query")
            if (not restrict_to_live and live_intent != "compare_with_corpus")
            else None
        )
        search_queries = generated_queries + (
            [topic_query] if topic_query and topic_query not in generated_queries else []
        )
        logger.warning(
            "query iterator: user_query=%r generated_queries=%r topic_query=%r search_queries=%r",
            user_query, generated_queries, topic_query, search_queries,
        )
        prefetched_tool_calls = (
            _run_deterministic_multi_search(search_queries, corpora, norm_filters, standards_norm_filters, envaudit_norm_filters,
                                             ragcore_manuals_norm_filters)
            if (not restrict_to_live and live_intent != "compare_with_corpus"
                and (len(search_queries) > 1 or pinned_docs))     # a pinned document has no rewrite's second variant: its one query is enough
            else []
        )
        for _i, _entry in enumerate(prefetched_tool_calls):
            _q = search_queries[_i] if _i < len(search_queries) else "?"
            _hits = ((_entry.get("result") or {}).get("result") or [])
            _top = [(h.get("doc_id"), round(h.get("score", 0), 3)) for h in _hits[:5]] if isinstance(_hits, list) else "?"
            logger.warning("  prefetch search %r -> top hits %s", _q, _top)
        prefetch_found = _prefetch_found_anything(prefetched_tool_calls)
        if prefetched_tool_calls and not prefetch_found:
            logger.warning("prefetch ran but retrieved nothing -- leaving the executor its own search tools")
        if prefetch_found and config.RAGCORE_RETRIEVAL_MODE == "key_summary":
            # See _divert_top_prefetched_chunks' own docstring -- key_summary
            # mode needs a real "divert to full text" pass over this
            # evidence, and the executor can no longer be trusted to do it
            # once told these searches are already done.
            prefetched_tool_calls = prefetched_tool_calls + _divert_top_prefetched_chunks(prefetched_tool_calls)
        # E1: skip the executor's own LLM round when the pre-fetch already
        # found evidence and the query needs nothing search can't provide --
        # see classify_retrieval_followup_llm. Never skipped with a document
        # attached to THIS chat (live flows keep their executor behaviour;
        # other chats' documents are handled by _fill_retrieval_gaps, which
        # runs either way) or when the classifier can't decide (None).
        skip_executor = False
        search_again = False  # the check judged the pre-fetched passages don't hold the point asked about
        if prefetch_found and query_type == "content" and not session_has_ready_doc:
            digest = (_prefetch_evidence_digest(prefetched_tool_calls, config.RAGCORE_FOLLOWUP_EVIDENCE_PASSAGES)
                      if config.RAGCORE_FOLLOWUP_SEES_EVIDENCE else None)
            followup_needs = classify_retrieval_followup_llm(user_query, evidence=digest)
            skip_executor = followup_needs == []
            search_again = "further_search" in (followup_needs or [])
            logger.warning("retrieval follow-up needs=%r -> executor %s", followup_needs, "skipped" if skip_executor else "runs")
        if skip_executor:
            exec_result = {"success": True, "tool_calls": [], "iterations": 0}
        else:
            executor = get_executor_agent(
                callbacks=RagcoreTrackerCallback("execute", on_event=on_event), query_type=query_type, corpora=corpora,
                live_scope=effective_live_scope, restrict_to_live=restrict_to_live,
                exclude_tools=_MULTI_SEARCH_TOOL_NAMES if prefetch_found and not search_again else None,
            )
            exec_task = (
                f"User query: {user_query}\n"
                + (
                    "The user has an uploaded document active in this conversation, and this query is "
                    "about THAT DOCUMENT ONLY -- you were not given any corpus-search tools this turn "
                    "(only the document tools and, if useful, the calculate_* tools). Answer entirely "
                    "from search_live_chunks / get_live_chunk_content / list_live_requirements / "
                    "list_live_documents. Do not claim you lack access to standards or corpus content -- "
                    "you were not asked to use it for this turn.\n"
                    if restrict_to_live else ""
                )
                + (
                    "The user has an uploaded document active AND this query explicitly asks to compare/"
                    "audit/benchmark it against the standards corpus -- use search_live_chunks (or "
                    "get_live_chunk_content) for what the document itself says, AND search_all_corpora_chunks "
                    "(or the relevant single-corpus search tool) for the actual audit criteria/standard text, "
                    "and ground any comparison claim in a real citation from each side, not from memory.\n"
                    "For the corpus side specifically, follow this priority order, don't treat every corpus "
                    "hit as equally authoritative: FIRST call search_chunks with norm_filters={'doc_type': "
                    "'Handbook'} (or add that to whatever norm_filters this turn already has) -- the RAGCORE "
                    "Handbook (doc_type=\"Handbook\", doc_id RAGCORE-04/RAGCORE-05) is this corpus's own primary "
                    "authoritative reference for IT-audit criteria, and should be checked before anything "
                    "else. Only bring in OTHER corpus documents (other RAGCORE reports, STANDARDS/ENVAUDIT material) "
                    "as secondary/supporting citations if they come up as genuinely relevant on their own "
                    "merits (e.g. cited within the Handbook content itself, or directly on-topic where the "
                    "Handbook doesn't cover the specific point) -- not as an equal-weight alternative source.\n"
                    if (live_intent == "compare_with_corpus") else ""
                )
                + f"Corpus/corpora this query needs (your tool bag was already scoped to this): {corpora}\n"
                f"Normalized filters (RAGCORE): {norm_filters}\n"
                + (f"Normalized filters (STANDARDS): {standards_norm_filters}\n" if "standards" in corpora else "")
                + (f"Normalized filters (ENVAUDIT): {envaudit_norm_filters}\n" if "envaudit" in corpora else "")
                + (_working_group_names_line() if "ragcore" in corpora else "")
                + f"Generated search queries: {generated_queries}\n"
                f"Query type: {query_type}\n"
                + (f"Comparison entities (see the executor prompt's COMPARISON handling): {comparison_entities}\n"
                   if comparison_entities else "")
                + (f"Breakdown dimension (see the executor prompt's BREAKDOWN handling: how many documents "
                   f"per value -> get_document_count_by_group with this dimension; what each value's "
                   f"documents say -> search_chunks_by_group with this dimension; a query asking both "
                   f"gets both): {breakdown_dimension}\n"
                   if breakdown_dimension else "")
                + (f"Documents actually cited in the PREVIOUS answer of this chat (real doc_id/doc_title/"
                   f"country pairs, not a guess): {last_referenced_docs}\n"
                   f"If this query is a vague follow-up reference ('that report', 'the document mentioned "
                   f"above', 'it') rather than a genuinely new topic, resolve it to one of THESE real "
                   f"documents (e.g. filter by doc_id, or call get_chunk_content on it directly -- it auto-"
                   f"routes to the right corpus from doc_id alone) instead of guessing which document was meant "
                   f"from the conversation text alone -- especially important when a document's own TITLE is "
                   f"shared by more than one real document (confirmed live: two different countries' reports "
                   f"can carry the exact same title), where title alone can't disambiguate but the doc_id here can.\n"
                   if last_referenced_docs else "")
                + (
                    (
                        f"A search for each of these query variants has already run, but the passages it found "
                        f"do not contain the specific point the user asks about: {generated_queries}\n"
                        f"Search again, more narrowly, with your search tools: within the document(s) the "
                        f"question names or that the evidence points to, using the question's own key terms "
                        f"rather than the document's name. Then stop -- do not summarize what you found."
                        if prefetch_found and search_again else
                        f"A search for EACH of these generated query variants has ALREADY been run and its "
                        f"evidence already captured -- that's why the general search tools aren't in your "
                        f"list this turn, there's nothing left to search with them: {generated_queries}\n"
                        f"Only call a tool now for something that search genuinely can't cover -- a whole "
                        f"document's full text (get_full_document), a standard's citation lineage "
                        f"(get_related_pronouncements), a specific table/figure (get_chunk_assets/"
                        f"search_asset_narrations), or a count/calculation. If nothing further is needed, "
                        f"say so and stop -- you do not need to summarize or repeat what's already found."
                        if prefetch_found else
                        "Carry out your retrieval yourself with search_chunks (or "
                        "get_document_count for a count "
                        "query) -- follow the executor prompt's full strategy, including the "
                        "get_chunk_content switch-diversion and get_chunk_assets lookups."
                    )
                )
            )
            exec_result = run_executor(executor, exec_task)
        if prefetched_tool_calls:
            exec_result["tool_calls"] = prefetched_tool_calls + exec_result.get("tool_calls", [])
    exec_result["tool_calls"] = _fill_retrieval_gaps(
        exec_result.get("tool_calls", []), user_query, query_type, corpora,
        norm_filters, standards_norm_filters, envaudit_norm_filters, ragcore_manuals_norm_filters,
        live_scope=effective_live_scope, restrict_to_live=restrict_to_live,
        generated_queries=generated_queries,
    )
    if config.RAGCORE_WITHIN_DOC and query_type == "content" and not restrict_to_live:
        exec_result["tool_calls"] = _search_within_documents(exec_result["tool_calls"], user_query, generated_queries)
    if config.RAGCORE_PART_CHECK and query_type == "content" and not restrict_to_live and not pinned_docs:
        exec_result["tool_calls"] = _read_missing_parts(exec_result["tool_calls"], user_query)
    # A breakdown always carries its real per-value document counts. Whether the executor fetches them is its
    # judgment, and confirmed live (2026-10-30) it read "where are they concentrated" as a content question, so the
    # answer could only list themes; the counts are one database query, added here unless already fetched.
    if breakdown_dimension and len(corpora) == 1 and not restrict_to_live and not any(
            c.get("tool") == "get_document_count_by_group" for c in exec_result.get("tool_calls", [])):
        from ragcore.pipeline.ragcore_tools import get_document_count_by_group
        _, _count_filters = _understood_count_fields(understood, corpora[0])
        _entry = _make_tool_call_entry("get_document_count_by_group", get_document_count_by_group,
                                       {"dimension": breakdown_dimension, "norm_filters": _count_filters, "corpus": corpora[0]})
        if _entry["result"]["success"]:
            exec_result["tool_calls"] = exec_result.get("tool_calls", []) + [_entry]
    # A count or calculation question whose filters resolved always carries the count for exactly those filters: the
    # executor was confirmed live (2026-10-30) computing "what share comes from India" from the total alone, feeding
    # the calculator a figure no source states. One database query per corpus, unless already fetched.
    if query_type in ("count", "calculate") and not restrict_to_live:
        from ragcore.pipeline.ragcore_tools import get_document_count
        for _corpus in corpora:
            _, _filters = _understood_count_fields(understood, _corpus)
            if not any(v not in (None, "", [], {}) for v in (_filters or {}).values()):
                continue
            if any(c.get("tool") == "get_document_count" and (c.get("arguments") or {}).get("corpus", "ragcore") == _corpus
                   and (c.get("arguments") or {}).get("norm_filters") == _filters for c in exec_result.get("tool_calls", [])):
                continue
            _entry = _make_tool_call_entry("get_document_count", get_document_count, {"norm_filters": _filters, "corpus": _corpus})
            if _entry["result"]["success"]:
                exec_result["tool_calls"] = exec_result.get("tool_calls", []) + [_entry]
    # ...and every breakdown is reported with its total. Given groups alone, the answer step was confirmed live
    # (2026-10-30) to present the largest group as the total; the total is one more database query.
    _counted = {(c.get("arguments") or {}).get("corpus", "ragcore") for c in exec_result.get("tool_calls", [])
                if c.get("tool") == "get_document_count"}
    for _g in [c for c in exec_result.get("tool_calls", []) if c.get("tool") == "get_document_count_by_group"]:
        _args = _g.get("arguments") or {}
        _corpus = _args.get("corpus", "ragcore")
        if _corpus in _counted:
            continue
        from ragcore.pipeline.ragcore_tools import get_document_count
        _entry = _make_tool_call_entry("get_document_count", get_document_count,
                                       {"norm_filters": _args.get("norm_filters"), "corpus": _corpus})
        if _entry["result"]["success"]:
            exec_result["tool_calls"] = exec_result.get("tool_calls", []) + [_entry]
            _counted.add(_corpus)
    _account_for_retrieval(exec_result.get("tool_calls", []))
    strategy = _collect_strategy_from_tool_calls(exec_result.get("tool_calls", []))
    strategy["norm_filters"] = norm_filters
    strategy["generated_queries"] = generated_queries
    evidence_tool_calls = _drop_redundant_raw_query_calls(exec_result.get("tool_calls", []), user_query, generated_queries)
    if config.RAGCORE_RAW_LEG_PROTECT and query_type == "content" and not restrict_to_live and not pinned_docs and not comparison_entities:
        # Not for a comparison: its question blends the sides, so a plain search on it returns generic hits (I13, 2026-11-16: five protected
        # passages from unrelated documents displaced the one passage that carried both of one side's facts); the per-side searches are the
        # right tool there.
        # A plain search on the question itself, with no filters and none of the agents' wording, found the answer passage in the top 36 for
        # 98.0% of 151 benchmark questions; the full pipeline reached the writer with it for 94.7%, and found nothing the plain search missed
        # (2026-11-16). Its best hits are therefore guaranteed to reach the writer, next to whatever the agents retrieved.
        from ragcore.pipeline.ragcore_tools import search_all_corpora_chunks
        _leg = _make_tool_call_entry("search_all_corpora_chunks", search_all_corpora_chunks,
                                     {"query_text": semantic_query or user_query, "top_k": config.RAGCORE_RAW_LEG_PROTECT, "norm_filters": {},
                                      "standards_norm_filters": {}, "envaudit_norm_filters": {}, "ragcore_manuals_norm_filters": {}})
        if _leg["result"].get("success") and _leg["result"].get("result"):
            _leg["_raw_supplement"] = True      # _drop_redundant_raw_query_calls leaves a marked call alone
            _leg["_raw_leg"] = True
            evidence_tool_calls = list(evidence_tool_calls) + [_leg]
        else:
            turn_ledger.degrade("raw_leg", "the plain search on the question itself returned nothing or failed",
                                "the evidence is what the agents' searches retrieved")
    evidence = _collect_evidence_from_tool_calls(evidence_tool_calls)
    _cap_evidence_for_writer(evidence.get("chunks") or [], evidence_tool_calls)
    doc_cap_notes = _cap_fetched_documents(evidence.get("chunks") or [], user_query)
    doc_cap_notes += sorted({h["_live_read_note"] for h in evidence.get("chunks") or [] if h.get("_live_read_note")})   # the user's own words: the rewrite drops detail (a figure, a name) that places the passage
    _cap_assets_for_writer(evidence.get("assets") or [])
    _downgrade_low_rank_full_content_hits(evidence.get("chunks") or [])
    _assign_citation_indices(evidence.get("chunks") or [])
    SEARCH_WIDTH_DIVISOR.reset(_sides_token)
    _unified.PER_DOC_LIMIT.reset(_per_doc_token)
    _unified.BOOST_DOC_IDS.reset(_boost_token)
    CARRIED_FILTERS.reset(_carried_token)
    Token_tracker.end_stage("execute")
    turn_ledger.raise_if_deferred()

    # ── Step 7: synthesizer_agent -- no tools, pure summarization from the
    # executor's already-assembled evidence (see ragcore_agents run_synthesizer). ──
    Token_tracker.start_stage("synthesize")
    _stage_event("synthesize", "Writing the answer")
    synthesizer = get_synthesizer_agent(callbacks=RagcoreTrackerCallback("synthesize", on_event=on_event))
    # Anything the turn had to do without is stated to the answer step, which must tell the user.
    understood["registry_notes"] = list(understood.get("registry_notes") or []) + turn_ledger.current().notes_for_answer()
    understood["registry_notes"].extend(doc_cap_notes)
    flag_note = _registry_flag_note(user_query, evidence)
    if flag_note:
        understood["registry_notes"].append(flag_note)
    weak = _weak_evidence_note(evidence)
    if weak:
        understood["registry_notes"].append(weak)
    if config.RAGCORE_NAMED_DOC_ABSENT:
        from ragcore.retrieval import named_documents
        for ident in named_documents.missing_identifiers(user_query):
            understood["registry_notes"].append(
                f"The question names {ident}, and the registry holds no document with that number. Open by saying that no such document is "
                "in the corpus; passages of other documents are not about it and must not be described as its content. They may be "
                "mentioned only as different, named documents.")
    for title in _unmatched_quoted_titles(user_query, evidence):
        understood["registry_notes"].append(
            f'The question names "{title}", but no retrieved document has that title and the phrase does not occur in any retrieved '
            "passage. Open by saying that this document was not found among the retrieved material; anything else you mention is a "
            "different document and must be presented as such, with its own title, never as the content of the one asked for.")
    synth_result = run_synthesizer(
        synthesizer, user_query, understood, strategy, evidence=evidence,
        conversation_history=conversation_history,
    )
    Token_tracker.end_stage("synthesize")
    Token_tracker.start_stage("verify")      # the answer checks and revisions below: timed and counted as their own stage

    # Post-retrieval clarification: the synthesizer, having actually seen
    # what search_chunks/etc. returned, may decide it can't answer
    # confidently and ask a targeted follow-up instead (see
    # _SYNTHESIZER_PROMPT's CLARIFICATION_NEEDED contract) -- grounded in
    # real retrieval results, not a pre-retrieval guess about vagueness.
    raw_answer = (synth_result.get("answer") or "").strip()
    writer_findings = None
    source_status = None
    if config.RAGCORE_WRITER_FACTS_FIRST or config.RAGCORE_WRITER_PARTS:
        try:
            raw_answer, writer_findings = _split_findings(raw_answer)
        except turn_ledger.StageFailure as first_failure:
            if not config.RAGCORE_WRITER_FORMAT_RETRY:
                raise
            # A reply in the wrong shape is one bad sample from the model, not a property of the question: the writer is asked once
            # more, the retry is written to the turn ledger, and a second malformed reply fails the turn exactly as before.
            logger.warning("writer reply malformed (%s) -- asking the writer once more", first_failure.reason)
            turn_ledger.record("synthesize", turn_ledger.RETRIED, f"the first written reply was malformed ({first_failure.reason}); the writer was asked once more",
                               "the answer comes from the second reply")
            Token_tracker.start_stage("synthesize")
            synth_result = run_synthesizer(
                synthesizer, user_query, understood, strategy, evidence=evidence,
                conversation_history=conversation_history,
            )
            Token_tracker.end_stage("synthesize")
            Token_tracker.start_stage("verify")
            raw_answer, writer_findings = _split_findings((synth_result.get("answer") or "").strip())
        if config.RAGCORE_WRITER_PARTS:
            raw_answer, source_status = _apply_source_line(raw_answer, writer_findings)
    abstention_cut = False
    if config.RAGCORE_ABSTENTION_SHAPE and query_type == "content" and not raw_answer.startswith("CLARIFICATION_NEEDED:"):
        from ragcore.pipeline import abstention
        raw_answer, abstention_cut = abstention.shape(user_query, raw_answer)   # a statement that the asked source is absent is the whole answer
    guardrail_verdict = None
    if raw_answer.startswith("CLARIFICATION_NEEDED:"):
        guardrail_verdict = "needs_clarification"
        raw_answer = raw_answer[len("CLARIFICATION_NEEDED:"):].strip()
    else:
        raw_answer = _clean_citations(raw_answer, evidence.get("chunks"))
        # _SYNTHESIZER_PROMPT's own template literally starts with the
        # line "Answer:" before the actual answer text (see ragcore_agents.py)
        # -- useful as a format anchor for the model, but it was never
        # meant to be user-facing copy; nothing downstream stripped it, so
        # it rendered as a redundant literal label at the top of every
        # chat bubble ("Answer: <text>" inside a box that's already
        # obviously the assistant's answer). Stripped here, display-only --
        # the prompt itself is untouched, so the model still gets the same
        # format anchor to write against.
        raw_answer = re.sub(r"^answer:\s*", "", raw_answer, count=1, flags=re.IGNORECASE)
    # suggested next questions, shown by the UI as clickable chips -- out of the answer text before any revision
    raw_answer, followups = _split_followups(raw_answer)
    if guardrail_verdict == "needs_clarification":
        followups = []

    # Completeness gate: only for a genuine content answer (a clarification
    # or a count/calculate answer naturally cites few/no sources, and that's
    # correct, not incomplete -- see _citation_diversity_gap's own
    # docstring for the confirmed-live failure this catches). One extra,
    # targeted completion, reusing the SAME evidence already retrieved this
    # turn -- not a retrieval fallback (retrieval already did its job here),
    # a quality gate on the single synthesis call's own judgment about how
    # much of that evidence to actually use.
    completeness_revised = False
    # (a "not found" statement is the whole answer by design: asking the writer to go back and use retrieved documents it did not cite
    # would turn the abstention back into a summary of other documents)
    if guardrail_verdict != "needs_clarification" and query_type == "content" and source_status != "not_found":
        missing_docs = _citation_diversity_gap(raw_answer, evidence.get("chunks") or [])
        if missing_docs:
            revised = _revise_for_completeness(user_query, raw_answer, missing_docs)
            if revised:
                revised = _clean_citations(revised, evidence.get("chunks"))
                revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
                raw_answer = revised
                completeness_revised = True

    # Parts gate: every part of the question must be addressed (stated, or stated to be absent from the sources). One check on the
    # question and the answer; one targeted rewrite only when a part is missing. See parts_gate.py.
    parts_info = None
    if config.RAGCORE_PARTS_GATE and guardrail_verdict != "needs_clarification" and query_type == "content" and source_status != "not_found":
        from ragcore.pipeline import parts_gate
        revised, parts_info = parts_gate.run(user_query, raw_answer, evidence.get("chunks") or [])
        if revised:
            revised = _clean_citations(revised, evidence.get("chunks"))
            revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
            revised, _ = _split_followups(revised)
            raw_answer = revised

    # Absence gate: a claim that the documents say nothing on the point (or that records disagree) is checked against
    # the sources the writer was given; one rewrite only when a verified quote contradicts it. See absence_gate.py.
    absence_info = None
    if config.RAGCORE_ABSENCE_GATE and guardrail_verdict != "needs_clarification" and query_type == "content":
        from ragcore.pipeline import absence_gate
        revised, absence_info = absence_gate.run(user_query, raw_answer, evidence.get("chunks") or [],
                                                 list(understood.get("registry_notes") or []))
        if revised:
            revised = _clean_citations(revised, evidence.get("chunks"))
            revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
            revised, _ = _split_followups(revised)
            raw_answer = revised

    # Output-leak gate: same "detect a gap, then one bounded targeted
    # revision reusing the same evidence" shape as the completeness gate
    # right above, immediately after it -- deliberately AFTER the
    # completeness revision (if any) ran, so this checks the answer that's
    # actually about to be shown, not a pre-revision draft. Only for a
    # genuine content answer, same scoping reasoning as the completeness
    # gate: a clarification has no "artifact" to leave incomplete, and a
    # count/calculate answer isn't the drafted-artifact shape this is
    # checking for. See detect_output_leak_llm's own docstring (ragcore_agents
    # .py) for the two failure modes this catches and why it's a classifier
    # call, not a regex.
    output_leak_revised = False
    if guardrail_verdict != "needs_clarification" and query_type == "content":
        leak_check = detect_output_leak_llm(raw_answer)
        if leak_check.get("has_leak") and leak_check.get("problems"):
            revised = _revise_output_leak(user_query, raw_answer, leak_check["problems"])
            if revised:
                revised = _clean_citations(revised, evidence.get("chunks"))
                revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
                raw_answer = revised
                output_leak_revised = True

    # Voice gate: deterministic -- internal wording leaked into the answer, or an answer that opens with what is
    # missing although it then gives cited material. One targeted rewrite on the same evidence.
    voice_revised = False
    if guardrail_verdict != "needs_clarification":
        voice = _voice_problems(raw_answer)
        # A revision does not always remove what it was asked to (confirmed live 2026-10-30), so check its result
        # and allow one further attempt on whatever is left.
        for _attempt in range(2):
            if not voice:
                break
            if _attempt:  # the model runs at temperature 0, so the same request again gives the same answer: point at the words
                voice = voice + [f'rewrite this sentence: "{sent}"' for sent in _voice_sentences(raw_answer)]
            revised = _revise_voice(user_query, raw_answer, voice)
            if not revised:
                break
            revised = _clean_citations(revised, evidence.get("chunks"))
            revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
            revised, _ = _split_followups(revised)
            raw_answer = revised
            voice_revised = True
            voice = _voice_problems(raw_answer)

    # Numbers gate: deterministic (answer_numbers.py) -- every figure the answer states must be one its sources state,
    # and a figure in a sentence that cites sources must be stated by those sources. Last of the revision gates so no
    # later pass can change a figure. One targeted rewrite with the exact source figures; kept only if it leaves fewer
    # unsupported figures, and whatever remains unsupported is recorded for the decision log, never dropped silently.
    numbers_revised = False
    numbers_unsupported: list[dict] = []
    if guardrail_verdict != "needs_clarification":
        from ragcore.core.answer_numbers import unsupported_numbers, fix_arithmetic
        by_citation, always, names, labelled = _numbers_evidence(user_query, evidence, strategy, conversation_history)
        # every calculation the answer writes out is recomputed (a wrong result corrected), and its result counts as
        # supported when all its inputs are figures the sources state
        source_figures = set().union(always, *by_citation.values())

        def _arith(text):
            fixed, fixes, results = fix_arithmetic(text, source_figures)
            if fixes:
                logger.warning("numbers gate: calculation result(s) corrected: %s", fixes)
            always.update(results)
            return fixed

        raw_answer = _arith(raw_answer)
        numbers_unsupported = unsupported_numbers(raw_answer, by_citation, always, names, labelled)
        if numbers_unsupported:
            logger.warning("numbers gate: %d figure(s) not stated by their sources: %s", len(numbers_unsupported),
                           [(p["number"], p["cited"]) for p in numbers_unsupported])
            revised = _revise_numbers(user_query, raw_answer, numbers_unsupported, evidence, strategy)
            if revised:
                revised = _clean_citations(revised, evidence.get("chunks"))
                revised = re.sub(r"^answer:\s*", "", revised, count=1, flags=re.IGNORECASE)
                revised, _ = _split_followups(revised)
                revised = _arith(revised)
                remaining = unsupported_numbers(revised, by_citation, always, names, labelled)
                if len(remaining) < len(numbers_unsupported):
                    raw_answer, numbers_unsupported, numbers_revised = revised, remaining, True
                    # The voice gate ran before this revision, which can itself add wording about the system or its
                    # own corrections (confirmed live 2026-10-30): check again, and keep a voice fix only if every
                    # figure is still supported.
                    voice_after = _voice_problems(raw_answer)
                    if voice_after:
                        fixed = _revise_voice(user_query, raw_answer, voice_after)
                        if fixed:
                            fixed = re.sub(r"^answer:\s*", "", _clean_citations(fixed, evidence.get("chunks")), count=1, flags=re.IGNORECASE)
                            fixed, _ = _split_followups(fixed)
                            if len(unsupported_numbers(fixed, by_citation, always, names, labelled)) <= len(numbers_unsupported):
                                raw_answer, voice_revised = fixed, True
                logger.warning("numbers gate: revision %s -- %d figure(s) still unsupported", "kept" if numbers_revised
                               else "discarded", len(remaining))

    # The exact source location of each citation, appended last so no revision pass can disturb it. Not for a
    # clarifying question, which cites nothing.
    if guardrail_verdict != "needs_clarification":
        raw_answer += _references_block(raw_answer, evidence.get("chunks"))

    # Includes the UNDERSTANDER's own tool_calls (normalize_filters) --
    # confirmed missing here before: normalize_filters genuinely runs every
    # query (it's the understander's one mandatory tool -- see
    # _UNDERSTANDER_PROMPT), but only exec_result/synth_result were ever
    # merged into what the terminal decision log and the webapp's "Tool
    # calls" panel show, so that real call was silently invisible in both --
    # looked like filtering wasn't happening even when it genuinely was
    # (or was genuinely attempted and came back all-null, which is also a
    # real, visible-now distinction from "never ran at all").
    all_tool_calls = (
        understood.get("_tool_calls", [])
        + exec_result.get("tool_calls", [])
        + synth_result.get("tool_calls", [])
    )
    result = {
        "answer": raw_answer,
        "_understood": understood,
        "_iterated": iterated,
        "_query_type_hint": query_type_hint,
        "_norm_filters": norm_filters,
        "_corpora": corpora,
        # None when no ready live document existed this turn (ordinary
        # corpus-only query, unchanged behavior); "document_only" or
        # "compare_with_corpus" from classify_live_intent_llm otherwise --
        # surfaced for the same reason _corpora is: so the webapp's
        # decision-log panel shows WHY the corpus was or wasn't searched,
        # not just that it was or wasn't.
        "_live_intent": live_intent,
        "_executor_success": exec_result.get("success"),
        "_executor_iterations": exec_result.get("iterations"),
        # True when _citation_diversity_gap caught the first synthesis pass
        # underusing the evidence and _revise_for_completeness ran a second
        # pass to fix it -- surfaced for the same reason every other _*
        # field here is: so the admin decision-log panel shows WHEN and WHY
        # this happened, not just a final answer that looks fine either way.
        "_completeness_revised": completeness_revised,
        # True when detect_output_leak_llm caught an incomplete/placeholder
        # gap or a leaked-markup defect in the (possibly already
        # completeness-revised) answer and _revise_output_leak ran a
        # further pass to fix it -- surfaced for the same reason
        # _completeness_revised is: so the admin decision-log panel shows
        # WHEN and WHY this happened, not just a final answer that looks
        # fine either way.
        "_output_leak_revised": output_leak_revised,
        "_voice_revised": voice_revised,
        "_absence_gate": absence_info,
        "_parts_gate": parts_info,
        "_writer_findings": writer_findings,
        "_abstention_cut": abstention_cut,
        "_source_status": source_status,
        "_numbers_revised": numbers_revised,
        "_numbers_unsupported": numbers_unsupported,
        "_followups": followups,
        "_tool_calls": all_tool_calls,
        "_guardrail": guardrail_verdict,
    }
    exec_results = {
        "chunks": evidence.get("chunks", []),
        "assets": evidence.get("assets", []),
        "document_count": strategy.get("document_count") or evidence.get("document_count"),
        "document_counts": strategy.get("document_counts") or evidence.get("document_counts") or [],
        "document_count_groups": strategy.get("document_count_groups") or evidence.get("document_count_groups") or [],
        "calculation_results": strategy.get("calculations", []),
        "minio_files": evidence.get("minio_files", []),
        "related_pronouncements": evidence.get("related_pronouncements", []),
        "available_live_documents": evidence.get("available_live_documents", []),
        "tool_errors": strategy.get("errors", []) + evidence.get("errors", []),
    }
    Token_tracker.end_stage("verify")
    return result, exec_results


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null"))


def _clean_dict_deep(d: dict) -> dict:
    """Same idea as the {k: v for k, v in d.items() if not _is_empty(v)}
    filter used throughout this module, but recursive -- confirmed live
    that a tool call's arguments can carry norm_filters as a
    NESTED dict (e.g. {"norm_filters": {"country": "Denmark", "has_table":
    "null", ...}}), and every prior cleaning pass here only stripped empty
    values at the top level of the arguments dict, leaving every unset
    filter field (has_table/has_figure/sai_name/etc, literal string "null"
    since that's how an unset field round-trips through the LLM's own tool-
    call JSON) visible verbatim -- pure display noise, not a sign those
    filters are being forced/hardcoded; they're still only ever set when
    build_filters_llm genuinely extracts them."""
    if not isinstance(d, dict):
        return d
    out = {}
    for k, v in d.items():
        if k.startswith("_") or _is_empty(v):
            continue
        out[k] = _clean_dict_deep(v) if isinstance(v, dict) else v
    return out


def _print_kv_lines(d: dict, indent: str = "  ") -> None:
    """Prints only the non-empty fields of a flat dict as `key: value` lines
    -- no {}/None noise, no fields that carry no information for this query."""
    shown = {k: v for k, v in (d or {}).items() if not k.startswith("_") and not _is_empty(v)}
    if not shown:
        print(f"{indent}(none)")
        return
    width = max(len(k) for k in shown)
    for k, v in shown.items():
        print(f"{indent}{k:<{width}} : {v}")


def _print_list_lines(items: list, indent: str = "  ") -> None:
    if not items:
        print(f"{indent}(none)")
        return
    for i, item in enumerate(items, 1):
        print(f"{indent}{i}. {item}")


def _print_decision_log(result: dict, exec_results: dict) -> None:
    print(f"\n{_BOLD}── QUERY ITERATOR ──{_RESET}")
    _print_list_lines(result["_iterated"].get("generated_queries"))

    print(f"\n{_BOLD}── QUERY TYPE (LLM-classified) ──{_RESET}  {result['_query_type_hint']}")

    understood = result["_understood"]
    print(f"\n{_BOLD}── UNDERSTANDING ──{_RESET}")
    print(f"  summary : {understood.get('summary', '')}")
    print(f"  intent  : {understood.get('intent', '')}")
    entities = understood.get("entities") or {}
    shown_entities = {k: v for k, v in entities.items() if not _is_empty(v)}
    if shown_entities:
        print("  entities:")
        _print_kv_lines(shown_entities, indent="    ")
    else:
        print("  entities: (none extracted)")

    print(f"\n{_BOLD}── FILTER NORMALIZATION ──{_RESET}")
    _print_kv_lines(result["_norm_filters"])

    print(f"\n{_BOLD}── TOOL CALLS ──{_RESET}")
    for call in result["_tool_calls"]:
        ok = (call.get("result") or {}).get("success")
        marker = _GREEN + "✓" + _RESET if ok else _YELLOW + "✗" + _RESET
        args = _clean_dict_deep(call.get("arguments") or {})
        print(f"  {marker} {call['tool']}")
        if args:
            _print_kv_lines(args, indent="      ")

    print(f"\n{_BOLD}── EVIDENCE SUMMARY ──{_RESET}")
    print(f"  chunks       : {len(exec_results.get('chunks', []))}")
    print(f"  assets       : {len(exec_results.get('assets', []))}")
    print(f"  document_count: {exec_results.get('document_count')}")
    print(f"  calculations : {len(exec_results.get('calculation_results', []))}")
    print(f"  errors       : {len(exec_results.get('tool_errors', []))}")


def _print_answer(result: dict) -> None:
    print(f"\n{_CYAN}{_BOLD}── ANSWER ──{_RESET}")
    print(result["answer"])


def handle(user_query: str) -> None:
    """Terminal entrypoint: run one query, print the decision log + answer + token summary."""
    Token_tracker.new_query(1, user_query)
    result, exec_results = run_pipeline(user_query)
    Token_tracker.finalize_query()
    _print_decision_log(result, exec_results)
    _print_answer(result)
    print(f"\n{_BOLD}── TOKEN & TIMING USAGE ──{_RESET}")
    print(Token_tracker.get_query_summary())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        handle(" ".join(sys.argv[1:]))
    else:
        print("RAGCORE pipeline (Yukta-based) — interactive mode. Type 'exit' to quit.\n")
        while True:
            try:
                q = input(f"{_BOLD}query>{_RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            handle(q)
