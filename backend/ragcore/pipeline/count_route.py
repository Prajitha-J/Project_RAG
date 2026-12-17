"""
count_route.py -- questions answered from document metadata alone ("how many", "which country has the most",
per-year counts, shares, average publication year, X vs Y) are answered here instead of by the search pipeline.

WHY: the number itself is a query over the document registry, but the general pipeline ran its full chain for it --
understander, executor rounds that resend the whole tool catalogue, and an answer step given every counted document's
title. Measured 2026-11-01: 34,224 tokens for a one-sentence count, 74,784 for a year-range share; and wherever the
model summed or averaged numbers itself the review found them wrong (Europe 103 vs 120, a share over the wrong base).

HOW: (1) one small call turns the question into a query spec, checked against the registry's real fields and values;
(2) the counts are computed here from the registry's de-duplicated document table (plus the CAG manuals, which have no
registry rows); (3) one short call writes the answer from those figures only; every figure in it is checked against
the computed result, and an answer that still states a figure not computed falls back to a plain rendering of them.
A question that needs what documents SAY (a figure inside a report, a finding) is not a metadata question: the spec
step says so and the turn goes through the normal pipeline.
"""
from __future__ import annotations

import json
import logging
import re
import time

from ragcore.core import config
from ragcore.db import registry
from ragcore.core import ragcore_tracing
from ragcore.core.answer_numbers import evidence_numbers, normalize, _NUM_RE
from ragcore.pipeline.ragcore_agents import expand_country_group_llm, get_ragcore_llm_client, parse_json_response, _record_llm_usage

logger = logging.getLogger(__name__)

CORPORA = {
    "ragcore": "RAGCORE -- IT audit reports by national audit institutions",
    "envaudit": "ENVAUDIT -- environmental audit reports by national audit institutions",
    "standards": "STANDARDS -- auditing standards, principles and guidance (ISSAI, GUID, STANDARDS-P)",
    "groupf": "GROUPF working group -- guidance", "groupd": "GROUPD working group -- guidance",
    "groupe": "GROUPE working group -- guidance", "groupb": "GROUPB working group -- guidance",
    "groupg_ksdi": "GROUPG / KSDI working group -- guidance", "groupc": "GROUPC working group -- guidance",
    "groupa": "GROUPA -- guidance", "ragcore_manuals": "CAG audit manuals",
}
GROUP_FIELDS = ("country", "publication_year", "corpus", "working_group", "audit_type", "document_kind",
                "pronouncement_family")
MEASURES = ("count", "share", "average_year", "per_year", "year_over_year", "countries", "list", "duplicates")
SHARE_BASES = ("selection", "corpus", "library")
LIST_LIMIT = 100
LEFT_OUT_LIST_LIMIT = 8

SPEC_PROMPT = """
You turn a question about a library of audit documents into a query over the documents' metadata. Each document has:
corpus, country, publication_year, audit_type, document_kind, working_group, and a short subject and title.

Decide first whether the question can be answered from that metadata alone -- counting documents, breaking them down,
comparing groups of them, shares, average publication year, counts per year. A question that needs what the
documents SAY (a figure, finding, rule or recommendation inside a document) cannot, even if it asks for a number or a
calculation: set answerable_from_metadata to false and leave the rest empty.

Otherwise fill the spec with values from the lists you are given:
- corpus: the corpora the question is about ([] when it is about the whole library).
- filters: what every counted document must satisfy. country: the countries or groups of countries (a continent, a
  region or a bloc) as the question names them. year_from / year_to: publication years, inclusive, when the question
  restricts them. audit_type, document_kind, document_family (a family of standards): a value from the lists, only
  when the question restricts to it. A kind of audit or a subject that a whole corpus is defined by (see the corpus
  descriptions) selects that corpus and is never a topic. topic:
  words a document's subject or title must contain, only when the question restricts to a subject that no field
  above captures.
- compare: when the question compares named groups of documents, or asks for the share one named group has of
  the selected documents, one entry per named group, each with a label as the question names it and the fields that
  define that group (country, corpus, year_from, year_to). A group whose share is asked is an entry here, never a
  filter: the filters define the whole the share is taken of. Otherwise [].
- group_by: a field to break the counts down by, when the question asks for a breakdown, a "which ... has the most",
  or a count or share for each value of a field (each corpus, each working group, each country). Otherwise null.
- A question about audit reports only (not guidance or standards) restricts document_kind to the audit-report kind.
- measures: what to report -- count always; share when a percentage or share is asked; average_year when an average
  publication year is asked; per_year when counts per year are asked; year_over_year when growth or change between
  years is asked; countries when the number of countries is asked; list when the question asks to list or name
  the documents; duplicates when the question asks how many records are recorded as duplicate copies of other documents.
- share_of: what a share is a share of -- "selection" (the documents the filters select), "corpus" (all documents of
  the named corpora) or "library" (all documents in every corpus). null when no share is asked.

Respond with ONLY a JSON object, no prose:
{"answerable_from_metadata": true|false, "corpus": [...], "filters": {"country": [...], "year_from": null,
 "year_to": null, "audit_type": null, "document_kind": null, "document_family": null, "topic": [...]}, "compare": [...], "group_by": null,
 "measures": ["count"], "share_of": null}
""".strip()

SUBGROUP_NOTE = """

A TOTAL AND A SUB-COUNT. When the question asks how many documents there are AND ALSO how many of those have a further property
(a kind of document, a country, a range of years, an audit type), the further property defines one entry in compare -- its documents
are the sub-count -- and the filters keep only what restricts the total. Never apply the further property as a filter on the whole:
the total would be lost. Add share to the measures and set share_of to "selection", so that the sub-count is reported against the
total. This applies only when TWO separate numbers are asked for. A question that asks one number -- how many documents have a
property -- restricts the selection by that property: put the property in the filters and leave compare empty."""

ABOUT_DOCUMENTS_NOTE = """

WHAT IS BEING COUNTED. The query counts and compares the DOCUMENTS themselves: how many there are, of which kind, from where, published
when. A question about the size, growth, amount or change of something that the documents DESCRIBE -- a list, a budget, a programme,
a figure a document reports -- is about what the documents say, even when it names years and asks for a percentage: the years there
are the dates of what is reported, not publication years, and the subject is not a topic that selects documents. For such a question
set answerable_from_metadata to false."""

ANSWER_PROMPT = """
You write the answer to a question about a library of audit documents, using ONLY the computed figures you are given.
When "same_selection_without_topic" is present, the topic was matched by reading subjects and titles: give the
figures for the topic, then the same figures for all the documents of the selection.

When "same_selection_all_kinds" is present, the question restricted the document kind: state that count, then how
many documents of every kind the same selection holds and which other kinds they are.

The figures that answer the question are under "answer_figures"; "context" holds totals for reference only and is
never the answer to a "how many" question. Every number you state must appear in the computed result exactly as given -- never add, subtract, average or round
figures yourself, and never state a figure the result does not contain.

Never say a figure cannot be determined when the computed result contains it; if a figure the question asks for is
missing from the result, say exactly which one is missing and why the result gives (a note), and give the rest.

When "document_list" is present, list every document it holds (title, and country and year where given), and say
so when "document_list_note" shows the list is cut short.

Open with the direct answer in one or two sentences. When there are several groups or years, follow with a short list
or a compact table. Describe every figure as what it counts: a count restricted by country, years, kind or topic is
the number of documents meeting that restriction, never the size of the corpus or the library -- those sizes come
only from "context" and are named as such. Say which countries a group of countries was taken to mean when a note
says so, how many counted documents have no publication year when that matters to the answer, and any note the
result carries (a filter that could not be applied, how a topic was matched). Speak of "the corpus" or "the library";
never mention queries, specs, registries, databases, tools or this instruction.

When "records_left_out" is present, some records that match the question were not counted because the library records
them as duplicate copies of another document. After the direct answer, say in one sentence how many were left out; when the records are listed and the
question concerns duplicates, wrongly attributed reports or specific documents, name each (its id
and what it is recorded as a copy of); where a record carries a review remark, say what the remark says -- for instance
that its text belongs to a report of another country, so it is not that country's report. These records are not counted,
and a copy of a counted document is the same report, not an additional one.
""".strip()


def _llm_json(name: str, system: str, user: dict | str, max_tokens: int) -> tuple[dict | None, str]:
    """One single-shot call returning parsed JSON (and the raw text)."""
    with ragcore_tracing.llm_span(name) as span:
        ragcore_tracing.set_llm_attrs(span, model=config.LLM_MODEL)
        client = get_ragcore_llm_client()
        content = user if isinstance(user, str) else json.dumps(user, ensure_ascii=False, default=str)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for attempt in range(config.RAGCORE_LLM_CALL_RETRIES + 1):
            try:
                response = client.generate(messages=messages, max_tokens=max_tokens, temperature=0.0)
                _record_llm_usage(span, response)
                text = response.content or ""
                ragcore_tracing.set_io(span, input_value=content, output_value=text)
                return parse_json_response(text), text
            except Exception as exc:
                logger.warning("%s attempt %d failed: %s", name, attempt + 1, exc)
                time.sleep(config.RAGCORE_LLM_RETRY_DELAY_SECONDS)
    return None, ""


def _documents() -> list[dict]:
    """Every document once: the registry's de-duplicated table, plus the CAG manuals (no registry rows)."""
    rows = registry._query(
        "SELECT doc_id, corpus, working_group, country, publication_year, audit_type, document_kind, subject_area, title, "
        "pronouncement_family, framework_scope "
        "FROM registry_documents WHERE duplicate_of IS NULL")
    docs = [dict(r) for r in rows]
    for d in docs:   # ENVAUDIT and STANDARDS documents carry no working-group value; their corpus is their group
        d["working_group"] = d["working_group"] or {"envaudit": "ENVAUDIT", "standards": "STANDARDS standards and guidance"}.get(d["corpus"])
    manuals = registry._query('SELECT DISTINCT doc_id FROM "RAGCORE_manuals"')
    docs += [{"doc_id": r["doc_id"], "corpus": "ragcore_manuals", "working_group": "CAG manuals", "country": None,
              "publication_year": None, "audit_type": None, "document_kind": "manual", "subject_area": None, "title": None,
              "pronouncement_family": None, "framework_scope": None}
             for r in manuals]
    return docs


def _excluded_records() -> list[dict]:
    """The registry rows left out of every count because they are recorded as a duplicate copy of another document
    (with the review remark, where one explains why). Same fields as _documents(), so the same selection applies."""
    rows = registry._query(
        "SELECT doc_id, corpus, working_group, country, publication_year, audit_type, document_kind, subject_area, title, "
        "pronouncement_family, framework_scope, duplicate_of, needs_review "
        "FROM registry_documents WHERE duplicate_of IS NOT NULL")
    out = [dict(r) for r in rows]
    for d in out:
        d["working_group"] = d["working_group"] or {"envaudit": "ENVAUDIT", "standards": "STANDARDS standards and guidance"}.get(d["corpus"])
    return out


def _records_left_out(sel: list[dict], base: dict, excluded: list[dict], question: str | None) -> dict | None:
    """The records the count did not include, for the selection the question asked about: records that would have met
    the same restrictions themselves, and records that are copies of a document the count did include. Without this a
    count silently drops them, and a question about duplicates or wrongly attributed reports cannot be answered from it."""
    if not excluded:
        return None
    counted = {d["doc_id"] for d in sel}
    names = {d["doc_id"]: d for d in sel}
    meets = {d["doc_id"]: d for d in _select(excluded, base, [], question)}
    folded = {d["doc_id"]: d for d in excluded if d["duplicate_of"] in counted}
    rows = {**meets, **folded}
    if not rows:
        return None
    if len(rows) > LEFT_OUT_LIST_LIMIT:
        # a broad selection (a whole corpus, the whole library): the number says it; a list of every copy would bury the answer
        return {"count": len(rows), "names_not_listed": "too many to list; ask about a country, topic or document to see them"}
    records = []
    for d in sorted(rows.values(), key=lambda r: r["doc_id"]):
        rec = {"id": d["doc_id"], "title": str(d.get("title") or "")[:90], "country": d.get("country"),
               "recorded_as_copy_of": d["duplicate_of"]}
        if d["duplicate_of"] in counted:
            rec["copy_of_a_counted_document"] = True
        if d.get("needs_review"):
            rec["review_remark"] = str(d["needs_review"])[:240]
        records.append(rec)
    return {"count": len(rows), "records": records}


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"\w+", text.lower())}


def _corpus_named_by(phrase: str) -> str | None:
    """The one corpus whose description holds every word of the phrase; None when none or several do."""
    hits = [c for c, desc in CORPORA.items() if _words(phrase) <= _words(desc)]
    return hits[0] if len(hits) == 1 else None


def _corpus_named_in(question: str) -> str | None:
    """The one collection a question names, read from the collection descriptions themselves: its key written as a word, or a
    run of two or three words that only one description holds. None when the question names none, or more than one. Used
    when the spec step left the collection unset -- a question about "<kind> audit documents" must not count the library."""
    words = re.findall(r"[A-Za-z0-9]+", question or "")
    named = {w.lower() for w in words if w.lower() in CORPORA}
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            c = _corpus_named_by(" ".join(words[i:i + n]))
            if c:
                named.add(c)
    return next(iter(named)) if len(named) == 1 else None


def _valid_spec(spec: dict, docs: list[dict]) -> dict | None:
    """The spec with every value checked against what the documents really carry; None if it is unusable."""
    if not isinstance(spec, dict) or not spec.get("answerable_from_metadata"):
        return None
    kinds = {d["document_kind"] for d in docs if d["document_kind"]}
    types = {d["audit_type"] for d in docs if d["audit_type"]}
    f = spec.get("filters") or {}

    def year(v):
        return int(v) if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()) else None

    def side_or_base(x):
        return {"country": [c for c in (x.get("country") or []) if isinstance(c, str) and c.strip()],
                "corpus": [c for c in (x.get("corpus") or []) if c in CORPORA],
                "year_from": year(x.get("year_from")), "year_to": year(x.get("year_to"))}

    def real(v, known):
        vals = [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x in known]
        return vals or None

    out = side_or_base({**f, "corpus": spec.get("corpus")})
    families = {d["pronouncement_family"] for d in docs if d["pronouncement_family"]}
    out.update(audit_type=real(f.get("audit_type"), types), document_kind=real(f.get("document_kind"), kinds),
               document_family=real(f.get("document_family"), families), topic=[])
    for t in (f.get("topic") or []):
        if not isinstance(t, str) or len(t.strip()) < 3:
            continue
        # a "topic" that only names what one corpus is (every word of it in that corpus's description) selects the
        # corpus: "IT audit" was once kept as a topic, the corpus left unset, and 5 of Denmark's 8 IT audit reports
        # were judged "about IT audit" (2026-11-01). Within a different corpus it is a real subject and stays a topic.
        named = _corpus_named_by(t)
        if named and (not out["corpus"] or out["corpus"] == [named]):
            out["corpus"] = [named]
        else:
            out["topic"].append(t)
    # a group's own document kind is part of what selects it (it was dropped here before, so "how many of them are guidance" counted the
    # whole collection); only a value the library really has is kept
    compare = [dict(side_or_base(s), label=str(s.get("label") or "").strip(), document_kind=real(s.get("document_kind"), kinds))
               for s in (spec.get("compare") or []) if isinstance(s, dict) and s.get("label")]
    for side in compare:
        # a side with nothing of its own to select by, whose label is a country: that country defines the side
        # (both countries were once put in the overall filter, and each side counted both)
        if not any(side.get(k) for k in ("country", "corpus", "year_from", "year_to")) and registry.resolve_country(side["label"]):
            side["country"] = [side["label"]]
        elif not any(side.get(k) for k in ("country", "corpus", "year_from", "year_to")):
            # likewise a label that names a collection (a working group or corpus): that collection defines the side --
            # without it the side selected the whole library and every group read 100% (seen 2026-11-05)
            key = side["label"].strip().lower().replace(" ", "_").replace("/", "_")
            named = key if key in CORPORA else _corpus_named_by(side["label"])
            if named:
                side["corpus"] = [named]
        if not any(side.get(k) for k in ("country", "corpus", "year_from", "year_to")):
            # still nothing of its own: a label that names one kind of document defines the side by that kind
            lw = _words(side["label"])
            by_kind = [k for k in kinds if _words(k.replace("_", " ")) & lw]
            if len(by_kind) == 1:
                side["document_kind"] = by_kind
    if any(not any(side.get(k) for k in ("country", "corpus", "year_from", "year_to", "document_kind")) for side in compare):
        # a group that nothing selects would silently be the whole library (every group read 100%): not a count as asked
        return None
    base_corpus = set(out.get("corpus") or [])
    if any(not (side.get("country") or side.get("year_from") or side.get("year_to") or side.get("document_kind")
                or (side.get("corpus") and set(side["corpus"]) != base_corpus)) for side in compare):
        # a group that selects exactly what the filters already select is the whole selection again (100%), whatever its label
        return None
    measures = [m for m in (spec.get("measures") or ["count"]) if m in MEASURES] or ["count"]
    if out["year_from"] and out["year_to"] and out["year_to"] > out["year_from"]:
        # a question over several years gets its per-year figures and their change computed, so an answer about a
        # trend never lacks them (the spec once asked only for the total and the answer called growth undeterminable)
        measures += [m for m in ("per_year", "year_over_year") if m not in measures]
    # two or more groups compared; or one group whose share of the selection is asked
    enough = len(compare) >= 2 or (len(compare) == 1 and "share" in measures)
    return {"base": out, "compare": compare if enough else [],
            "group_by": spec.get("group_by") if spec.get("group_by") in GROUP_FIELDS else None,
            "measures": measures,
            "share_of": spec.get("share_of") if spec.get("share_of") in SHARE_BASES else None}


_region_cache: dict = {}


def _resolve_countries(phrases: list[str], notes: list[str], question: str | None = None) -> list[str] | None:
    """The registry's countries for the phrases (a country, or a group of countries); None = no country filter."""
    if not phrases:
        return None
    out = []
    for p in phrases:
        real = registry.resolve_country(p)
        if real:
            out.append(real)
            continue
        key = registry.norm(p)
        if key not in _region_cache:      # a group name is read once per process: the model's reading of "European" must not drift between questions
            _region_cache[key] = expand_country_group_llm(p, registry.countries(), question)
        members = _region_cache[key]
        if members:
            out += members
            notes.append(f"'{p}' taken to mean: {', '.join(members)}")
        else:
            notes.append(f"'{p}' matched no country in the library and was not applied")
    return sorted(set(out)) if out else None


def _select(docs: list[dict], crit: dict, notes: list[str], question: str | None = None) -> list[dict]:
    countries = _resolve_countries(crit.get("country") or [], notes, question)
    sel = docs
    if crit.get("corpus"):
        sel = [d for d in sel if d["corpus"] in crit["corpus"]]
    if countries is not None:
        sel = [d for d in sel if d["country"] in countries]
    if crit.get("year_from") is not None:
        sel = [d for d in sel if d["publication_year"] and d["publication_year"] >= crit["year_from"]]
    if crit.get("year_to") is not None:
        sel = [d for d in sel if d["publication_year"] and d["publication_year"] <= crit["year_to"]]
    if crit.get("audit_type"):
        sel = [d for d in sel if d["audit_type"] in crit["audit_type"]]
    if crit.get("document_kind"):
        sel = [d for d in sel if d["document_kind"] in crit["document_kind"]]
    if crit.get("document_family"):
        # a pronouncement family exists only within the STANDARDS Framework of Professional Pronouncements
        sel = [d for d in sel if d["pronouncement_family"] in crit["document_family"] and d["framework_scope"] == "IFPP"]
    if crit.get("topic"):
        sel = _about_topic(sel, crit["topic"])
        notes.append(f"documents about {' / '.join(crit['topic'])} were picked by reading each document's subject and title")
    return sel


TOPIC_PROMPT = """
You are given a topic and a numbered list of documents, each with its subject and title. Return the numbers of the
documents that are about the topic -- a document is about it when its subject or title shows that the topic is what
the document examines, including under a narrower or related name. Respond with ONLY a JSON object: {"about": [numbers]}
""".strip()


def _about_topic(docs: list[dict], topic: list[str]) -> list[dict]:
    """The documents whose subject or title is about the topic, read by one call -- matching the topic's words as text
    found 2 'cybersecurity or cloud' reports among 209 IT audits (2026-11-01). Cached per (topic, documents)."""
    key = (tuple(sorted(topic)), tuple(sorted(d["doc_id"] for d in docs)))
    if key in _topic_cache:
        return [d for d in docs if d["doc_id"] in _topic_cache[key]]
    listing = "\n".join(f"{i}. {d['subject_area'] or ''} | {d['title'] or ''}" for i, d in enumerate(docs, 1))
    parsed, _ = _llm_json("count_topic_llm", TOPIC_PROMPT, f"Topic: {' / '.join(topic)}\n\nDocuments:\n{listing}",
                          max_tokens=1500)
    nums = {int(n) for n in ((parsed or {}).get("about") or []) if str(n).isdigit()}
    picked = [d for i, d in enumerate(docs, 1) if i in nums]
    _topic_cache[key] = {d["doc_id"] for d in picked}
    return picked


_topic_cache: dict = {}


def _pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 1) if whole else None


def _figures(sel: list[dict], measures: list[str], group_by: str | None, crit: dict, share_whole: int | None) -> dict:
    out: dict = {"documents": len(sel)}
    if "share" in measures and share_whole:
        out["share_percent"] = _pct(len(sel), share_whole)
    years = [d["publication_year"] for d in sel if d["publication_year"]]
    if "average_year" in measures:
        out["average_publication_year"] = round(sum(years) / len(years), 1) if years else None
        out["documents_without_year"] = len(sel) - len(years)
    if "per_year" in measures or "year_over_year" in measures:
        lo = crit.get("year_from") or (min(years) if years else None)
        hi = crit.get("year_to") or (max(years) if years else None)
        if lo and hi:
            per = {y: sum(1 for v in years if v == y) for y in range(lo, hi + 1)}
            out["per_year"] = per
            if "year_over_year" in measures:
                out["year_over_year_percent"] = {f"{y - 1}-{y}": (_pct(per[y] - per[y - 1], per[y - 1]) if per[y - 1]
                                                                  else "not defined (no documents in the earlier year)")
                                                 for y in range(lo + 1, hi + 1)}
        out["documents_without_year"] = len(sel) - len(years)
    if "list" in measures:
        # the documents themselves, when the question asks to list or name them (confirmed 2026-11-01: "list all the
        # ISSAI documents" got only the count)
        shown = sorted(sel, key=lambda d: str(d.get("title") or d["doc_id"]))[:LIST_LIMIT]
        out["document_list"] = [{"title": d.get("title") or d["doc_id"], "country": d.get("country"),
                                 "year": d.get("publication_year")} for d in shown]
        if len(sel) > LIST_LIMIT:
            out["document_list_note"] = f"the first {LIST_LIMIT} of {len(sel)} documents, by title"
    if "countries" in measures:
        names = sorted({d["country"] for d in sel if d["country"] and d["country"] != "Global"})
        out["countries"] = len(names)
        out["country_names"] = names
    if group_by:
        counts: dict = {}
        for d in sel:
            if d.get(group_by) is not None:
                counts[d[group_by]] = counts.get(d[group_by], 0) + 1
        groups = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        out["by_" + group_by] = [{"value": k, "documents": n,
                                  **({"share_percent": _pct(n, share_whole or len(sel))} if "share" in measures else {})}
                                 for k, n in groups]
        # documents with no value for the field are counted apart, never ranked as if they were a value (they once
        # came out as "the country with the most documents")
        unrecorded = sum(1 for d in sel if d.get(group_by) is None)
        if unrecorded:
            out[f"documents_without_{group_by}"] = unrecorded
    return out


def compute(spec: dict, docs: list[dict], excluded: list[dict] | None = None) -> dict:
    notes: list[str] = []
    base = spec["base"]
    question = spec.get("question")
    sel = _select(docs, base, notes, question)
    library = len(docs)
    corpus_total = len([d for d in docs if not base.get("corpus") or d["corpus"] in base["corpus"]])
    whole = {"selection": len(sel), "corpus": corpus_total, "library": library}.get(spec["share_of"] or "selection")
    result: dict = {}
    if spec["compare"]:
        result["selected_documents"] = len(sel)
        sides = []
        for s in spec["compare"]:
            crit = {**base, **{k: v for k, v in s.items() if v not in (None, [], "") and k != "label"}}
            side_sel = _select(sel if not s.get("corpus") else docs, crit, notes, question)
            sides.append({"label": s["label"], **_figures(side_sel, spec["measures"], spec["group_by"], crit, whole)})
        result["answer_figures"] = sides
    else:
        result["answer_figures"] = _figures(sel, spec["measures"], spec["group_by"], base, whole)
    if base.get("document_kind"):
        # "audit reports" is a document kind, and the audit corpora also hold guidance, research papers and other
        # kinds: the answer gives the restricted count AND the same selection over every kind, with what the others
        # are, so it is exact under either reading (user decision 2026-11-01)
        def all_kinds(crit):
            every = _select(docs, {**crit, "document_kind": None}, [], question)
            others: dict = {}
            for d in every:
                if d["document_kind"] not in crit["document_kind"]:
                    others[d["document_kind"] or "(not recorded)"] = others.get(d["document_kind"] or "(not recorded)", 0) + 1
            return {"documents_of_every_kind": len(every), "other_kinds": dict(sorted(others.items(), key=lambda kv: -kv[1]))}
        if spec["compare"]:
            # the whole selection's own total only when the question narrows it (a year range, a country, a topic):
            # over a plain corpus it restates the corpus and only confused the answer (2026-11-01)
            if any(base.get(k) for k in ("country", "year_from", "year_to", "audit_type", "document_family", "topic")):
                result["selection_all_kinds"] = all_kinds(base)
            result["same_selection_all_kinds"] = [
                {"label": s["label"], **all_kinds({**base, **{k: v for k, v in s.items() if v not in (None, [], "") and k != "label"}})}
                for s in spec["compare"]]
        else:
            result["same_selection_all_kinds"] = all_kinds(base)
    if base.get("topic") and not spec["compare"]:
        # a topic is read from subjects and titles, a judgement: the same figures over the whole selection are given
        # too, so the reader sees both (user decision 2026-11-01: exact under either reading)
        crit = {**base, "topic": []}
        result["same_selection_without_topic"] = _figures(_select(docs, crit, [], question), spec["measures"], spec["group_by"], crit, whole)
    left_out = _records_left_out(sel, base, excluded or [], question)
    if left_out:
        result["records_left_out"] = left_out
    if "duplicates" in spec["measures"] and isinstance(result.get("answer_figures"), dict):
        result["answer_figures"]["duplicate_records"] = left_out["count"] if left_out else 0
    # context only -- never the answer itself
    result["context"] = {"library_total_documents": library}
    if base.get("corpus"):
        result["context"].update(corpora={c: CORPORA[c] for c in base["corpus"]}, corpus_total_documents=corpus_total)
    if spec["share_of"]:
        result["share_of"] = {"selection": "the selected documents", "corpus": "all documents of the corpus",
                              "library": "all documents in the library"}[spec["share_of"]] + f" ({whole})"
    result["notes"] = sorted(set(notes)) + ["each document is counted once (duplicate copies excluded)"]
    return result


TABLES_NOTE = """

The numeric series in the result -- counts per year, year-over-year changes, breakdowns by a field, and the figures of each
compared group -- are added below your text automatically, as tables built from the computed result. Do not write those series
out yourself. Lists of countries or documents are still yours to write, exactly as given in the result and never from memory. Say in words what they show: the direct answer, which group, year or value stands out,
and any note the result carries. When a topic's figures and the same selection's figures without the topic are both present,
say in one sentence which set is which.
Never draw a table or write a row of figures for those series, and never write a placeholder such as "data missing": where they
would go, one sentence saying they are in the tables below is enough."""


def _writer_prompt(with_tables: bool) -> str:
    if not with_tables:
        return ANSWER_PROMPT
    # the base prompt asks for a table when there are several groups or years; the tables are built in code now
    return re.sub(r"When there are several groups or years, follow with a short list\s+or a compact table\. ", "", ANSWER_PROMPT) + TABLES_NOTE


def _strip_tables(text: str) -> str:
    """Tables come from the computed result (see _render_tables); one the writing step drew itself is dropped."""
    kept, in_table = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            in_table = True
            continue
        if in_table and not line.strip():
            in_table = False
            continue
        in_table = False
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _cell(v) -> str:
    return "n/a" if v is None else str(v).replace("|", "/").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(":---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _series_tables(fig: dict, title: str, skip_per_year: bool = False) -> list[str]:
    """Tables for the series held in one figure set. Every value and label is read from the computed result."""
    out = []
    if fig.get("per_year") and not skip_per_year:
        out.append(f"**{title}: documents per year**\n\n" + _md_table(["Year", "Documents"], [[y, n] for y, n in fig["per_year"].items()]))
    if fig.get("year_over_year_percent"):
        out.append(f"**{title}: change from the previous year (%)**\n\n"
                   + _md_table(["Years", "Change (%)"], [[k, v] for k, v in fig["year_over_year_percent"].items()]))
    for key, val in fig.items():
        if key.startswith("by_") and isinstance(val, list) and len(val) > 1:   # a one-row breakdown only repeats the group
            has_share = any("share_percent" in r for r in val)
            head = [key[3:].replace("_", " ").capitalize(), "Documents"] + (["Share (%)"] if has_share else [])
            out.append(f"**{title}: by {key[3:].replace('_', ' ')}**\n\n"
                       + _md_table(head, [[r["value"], r["documents"]] + ([r.get("share_percent")] if has_share else []) for r in val]))
    return out


_SERIES_KEYS = ("per_year", "year_over_year_percent")   # numeric series only: figures that pair a label with a number. Name lists stay with the writer (hiding one made it invent titles, 2026-11-05)


def _without_series(fig):
    """A figure set as the answer-writing step sees it when the series are rendered as tables: the totals, shares and the
    leading entries of a breakdown stay (a "which has the most" question needs them); the series themselves do not, so the
    writer cannot restate them under the wrong label."""
    if isinstance(fig, list):
        return [_without_series(f) for f in fig]
    if not isinstance(fig, dict):
        return fig
    out = {k: ("computed -- shown in a table added below your text" if k in _SERIES_KEYS else v) for k, v in fig.items()}
    for k, v in list(out.items()):
        if k.startswith("by_") and isinstance(v, list) and len(v) > 3:
            out[k] = v[:3]
            out[k + "_note"] = f"only the first 3 of {len(v)} shown here; the full breakdown is in a table added below"
    return out


def _result_for_writer(result: dict) -> dict:
    shown = dict(result)
    for key in ("answer_figures", "same_selection_without_topic"):
        if key in shown:
            shown[key] = _without_series(shown[key])
    shown["tables_added_below"] = "the numeric series marked below are shown in tables added below your text"
    return shown


def _render_tables(result: dict, spec: dict) -> str:
    """The result's series as markdown tables, built here so every number sits under the label the result gives it."""
    base = spec.get("base") or {}
    topic = " / ".join(base.get("topic") or [])
    main = f"Documents about {topic}" if topic else "Selected documents"
    figs = result.get("answer_figures")
    blocks: list[str] = []
    if isinstance(figs, list):                                    # compared groups: one table, a row per group
        cols = [("documents", "Documents"), ("share_percent", "Share (%)"), ("average_publication_year", "Average publication year"),
                ("countries", "Countries"), ("documents_without_year", "Without a year")]
        cols = [(k, h) for k, h in cols if any(k in f for f in figs)]
        if len(figs) > 1:
            blocks.append(f"**{main}: by group**\n\n" + _md_table(["Group"] + [h for _, h in cols], [[f["label"]] + [f.get(k) for k, _ in cols] for f in figs]))
        years = sorted({y for f in figs for y in (f.get("per_year") or {})})
        if years:
            blocks.append(f"**{main}: documents per year**\n\n"
                          + _md_table(["Year"] + [f["label"] for f in figs], [[y] + [(f.get("per_year") or {}).get(y) for f in figs] for y in years]))
        for f in figs:
            blocks += _series_tables(f, f["label"], skip_per_year=True)
    elif isinstance(figs, dict):
        blocks += _series_tables(figs, main)
    alt = result.get("same_selection_without_topic")
    if isinstance(alt, dict):
        blocks += _series_tables(alt, "Same selection without the topic restriction")
    return "\n\n".join(blocks)


def _with_every_kind_total(text: str, result: dict) -> str:
    """Option C made certain: when the count was restricted to a document kind, the same selection's total over every
    kind is stated -- added here if the written answer left it out."""
    every = result.get("same_selection_all_kinds")
    if not every:
        return text
    entries = every if isinstance(every, list) else [dict(every, label=None)]
    if result.get("selection_all_kinds"):
        entries = [dict(result["selection_all_kinds"], label="the whole selection")] + entries
    missing = [e for e in entries if e.get("other_kinds") and str(e["documents_of_every_kind"]) not in re.findall(r"\d+", text)]
    if not missing:
        return text
    lines = []
    for e in missing:
        others = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in e["other_kinds"].items())
        who = f"For {e['label']}, the" if e.get("label") else "The"
        lines.append(f"{who} same selection holds {e['documents_of_every_kind']} documents of every kind; besides the "
                     f"counted kind they are: {others}.")
    return text + "\n\n" + " ".join(lines)


def _with_untopical_figures(text: str, result: dict) -> str:
    """For a topic question, the same figures over all the selection's documents are stated -- added here if the
    written answer left them out (which documents are 'about' a topic is a reading, and varies with the wording)."""
    alt = result.get("same_selection_without_topic")
    if not alt or str(alt.get("documents")) in re.findall(r"\d+", text):
        return text
    parts = [f"Across all {alt['documents']} documents of the selection, without the topic restriction"]
    if alt.get("per_year"):
        parts.append("per year: " + ", ".join(f"{y}: {n}" for y, n in alt["per_year"].items()))
    if alt.get("year_over_year_percent"):
        parts.append("year-over-year change: " + ", ".join(
            f"{k}: {v}%" if isinstance(v, (int, float)) else f"{k}: {v}" for k, v in alt["year_over_year_percent"].items()))
    return text + "\n\n" + "; ".join(parts) + "."


def _unsupported(answer: str, allowed: set[str]) -> list[str]:
    text = re.sub(r"(?m)^\s*\d+[.)]\s", " ", answer or "")      # a numbered list's markers are not figures
    return [m.group(1) for m in _NUM_RE.finditer(text) if normalize(m.group(1)) not in allowed]

# ── the answer, composed in code ──────────────────────────────────────────────────────────────────────────────────
# Every figure, label and name below is read from the computed result or the spec; no model writes any of it, so nothing
# can state a figure that was not computed (and there is no check that could fail and need a fall-back). Wording is fixed
# per kind of figure, never per question.

def _corpus_label(c: str) -> str:
    return CORPORA.get(c, c).split(" -- ")[0].split(" working group")[0].strip()


def _describe(base: dict) -> str:
    """The reading of the question as labelled fields, from the spec: what every counted document had to satisfy."""
    parts = []
    if base.get("corpus"):
        parts.append("collection " + " and ".join(_corpus_label(c) for c in base["corpus"]))
    if base.get("country"):
        parts.append("country " + ", ".join(base["country"]))
    if base.get("year_from") is not None or base.get("year_to") is not None:
        lo, hi = base.get("year_from"), base.get("year_to")
        parts.append(f"published {lo}-{hi}" if lo is not None and hi is not None else (f"published from {lo}" if lo is not None else f"published up to {hi}"))
    if base.get("audit_type"):
        parts.append("audit type " + ", ".join(base["audit_type"]))
    if base.get("document_kind"):
        parts.append("kind " + ", ".join(k.replace("_", " ") for k in base["document_kind"]))
    if base.get("document_family"):
        parts.append("family " + ", ".join(base["document_family"]))
    if base.get("topic"):
        parts.append("about " + " / ".join(base["topic"]))
    return "; ".join(parts) if parts else "all documents in the library"


def _n(count, noun="document") -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _fig_sentences(fig: dict, subject: str, share_of: str | None) -> list[str]:
    out = []
    by = [(k, v) for k, v in fig.items() if k.startswith("by_") and isinstance(v, list) and v]
    for key, val in by:
        field = key[3:].replace("_", " ")
        top = val[0]["documents"]
        leaders = [r["value"] for r in val if r["documents"] == top]
        lead = ", ".join(str(x) for x in leaders)
        out.append(f"By {field}, {lead} {'has' if len(leaders) == 1 else 'each have'} the most: {_n(top)}"
                   + (f" ({val[0]['share_percent']}%)" if val[0].get("share_percent") is not None else "") + ".")
        missing = fig.get(f"documents_without_{key[3:]}")
        if missing:
            out.append(f"{_n(missing)} had no recorded {field} and are not ranked.")
    if fig.get("duplicate_records") is not None:
        out.append(f"Records recorded as duplicate copies of other documents: {fig['duplicate_records']}.")
    out.append(f"{subject}: {_n(fig['documents'])}.")
    if fig.get("share_percent") is not None:
        out.append(f"That is {fig['share_percent']}% of {share_of or 'the selection'}.")
    if fig.get("average_publication_year") is not None:
        out.append(f"The average publication year is {fig['average_publication_year']}"
                   + (f" ({_n(fig['documents_without_year'])} without a year)." if fig.get("documents_without_year") else "."))
    elif fig.get("documents_without_year") and ("per_year" in fig or "year_over_year_percent" in fig):
        out.append(f"{_n(fig['documents_without_year'])} had no publication year.")
    if fig.get("countries") is not None and fig.get("country_names") is not None:
        out.append(f"They come from {_n(fig['countries'], 'country').replace('countrys', 'countries')}: " + ", ".join(fig["country_names"]) + ".")
    if "per_year" in fig or "year_over_year_percent" in fig:
        out.append("The year-by-year figures are in the tables below.")
    if fig.get("document_list"):
        out.append("The documents:\n" + "\n".join(
            f"- {d.get('title')}" + (" (" + ", ".join(str(x) for x in (d.get("country"), d.get("year")) if x) + ")" if (d.get("country") or d.get("year")) else "")
            for d in fig["document_list"]) + (f"\n({fig['document_list_note']})" if fig.get("document_list_note") else ""))
    return out


def _left_out_sentences(left: dict | None) -> list[str]:
    if not left:
        return []
    if left.get("records"):
        lines = []
        for r in left["records"]:
            line = f"- {r['id']} is recorded as a copy of {r['recorded_as_copy_of']}"
            if r.get("review_remark"):
                line += f"; review remark: {r['review_remark']}"
            lines.append(line)
        return [f"{_n(left['count'], 'record')} matching the question {'was' if left['count'] == 1 else 'were'} left out of the count because "
                f"the library records {'it' if left['count'] == 1 else 'them'} as duplicate copies of other documents:\n" + "\n".join(lines)]
    return [f"{_n(left['count'], 'record')} were left out of the count as duplicate copies of other documents."]


def _unapplied_restrictions(raw: dict, spec: dict, result: dict) -> list[str]:
    """Restrictions the question stated that the count could not apply (a country the library does not have, an audit type
    or document kind that is not one of its values). A count that drops one answers a different question -- the whole
    selection instead of the restricted one -- so such a question is not a metadata count as asked."""
    lost = [n for n in result.get("notes") or [] if "was not applied" in n]
    f = (raw or {}).get("filters") or {}
    for key in ("audit_type", "document_kind", "document_family"):
        if f.get(key) and not spec["base"].get(key):
            lost.append(f"{key.replace('_', ' ')} {f[key]} is not a value the library has")
    return lost


_CATALOGUED_FIELDS = (("document_family", "pronouncement_family"), ("audit_type", "audit_type"), ("document_kind", "document_kind"))


def _conflicting_restrictions(base: dict, docs: list[dict]) -> list[str]:
    """Restrictions that cannot hold together: a catalogued value the library has, but only in corpora other than the selected
    ones. Such a selection is empty by construction -- confirmed live 2026-11-11: "applicable GUID documents for IT audits" read
    "IT audits" as the RAGCORE corpus and the family GUID (which exists only in the STANDARDS corpus) as a second restriction, and
    answered "Total: 0 documents". One of the two words was not a catalogued restriction at all (here, a subject), so the
    question is not a count of the inventory as asked."""
    chosen = base.get("corpus") or []
    if not chosen:
        return []
    out = []
    for key, field in _CATALOGUED_FIELDS:
        vals = base.get(key) or []
        have = [d for d in docs if d.get(field) in vals]
        if vals and have and not any(d["corpus"] in chosen for d in have):
            out.append(f"{key.replace('_', ' ')} {', '.join(vals)} exists only in {', '.join(sorted({d['corpus'] for d in have}))}, not in {', '.join(chosen)}")
    return out


def _compose_answer(result: dict, spec: dict) -> str:
    base = spec.get("base") or {}
    figs = result.get("answer_figures")
    share_of = result.get("share_of")
    lines = [f"Counted: {_describe(base)}."]
    if isinstance(figs, list):
        if result.get("selected_documents") is not None and any(f.get("share_percent") is not None for f in figs):
            # a share is a share OF something: the size of that selection is itself an answer to "how many", not only a bracket
            lines.append(f"Selected documents in total: {result['selected_documents']}.")
        for f in figs:
            bits = [f"{_n(f['documents'])}"]
            if f.get("share_percent") is not None:
                bits.append(f"{f['share_percent']}% of {share_of or 'the selection'}")
            if f.get("average_publication_year") is not None:
                bits.append(f"average publication year {f['average_publication_year']}")
            if f.get("countries") is not None:
                bits.append(_n(f["countries"], "country").replace("countrys", "countries"))
            lines.append(f"- {f['label']}: " + ", ".join(bits))
        if len(figs) > 1 and not any(f.get("average_publication_year") is not None for f in figs):
            top = max(f["documents"] for f in figs)
            leaders = [f["label"] for f in figs if f["documents"] == top]
            lines.append(("Most documents: " + ", ".join(leaders) + f" ({_n(top)})") + (" -- tied." if len(leaders) > 1 else "."))
        elif len(figs) > 1:
            best = max((f for f in figs if f.get("average_publication_year") is not None), key=lambda f: f["average_publication_year"])
            lines.append(f"Highest average publication year: {best['label']} ({best['average_publication_year']}).")
        for f in figs:
            for key, val in f.items():
                if key.startswith("by_") and isinstance(val, list) and len(val) > 1:   # one entry is just the group itself
                    lines.append(f"{f['label']}, by {key[3:].replace('_', ' ')}: " + ", ".join(f"{r['value']} {r['documents']}" for r in val) + ".")
    elif isinstance(figs, dict):
        lines += _fig_sentences(figs, "Total", share_of)
    alt = result.get("same_selection_without_topic")
    if isinstance(alt, dict):
        lines.append(f"Over the same selection without the topic restriction: {_n(alt['documents'])}.")
    lines += _left_out_sentences(result.get("records_left_out"))
    for note in result.get("notes") or []:
        if note and not note.startswith("each document is counted once"):
            lines.append(note[0].upper() + note[1:] + ("" if note.endswith(".") else "."))
    lines.append("Each document is counted once (duplicate copies excluded).")
    return "\n\n".join(lines) if not isinstance(figs, list) else "\n".join(lines[:1]) + "\n\n" + "\n".join(lines[1:])


def answer(question: str, semantic_query: str | None = None, corpora_hint: list[str] | None = None) -> dict | None:
    """{"answer", "spec", "result", "tool_call"} for a metadata question; None only when the question is not one (a
    routing decision -- the caller takes the normal pipeline). A failure is never turned into a degraded answer or a
    hand-off: it raises turn_ledger.StageFailure and the turn fails visibly (user decision 2026-11-05: no fall-backs)."""
    from ragcore.core.turn_ledger import StageFailure
    try:
        docs = _documents()
        lists = {"corpora": CORPORA,
                 "document_kind": sorted({d["document_kind"] for d in docs if d["document_kind"]}),
                 "audit_type": sorted({d["audit_type"] for d in docs if d["audit_type"]}),
                 "document_family": sorted({d["pronouncement_family"] for d in docs if d["pronouncement_family"]}),
                 "publication_years": [min(d["publication_year"] for d in docs if d["publication_year"]),
                                       max(d["publication_year"] for d in docs if d["publication_year"])]}
        q = semantic_query or question
        raw, _ = _llm_json("count_spec_llm", SPEC_PROMPT + (SUBGROUP_NOTE if config.RAGCORE_COUNT_SUBGROUPS else "") + (ABOUT_DOCUMENTS_NOTE if config.RAGCORE_COUNT_ABOUT_DOCUMENTS else ""), {"question": q, **lists}, max_tokens=700)
        if not isinstance(raw, dict):
            raise StageFailure("count_route", "the question could not be read as a query over the documents", retryable=True)
        spec = _valid_spec(raw, docs)
        if spec is not None:
            spec["question"] = question
        if spec is not None and not spec["compare"] and not spec["group_by"]:
            named_c = spec["base"].get("country") or []
            if len(named_c) > 1 and all(registry.resolve_country(c) for c in named_c):
                # a restriction naming several countries is answered per country as well as in total (a question that
                # compares or lists them must not get only the sum -- seen 2026-11-05: Norway + Canada answered "7")
                spec["group_by"] = "country"
        names_own_groups = bool(spec) and (any(side.get("corpus") for side in spec.get("compare") or [])
                                           or spec.get("group_by") in ("corpus", "working_group"))
        if spec is not None and not spec["base"]["corpus"] and not names_own_groups:
            named_corpus = _corpus_named_in(question)
            if named_corpus:
                spec["base"]["corpus"] = [named_corpus]
        if spec is not None and not spec["base"]["corpus"] and corpora_hint and not names_own_groups:
            # (when the question itself names the groups to compare, those define the selection -- the router's guess must
            # not narrow the whole it is measured against: a breakdown over eight named working groups was cut to two)
            # no corpus in the spec, but the pipeline's own corpus router narrowed the question to some corpora
            # (confirmed live: "the environmental audit reports" counted across the whole library) -- use them
            hint = [c for c in corpora_hint if c in CORPORA]
            if hint and len(hint) < len({"ragcore", "envaudit", "standards", "ragcore_manuals"}):
                # a guess by the router never overrides what the question's own restrictions require: a family or kind that
                # lives in another corpus keeps the selection wide
                if not (config.RAGCORE_COUNT_CONFLICT_CHECK and _conflicting_restrictions({**spec["base"], "corpus": hint}, docs)):
                    spec["base"]["corpus"] = hint
        if spec is None:
            logger.info("count route: not a metadata question -> normal pipeline (%r)", raw.get("answerable_from_metadata"))
            return None
        if config.RAGCORE_COUNT_CONFLICT_CHECK:
            # checked once the corpus is final (the spec's own, the one the question's words name, or the router's guess)
            clash = _conflicting_restrictions(spec["base"], docs)
            if clash:
                logger.info("count route: the stated restrictions cannot hold together (%s) -> not a metadata count as asked", "; ".join(clash))
                return None
        result = compute(spec, docs, _excluded_records() if config.RAGCORE_REGISTRY_FLAG_NOTES else None)
        lost = _unapplied_restrictions(raw, spec, result)
        if lost:
            logger.info("count route: a stated restriction could not be applied (%s) -> not a metadata count as asked", "; ".join(lost))
            return None
        tables = _render_tables(result, spec) if (config.RAGCORE_COUNT_TABLES or config.RAGCORE_COUNT_COMPOSED) else ""
        if config.RAGCORE_COUNT_COMPOSED:
            text = _with_every_kind_total(_compose_answer(result, spec), result)
            text = text + "\n\n" + tables if tables else _with_untopical_figures(text, result)
            return {"answer": text, "spec": spec, "result": result,
                    "tool_call": {"tool": "count_documents", "arguments": spec, "result": {"success": True, "result": result}}}
        shown = _result_for_writer(result) if tables else result
        allowed = evidence_numbers([json.dumps(result, default=str), json.dumps(shown, default=str), question, q])   # what the writer was shown counts too
        user = f"Question: {question}\n\nComputed result:\n{json.dumps(shown, ensure_ascii=False, default=str)}"
        text = ""
        for attempt in range(2):
            _, text = _llm_json("count_answer_llm", _writer_prompt(bool(tables)) + "\nReply with the answer text only.", user, max_tokens=3000)
            bad = _unsupported(text, allowed)
            if text.strip() and not bad:
                break
            user += (f"\n\nYour previous answer stated figures the computed result does not contain: {', '.join(bad)}. "
                     "Write it again using only figures from the computed result.")
        else:
            raise StageFailure("count_route", "the written answer kept stating figures that were not computed", retryable=True)
        text = _with_every_kind_total(text.strip(), result)
        if tables:
            text = _strip_tables(text)
        text = text + "\n\n" + tables if tables else _with_untopical_figures(text, result)
        return {"answer": text, "spec": spec, "result": result,
                "tool_call": {"tool": "count_documents", "arguments": spec, "result": {"success": True, "result": result}}}
    except StageFailure:
        raise
    except Exception as exc:
        logger.exception("count route failed")
        raise StageFailure("count_route", f"unexpected error ({type(exc).__name__})", retryable=True, cause=exc) from exc
