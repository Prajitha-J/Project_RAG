"""
ragcore_tools.py — Yukta Tool definitions for the RAGCORE audit-report RAG system.

PROVISIONAL FIRST CUT. Per the integration plan, exact tool contracts
(parameter shapes, which tools exist at all) will be finalized once the
RAGCORE DB/tool work is further along. What's registered here wraps the
RAGCORE-schema functions that already existed (ragcore_db_client.py's
search_chunks/get_document_count, the schema-agnostic calculation helpers)
plus the MinIO listing helper — ported, not reimplemented.

Every tool's name/description/parameters live in exactly one place (the
Tool() definitions below) and that's what the LLM sees via
ToolProcessor.format_for_llm() — no separate hardcoded prompt tool-list,
no schema JSON files, no registry indirection.

Chunk hit shape (from ragcore_db_client.search_chunks): chunk_id, doc_id,
doc_title, doc_type, audit_type, country, title, subtitle, content, figures,
table, language, section_id, section_level, publication_month,
publication_year, has_table, has_figure, SAI_name, score, assets (list of
real table/figure content, auto-attached whenever has_table or has_figure
is true -- see ragcore_db_client._attach_assets).
"""
import contextvars
import functools
import logging
import re
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psycopg2
from yukta import Tool, ToolParameter, ToolProcessor, ToolType

from ragcore.core import config
from ragcore.core import turn_ledger

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# ENVAUDIT duplicate-document exclusion
#
# The ENVAUDIT corpus has a confirmed, real data problem: at least 12 real
# reports were ingested more than once under different doc_ids (same
# title, same country, same-or-near-identical chunk content and counts --
# see scripts/find_envaudit_duplicates.py, which produced this file by
# checking exactly that). This database is shared with production, so a
# DB write/migration was deliberately avoided in favor of this reviewed,
# version-controlled exclusion list the pipeline reads at query time --
# nothing in the database is deleted or modified; the duplicate doc_ids'
# rows and chunks are untouched, just never returned as search hits.
# ═══════════════════════════════════════════════════════════════════════════
import json as _json
import os as _os

_ENVAUDIT_DUPLICATE_DOC_IDS_PATH = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "envaudit_duplicate_doc_ids.json")
_envaudit_duplicate_doc_ids_cache: frozenset[str] | None = None


def _copies_with_text(doc_ids: set[str]) -> set[str] | None:
    """Which of these ENVAUDIT doc_ids have chunks (searchable text) right now; None when that can't be checked."""
    try:
        from ragcore.db import envaudit_db_client
        rows = envaudit_db_client._query('SELECT DISTINCT doc_id FROM "ENVAUDIT_audit_chunks" WHERE doc_id = ANY(%s)', [sorted(doc_ids)])
        return {r["doc_id"] for r in rows}
    except Exception:
        logger.exception("could not check which ENVAUDIT duplicate copies have text -- applying the exclusion list as written")
        turn_ledger.degrade("duplicate_exclusion", "the check of which duplicate copies have searchable text could not run",
                            "the duplicate exclusion list was applied as written and may hide a copy that has text")
        return None


def _envaudit_duplicate_doc_ids() -> frozenset[str]:
    """doc_ids to hide as duplicates. The list was made when every copy of a report had its chunks; a copy whose text
    was later removed must not take the report's only searchable copy with it (confirmed live 2026-10-30: one group's
    kept copy had no chunks, so excluding its duplicate hid the report from search and counts). So in each group the
    first copy that has text -- the listed one when it has -- is kept, and only the others are hidden."""
    global _envaudit_duplicate_doc_ids_cache
    if _envaudit_duplicate_doc_ids_cache is not None:
        return _envaudit_duplicate_doc_ids_cache
    try:
        with open(_ENVAUDIT_DUPLICATE_DOC_IDS_PATH, encoding="utf-8") as f:
            data = _json.load(f)
        groups = data.get("groups", [])
        copies = [[d for d in [g.get("canonical_doc_id"), *g.get("duplicate_doc_ids", [])] if d] for g in groups]
        with_text = _copies_with_text({d for c in copies for d in c})
        ids = set()
        for g, group_copies in zip(groups, copies):
            keep = next((d for d in group_copies if d in with_text), None) if with_text is not None else g.get("canonical_doc_id")
            ids.update(d for d in g.get("duplicate_doc_ids", []) if d != keep)
    except FileNotFoundError:
        ids = set()
    except Exception:
        logger.exception("failed to load envaudit_duplicate_doc_ids.json -- excluding nothing this run")
        ids = set()
    _envaudit_duplicate_doc_ids_cache = frozenset(ids)
    return _envaudit_duplicate_doc_ids_cache


def _drop_known_envaudit_duplicates(hits: list[dict]) -> list[dict]:
    excluded = _envaudit_duplicate_doc_ids()
    if not excluded:
        return hits
    return [h for h in hits if h.get("doc_id") not in excluded]


# ═══════════════════════════════════════════════════════════════════════════
# Query understanding
#
# The query iterator (rephrasing) and filter matching (fuzzy-matching
# entities to real DB values) used to live here as regex/keyword-based
# functions (build_semantic_query, iterate_query, build_filters,
# generate_search_queries). Removed entirely -- both are now real, single-
# shot LLM calls in ragcore_agents.py (iterate_query_llm, build_filters_llm,
# classify_query_type_llm) per an explicit "nothing hardcoded" requirement:
# deciding how to rephrase a query, classify its type, or match "ANAO" to
# "Australian National Audit Office" are semantic judgment calls, not fixed
# patterns a regex/keyword list can reliably cover. Single-shot (not a
# tool-calling loop) specifically to avoid this deployment's confirmed
# repetition-loop failure mode at temperature 0 -- see ragcore_agents.py's
# module docstring.
# ═══════════════════════════════════════════════════════════════════════════

def _unwrap_single_values(entities: dict | None) -> dict | None:
    """The understander routinely passes each field as a one-element list
    (e.g. {"doc_id": ["GUID 5100"]}) even for a single value -- confirmed
    live: the metadata matchers only accept one exact value per field, so
    every list came back null, and the understander burned its whole
    iteration budget retrying variants of an already-correct value. A
    one-element list is unwrapped to its value; a genuine multi-value list
    is left as-is (one filter field can't hold several values)."""
    if not isinstance(entities, dict):
        return entities
    return {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in entities.items()}


def normalize_filters(entities: dict | None = None) -> dict[str, Any]:
    """
    THE filter-normalization step, as a genuine tool call the understander
    agent makes itself (not a deterministic step glued between pipeline
    stages by ragcore_pipeline.py). Matches raw entity values the agent just
    extracted against the REAL values that exist in the database --
    document_metadata for country/sai_name/doc_type/audit_type, audit_chunks
    for language -- via ragcore_agents.build_filters_llm's own LLM-based
    matching (still hits document_metadata's real candidate values, still
    validates every returned value is genuinely in the DB before trusting
    it; this wrapper just exposes that as a callable tool instead of a
    function ragcore_pipeline.py calls between agent stages). publication_
    month/publication_year/section_level/has_table/has_figure pass through
    plain factual parsing (not a DB lookup -- "March" is unambiguously
    month 3, nothing to match against real values for).
    """
    from ragcore.pipeline.ragcore_agents import build_filters_llm  # lazy import -- ragcore_agents imports this module for tool processors  # lazy import -- ragcore_agents imports this module for tool processors
    return build_filters_llm(entities=_unwrap_single_values(entities))


def _validate_count_filters(corpus: str, norm_filters: dict | None) -> tuple[dict, dict]:
    """Drops any norm_filters value that isn't a REAL, known value for this
    corpus/field. get_document_count's underlying db-client functions do an
    exact SQL '=' match (see e.g. standards_db_client.py's _eq helper), so a
    filter value that was never actually validated against the real DB --
    an invented/free-text guess like audit_type="Information Systems (IS)
    audit" when this corpus's real audit_type values are just Compliance/
    Financial/General (all types)/General (cross-cutting)/Performance --
    doesn't fail loudly. It just matches zero rows, silently returning a
    false "0 documents" for a topic that may have plenty of real matches.

    Confirmed live as a real bug: exactly this happened for "GUID documents
    for IT Audit" once the executor started trying to set a topical filter
    instead of leaving one empty (the fix for the PREVIOUS bug -- a bare
    unfiltered count -- exposed this one). The executor had called
    normalize_standards_filters for document_type but never ran audit_type
    through it, so an unvalidated, non-existent value reached the count
    query directly.

    Dropping an unmatched value (treating it as "no filter for this field"
    rather than "match nothing") is the same discipline normalize_filters/
    build_filters_llm already apply when a raw entity doesn't match a real
    DB value -- this enforces that same rule as a hard backstop at the one
    point that actually executes an exact-match count query, since trusting
    every caller to have already run every field through the right
    normalizer tool has already proven unreliable."""
    if not norm_filters:
        return norm_filters or {}, {}
    from ragcore.retrieval import ragcore_filter_normalizer as _wfn

    # ALL real filter keys each corpus's own db-client WHERE-builder
    # actually recognizes (see standards_db_client._build_standards_where,
    # ragcore_db_client._build_ragcore_where, envaudit_db_client._build_envaudit_
    # where's own _eq(...) call lists) -- not just the subset that also
    # has a fixed candidate-value list below. A key that isn't in this set
    # at all is silently a no-op in the WHERE clause (the db-client's own
    # _eq helper just never looks at it), which is a DIFFERENT failure
    # mode from "real field, invalid value" and needs catching separately.
    #
    # Confirmed live as a real, concrete bug this closes: RAGCORE/ENVAUDIT's
    # document-type filter key is "doc_type" (an alias onto their own
    # document_type column), but STANDARDS's is the unaliased "document_
    # type" -- the one real field-naming inconsistency across the three
    # corpora's own filter conventions. An executor comparing "GUID vs
    # ISSAI vs STANDARDS-P" reused "doc_type" (right for the other two
    # corpora, wrong for this one) for all three get_document_count calls;
    # every one of them silently ignored the filter and returned the same
    # unfiltered 50-document total three times over -- and the synthesizer
    # then answered with three DIFFERENT, plausible-looking but entirely
    # fabricated numbers instead of reporting what its own evidence
    # actually said.
    _VALID_KEYS = {
        "standards": {
            "document_type", "pronouncement_family", "framework_scope", "ifpp_category",
            "issai_number", "layer", "audit_type", "doc_id", "doc_title", "section_level",
            "has_table", "has_figure", "doc_ids",
        },
        "envaudit": {
            "country", "sai_name", "doc_type", "audit_type", "publication_year",
            "publication_month", "section_level", "doc_id", "doc_title", "domain", "domain_code", "doc_ids",
        },
        "ragcore": {
            "country", "sai_name", "doc_type", "audit_type", "language", "publication_month",
            "publication_year", "section_level", "doc_id", "doc_title", "doc_ids",
        },
        "ragcore_manuals": {
            "doc_id", "doc_title", "published_on", "section_level", "has_table", "has_figure", "doc_ids",
        },
    }

    if corpus == "standards":
        cache = _wfn._standards_metadata_cache
        known = {
            "document_type": cache.document_types, "pronouncement_family": cache.pronouncement_families,
            "framework_scope": cache.framework_scopes, "ifpp_category": cache.ifpp_categories,
            "issai_number": cache.issai_numbers, "layer": cache.layers, "audit_type": cache.audit_types,
            "doc_id": cache.doc_ids, "doc_title": cache.doc_titles,
        }
    elif corpus == "envaudit":
        cache = _wfn._envaudit_metadata_cache
        known = {
            "country": cache.countries, "sai_name": cache.sai_names, "doc_type": cache.doc_types,
            "audit_type": cache.audit_types, "domain": cache.domains, "domain_code": cache.domain_codes,
            "doc_id": cache.doc_ids, "doc_title": cache.doc_titles,
        }
    elif corpus == "ragcore":
        cache = _wfn._metadata_cache
        known = {
            "country": cache.countries, "sai_name": cache.sai_names, "doc_type": cache.doc_types,
            "audit_type": cache.audit_types, "language": cache.languages,
            "doc_id": cache.doc_ids, "doc_title": cache.doc_titles,
        }
    elif corpus == "ragcore_manuals":
        cache = _wfn._ragcore_manuals_metadata_cache
        known = {
            "published_on": cache.published_ons, "section_level": cache.section_levels,
            "doc_id": cache.doc_ids, "doc_title": cache.doc_titles,
        }
    else:
        return norm_filters, {}  # a working-group corpus -- no metadata cache exists for these yet, trust as-is

    valid_keys = _VALID_KEYS[corpus]
    cleaned = {}
    dropped = {}
    for key, value in norm_filters.items():
        if key not in valid_keys:
            # Not a real filter field for this corpus at all (a
            # cross-corpus key mix-up, e.g. "doc_type" on standards) --
            # this check runs regardless of whether the metadata cache is
            # loaded, since it's a static field-name fact, not a DB value
            # lookup.
            dropped[key] = value
            logger.warning(
                "get_document_count: dropping %s filter %s=%r -- not a real filter field for "
                "this corpus (field-name mismatch, not a bad value) -- counting without it "
                "instead of silently ignoring it in the WHERE clause", corpus, key, value,
            )
            continue
        if not cache.cached:
            cleaned[key] = value  # cache never loaded (e.g. DB unreachable at startup) -- can't value-check, but the key itself is real, so keep it
            continue
        valid_values = known.get(key)
        if valid_values is None or value is None or (isinstance(value, str) and value in valid_values):
            cleaned[key] = value  # no fixed candidate list for this field (e.g. publication_year), or a real, verified value -- keep as-is
        elif isinstance(value, (list, tuple)) and any(isinstance(v, str) and v in valid_values for v in value):
            # several values (the countries of a region): documents matching any of them; only the real ones are kept
            real = [v for v in value if isinstance(v, str) and v in valid_values]
            cleaned[key] = real[0] if len(real) == 1 else real
            if len(real) < len(value):
                dropped[key] = [v for v in value if v not in real]
        else:
            dropped[key] = value
            logger.warning(
                "get_document_count: dropping unmatched %s filter %s=%r (not a real known value) -- "
                "counting without it instead of silently returning 0", corpus, key, value,
            )
    return cleaned, dropped


def get_document_count(norm_filters: dict | None = None, corpus: str = "ragcore") -> dict[str, Any]:
    """
    Count unique documents (and matching chunks) for the given filters, in
    whichever corpus `corpus` names: "ragcore" (default) / "standards" / "envaudit" /
    "ragcore_manuals" / a working-group code.
    ONE tool for every corpus, not a separately-named tool each --
    merged this session per explicit direction, specifically to close a
    real bug that having three separate tool names caused: the pipeline's
    tool-call collectors matched tool NAMES to decide where a result goes,
    and one of the two collector functions (the one that actually feeds the
    synthesizer's prompt text, ragcore_pipeline._collect_strategy_from_tool_
    calls) only ever recognized the literal string "get_document_count" --
    confirmed live that "how many STANDARDS pronouncements are there"
    correctly called get_standards_document_count and got back the right
    answer (49) in exec_results, yet the synthesizer said "no information",
    because that separately-named tool call never matched the OTHER
    collector's hardcoded "get_document_count" check. A single tool name
    for all three corpora makes that whole class of name-drift bug
    structurally impossible -- there's only one name to ever match.

    norm_filters must be shaped for whichever corpus is named -- the
    caller passes the right one (norm_filters / standards_norm_filters /
    envaudit_norm_filters, from the understander's own per-corpus filter
    normalization).

    For corpus="standards" specifically, two classification fields are available in norm_filters:
      - pronouncement_family -- the top-level category a pronouncement belongs to, matching the corpus's own source folder
        structure. Use it for an ordinary count of documents of a kind.
      - framework_scope + ifpp_category -- the stricter authority taxonomy (see IFPP_and_Non_IFPP_Taxonomy_for_RAG.md at the
        project root). Not every document of a family is a currently registered pronouncement under it, so its counts can differ
        from pronouncement_family's. Use these two fields only for a question specifically about official, formal or current
        status; an ordinary count of documents of a kind uses pronouncement_family, which counts them all.
    """
    requested_filters = norm_filters or {}
    norm_filters, dropped_filters = _validate_count_filters(corpus, norm_filters)
    from ragcore.db.working_groups_db_client import discover_group_tables as _discover_wg_tables
    if corpus == "standards":
        from ragcore.db.standards_db_client import get_standards_document_count as _db_get_document_count
        raw = _db_get_document_count(norm_filters=norm_filters)
    elif corpus == "envaudit":
        from ragcore.db.envaudit_db_client import get_envaudit_document_count as _db_get_document_count
        raw = _db_get_document_count(norm_filters=norm_filters)
        # Same known-duplicate exclusion search_envaudit_chunks applies (see
        # _drop_known_envaudit_duplicates's own docstring) -- a count/"list them"
        # answer double-counting a re-ingested report is the same real bug,
        # just surfacing as a wrong number instead of a duplicate citation.
        excluded = _envaudit_duplicate_doc_ids()
        if excluded and raw.get("document_ids"):
            raw = {
                **raw,
                "document_ids": [d for d in raw["document_ids"] if d not in excluded],
                "documents": [d for d in (raw.get("documents") or []) if d.get("doc_id") not in excluded],
            }
            raw["unique_document_count"] = len(raw["document_ids"])
    elif corpus == "ragcore_manuals":
        from ragcore.db.ragcore_manuals_db_client import get_ragcore_manuals_document_count as _db_get_document_count
        raw = _db_get_document_count(norm_filters=norm_filters)
    elif corpus.upper() in _discover_wg_tables():
        # Any working-group reference corpus discovered directly from the
        # database (see working_groups_db_client.discover_group_tables) --
        # pass corpus=<group code>, e.g. 'GROUPF'. Not a fixed list: whatever
        # working_groups_db_client actually finds ingested is what's valid
        # here, so a newly-ingested group works without touching this code.
        from ragcore.db.working_groups_db_client import get_group_document_count
        raw = get_group_document_count(corpus.upper(), norm_filters=norm_filters)
    else:
        from ragcore.db.ragcore_db_client import get_document_count as _db_get_document_count
        raw = _db_get_document_count(norm_filters=norm_filters)
    result = {
        "corpus":                corpus,
        "unique_document_count": raw.get("unique_document_count", 0),
        "document_ids":          raw.get("document_ids", []),
        # Full (doc_id, doc_title[, country, publication_year]) list
        # straight from the real metadata table, no cap -- see the
        # db-client-level get_document_count's own docstring for why this
        # exists (a "list them" follow-up needs the real full list to
        # answer from, not a 10-item sample).
        "documents":             raw.get("documents", []),
        "chunk_count":           raw.get("chunk_count", 0),
        "total_chunks_in_store": raw.get("total_chunks_in_store", 0),
        "filters_applied":       raw.get("filters_applied", {}),
    }
    # "How many countries/which year had the most documents" facets, when
    # the underlying db-client function computed them (ragcore/envaudit both do;
    # a working-group corpus without one won't have these keys, which is
    # fine -- absent, not wrong).
    for facet in ("unique_countries", "unique_country_count", "documents_by_year"):
        if facet in raw:
            result[facet] = raw[facet]
    # Surfaces exactly which requested filter(s) didn't match any real DB
    # value and got silently dropped -- without this, a dropped filter and
    # "no filter was ever requested" look identical (both end up with
    # filters_applied={}), and the synthesizer has no way to tell them
    # apart. Confirmed live as a real bug from that ambiguity: a
    # get_document_count call meant to be scoped to audit_type="it" (not a
    # real value -- the real one is "it_audit") got its filter silently
    # dropped and returned the corpus's own unfiltered total; the
    # synthesizer, expecting an IT-audit-specific number and seeing the
    # same total as the unfiltered baseline call in the same turn,
    # concluded there were "0 IT Audit Reports" instead of realizing the
    # filter never actually applied.
    if dropped_filters:
        result["requested_filters"] = requested_filters
        result["filters_dropped"] = dropped_filters
        result["filters_dropped_note"] = (
            "The following requested filter value(s) do not match any real value in the "
            "database and were dropped -- the count below is UNFILTERED for those field(s), "
            "not zero for them: " + ", ".join(f"{k}={v!r}" for k, v in dropped_filters.items())
        )
    return result


_get_document_count_strict = get_document_count


@functools.wraps(_get_document_count_strict)
def get_document_count(norm_filters: dict | None = None, corpus: str = "ragcore") -> dict[str, Any]:
    result = _get_document_count_strict(norm_filters=norm_filters, corpus=corpus)
    _with_canonical_countries(result)
    _with_registry_years(result)
    return _with_zero_result_alternatives(result, corpus)


def _with_registry_years(result: dict) -> None:
    """Each counted document's publication year as the registry records it (it holds years the corpus tables lack),
    the per-year breakdown rebuilt from those years, and their average -- computed here, so an answer never has to
    average years itself. Documents with no year are counted, never guessed. Left as the corpus reported them if the
    registry can't be read."""
    docs = result.get("documents") or []
    if not docs:
        return
    try:
        from ragcore.db import registry
        years = registry.publication_years([d.get("doc_id") for d in docs])
    except Exception:
        logger.exception("registry year lookup failed -- keeping the corpus's own publication years")
        turn_ledger.degrade("registry_years", "the registry could not be read for publication years",
                            "publication years come from the corpus's own records and may differ from the registry")
        return
    for d in docs:
        if years.get(str(d.get("doc_id"))):
            d["publication_year"] = years[str(d.get("doc_id"))]
    known = [int(d["publication_year"]) for d in docs if str(d.get("publication_year") or "").isdigit()]
    by_year: dict[str, int] = {}
    for y in known:
        by_year[str(y)] = by_year.get(str(y), 0) + 1
    result["documents_by_year"] = dict(sorted(by_year.items()))
    result["documents_without_year"] = len(docs) - len(known)
    if known:
        result["average_publication_year"] = round(sum(known) / len(known), 1)


def _with_canonical_countries(result: dict) -> None:
    """Countries reported in the registry's spelling for exactly the documents counted (registry.canonical_countries)
    -- confirmed live 2026-10-30: per-corpus spellings counted the UK twice and "Global" as a country. Left as the
    corpus reported them if the registry can't be read."""
    if not isinstance(result, dict) or not result.get("document_ids"):
        return
    try:
        from ragcore.db import registry
        countries = registry.canonical_countries(result["document_ids"])
    except Exception:
        logger.exception("canonical country lookup failed -- keeping the corpus's own country spellings")
        turn_ledger.degrade("registry_countries", "the registry could not be read for country names",
                            "country names come from the corpus's own spellings, so one country may be counted under two names")
        return
    result["unique_countries"] = countries
    result["unique_country_count"] = len(countries)


def _with_zero_result_alternatives(result: dict, corpus: str) -> dict:
    """When a count with two or more filters matches NO documents, say what removing each filter on its own
    would match. A flat zero for the whole combination is true but not the answer -- it can mean the filters
    together are simply too narrow (or that one of them came from earlier in the conversation and was never
    a requirement). Counts with fewer than two filters are left alone: there is nothing to relax."""
    applied = {k: v for k, v in (result.get("filters_applied") or {}).items() if v not in (None, "", [], {})}
    if result.get("unique_document_count") or len(applied) < 2:
        return result
    alternatives = []
    for key, value in applied.items():
        subset = {k: v for k, v in applied.items() if k != key}
        try:
            alt = _get_document_count_strict(norm_filters=subset, corpus=corpus)
        except Exception:
            logger.warning("zero-result alternative (without %s) failed", key, exc_info=True)
            continue
        if alt.get("unique_document_count"):
            alternatives.append({
                "without_filter": {key: value}, "filters_applied": subset,
                "unique_document_count": alt["unique_document_count"], "documents": (alt.get("documents") or [])[:60],
            })
    if alternatives:
        result["zero_result_alternatives"] = alternatives
        result["zero_result_note"] = (
            "No document matches ALL of the filters together. 'zero_result_alternatives' lists what matches when each "
            "one filter is removed on its own. The zero is true only for the exact combination; it does not mean nothing "
            "relevant exists."
        )
    return result


def get_document_count_by_group(dimension: str, norm_filters: dict | None = None, corpus: str = "ragcore") -> dict[str, Any]:
    """
    ONE call answering "how many documents per value of X" for whichever
    corpus `corpus` names -- e.g. dimension="pronouncement_family" for
    corpus="standards" answers "GUID vs ISSAI vs STANDARDS-P counts" in one
    call instead of one get_document_count call per value.

    Use this INSTEAD of calling get_document_count once per value whenever
    the query asks for a count broken down by / compared across multiple
    real values of the SAME field -- confirmed live as a real, repeated
    bug otherwise: an N-way comparison count needed N separate
    get_document_count calls (and sometimes more, when the executor
    guessed a wrong filter key along the way and had to retry), each
    resending the full accumulated tool-call history, directly inflating
    that turn's token cost by a factor of N for no reason -- the DB can
    answer "count per value" in a single grouped query just as easily as
    it answers one value at a time.

    Returns {"corpus": str, "dimension": str, "groups": [{"value": str,
    "unique_document_count": int}], "filters_applied": dict}. filters_
    applied narrows the pool BEFORE grouping (e.g. restrict to one
    country's documents, then break down by audit_type within it) --
    leave it empty for an unscoped "every value in the whole corpus"
    breakdown.
    """
    norm_filters, dropped_filters = _validate_count_filters(corpus, norm_filters)
    if corpus == "standards":
        from ragcore.db.standards_db_client import get_standards_document_count_by_group as _db_fn
    elif corpus == "envaudit":
        from ragcore.db.envaudit_db_client import get_envaudit_document_count_by_group as _db_fn
    elif corpus == "ragcore_manuals":
        from ragcore.db.ragcore_manuals_db_client import get_ragcore_manuals_document_count_by_group as _db_fn
    else:
        from ragcore.db.ragcore_db_client import get_document_count_by_group as _db_fn
    raw = _db_fn(dimension=dimension, norm_filters=norm_filters)
    result = {
        "corpus": corpus,
        "dimension": raw.get("dimension", dimension),
        "groups": raw.get("groups", []),
        "filters_applied": raw.get("filters_applied", {}),
    }
    # Same dropped-filter transparency as get_document_count -- see that
    # function's own comment for the real bug this prevents (a silently
    # unfiltered result read as if it were a real zero/narrower count).
    if dropped_filters:
        result["filters_dropped"] = dropped_filters
        result["filters_dropped_note"] = (
            "The following requested filter value(s) do not match any real value in the "
            "database and were dropped -- the breakdown below is UNFILTERED for those "
            "field(s): " + ", ".join(f"{k}={v!r}" for k, v in dropped_filters.items())
        )
    logger.debug("get_document_count_by_group(corpus=%s, dimension=%s) → %d group(s)", corpus, dimension, len(result["groups"]))
    return result


def get_full_document(doc_id: str, corpus: str = "ragcore") -> dict[str, Any]:
    """
    Every chunk of ONE document, in true reading order (page, then
    paragraph sequence within page) -- NOT a search: no query_text, no
    relevance ranking, no risk of a real paragraph getting cut just
    because it scored low against a topic phrase. Use this instead of
    search_chunks/search_all_corpora_chunks/search_standards_chunks/
    search_envaudit_chunks whenever the user asks for a document's actual
    content sequentially, completely, or verbatim ("list all paragraphs",
    "give me the full text", "show me the entire document") -- never for
    what a document SAYS ABOUT a topic, which still needs a real search.

    Confirmed live as a real, concrete gap this closes: a "list all
    paragraphs verbatim" request for GUID 5100 was answered via an
    ordinary similarity search, which correctly found most paragraphs but
    silently dropped 1.3 and 1.4 -- both real, correctly-extracted chunks
    that just scored lower against the generic "list everything" query
    text than the more keyword-distinctive paragraphs around them. A
    similarity search ranks by relevance; it was never going to reliably
    return "all of them" just because it was asked to.

    corpus: 'ragcore' (default), 'standards', 'envaudit', 'ragcore_manuals', or 'live' (an uploaded
    document -- caller must use get_full_live_document instead, since a
    live doc_id also needs the requesting user_id; not yet supported for a
    working-group corpus here). No cap on chunk count -- see the
    db-client-level get_document_chunks's own docstring for why a prior
    max_chunks=150 ceiling was removed (it never actually fired for any
    document seen so far, and an artificial ceiling on "give me
    everything" defeats the entire point of this tool over an ordinary
    ranked search). The separate, real truncation this bug's own
    investigation found was one turn downstream -- in the synthesizer's
    own output-token budget, not here.

    """
    if corpus == "standards":
        from ragcore.db.standards_db_client import get_standards_document_chunks as _db_get
    elif corpus == "envaudit":
        from ragcore.db.envaudit_db_client import get_envaudit_document_chunks as _db_get
    elif corpus == "ragcore_manuals":
        from ragcore.db.ragcore_manuals_db_client import get_ragcore_manuals_document_chunks as _db_get
    else:
        from ragcore.db.ragcore_db_client import get_document_chunks as _db_get
    result = _db_get(doc_id)
    # A doc_id that doesn't exist returns a "success" result with zero
    # chunks rather than raising -- confirmed live as a real, repeated
    # failure: the model passed the document's own human-readable doc_title
    # ("STANDARDS-P-10-Mexico-Declaration-on-SAI-Independence") instead of its
    # real doc_id ("STANDARDSP10"), which it had already seen correctly on an
    # earlier search hit in the SAME turn -- get_full_document silently
    # "succeeded" with total_chunks=0 both times it tried, giving no signal
    # the id itself was wrong (as opposed to this being a genuinely empty
    # real document), so it never re-tried with the id it already had. Same
    # failure shape as the chunk_id router's own history (see
    # _fetch_chunk_content_routed's docstring above) -- raise a clear,
    # catchable error instead so the executor can self-correct in the same
    # turn rather than quietly treating "not found" as "this document has
    # no content".
    if not (result or {}).get("total_chunks"):
        # _resolve_doc_id_corpus/_ChunkNotFoundError are defined further
        # down this same module -- fine to reference here since Python
        # resolves names in a function body at call time, not definition
        # time, and this only ever runs after the whole module has loaded.
        if _resolve_doc_id_corpus(doc_id) is None:
            raise _ChunkNotFoundError(
                f"doc_id {doc_id!r} doesn't match any known document in the {corpus} corpus -- "
                f"this looks like a document title/name rather than its real doc_id. Use the doc_id "
                f"field exactly as it appeared on a real search hit for this document, not its title."
            )
    return result


def _heading_paths(doc_id: str, corpus: str) -> dict[str, str]:
    """chunk_id -> heading path for every passage of one document, from that corpus's own table."""
    from ragcore.retrieval import unified_search
    spec = unified_search._all_corpora().get(corpus)
    if spec is None:
        raise ValueError(f"corpus {corpus!r} has no section headings to list")
    rows = spec["query"](f"SELECT c.chunk_id::text AS cid, c.heading_path AS hp FROM {spec['table']} c WHERE c.doc_id::text = %s", [doc_id])
    return {r["cid"]: (r["hp"] or "").strip() for r in rows}


# ═══════════════════════════════════════════════════════════════════════════
# Search execution
# ═══════════════════════════════════════════════════════════════════════════

def _truncate(text: str | None, max_chars: int | None) -> str | None:
    """
    Keeps both the head AND tail of the text, not just the head. Confirmed
    live as a real bug: a chunk's intro/background ran ~7000 characters
    before its actual specific finding -- head-only truncation at 1500
    chars silently cut the answer the query was asking about before it ever
    reached the synthesizer, which then correctly (from what little it saw)
    reported it couldn't find a specific answer. Splitting the budget
    between head and tail means the end of a chunk -- often where a
    conclusion or specific finding actually lives, as in that case -- always
    survives truncation alongside the opening context.
    """
    if not text or not max_chars or len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return f"{text[:half]} …[{omitted} chars omitted]… {text[-half:]}"


def _cap_hit_sizes(hits: list[dict]) -> list[dict]:
    """
    Caps each hit's content/asset text to config.MAX_EVIDENCE_CHARS before it
    ever reaches the LLM -- this is what actually controls token spend,
    unlike truncating only at final-print time. A real run without this cap
    sent 10 full chunks (each a whole document section, easily 500-2000+
    words) plus their attached assets on every subsequent tool-calling
    iteration, since the tool RESULT is what gets resent each turn in a
    stateless multi-turn loop -- confirmed as the actual token leak, not the
    multi-turn resend pattern itself (which is unavoidable).

    Only meaningful in "full_content" retrieval mode -- in "key_summary" mode
    hit["content"] is already the short key_audit_chunks.key_summary (or, for
    any chunk not yet summarized, falls back to raw content, which still
    benefits from this same cap as a safety net).
    """
    cap = config.MAX_EVIDENCE_CHARS
    if not cap:
        return hits
    for h in hits:
        if "content" in h:
            h["content"] = _truncate(h["content"], cap)
        for a in h.get("assets") or []:
            a["narration"] = _truncate(a.get("narration"), cap)
            a["table_markdown"] = _truncate(a.get("table_markdown"), cap)
    return hits


def downgrade_low_rank_hits_to_key_summary(hits: list[dict], top_n: int, ragcore_only: bool = True) -> int:
    """
    "full_content" mode's own cost control: only the top `top_n` hits (by
    score) keep their real, raw content -- every hit ranked below that gets
    downgraded to its key_summary (the same real, accurate text key_summary
    mode already relies on for everything) instead of raw content, rather
    than every hit a search returns paying full-text token cost regardless
    of rank. Mutates `hits` in place; returns how many were downgraded.

    Shared by search_chunks/search_all_corpora_chunks (applied to what THIS
    call returns, so it also shrinks what the calling agent accumulates in
    its own growing conversation across iterations -- not just what
    eventually reaches the synthesizer) and ragcore_pipeline's own final pass
    (applied once more across a whole turn's merged evidence from every
    call, since two calls in one turn each keeping their own top_n would
    let more than top_n full-text hits through in total).

    RAGCORE-only by default (ragcore_only=True): key_audit_chunks is the one
    summary table that's actually populated (ENVAUDIT's own equivalent exists
    but is still empty, STANDARDS has none at all -- see envaudit_db_client.py's
    module docstring) -- a hit whose _corpus/source_corpus isn't "ragcore"
    keeps its full content untouched rather than being downgraded to a
    summary that doesn't exist. Never touches a hit already flagged
    _diverted_to_full_text=True -- that was a deliberate, already-paid-for
    decision (the executor explicitly fetched it), not something to undo.

    A hit whose own chunk.language is set and not English (flagged
    2026-10-09, see project_nonenglish_chunks_key_summary_design memory --
    Dutch/Albanian/Latvian chunks in audit_chunks_v2, Czech CZE_02 chunks in
    ENVAUDIT_audit_chunks_v2) is always downgraded regardless of rank: raw
    content there is foreign-language text an English-speaking reader
    can't use, so it never belongs in the top_n kept in full -- only the
    key_summary (which key_summary generation now translates for these) is
    ever useful to show.
    """
    def _is_ragcore(h: dict) -> bool:
        return not ragcore_only or h.get("_corpus") == "ragcore" or h.get("source_corpus") == "ragcore"

    def _non_english(h: dict) -> bool:
        lang = h.get("language")
        return bool(lang) and lang != "English"

    eligible = [h for h in hits if _is_ragcore(h) and not h.get("_diverted_to_full_text")]
    always = [h for h in eligible if _non_english(h)]
    ranked = sorted(
        (h for h in eligible if not _non_english(h)),
        key=lambda h: h.get("score") or 0, reverse=True,
    )
    tail = always + ranked[top_n:]
    if not tail:
        return 0

    def _hit_corpus(h: dict) -> str:
        return h.get("_corpus") or h.get("source_corpus") or "ragcore"

    summaries: dict = {}
    by_corpus: dict[str, list] = {}
    for h in tail:
        by_corpus.setdefault(_hit_corpus(h), []).append((h.get("doc_id"), h.get("chunk_id")))
    if by_corpus.get("ragcore"):
        from ragcore.db.ragcore_db_client import get_key_summaries as _ragcore_get_key_summaries
        summaries.update(_ragcore_get_key_summaries(by_corpus["ragcore"]))
    if by_corpus.get("envaudit"):
        from ragcore.db.envaudit_db_client import get_key_summaries as _envaudit_get_key_summaries
        summaries.update(_envaudit_get_key_summaries(by_corpus["envaudit"]))

    downgraded = 0
    for h in tail:
        summary = summaries.get((h.get("doc_id"), h.get("chunk_id")))
        if summary:
            h["content"] = summary
            h["_summarized_for_cost"] = True
            downgraded += 1
    return downgraded


def _drop_publication_year_if_zero_hits(hits: list, norm_filters: dict | None, retry_fn, tool_name: str) -> list:
    """
    publication_year is extracted from ANY 4-digit year mentioned in the
    query text (see ragcore_filter_normalizer._parse_year -- plain regex, no
    semantic judgment) and enforced as a hard SQL equality filter
    (ragcore_db_client._build_ragcore_where). But a year mentioned in a query
    is often the year the underlying data/audit covers, not the report's
    own publication_year -- e.g. "expenditure in 2009" can live in a report
    published in 2011. When that mismatch happens the filter silently
    excludes the one document that actually answers the query and the
    caller gets back zero hits with no way to tell the filter, not a real
    lack of evidence, was the cause.

    Only publication_year gets this treatment -- it's the one norm_filters
    field with no LLM/DB-backed matching behind it (country/sai_name/
    doc_type/audit_type all go through match_document_metadata_filters_llm
    first), so it's the one field safe to auto-relax without second-
    guessing a judgment call the LLM actually made carefully.
    """
    if hits or not norm_filters or norm_filters.get("publication_year") is None:
        return hits
    relaxed_filters = {k: v for k, v in norm_filters.items() if k != "publication_year"}
    logger.info(
        "%s: 0 hits with publication_year=%s filter -- retrying once without it",
        tool_name, norm_filters["publication_year"],
    )
    return retry_fn(relaxed_filters)


def search_chunks(
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    mode: str | None = None,
    _apply_cost_downgrade: bool = True,
    _query_vector: list[float] | None = None,
) -> list[dict]:
    """
    Vector-search RAGCORE audit-report chunks for the given query, honoring any
    normalized metadata filters. Embeds query_text via llm_client.get_embedding
    (bge-m3) then delegates to ragcore_db_client.search_chunks. Every hit with
    has_table=true or has_figure=true already carries its real table/figure
    content under hit["assets"] -- no separate tool call needed to see it.

    Retrieval mode (see config.RAGCORE_RETRIEVAL_MODE for the full explanation;
    pass mode= to override the configured default for one call):
      - "key_summary" (default): hit["content"] is the detailed, pre-computed
        key-summary for that chunk, not the full text -- read it to judge
        relevance, then call get_chunk_content(doc_id, chunk_id) for the
        chunk(s) you actually need before answering. hit["has_key_summary"]
        tells you whether that's a real summary (True) or raw content used
        as a fallback because that chunk hasn't been summarized yet (False).
      - "full_content": hit["content"] is the raw chunk text directly
        (capped to config.MAX_EVIDENCE_CHARS -- see _cap_hit_sizes).

    If the initial search comes back empty AND norm_filters pinned a
    publication_year, retries once with that one filter dropped -- see
    _drop_publication_year_if_zero_hits.
    """
    from ragcore.db.ragcore_db_client import search_chunks as _db_search_chunks
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    resolved_mode = mode or config.RAGCORE_RETRIEVAL_MODE
    hits = _db_search_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=norm_filters, top_k=k, mode=resolved_mode)
    hits = _drop_publication_year_if_zero_hits(
        hits, norm_filters,
        lambda relaxed: _db_search_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=relaxed, top_k=k, mode=resolved_mode),
        "search_chunks",
    )
    if resolved_mode == "full_content":
        hits = _cap_hit_sizes(hits)
        # All hits here are RAGCORE by construction (this tool is RAGCORE-only)
        # -- ragcore_only=False skips the per-hit corpus check accordingly.
        # See downgrade_low_rank_hits_to_key_summary's own docstring for why
        # this happens here too, not just once in the pipeline's final pass:
        # it also shrinks what the calling agent itself accumulates across
        # its own iterations, not just what reaches the synthesizer.
        #
        # _apply_cost_downgrade=False when this is a sub-search called from
        # search_all_corpora_chunks's fan-out (see that function's own
        # _run_corpus): its score at this point is only this ONE corpus's
        # own provisional RRF ranking, not the final cross-corpus score --
        # search_all_corpora_chunks re-fuses the whole pooled set afterward,
        # so which hits are "low rank" isn't known yet here.
        # search_all_corpora_chunks applies this same downgrade itself,
        # once, after its own fusion finishes and every score is final.
        if _apply_cost_downgrade:
            downgrade_low_rank_hits_to_key_summary(hits, config.RAGCORE_FULL_CONTENT_TOP_N, ragcore_only=False)
    logger.debug("search_chunks → %d hits (mode=%s)", len(hits), resolved_mode)
    return hits


def list_matching_entities(
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
) -> list[dict]:
    """
    Discover which values of a dimension (country, sai_name, doc_type,
    audit_type, publication_year, or any other real filterable field) have
    genuinely relevant content for this query -- grouped by that dimension's
    OWN best match, not a single corpus-wide top-k that can silently starve
    whole groups out (see ragcore_db_client.list_matching_entities's docstring
    for a real confirmed example). Call this FIRST for a "breakdown by X"
    query, then run search_chunks once per returned value (added into
    norm_filters) -- never one merged search across all of them.

    Each returned entry carries suggested_top_k -- USE THIS as the top_k
    argument for that value's search_chunks call, don't fall back to
    search_chunks' own default. Without it, N discovered values each
    defaulting to the full top_k independently makes total evidence scale
    as N*top_k with nothing capping it. suggested_top_k instead divides one
    fixed overall evidence budget (config.TOP_K -- the same number that
    already represents "enough evidence for one focused answer") across
    however many values were actually discovered, so total evidence volume
    stays roughly constant regardless of how many values a breakdown has,
    with a floor so no single value gets starved down to nothing.
    """
    from ragcore.db.ragcore_db_client import list_matching_entities as _db_list_matching_entities
    rows = _db_list_matching_entities(query_text=query_text, dimension=dimension, norm_filters=norm_filters)
    if rows:
        # Floor of 3 so a value never gets so little evidence its own
        # section is unusable; the divide keeps the OVERALL total bounded
        # regardless of how many values list_matching_entities discovered.
        per_value_k = max(3, config.TOP_K // len(rows))
        for r in rows:
            r["suggested_top_k"] = per_value_k
    logger.debug(
        "list_matching_entities(dimension=%s) → %d value(s), suggested_top_k=%s",
        dimension, len(rows), rows[0]["suggested_top_k"] if rows else None,
    )
    return rows


def search_chunks_by_group(
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
) -> dict:
    """
    ONE-SHOT breakdown retrieval: for a "by X" query, discovers which values
    of X have genuinely relevant content AND fetches each one's own top
    chunks, together, in this single call -- no list_matching_entities +
    per-value search_chunks looping needed. Each group only gets dropped for
    genuinely having nothing relevant, never for losing a ranking contest
    against other groups, and total evidence stays bounded regardless of how
    many groups exist (one fixed budget divided across them, not one full
    budget per group). Returns {"groups": [{"<dimension>": value, "score":
    float, "hit_count": int, "hits": [...]}]} -- each group's hits already
    shaped like search_chunks' own hits, assets included.
    """
    from ragcore.db.ragcore_db_client import search_chunks_by_group as _db_search_chunks_by_group
    result = _db_search_chunks_by_group(query_text=query_text, dimension=dimension, norm_filters=norm_filters)
    logger.debug(
        "search_chunks_by_group(dimension=%s) → %d group(s)", dimension, len(result.get("groups", []))
    )
    return result


def intersect_search_results(
    query_text_a: str,
    query_text_b: str,
    join_field: str = "country",
    corpus_a: str = "ragcore",
    corpus_b: str = "ragcore",
    norm_filters_a: dict | None = None,
    norm_filters_b: dict | None = None,
    top_k: int | None = None,
) -> dict:
    """
    Answers "does X satisfy condition A AND condition B" when X itself
    isn't named in the query -- an ENTITY-DISCOVERY-THEN-COMPARE shape,
    e.g. "which country has audited BOTH an e-procurement system AND a
    public-transport agency" or "which SAI has published both a
    cybersecurity report AND a waste-management report". Runs TWO
    independent retrievals (query_text_a/corpus_a/norm_filters_a and
    query_text_b/corpus_b/norm_filters_b -- corpus_a/corpus_b can be the
    same corpus or different ones, e.g. "ragcore" + "envaudit"), then intersects
    the two hit sets by join_field (a real field every hit already
    carries -- "country", "doc_id", or "sai_name"/"SAI_name"). Only
    join_field values that appear in BOTH result sets come back.

    Use this instead of running two ordinary, unrelated searches and
    merging everything by relevance score -- that approach has no way to
    actually verify the two conditions land on the SAME entity, so it just
    returns whichever individual hit scored highest overall, which is
    often not the entity the query is really asking about. Confirmed live
    as a real, reproducible failure: "which country has published both a
    RAGCORE performance audit report about cybersecurity and a ENVAUDIT
    environmental audit report about waste management" was answered with
    two separate, unjoined search_all_corpora_chunks calls -- the
    highest-scoring individual hit (a different country's cybersecurity
    report) won, even though the real answer (a country with BOTH) was
    sitting in the corpus and never checked.

    join_field="country" is a same-string comparison -- it will NOT match
    across a real naming discrepancy between corpora, e.g. RAGCORE's "UK"
    vs ENVAUDIT's "United Kingdom" (a known, unresolved corpus inconsistency).
    Prefer join_field="doc_id" only when both searches are scoped to the
    SAME corpus and you're checking whether one document satisfies two
    conditions, not whether one entity does across two documents.

    Returns {"join_field": str, "matches": [{"<join_field value>": ...,
    "hits_a": [...], "hits_b": [...]}], "corpus_a": str, "corpus_b": str,
    "hit_count_a": int, "hit_count_b": int} -- "matches" is empty when no
    entity satisfies both conditions (a real, legitimate answer -- report
    it as "no match found", never invent one).
    """
    k = top_k if top_k is not None else config.TOP_K

    def _search(corpus: str, query_text: str, norm_filters: dict | None) -> list[dict]:
        if corpus == "standards":
            return search_standards_chunks(query_text=query_text, norm_filters=norm_filters, top_k=k)
        if corpus == "envaudit":
            return search_envaudit_chunks(query_text=query_text, norm_filters=norm_filters, top_k=k)
        return search_chunks(query_text=query_text, norm_filters=norm_filters, top_k=k)

    hits_a = _search(corpus_a, query_text_a, norm_filters_a)
    hits_b = _search(corpus_b, query_text_b, norm_filters_b)

    def _join_value(hit: dict) -> str | None:
        # "sai_name" is stored under the "SAI_name" key on every hit dict
        # (see _HIT_SELECT_COLUMNS's "AS \"SAI_name\"" alias) -- accept
        # either spelling so a caller doesn't have to know that quirk.
        key = "SAI_name" if join_field.lower() == "sai_name" else join_field
        value = hit.get(key)
        return value.strip().lower() if isinstance(value, str) and value.strip() else None

    def _group(hits: list[dict]) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for h in hits:
            v = _join_value(h)
            if v:
                grouped.setdefault(v, []).append(h)
        return grouped

    def _intersect(ha: list[dict], hb: list[dict]) -> list[dict]:
        ga, gb = _group(ha), _group(hb)
        result = []
        for v in sorted(set(ga) & set(gb)):
            side_a, side_b = ga[v], gb[v]
            key_field = "SAI_name" if join_field.lower() == "sai_name" else join_field
            display_value = side_a[0].get(key_field) or side_b[0].get(key_field)
            result.append({join_field: display_value, "hits_a": side_a[:5], "hits_b": side_b[:5]})
        return result

    matches = _intersect(hits_a, hits_b)

    # A narrow topical norm_filter (e.g. a "domain" tag) can exclude the
    # real match even when the query_text alone would have found it --
    # confirmed live as a real bug: a ENVAUDIT search filtered to
    # domain="Waste Management" came back with zero hits for a country
    # whose actual waste-management report exists in the corpus but isn't
    # tagged with that exact domain value, so the intersection missed a
    # real match. Retry ONCE with both sides' norm_filters dropped
    # entirely (relying on query_text alone) rather than
    # trusting the executor to notice an empty result and retry itself --
    # this project has repeatedly found that a prompt-only "please retry"
    # instruction doesn't reliably fire, so the retry is deterministic
    # here instead, same reasoning as search_chunks's own
    # _drop_publication_year_if_zero_hits precedent.
    retried = False
    if not matches and (norm_filters_a or norm_filters_b):
        retried = True
        hits_a_retry = _search(corpus_a, query_text_a, None) if norm_filters_a else hits_a
        hits_b_retry = _search(corpus_b, query_text_b, None) if norm_filters_b else hits_b
        matches = _intersect(hits_a_retry, hits_b_retry)
        if matches:
            hits_a, hits_b = hits_a_retry, hits_b_retry

    logger.debug(
        "intersect_search_results(join_field=%s, corpus_a=%s, corpus_b=%s) → "
        "%d hits_a, %d hits_b, %d shared %s value(s)%s",
        join_field, corpus_a, corpus_b, len(hits_a), len(hits_b), len(matches), join_field,
        " (after filter-dropped retry)" if retried else "",
    )
    return {
        "join_field": join_field,
        "matches": matches,
        "corpus_a": corpus_a,
        "corpus_b": corpus_b,
        "hit_count_a": len(hits_a),
        "hit_count_b": len(hits_b),
        "retried_without_filters": retried,
    }


def _get_chunk_content_ragcore(doc_id: str, chunk_id) -> dict | None:
    from ragcore.db.ragcore_db_client import get_chunk_content as _db_get_chunk_content
    row = _db_get_chunk_content(doc_id=doc_id, chunk_id=chunk_id)
    logger.debug("get_chunk_content(%s, %s) → %s", doc_id, chunk_id, "found" if row else "not found")
    return row


# ═══════════════════════════════════════════════════════════════════════════
# Unified chunk-content router -- ONE tool for "fetch this chunk's full
# text", auto-routing by doc_id, replacing 4 separately-named near-
# identical tools (get_chunk_content/get_standards_chunk_content/
# get_envaudit_chunk_content, plus working groups' get_group_chunk_content
# which was never even wired in as an executor tool at all).
#
# Confirmed live as a real, repeated, expensive bug this fixes: a real
# "difference between GUID 5100 and GUID 5200" query called the RAGCORE-only
# get_chunk_content on an STANDARDS doc_id -- first with a string chunk_id
# ("GUID5100-1"), which raised a real Postgres type error
# (audit_chunks.chunk_id is `integer`), then retried with an int chunk_id
# (1), which didn't error but silently returned None (GUID5100 genuinely
# isn't in audit_chunks at all) -- recorded as "success": true, "result":
# null, giving the executor no signal anything was wrong. It then called
# that same wrong (tool, doc_id, chunk_id) combination FIVE MORE times in
# the same turn. None of the 4 old tools' descriptions said which corpus
# they applied to ("Fetch the full, untruncated content of one specific
# chunk by doc_id and chunk_id" -- nothing RAGCORE-specific in the text),
# so the model had no way to know it picked wrong. Since doc_ids never
# collide across any corpus (confirmed repeatedly across this whole
# project), routing can be fully automatic from doc_id alone -- no
# corpus= argument needed, unlike get_document_count's own three-tools-
# merged-into-one precedent (which still takes an explicit corpus= since
# a count question can genuinely be unscoped).
# ═══════════════════════════════════════════════════════════════════════════

_DOC_ID_CORPUS_INDEX: dict[str, str] | None = None
_DOC_ID_CORPUS_INDEX_AT: float = 0.0
_DOC_ID_CORPUS_INDEX_REFRESH_SECONDS = 600
_doc_id_corpus_lock = threading.Lock()


def _build_doc_id_corpus_index() -> dict[str, str]:
    import time as _time
    from ragcore.db import ragcore_db_client
    from ragcore.db import standards_db_client
    from ragcore.db import envaudit_db_client
    from ragcore.db import ragcore_manuals_db_client
    from ragcore.db.working_groups_db_client import discover_group_tables, _query as _wg_query

    index: dict[str, str] = {}
    for r in ragcore_db_client._query("SELECT doc_id FROM document_metadata"):
        index[r["doc_id"]] = "ragcore"
    for r in standards_db_client._query("SELECT doc_id FROM standards_doc_metadata"):
        index[r["doc_id"]] = "standards"
    for r in envaudit_db_client._query('SELECT doc_id FROM "ENVAUDIT_document_metadata"'):
        index[r["doc_id"]] = "envaudit"
    for r in ragcore_manuals_db_client._query('SELECT DISTINCT doc_id FROM "RAGCORE_manuals"'):
        index[r["doc_id"]] = "ragcore_manuals"
    for group, chunk_table in discover_group_tables().items():
        prefix = chunk_table[: -len("_chunks")]
        try:
            rows = _wg_query(f'SELECT doc_id FROM "{prefix}_doc_metadata"')
        except Exception:
            logger.warning("_build_doc_id_corpus_index: no %s_doc_metadata table for group %s -- skipping", prefix, group)
            continue
        for r in rows:
            index[r["doc_id"]] = group
    logger.info("_build_doc_id_corpus_index: %d doc_ids indexed across ragcore/standards/envaudit/%d working groups",
                len(index), len(discover_group_tables()))
    return index


def _resolve_doc_id_corpus(doc_id: str) -> str | None:
    """doc_id -> "ragcore" | "standards" | "envaudit" | <working-group code>, or
    None if genuinely unknown. Cached, periodically refreshed -- same
    lazy-build + _REFRESH_SECONDS pattern as ragcore_doc_resolver.py/
    standards_doc_resolver.py/envaudit_doc_resolver.py/working_groups_doc_
    resolver.py this session, so a newly-ingested document becomes
    resolvable within the same window without a restart."""
    import time as _time
    global _DOC_ID_CORPUS_INDEX, _DOC_ID_CORPUS_INDEX_AT
    if _DOC_ID_CORPUS_INDEX is None or (_time.monotonic() - _DOC_ID_CORPUS_INDEX_AT) > _DOC_ID_CORPUS_INDEX_REFRESH_SECONDS:
        with _doc_id_corpus_lock:
            if _DOC_ID_CORPUS_INDEX is None or (_time.monotonic() - _DOC_ID_CORPUS_INDEX_AT) > _DOC_ID_CORPUS_INDEX_REFRESH_SECONDS:
                try:
                    _DOC_ID_CORPUS_INDEX = _build_doc_id_corpus_index()
                except Exception:
                    logger.exception("_resolve_doc_id_corpus: failed to build index")
                    if _DOC_ID_CORPUS_INDEX is None:
                        _DOC_ID_CORPUS_INDEX = {}
                _DOC_ID_CORPUS_INDEX_AT = _time.monotonic()
    return _DOC_ID_CORPUS_INDEX.get(doc_id)


def _normalize_chunk_id(corpus: str, doc_id: str, chunk_id) -> Any:
    """The model sometimes passes the compound chunk_id it saw in a search
    hit (e.g. "GUID5100-1") even for RAGCORE (where audit_chunks.chunk_id is
    a plain `integer` column) -- and, less often, a bare number for a
    non-RAGCORE corpus (where chunk_id is really "<doc_id>-<n>" text).
    Normalizes to whatever the target table actually expects instead of
    letting either mismatch reach the DB as a type error or a silent
    zero-row lookup."""
    s = str(chunk_id)
    if corpus == "ragcore":
        if s.startswith(f"{doc_id}-"):
            s = s[len(doc_id) + 1:]
        try:
            return int(s)
        except ValueError:
            return chunk_id
    else:
        if not s.startswith(f"{doc_id}-"):
            return f"{doc_id}-{s}"
        return s


class _ChunkNotFoundError(Exception):
    pass


def _fetch_chunk_content_routed(doc_id: str, chunk_id) -> dict | None:
    corpus = _resolve_doc_id_corpus(doc_id)
    if corpus is None:
        raise _ChunkNotFoundError(
            f"doc_id {doc_id!r} doesn't match any known document in any corpus (ragcore/standards/envaudit/ragcore_manuals/working groups) -- "
            f"double-check the doc_id, e.g. against a recent search_*_chunks hit."
        )

    norm_chunk_id = _normalize_chunk_id(corpus, doc_id, chunk_id)

    try:
        if corpus == "ragcore":
            row = _get_chunk_content_ragcore(doc_id, norm_chunk_id)
        elif corpus == "standards":
            row = get_standards_chunk_content(doc_id, norm_chunk_id)
        elif corpus == "envaudit":
            row = get_envaudit_chunk_content(doc_id, norm_chunk_id)
        elif corpus == "ragcore_manuals":
            row = get_ragcore_manuals_chunk_content(doc_id, norm_chunk_id)
        else:
            from ragcore.db.working_groups_db_client import get_group_chunk_content
            row = get_group_chunk_content(corpus, doc_id, norm_chunk_id)
    except psycopg2.DataError:
        # chunk_id didn't fit the target column's type (e.g. the caller
        # passed some other identifier -- an asset_id, a doc_id, anything
        # that isn't a real chunk_id) -- confirmed live as a real, repeated
        # failure mode (see this function's own history above): letting the
        # raw DB error reach the executor as an uncaught exception cost it
        # its whole iteration budget retrying variations of the same wrong
        # value. A clean, catchable _ChunkNotFoundError instead lets the
        # executor's own tool-result handling recover in the SAME turn.
        raise _ChunkNotFoundError(
            f"chunk_id {chunk_id!r} isn't a valid chunk_id for doc_id {doc_id!r} in the {corpus} corpus -- "
            f"use the chunk_id field exactly as it appeared on a real search hit for this document, not "
            f"any other identifier (e.g. an asset_id) that might also be present on that hit."
        ) from None

    if row is None:
        raise _ChunkNotFoundError(
            f"No chunk {chunk_id!r} found for doc_id {doc_id!r} in the {corpus} corpus -- "
            f"the doc_id resolved correctly, but that exact chunk_id doesn't exist there. "
            f"Use the chunk_id exactly as it appeared on a real search hit."
        )
    return row


# Per-pipeline-run memoization: the same (doc_id, chunk_id) pair confirmed
# live being re-fetched 5-6+ times in one turn with nothing new learned
# each time -- no de-duplication existed anywhere in the tool-calling loop.
# threading.local() is safe without new dependencies: webapp/server.py
# already runs each request's pipeline call in its own OS thread (see that
# file's own module docstring), so each concurrent request gets its own
# cache automatically. Cleared once per pipeline run by ragcore_pipeline
# (reset_chunk_content_cache), not left to grow across turns/requests.
_chunk_content_cache = threading.local()


def reset_chunk_content_cache() -> None:
    _chunk_content_cache.store = {}


def get_chunk_content(doc_id: str, chunk_id) -> dict | None:
    """
    Fetch the full, untruncated content of one specific chunk by doc_id and
    chunk_id -- the "divert" half of the switch-diversion pattern. Works
    for ANY corpus (RAGCORE, STANDARDS, ENVAUDIT, or any working group) -- doc_id
    alone determines which one automatically, so this is the only "fetch
    full chunk text" tool you need regardless of which corpus a hit came
    from. Call this ONLY after a search tool (in key_summary mode) has
    shown you a chunk whose key_summary indicates it actually answers the
    query; then answer from THIS result's content, not the summary. Also
    includes the chunk's real table/figure content under "assets" if it
    has any. chunk_id can be passed exactly as it appeared on the search
    hit that pointed you here (either a bare number or "<doc_id>-<n>") --
    it's normalized automatically either way.
    """
    store = getattr(_chunk_content_cache, "store", None)
    if store is None:
        store = _chunk_content_cache.store = {}
    key = (str(doc_id), str(chunk_id))
    if key in store:
        return store[key]
    result = _fetch_chunk_content_routed(doc_id, chunk_id)
    store[key] = result
    return result


def get_chunk_assets(doc_id: str, chunk_id: int) -> list[dict]:
    """
    Explicit lookup of the real table/figure content for one chunk (its MinIO
    image/HTML location, reconstructed table_markdown, and reviewed
    narration description). Use when you already have a chunk_id and need
    its table/figure detail directly, without re-running search_chunks --
    search_chunks already auto-attaches this to any hit with has_table or
    has_figure true, so this is mainly for a targeted follow-up lookup.
    """
    from ragcore.db.ragcore_db_client import get_chunk_assets as _db_get_chunk_assets
    rows = _db_get_chunk_assets(doc_id=doc_id, chunk_id=chunk_id)
    cap = config.MAX_EVIDENCE_CHARS
    for r in rows:
        r["narration"] = _truncate(r.get("narration"), cap)
        r["table_markdown"] = _truncate(r.get("table_markdown"), cap)
    return rows


def search_asset_narrations(
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Vector-search table/figure descriptions directly (bypasses needing a
    covering text chunk first). Use for queries specifically about what a
    chart, graph, or table shows -- e.g. "what does the compliance chart
    show for Australia" -- rather than a general content search.

    If the initial search comes back empty AND norm_filters pinned a
    publication_year, retries once with that one filter dropped -- see
    _drop_publication_year_if_zero_hits.
    """
    from ragcore.db.ragcore_db_client import search_asset_narrations as _db_search_asset_narrations
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_asset_narrations(
        query_text=query_text, norm_filters=norm_filters, asset_type=asset_type, top_k=k,
    )
    hits = _drop_publication_year_if_zero_hits(
        hits, norm_filters,
        lambda relaxed: _db_search_asset_narrations(
            query_text=query_text, norm_filters=relaxed, asset_type=asset_type, top_k=k,
        ),
        "search_asset_narrations",
    )
    cap = config.MAX_EVIDENCE_CHARS
    for h in hits:
        h["narration"] = _truncate(h.get("narration"), cap)
        h["table_markdown"] = _truncate(h.get("table_markdown"), cap)
        # asset_id (the table/figure's own internal MinIO-style key, e.g.
        # "doc-bbab0cc27469::table-page061_table_02") is dropped before
        # this reaches the model -- confirmed live as a real, repeated
        # failure: the model picked THIS field instead of chunk_id (a plain
        # int, already in the same row) when calling get_chunk_content,
        # since both sit in the same result with similarly-generic names.
        # That hits audit_chunks.chunk_id (an `integer` column) with a
        # string it can't cast, raising a raw DB error -- and nothing in
        # this tool bag actually needs asset_id back from the model: table/
        # figure content is already auto-attached to any get_chunk_content
        # call on a chunk with has_table/has_figure true (see
        # get_chunk_assets' own docstring), so there is no legitimate call
        # this field would ever be needed for.
        h.pop("asset_id", None)
    logger.debug("search_asset_narrations → %d hits", len(hits))
    return hits


# ═══════════════════════════════════════════════════════════════════════════
# STANDARDS standards corpus (ISSAI/IAASB/STANDARDS-P/GUID pronouncements) --
# same tool-wrapper pattern as the RAGCORE search tools above, delegating to
# standards_db_client.py instead of ragcore_db_client.py. Registered as a
# SEPARATE tool bag (see _STANDARDS_EXECUTOR_TOOLS / build_executor_tool_
# processor's corpora param below) -- a real per-query classify_corpus_llm
# judgment call (ragcore_pipeline.py) decides whether a query needs this bag,
# the RAGCORE bag, or both, rather than always handing the executor every
# tool from both corpora on every turn.
# ═══════════════════════════════════════════════════════════════════════════

def normalize_standards_filters(entities: dict | None = None) -> dict[str, Any]:
    """
    STANDARDS counterpart to normalize_filters -- matches raw entity values
    (document_type, pronouncement_family, issai_number, layer, audit_type,
    doc_id, doc_title, section_level) against the REAL values that exist in
    standards_doc_metadata/standards_chunks, same DB-verified judgment-call
    principle (e.g. turns "IT audit guidance" into the real audit_type
    value "General (cross-cutting)" that GUID-5100 actually carries, or
    "financial audit standard" into document_type "Standards" + audit_type
    "Financial" -- never invents a value that isn't genuinely in the DB).

    pronouncement_family is the real, backfilled top-level split this corpus's own source folders are organized into -- use it
    for "how many documents of a kind" questions. It is a DIFFERENT field from document_type, which holds the finer
    sub-classification inside one family; no single document_type value means a whole family.
    """
    from ragcore.pipeline.ragcore_agents import build_standards_filters_llm  # lazy import -- ragcore_agents imports this module for tool processors  # lazy import -- ragcore_agents imports this module for tool processors
    return build_standards_filters_llm(entities=_unwrap_single_values(entities))


_STANDARDS_PIN_FIELDS = ("doc_id", "doc_title", "issai_number")
_STANDARDS_CATEGORICAL_FIELDS = ("document_type", "pronouncement_family", "framework_scope", "ifpp_category", "layer", "audit_type")


def _drop_categorical_filters_if_pinned_and_zero_hits(hits: list, norm_filters: dict | None, retry_fn, tool_name: str) -> list:
    """
    Generalizes what was originally a narrower, audit_type-only version of
    this fix (kept here as the worked example the general version below is
    derived from -- see git history for the original if needed): a
    pronouncement's own categorical metadata (document_type,
    pronouncement_family, framework_scope, ifpp_category, layer,
    audit_type) describes what KIND of document it generally is, not the
    topic of whatever question the user is asking about it. The
    understander/matcher routinely (and correctly, on its own terms) also
    infers one or more of these from the query's own wording, and
    _build_standards_where ANDs everything together. When the user names one
    specific pronouncement by id/title/number, that ALONE already fully
    pins down exactly which document to search -- any ALSO-inferred
    categorical field is redundant at best, and at worst (as here) silently
    zeroes out the exact document the user asked about, because that
    field's own real value (individually genuine -- it matched some real
    document in the DB, just not THIS one) doesn't happen to match what
    this specific pinned document is tagged with.

    Originally confirmed live for audit_type specifically: "How does ISSAI
    140 apply to ... a performance audit?" -> issai_number="140" (correct)
    AND audit_type="Performance" (also a reasonable-sounding inference) ->
    zero hits, because ISSAI 140 is tagged "General (all types)", not
    "Performance". Confirmed again live (2026-09-28) with a DIFFERENT
    field, proving the bug shape generalizes rather than being specific to
    audit_type: "...under the STANDARDS Code of Ethics" -> doc_title=
    "ISSAI-130-Code-of-Ethics" (correct, pins the exact document) AND
    pronouncement_family="STANDARDS-P" (a real value -- just for a DIFFERENT
    5 documents, not this one, whose real pronouncement_family is "ISSAI")
    -> zero hits, cascading into "I don't have the text of the STANDARDS Code
    of Ethics" despite the pinned document being retrievable on its own.

    Same shape as _drop_publication_year_if_zero_hits above: only retry
    once, only drop the categorical fields (never doc_id/doc_title/
    issai_number themselves, which is what the user actually named), and
    only when one of those pin fields is present -- a categorical-only
    query (no specific document named) should still filter normally.
    """
    if hits or not norm_filters:
        return hits
    if not any(norm_filters.get(f) for f in _STANDARDS_PIN_FIELDS):
        return hits
    dropped = {f: norm_filters[f] for f in _STANDARDS_CATEGORICAL_FIELDS if norm_filters.get(f) is not None}
    if not dropped:
        return hits
    relaxed_filters = {k: v for k, v in norm_filters.items() if k not in dropped}
    logger.info(
        "%s: 0 hits with a pinned document (%s) + categorical filters %s -- retrying once without the categorical filters",
        tool_name, {f: norm_filters[f] for f in _STANDARDS_PIN_FIELDS if norm_filters.get(f)}, dropped,
    )
    return retry_fn(relaxed_filters)


def search_standards_chunks(
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    _query_vector: list[float] | None = None,
) -> list[dict]:
    """
    Vector-search the STANDARDS standards corpus (ISSAI/IAASB/STANDARDS-P/GUID
    pronouncements) for the given query, honoring normalized metadata
    filters (document_type, issai_number, layer, audit_type, doc_id,
    doc_title, section_level). Returns full chunk content directly (these
    are short reference-document sections, not audit-report-length chunks,
    so there's no key-summary/full-content split here). Every hit with
    has_table=true or has_figure=true already carries its real table/figure
    content under hit["assets"].

    After finding a relevant hit, consider calling get_related_pronouncements
    on its doc_id to see what standards it's built on (or what depends on
    it) -- these documents form a real layered dependency graph
    (STANDARDS-P constitutional principles -> general ISSAI principles ->
    per-audit-type ISSAI principles -> detailed ISSAI standards -> GUID
    extra guidance), and that chain can't be reconstructed from similarity
    score alone.
    """
    from ragcore.db.standards_db_client import search_standards_chunks as _db_search_standards_chunks
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_standards_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=norm_filters, top_k=k)
    hits = _drop_categorical_filters_if_pinned_and_zero_hits(
        hits, norm_filters,
        lambda relaxed: _db_search_standards_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=relaxed, top_k=k),
        "search_standards_chunks",
    )
    hits = _cap_hit_sizes(hits)
    logger.debug("search_standards_chunks → %d hits", len(hits))
    return hits


def get_standards_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    """Fetch the full content of one specific STANDARDS chunk by doc_id and
    chunk_id (e.g. after search_standards_chunks or get_related_pronouncements
    points at a specific section you need the exact text of)."""
    from ragcore.db.standards_db_client import get_standards_chunk_content as _db_get_standards_chunk_content
    row = _db_get_standards_chunk_content(doc_id=doc_id, chunk_id=chunk_id)
    logger.debug("get_standards_chunk_content(%s, %s) → %s", doc_id, chunk_id, "found" if row else "not found")
    return row


def search_standards_chunks_by_group(
    query_text: str = "",
    dimension: str = "document_type",
    norm_filters: dict | None = None,
) -> dict:
    """
    One-shot breakdown retrieval for the STANDARDS corpus (e.g. "compare how
    GUID guidance and ISSAI standards each treat X", dimension=
    "document_type"; or "compare Financial vs Performance vs Compliance
    treatment of X", dimension="audit_type") -- same one-to-many,
    never-starve-a-group pattern as RAGCORE's search_chunks_by_group.
    """
    from ragcore.db.standards_db_client import search_standards_chunks_by_group as _db_search_standards_chunks_by_group
    result = _db_search_standards_chunks_by_group(query_text=query_text, dimension=dimension, norm_filters=norm_filters)
    logger.debug(
        "search_standards_chunks_by_group(dimension=%s) → %d group(s)", dimension, len(result.get("groups", []))
    )
    return result


def search_standards_asset_narrations(
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Vector-search table/figure descriptions in the STANDARDS corpus directly
    (e.g. a query about what a specific diagram in a GUID document shows),
    independent of finding a covering text chunk first."""
    from ragcore.db.standards_db_client import search_standards_asset_narrations as _db_search_standards_asset_narrations
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_standards_asset_narrations(
        query_text=query_text, norm_filters=norm_filters, asset_type=asset_type, top_k=k,
    )
    cap = config.MAX_EVIDENCE_CHARS
    for h in hits:
        h["narration"] = _truncate(h.get("narration"), cap)
    logger.debug("search_standards_asset_narrations → %d hits", len(hits))
    return hits


def get_related_pronouncements(
    doc_id: str,
    direction: str = "both",
    max_depth: int = 2,
) -> dict[str, Any]:
    """
    Traverse the real citation graph between STANDARDS pronouncements --
    THE way to answer "what does this document build on" / "what depends
    on this document", genuinely, instead of guessing from similarity
    score. direction="cites": what doc_id points to (climbing toward
    STANDARDS-P, the constitutional layer). direction="cited_by": what points
    to doc_id (what depends on it). "both" (default): both directions.
    Each returned entry carries the related doc's layer/audit_type/
    citation_count and an excerpt of the actual citing text
    (example_context) -- use this to explain a real dependency chain like
    "GUID-5100 builds on ISSAI-3000 (the detailed performance-audit
    standard), which itself builds on ISSAI-300 (performance-audit
    principles) and ISSAI-100 (general principles), which is grounded in
    STANDARDS-P-1 (the Lima Declaration)."
    """
    from ragcore.db.standards_db_client import get_related_pronouncements as _db_get_related_pronouncements
    result = _db_get_related_pronouncements(doc_id=doc_id, direction=direction, max_depth=max_depth)
    logger.debug(
        "get_related_pronouncements(%s, direction=%s) → cites=%d cited_by=%d",
        doc_id, direction, len(result.get("cites", [])), len(result.get("cited_by", [])),
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════
# RAGCORE_manuals corpus (India's CAG own internal procedural audit manuals,
# 6 documents, single SAI/country) -- same tool-wrapper pattern as the
# STANDARDS/ENVAUDIT sections, delegating to ragcore_manuals_db_client.py. No asset
# narrations (none were built for this corpus), no citation graph, no
# key-summary mode switch -- genuinely simpler than the other three.
# ═══════════════════════════════════════════════════════════════════════════

def normalize_ragcore_manuals_filters(entities: dict | None = None) -> dict[str, Any]:
    """
    RAGCORE_manuals counterpart to normalize_filters -- matches raw entity
    values (doc_id, doc_title) against the REAL values that exist in
    "RAGCORE_manuals" (which manual), never invents a value that
    isn't genuinely in the DB. published_on/section_level are plain
    factual parsing, not a DB-matching judgment call.
    """
    from ragcore.pipeline.ragcore_agents import build_ragcore_manuals_filters_llm  # lazy import -- ragcore_agents imports this module for tool processors  # lazy import -- ragcore_agents imports this module for tool processors
    return build_ragcore_manuals_filters_llm(entities=_unwrap_single_values(entities))


def search_ragcore_manuals_chunks(
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    _query_vector: list[float] | None = None,
) -> list[dict]:
    """
    Vector-search CAG's own internal procedural audit manuals (Civil/
    Commercial/Compliance/Finance-Sector/IS Audit manuals, Financial Audit
    of PRIs Guidelines) for the given query, honoring normalized metadata
    filters (doc_id, doc_title, published_on, section_level, has_table,
    has_figure). Returns full chunk content directly -- no key-summary
    split, no attached assets (neither exists for this corpus).
    """
    from ragcore.db.ragcore_manuals_db_client import search_ragcore_manuals_chunks as _db_search_ragcore_manuals_chunks
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_ragcore_manuals_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=norm_filters, top_k=k)
    hits = _cap_hit_sizes(hits)
    logger.debug("search_ragcore_manuals_chunks → %d hits", len(hits))
    return hits


def get_ragcore_manuals_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    """Fetch the full content of one specific RAGCORE_manuals chunk by doc_id and chunk_id."""
    from ragcore.db.ragcore_manuals_db_client import get_ragcore_manuals_chunk_content as _db_get_ragcore_manuals_chunk_content
    row = _db_get_ragcore_manuals_chunk_content(doc_id=doc_id, chunk_id=chunk_id)
    logger.debug("get_ragcore_manuals_chunk_content(%s, %s) → %s", doc_id, chunk_id, "found" if row else "not found")
    return row


def search_ragcore_manuals_chunks_by_group(
    query_text: str = "",
    dimension: str = "doc_title",
    norm_filters: dict | None = None,
) -> dict:
    """One-shot breakdown retrieval across the manuals (for a question such as "compare how
    each manual treats X", dimension="doc_title")."""
    from ragcore.db.ragcore_manuals_db_client import search_ragcore_manuals_chunks_by_group as _db_search_ragcore_manuals_chunks_by_group
    result = _db_search_ragcore_manuals_chunks_by_group(query_text=query_text, dimension=dimension, norm_filters=norm_filters)
    logger.debug(
        "search_ragcore_manuals_chunks_by_group(dimension=%s) → %d group(s)", dimension, len(result.get("groups", []))
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════
# ENVAUDIT corpus (environmental-audit reports, 14 countries, 15 domains) --
# same tool-wrapper pattern as the STANDARDS section above, delegating to
# envaudit_db_client.py. A THIRD corpus-scoped executor tool bag (see
# _ENVAUDIT_EXECUTOR_TOOLS / build_executor_tool_processor's corpora param) --
# classify_corpus_llm picks between ragcore/standards/envaudit (any combination),
# same non-silent-exclusion principle as the two-corpus design already had.
# ═══════════════════════════════════════════════════════════════════════════

def normalize_envaudit_filters(entities: dict | None = None) -> dict[str, Any]:
    """
    ENVAUDIT counterpart to normalize_filters/normalize_standards_filters -- matches
    raw entity values (country, sai_name, doc_type, audit_type, publication_
    year, publication_month, doc_id, doc_title, section_level, domain,
    domain_code) against the REAL values in ENVAUDIT_document_metadata/
    ENVAUDIT_audit_chunks. domain/domain_code are ENVAUDIT-specific (e.g. "Climate
    Change & Emissions", "Air Quality & Pollution Control") -- the one filter
    neither the RAGCORE nor STANDARDS normalizer has a column for.
    """
    from ragcore.pipeline.ragcore_agents import build_envaudit_filters_llm  # lazy import -- ragcore_agents imports this module for tool processors  # lazy import -- ragcore_agents imports this module for tool processors
    return build_envaudit_filters_llm(entities=_unwrap_single_values(entities))


def search_envaudit_chunks(
    query_text: str = "",
    norm_filters: dict | None = None,
    top_k: int | None = None,
    _query_vector: list[float] | None = None,
) -> list[dict]:
    """
    Vector-search the ENVAUDIT environmental-audit corpus for the given query,
    honoring normalized filters
    (country, sai_name, doc_type, audit_type, publication_year, doc_id,
    doc_title, domain, domain_code). Same key_summary/full_content switch-
    diversion mode as RAGCORE's own search_chunks (ENVAUDIT_key_audit_chunks isn't
    populated yet, so key_summary mode currently falls back to raw content
    with has_key_summary=false -- functionally identical to full_content
    until that gets backfilled). Every hit with has_table=true or
    has_figure=true already carries its real table/figure content
    (description, image location) under hit["assets"], boosted into the
    ranking itself when a chunk's own text scores weakly but its attached
    asset scores strongly (same reasoning as search_standards_chunks).
    """
    from ragcore.db.envaudit_db_client import search_envaudit_chunks as _db_search_envaudit_chunks
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_envaudit_chunks(query_vector=_query_vector, query_text=query_text, norm_filters=norm_filters, top_k=k)
    hits = _drop_known_envaudit_duplicates(hits)
    hits = _cap_hit_sizes(hits)
    logger.debug("search_envaudit_chunks → %d hits", len(hits))
    return hits


def search_envaudit_chunks_by_group(
    query_text: str = "",
    dimension: str = "country",
    norm_filters: dict | None = None,
) -> dict:
    """
    ONE-SHOT breakdown retrieval for the ENVAUDIT corpus -- same contract as
    RAGCORE's search_chunks_by_group (discovers which values of `dimension`
    have genuinely relevant content AND fetches each one's own top chunks,
    together, in one call). Previously ENVAUDIT had no grouped-retrieval tool
    at all (RAGCORE and STANDARDS did) -- a "breakdown by country/domain" ENVAUDIT
    query had no way to avoid one search_envaudit_chunks call per value.
    """
    from ragcore.db.envaudit_db_client import search_envaudit_chunks_by_group as _db_search_envaudit_chunks_by_group
    result = _db_search_envaudit_chunks_by_group(query_text=query_text, dimension=dimension, norm_filters=norm_filters)
    for group in result.get("groups") or []:
        group["hits"] = _drop_known_envaudit_duplicates(group.get("hits") or [])
    logger.debug(
        "search_envaudit_chunks_by_group(dimension=%s) → %d group(s)", dimension, len(result.get("groups", []))
    )
    return result


def get_envaudit_chunk_content(doc_id: str, chunk_id: str) -> dict | None:
    """Fetch the full content of one specific ENVAUDIT chunk by doc_id and
    chunk_id (e.g. 'IND_01-ENV_GOVERNANCE-1')."""
    from ragcore.db.envaudit_db_client import get_envaudit_chunk_content as _db_get_envaudit_chunk_content
    row = _db_get_envaudit_chunk_content(doc_id=doc_id, chunk_id=chunk_id)
    logger.debug("get_envaudit_chunk_content(%s, %s) → %s", doc_id, chunk_id, "found" if row else "not found")
    return row


def search_envaudit_asset_narrations(
    query_text: str = "",
    norm_filters: dict | None = None,
    asset_type: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Vector-search table/figure descriptions in the ENVAUDIT corpus directly
    (e.g. a query about what a specific chart/table in an environmental
    audit report shows), independent of finding a covering text chunk
    first. Also the right tool for 'generate/give me a sample <X>'-shaped
    queries where X is a real structural artifact likely to already exist
    as a figure/table (matrix, framework, model) -- same pattern confirmed
    live in the STANDARDS corpus for the Audit Design Matrix case."""
    from ragcore.db.envaudit_db_client import search_envaudit_asset_narrations as _db_search_envaudit_asset_narrations
    k = top_k if top_k is not None else _shared_default(config.TOP_K)
    hits = _db_search_envaudit_asset_narrations(
        query_text=query_text, norm_filters=norm_filters, asset_type=asset_type, top_k=k,
    )
    hits = _drop_known_envaudit_duplicates(hits)
    cap = config.MAX_EVIDENCE_CHARS
    for h in hits:
        h["narration"] = _truncate(h.get("narration"), cap)
    logger.debug("search_envaudit_asset_narrations → %d hits", len(hits))
    return hits


# Absolute relevance floors on vector_similarity (exact bge-m3 cosine
# between query and chunk). An RRF score only says where a hit ranked in
# its own list, never whether anything in that list was actually relevant,
# so "is this on-topic at all" reads the cosine instead. Calibrated
# 2026-09-28 (.tmp_scratch/recall_eval/calibrate_similarity.py): for 162
# questions written from real chunks, the pool's best similarity was never
# below 0.595 and the source chunk's own never below 0.50 (5th percentile
# 0.545); for 20 queries on subjects absent from the corpus, the pool's
# best had median 0.52, and the best ISSAI-100 hit never exceeded 0.46.
#
# RETRY_SIMILARITY_FLOOR -- the pool's BEST hit below this means nothing
# in the corpus is close: search_all_corpora_chunks retries once with a
# simplified query.
# RELEVANT_HIT_SIMILARITY_FLOOR -- one hit at or above this is on-topic
# (the relevance-gated gap fills in ragcore_pipeline).
RETRY_SIMILARITY_FLOOR = 0.58
RELEVANT_HIT_SIMILARITY_FLOOR = 0.50

_CROSS_CORPUS_RRF_K = 60  # same constant as every per-corpus hybrid query


def _fuse_across_corpora(hits: list[dict]) -> list[dict]:
    """Re-rank hits pooled from several corpora by Reciprocal Rank Fusion
    over the WHOLE pool: one ranking by vector_similarity (the ANN leg's
    raw cosine) and one by text_rank (the BM25 leg's raw ts_rank), each
    across every corpus at once. Each corpus's own RRF "score" can't be
    merged directly -- it only encodes rank within that corpus's pool, so
    the #1 of an off-topic corpus scores the same as the #1 of the right
    one (confirmed live as a real bug before). The raw signals ARE on one
    scale: every corpus is embedded with the same model, and every chunk
    table's content_tsv has the same definition (title + subtitle +
    content, 'english' config). A hit the BM25 leg didn't match gets no
    term from it, exactly like the per-corpus SQL fusion."""
    def _ranks(value) -> dict[int, int]:
        ranked = sorted((i for i, h in enumerate(hits) if value(h) is not None), key=lambda i: value(hits[i]), reverse=True)
        return {i: pos + 1 for pos, i in enumerate(ranked)}

    vector_rank = _ranks(lambda h: h.get("vector_similarity"))
    text_rank = _ranks(lambda h: h.get("text_rank") or None)
    for i, h in enumerate(hits):
        h["score"] = sum(1.0 / (_CROSS_CORPUS_RRF_K + leg[i]) for leg in (vector_rank, text_rank) if i in leg)
    hits.sort(key=lambda h: h["score"], reverse=True)
    _collapse_identical_hits(hits)
    return hits


def _keep_scoped_share(hits: list[dict], k: int, guard_share: int) -> None:
    """In place, on a fused, best-first pool from a scoped search: the first k positions hold the best
    (k - guard_share) hits of the scoped sub-searches plus the best guard_share hits of the unfiltered guard
    pass (either side's unused share goes to the other), re-sorted by fused score; everything else follows.

    A filter narrows the search, and the guard pass exists only so that a wrong filter can't remove the right
    document -- it may add to the scoped results, never displace them. Re-ranking the whole pool on one scale
    let it do exactly that. Measured: in 64 scoped searches the scoped sub-search had the source passage in
    its own top 25 in 56, but only 40 survived the merge -- including passages it ranked 3rd and 4th, lost
    to guard hits from other corpora. guard_share is the guard pass's own size, so the guard keeps the share
    it was given and nothing new is tuned here."""
    scoped = [h for h in hits if h.get("_scoped")]
    others = [h for h in hits if not h.get("_scoped")]
    take_scoped = scoped[:max(0, k - guard_share)]
    take_others = others[:k - len(take_scoped)]
    take_scoped = scoped[:k - len(take_others)]
    head = sorted(take_scoped + take_others, key=lambda h: h.get("score") or 0.0, reverse=True)
    chosen = {id(h) for h in head}
    hits[:] = head + [h for h in hits if id(h) not in chosen]


def _collapse_identical_hits(hits: list[dict]) -> None:
    """In place: when several hits carry exactly the same text (a report ingested under two names,
    a chapter shared by cooperative audits, boilerplate repeated across standards), keep the best-ranked
    one and drop the rest -- they would only spend evidence slots and prompt tokens repeating themselves.
    The dropped copies' documents are kept on the survivor as `also_in_documents`, for tracing; that
    key is not part of the prompt view, so it costs no tokens. hits is already sorted best-first."""
    seen: dict[str, dict] = {}
    kept: list[dict] = []
    for h in hits:
        text = " ".join(str(h.get("content") or "").split()).lower()
        if len(text) < 20:  # too short to tell copies from coincidence
            kept.append(h)
            continue
        first = seen.get(text)
        if first is None:
            seen[text] = h
            kept.append(h)
        elif first.get("doc_id") != h.get("doc_id"):
            first.setdefault("also_in_documents", []).append(
                {k: h.get(k) for k in ("doc_id", "doc_title", "country") if h.get(k) is not None})
        # same document repeating itself: just drop the repeat
    hits[:] = kept


def _norm_query_text_for_retry(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _simplify_query_for_retry(query_text: str) -> str | None:
    """One small, single-purpose completion -- reduces a query to its bare
    content topic, stripping analysis/comparison/reasoning language that
    describes the TASK rather than the CONTENT (see search_all_corpora_
    chunks's retry logic for why this exists and the real scores that
    justify it). Deliberately a narrow, single-decision call rather than
    one more instruction buried in a long prompt -- a focused call asked
    to do exactly one small thing has been far more reliable all session
    than the same instruction as one clause among fifty in a big system
    prompt (which is exactly how this problem kept recurring under
    different wording despite being explicitly called out earlier).
    Returns None (caller keeps the original query, no retry) on any
    failure -- this is a quality improvement attempt, never something
    that should block or break a real search."""
    try:
        from ragcore.core.llm_client import get_completion
        raw = get_completion(
            system_prompt=(
                "Reduce the user's search query to a short, 2-6 word content-topic phrase. "
                "Strip every word that describes an ANALYSIS TASK rather than the CONTENT "
                "itself -- comparison/scope qualifiers (other countries, similar to, compared "
                "to, from various), reasoning language (underlying causes, why, how does X "
                "differ, attribute), and question framing (what does X say about, does X "
                "require). Keep only the real-world subject matter. Respond with ONLY the "
                "reduced phrase, no quotes, no explanation."
            ),
            user_prompt=query_text,
            temperature=0.0, max_tokens=20, bag="query_simplify_retry",
        )
        simplified = raw.strip().strip('"').strip("'") if isinstance(raw, str) else None
        return simplified or None
    except Exception:
        logger.warning("_simplify_query_for_retry failed", exc_info=True)
        return None


# Per-turn divisor applied to every per-side search tool's DEFAULT width
# (an explicit top_k from the caller is always honoured as given), set by
# ragcore_pipeline for each turn. The widened defaults were tuned for ONE
# broad topic; two cases need less:
# - a comparison searches once per side, so N sides would pull N times the
#   evidence -- confirmed live: a 3-country comparison sent up to 150 chunks
#   (~50k tokens) to the synthesizer. The width is shared across sides.
# - a focused question (a definition, one fact) is answered by a few
#   passages -- confirmed live: "What does ISSAI stand for" pulled 50 chunks
#   that all repeated the same definition, stacking 8+ citations on one
#   sentence. The understander's answer_scope decides which case applies.
SEARCH_WIDTH_DIVISOR: "contextvars.ContextVar[int]" = contextvars.ContextVar("ragcore_search_width_divisor", default=1)

# Per-turn record of corpus sub-searches that FAILED (as opposed to finding
# nothing) -- set to a fresh list by ragcore_pipeline.run_pipeline and merged
# into that turn's tool_errors. None outside a pipeline run (e.g. a script
# calling a search tool directly): failures are then only logged.
RETRIEVAL_FAILURES: "contextvars.ContextVar[list | None]" = contextvars.ContextVar("ragcore_retrieval_failures", default=None)

# Per-corpus filter keys whose value came from EARLIER in the conversation (the follow-up resolver folded it into
# the question), not from what the user typed this turn: {"standards": {"issai_number"}, ...}. Set by the pipeline
# for the turn. A search that comes back empty with such a filter applied is retried without exactly those
# filters -- a filter the user never restated must not be able to turn a real topic into "nothing found".
CARRIED_FILTERS: "contextvars.ContextVar[dict | None]" = contextvars.ContextVar("ragcore_carried_filters", default=None)


def _relax_carried(filters: dict | None, carried) -> tuple[dict, dict] | None:
    """(the filters with every carried one relaxed, the carried filters dropped), or None when none is applied.
    `carried` maps a filter key to what replaces it when relaxed (None: the filter is simply removed) -- e.g. the
    document set for everything the user typed THIS turn, in place of typed + carried together."""
    if not filters or not carried:
        return None
    dropped = {k: v for k, v in filters.items() if k in carried and v not in (None, "", [], {})}
    if not dropped:
        return None
    relaxed = {k: v for k, v in filters.items() if k not in dropped}
    for k in dropped:
        if carried[k] not in (None, "", [], {}):
            relaxed[k] = carried[k]
    return relaxed, dropped


def _record_retrieval_failures(messages: list[str]) -> None:
    sink = RETRIEVAL_FAILURES.get()
    if sink is not None:
        sink.extend(messages)


def _shared_default(default_k: int) -> int:
    """A search tool's default width for the current turn (see
    SEARCH_WIDTH_DIVISOR). Applied to every
    per-side search tool's default -- confirmed live the executor picks
    freely between search_all_corpora_chunks and the single-corpus
    searches, so sharing only one tool's default left the others
    multiplying. intersect_search_results is deliberately excluded: it's
    one call covering every side already."""
    return max(1, round(default_k / max(1, SEARCH_WIDTH_DIVISOR.get())))


def _has_real_filter(filters: dict | None) -> bool:
    """True when a filter dict actually constrains anything -- the
    normalizers return every field, mostly None, so an all-None dict is
    no scope at all."""
    return any(v not in (None, "", [], {}) for v in (filters or {}).values())


def search_all_corpora_chunks(
    query_text: str = "",
    norm_filters: dict | None = None,
    standards_norm_filters: dict | None = None,
    envaudit_norm_filters: dict | None = None,
    ragcore_manuals_norm_filters: dict | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Content search across ALL THREE corpora (RAGCORE country audit reports,
    STANDARDS standards/GUID/STANDARDS-P, ENVAUDIT environmental-audit reports) at
    once, pooled into one combined, re-ranked result -- the default choice
    for a content-type query instead of guessing which single corpus to
    search first.

    WHY THIS EXISTS: a topic-based guess about which corpus a query needs
    can be wrong when relevant content is filed under a corpus that doesn't
    topically match the query's own wording. Confirmed live as a real bug:
    a real, fully-ingested case study about a phishing attack (ENVAUDIT doc_id
    POL_01, chunk POL_01-CARBON_CREDITS-56) sits inside a ENVAUDIT report whose
    subject is emissions trading -- a query like "phishing attack in
    Poland" has no textual signal pointing at "environmental" or
    "emissions", so a pre-search corpus classifier reliably picks RAGCORE
    only and never searches ENVAUDIT at all, even though the understander's own
    entity extraction had correctly populated envaudit_norm_filters={'country':
    'Poland'}. Searching every corpus every time removes that blind spot.

    Each corpus is searched with its OWN norm_filters -- they are different
    value-spaces (RAGCORE's audit_type isn't STANDARDS's document_type isn't
    ENVAUDIT's domain/domain_code isn't RAGCORE_manuals' doc_id/published_on) --
    pass whichever of norm_filters/standards_norm_filters/envaudit_norm_filters/
    ragcore_manuals_norm_filters you actually have for this
    query; any you don't have real values for can be omitted.

    RAGCORE_manuals (CAG's own internal procedural manuals) is included here
    ONLY when ragcore_manuals_norm_filters has a real value -- unlike the
    other three corpora, it is NOT part of the always-on guard pass below
    (deliberately: it's a small, single-SAI corpus that should be reached
    via deliberate classifier routing, not folded into the "search
    everything regardless of filters" blind-spot safety net the three
    larger corpora share). For a query classify_corpus_llm routed to
    ragcore_manuals with no specific filter, call search_ragcore_manuals_chunks
    directly instead of relying on this tool to cover it. Each
    sub-search ranks by ANN + BM25 RRF within its own corpus; the pooled
    hits are then re-fused by RRF across every corpus at once (see
    _fuse_across_corpora), so the final order is on one scale. Every
    returned hit carries
    source_corpus ("ragcore"/"standards"/"envaudit") so you know which corpus-
    specific fields apply to it (country/sai_name vs issai_number/layer vs
    domain/domain_code) -- and after finding an STANDARDS hit this way, you
    can still call get_related_pronouncements on its doc_id same as usual.

    Costs roughly 3x a single corpus's own search (every call searches all
    three tables, not just one guessed corpus) -- negligible at these table
    sizes (8-13K rows each, all properly indexed); a single corpus's own
    search already completes in well under a second even at wide pool
    settings.

    Prefer this over search_chunks/search_standards_chunks/search_envaudit_chunks
    individually for ordinary content questions. Still reach for one of
    those single-corpus tools directly when you already know with certainty
    which one corpus is relevant (e.g. a follow-up narrowing to a specific
    doc_id you already resolved, or the query explicitly names one corpus/
    working group by name) -- searching all three is the safe default, not
    a mandatory replacement for every tool call.
    """
    # config.TOP_K (5) is a SINGLE-corpus default -- using it here as the
    # FINAL cutoff after pooling across all 10 corpora/working groups was a
    # real, confirmed bug: a document ranking a strong #12 by full-text
    # match within just ONE of the ten corpora's own results (real UK
    # "Improving broadband" report, directly on-topic) never appeared in
    # evidence at all for a genuinely broad "similar reports from other
    # countries" query, because it was competing against nine OTHER
    # corpora's own top candidates for only 5 total surviving slots. The
    # executor's own prompt already says to raise top_k for a broad
    # request, but that's a per-call judgment call it doesn't reliably
    # make (confirmed live: it didn't, on the exact query that hit this).
    # A larger tool-specific default doesn't rely on that judgment call
    # succeeding, and doesn't cost correctness on a narrow query either --
    # extra headroom just goes unused (the synthesizer only cites what's
    # actually evidence-backed); it only ever helps a query that needed
    # more than 5 slots to begin with.
    # Raised 20->60 (2026-09-26), alongside RAGCORE_DB_MAX_TOP_K 10->30 in
    # config.py: confirmed live that the DB layer's own per-call cap was
    # silently clamping per_corpus_k below regardless of this value, so a
    # relevant document (58-555 chunks on average, see envaudit_db_client.py's
    # module docstring for per-corpus density) was only ever getting 1-3 of
    # its chunks into the merged pool -- reads as a summary because the
    # synthesizer genuinely only saw a summary-sized slice of it.
    _DEFAULT_ALL_CORPORA_TOP_K = 50
    # Narrowed for comparisons and focused questions (see SEARCH_WIDTH_DIVISOR).
    k = top_k if top_k is not None else _shared_default(_DEFAULT_ALL_CORPORA_TOP_K)
    per_corpus_k = max(k, 10)  # each corpus gets a full pool so the merge doesn't starve a strong single-corpus hit

    # Every working-group reference corpus DISCOVERED FROM THE DATABASE
    # (see working_groups_db_client.discover_group_tables's own docstring
    # for exactly how/why -- not a hardcoded list, so a newly-ingested
    # group becomes searchable here automatically) -- same "search
    # everything, never guess which one corpus" reasoning as the three
    # named corpora, same hybrid+RRF retrieval architecture (see
    # working_groups_db_client.search_group_chunks), so their scores are
    # directly comparable in this same merge. source_corpus is the group's
    # own code (e.g. "groupf") so a hit's origin is always identifiable.
    from ragcore.db.working_groups_db_client import search_group_chunks, discover_group_tables
    group_codes = list(discover_group_tables())

    # Each sub-search returns (hits, error). A failure is still isolated --
    # the other corpora's results are kept -- but it is no longer SILENT:
    # see the failure handling after the fan-out in _run_pass.
    carried_filters = CARRIED_FILTERS.get() or {}  # read here, in the calling thread: worker threads don't inherit it

    def _run_corpus(text: str, corpus: str, filters: dict | None, fn, vec: list[float] | None, k: int | None = None) -> tuple[list[dict], str | None]:
        k = k or per_corpus_k
        try:
            hits = fn(query_text=text, norm_filters=filters, top_k=k, _query_vector=vec)
            if not hits:
                relaxed = _relax_carried(filters, carried_filters.get(corpus))
                if relaxed:
                    new_filters, dropped = relaxed
                    logger.warning("search_all_corpora_chunks: %s returned nothing with %s -- retrying without the filter(s) carried over "
                                   "from earlier in the conversation: %s", corpus, filters, dropped)
                    hits = fn(query_text=text, norm_filters=new_filters, top_k=k, _query_vector=vec)
                    for h in hits:
                        h["_filters_relaxed"] = dropped
        except Exception as exc:
            logger.exception("search_all_corpora_chunks: %s sub-search failed, continuing with the others", corpus)
            return [], f"{corpus}: {type(exc).__name__}: {exc}"
        for h in hits:
            h["source_corpus"] = corpus
            if filters:
                h["_scoped"] = True  # came from a search the caller scoped (see _keep_scoped_share)
        return hits, None

    def _run_group(text: str, group: str, vec: list[float] | None, k: int | None = None) -> tuple[list[dict], str | None]:
        try:
            hits = search_group_chunks(group, query_vector=vec, query_text=text, top_k=k or per_corpus_k)
        except Exception as exc:
            logger.exception("search_all_corpora_chunks: working-group %s sub-search failed, continuing with the others", group)
            return [], f"{group}: {type(exc).__name__}: {exc}"
        for h in hits:
            h["source_corpus"] = group.lower()
        return hits, None

    def _run_unified_pass(text: str) -> list[dict]:
        """One ranking over every corpus (unified_search.search) in place of the per-corpus fan-out, merge and guard
        pass below. Filters scope the search; if they leave nothing and some were carried over from earlier in the
        conversation, those are relaxed once, as the per-corpus path does."""
        from ragcore.retrieval import unified_search
        from ragcore.core.llm_client import get_embedding
        filters = {"norm_filters": norm_filters, "standards_norm_filters": standards_norm_filters,
                   "envaudit_norm_filters": envaudit_norm_filters, "ragcore_manuals_norm_filters": ragcore_manuals_norm_filters}
        vec = get_embedding(text)
        hits = unified_search.search(text, vec, filters, max(k, 10))
        if not hits and carried_filters:
            corpus_of = {"norm_filters": "ragcore", "standards_norm_filters": "standards", "envaudit_norm_filters": "envaudit",
                         "ragcore_manuals_norm_filters": "ragcore_manuals"}
            relaxed, dropped = dict(filters), {}
            for key, corpus in corpus_of.items():
                r = _relax_carried(filters[key], carried_filters.get(corpus))
                if r:
                    relaxed[key], dropped[corpus] = r
            if dropped:
                logger.warning("search_all_corpora_chunks: nothing in scope with %s -- retrying without the filter(s) "
                               "carried over from earlier in the conversation: %s", filters, dropped)
                hits = unified_search.search(text, vec, relaxed, max(k, 10))
                for h in hits:
                    h["_filters_relaxed"] = dropped
        return hits

    def _run_pass(text: str) -> list[dict]:
        """One full fan-out-and-fuse pass for query text `text` -- the
        ~10 sub-searches (3 named corpora + up to 7 working groups) are
        fully independent, so they run concurrently (see the module-level
        comment this replaced for the confirmed-live ~14s sequential-cost
        finding), followed by one RRF fusion over the whole merged pool.
        Every sub-search's own "score" is an RRF value relative to just
        that one corpus's candidate pool, not an absolute cross-corpus
        measure -- confirmed live as a real bug: a genuinely on-topic GROUPF
        hit (0.033, correctly #1 within its own corpus) lost to RAGCORE/ENVAUDIT
        hits (0.038-0.044) that only won their OWN corpus's internal race
        with content that wasn't actually on-topic. _fuse_across_corpora
        re-ranks everything on the raw vector and BM25 signals instead."""
        if config.RAGCORE_UNIFIED_SEARCH and text:
            return _run_unified_pass(text)
        # When the caller scoped this search with filters (a country, a
        # doc_id, a pronouncement family...), only corpora that were
        # actually GIVEN filters get searched -- an unfiltered sub-search
        # can't honor the requested scope, it just fills slots with
        # whatever ranks highest there. Confirmed live: a {"country":
        # "Sweden"} search came back mostly SDG/environmental/Big-Data
        # working-group chunks with nothing to do with Sweden, ~70 such
        # chunks across a 3-country comparison, most of a 44k-token
        # synthesizer prompt. A fully unscoped call still searches
        # everything, exactly as before.
        scoped = {
            "ragcore": _has_real_filter(norm_filters),
            "standards": _has_real_filter(standards_norm_filters),
            "envaudit": _has_real_filter(envaudit_norm_filters),
            "ragcore_manuals": _has_real_filter(ragcore_manuals_norm_filters),
        }
        any_scoped = any(scoped.values())
        # Embed the query text ONCE for the whole fan-out. Every sub-search
        # embeds the same text with the same model, so this was measured
        # live as 10 identical embedding calls per search (3 named corpora +
        # 7 working groups), 30+ per turn with the multi-query pre-fetch.
        # On failure, fall back to None: each sub-search then embeds on its
        # own exactly as before, so a transient embedding error costs no
        # more than it used to.
        vec = None
        if text:
            from ragcore.core.llm_client import get_embedding
            try:
                vec = get_embedding(text)
            except Exception:
                logger.exception("search_all_corpora_chunks: shared embedding failed, sub-searches will embed individually")
            # Same for the BM25 leg's query words: looked up once here, so the
            # sub-searches below read them from corpus_bm25's cache instead of
            # all querying the database at once.
            from ragcore.retrieval.corpus_bm25 import query_terms
            query_terms(text)
        ragcore_fn = lambda **kw: search_chunks(**kw, _apply_cost_downgrade=False)
        jobs = []
        if scoped["ragcore"]:
            jobs.append(lambda: _run_corpus(text, "ragcore", norm_filters, ragcore_fn, vec))
        if scoped["standards"]:
            jobs.append(lambda: _run_corpus(text, "standards", standards_norm_filters, search_standards_chunks, vec))
        if scoped["envaudit"]:
            jobs.append(lambda: _run_corpus(text, "envaudit", envaudit_norm_filters, search_envaudit_chunks, vec))
        if scoped["ragcore_manuals"]:
            jobs.append(lambda: _run_corpus(text, "ragcore_manuals", ragcore_manuals_norm_filters, search_ragcore_manuals_chunks, vec))
        # The question is ALSO searched with no filters, over every corpus (config.RAGCORE_ALWAYS_UNFILTERED). Filters come
        # from reading the question, and a reading can be wrong (a date from the content taken as a publication year, a name
        # matched to the wrong institution); a filter must be able to narrow the search but never to remove the right
        # document from it. Measured: plain search had the source passage in its top 10 for 44 of 48 questions, while the
        # filtered pipeline lost 16 of them. With no scope at all this is the ordinary full-size search; next to a scoped
        # search it is a guard slice (a third of the size): enough to keep the right document reachable, small enough not to
        # flood the results with off-topic hits from outside the scope. With the switch off, only scoped corpora are searched
        # when a scope exists (the previous behaviour), and everything when it does not.
        guard_on = config.RAGCORE_ALWAYS_UNFILTERED or not any_scoped
        guard_k = per_corpus_k if not any_scoped else max(3, per_corpus_k // 3)
        if guard_on:
            jobs.append(lambda: _run_corpus(text, "ragcore", None, ragcore_fn, vec, guard_k))
            jobs.append(lambda: _run_corpus(text, "standards", None, search_standards_chunks, vec, guard_k))
            jobs.append(lambda: _run_corpus(text, "envaudit", None, search_envaudit_chunks, vec, guard_k))
            jobs += [(lambda g=group: _run_group(text, g, vec, guard_k)) for group in group_codes]

        pass_pooled: list[dict] = []
        failures: list[str] = []
        seen: dict[tuple, dict] = {}
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            for hits, err in pool.map(lambda job: job(), jobs):  # scoped jobs come first, so their copy of a hit is the one kept
                for h in hits:
                    key = (h.get("source_corpus"), h.get("doc_id"), h.get("chunk_id"))
                    if key in seen:
                        continue
                    seen[key] = h
                    pass_pooled.append(h)
                if err:
                    failures.append(err)
        # Confirmed live (2026-09-28) that a silently-swallowed sub-search
        # failure is indistinguishable downstream from "this corpus has
        # nothing": connection-pool exhaustion surfaced to the user as
        # "I don't have the text of ..." for a document that was in the
        # corpus all along. Partial failures are recorded for this turn's
        # tool_errors (see RETRIEVAL_FAILURES); a TOTAL failure raises, so
        # the call is marked failed instead of reading as "no results".
        if failures:
            _record_retrieval_failures(failures)
            if len(failures) == len(jobs):
                raise RuntimeError(
                    f"search_all_corpora_chunks: all {len(jobs)} corpus sub-searches failed -- "
                    + "; ".join(failures[:3])
                )

        if text and pass_pooled:
            _fuse_across_corpora(pass_pooled)
            if any_scoped and guard_on:
                _keep_scoped_share(pass_pooled, k, guard_k)
        return pass_pooled

    pooled = _run_pass(query_text)

    # Retrieval self-grading: the best vector_similarity in the pool is a
    # genuine, measured signal for "did this query text actually work", not
    # something to guess at from wording alone (an RRF score can't say
    # this -- the #1 of any list scores the same). Confirmed live, TWICE, as
    # the same underlying failure with two different surface wordings: a
    # real, directly-on-topic document (UK "Improving broadband") scored
    # 0.97 against the crisp phrase "broadband network audit" but only
    # 0.08 against "audit reports on broadband network of other countries
    # or SAI" -- and later the same day, 0.08 again against "Estonia
    # national broadband rollout coverage gaps underlying causes and
    # investigation approach". Both times the query text carried
    # meta-search/analysis language (scope qualifiers, reasoning framing)
    # that doesn't describe the CONTENT being searched for -- and each
    # time was a DIFFERENT specific wording, which is exactly why trying
    # to prompt-instruct away every bad pattern one at a time doesn't
    # scale: the fix has to react to the measured symptom (nothing scored
    # well), not to an ever-growing list of phrasings to avoid. When the
    # top score comes back low, ask a small, single-purpose completion to
    # reduce the query to its bare content topic and retry once, merging
    # both passes' results rather than discarding the first -- the retry
    # can only ever add coverage, never lose what the first pass found.
    top_score = max((h.get("vector_similarity") or 0.0 for h in pooled if not h.get("_outside_scope")), default=0.0)
    if query_text and len(query_text.split()) > 4 and top_score < RETRY_SIMILARITY_FLOOR:
        simplified = _simplify_query_for_retry(query_text)
        if simplified and _norm_query_text_for_retry(simplified) != _norm_query_text_for_retry(query_text):
            logger.warning(
                "search_all_corpora_chunks: low-confidence top similarity %.4f for %r -- retrying with simplified query %r",
                top_score, query_text, simplified,
            )
            retry_pooled = _run_pass(simplified)
            # Both passes' orderings are RRF-fused as two more rankings: a
            # hit both passes found ranks above one only either found.
            # Premise-check passages (_outside_scope) are fused among themselves and kept below every scoped hit.
            groups = []
            for outside in (False, True):
                fused: dict[tuple, dict] = {}
                for ranked in (pooled, retry_pooled):
                    for pos, hit in enumerate((h for h in ranked if bool(h.get("_outside_scope")) == outside), start=1):
                        key = (hit.get("source_corpus"), hit.get("doc_id"), hit.get("chunk_id"))
                        entry = fused.setdefault(key, {"hit": hit, "score": 0.0})
                        entry["score"] += 1.0 / (_CROSS_CORPUS_RRF_K + pos)
                for entry in fused.values():
                    entry["hit"]["score"] = entry["score"]
                groups.append(sorted((e["hit"] for e in fused.values()), key=lambda h: h["score"], reverse=True))
            scoped_fused, outside_fused = groups
            if scoped_fused and outside_fused:
                floor, top = scoped_fused[-1]["score"], outside_fused[0]["score"]
                ceiling = scoped_fused[0]["score"] if config.RAGCORE_PREMISE_OUTSIDE_RANK else floor * 0.99
                for h in outside_fused:
                    h["score"] = ceiling * h["score"] / top
            pooled = scoped_fused + outside_fused

    # The premise check's passages (unified_search._outside_scope) sit after every scoped hit; k bounds the scoped
    # search, so they are kept beyond it rather than cut.
    scoped_hits = [h for h in pooled if not h.get("_outside_scope")]
    result = scoped_hits[:k] + [h for h in pooled if h.get("_outside_scope")]
    if config.RAGCORE_PREMISE_OUTSIDE_RANK:
        result.sort(key=lambda h: (-(h.get("score") or 0), 0 if h.get("_outside_scope") else 1))     # outside-scope passages compete on score (see unified_search.search)
    if config.RAGCORE_RETRIEVAL_MODE == "full_content":
        # Applied once here, on the FINAL cross-corpus-fused result (not
        # inside the ragcore sub-search above -- see search_chunks'
        # _apply_cost_downgrade docstring for why that would be premature).
        # ragcore_only=True (the default): each hit already carries
        # source_corpus from _run_corpus/_run_group above, so only the
        # ragcore-sourced ones (the one corpus with real key_summary data)
        # are eligible.
        downgrade_low_rank_hits_to_key_summary(result, config.RAGCORE_FULL_CONTENT_TOP_N)
    logger.debug(
        "search_all_corpora_chunks → %d hits pooled from 3 corpora + 7 working groups, %d kept (top_k=%d)",
        len(pooled), len(result), k,
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════
# MinIO document access (ported from query_parser.py, retargeted to the
# RAGCORE_MINIO_* endpoint instead of the CAG-era MINIO_* one)
# ═══════════════════════════════════════════════════════════════════════════

_minio_client = None


def get_minio_client():
    """Return a cached MinIO client for the RAGCORE bucket (lazy init, retries on failure)."""
    global _minio_client
    if _minio_client is not None:
        return _minio_client
    try:
        from minio import Minio
        client = Minio(
            endpoint=config.RAGCORE_MINIO_ENDPOINT,
            access_key=config.RAGCORE_MINIO_ACCESS_KEY,
            secret_key=config.RAGCORE_MINIO_SECRET_KEY,
            secure=config.RAGCORE_MINIO_USE_SSL,
        )
        try:
            client.bucket_exists(config.RAGCORE_MINIO_BUCKET)
            logger.info("MinIO client initialized → %s/%s", config.RAGCORE_MINIO_ENDPOINT, config.RAGCORE_MINIO_BUCKET)
        except Exception:
            logger.warning("MinIO connected but bucket '%s' may not exist — continuing anyway", config.RAGCORE_MINIO_BUCKET)
        _minio_client = client
        return _minio_client
    except Exception as exc:
        logger.error("Failed to initialize MinIO client: %s — will retry next call", exc)
        return None


def list_minio_files(prefix: str | None = None, bucket: str | None = None) -> list[dict]:
    """List objects in a MinIO bucket (name, size, last_modified, etag). 5s
    timeout. bucket defaults to config.RAGCORE_MINIO_BUCKET (the RAGCORE
    bucket) -- pass config.RAGCORE_MINIO_ISSAI_BUCKET to list the STANDARDS
    corpus's assets/pdfs instead. The underlying client connection isn't
    bucket-scoped (get_minio_client() just connects to the MinIO server),
    so any bucket the credentials can reach works here."""
    client = get_minio_client()
    if not client:
        logger.warning("MinIO client unavailable — skipping file listing")
        return []
    bucket = bucket or config.RAGCORE_MINIO_BUCKET

    result: list[dict] = []
    exception: list[Exception | None] = [None]

    def _run():
        try:
            for obj in client.list_objects(bucket, prefix=prefix, recursive=True):
                result.append({
                    "name": obj.object_name,
                    "size": obj.size,
                    "last_modified": str(obj.last_modified),
                    "etag": obj.etag,
                })
        except Exception as exc:
            exception[0] = exc

    timeout_s = config.RAGCORE_MINIO_LIST_TIMEOUT_SECONDS
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)

    if thread.is_alive():
        logger.warning("MinIO list_objects timed out after %ss — returning empty", timeout_s)
        return []
    if exception[0]:
        logger.error("MinIO list_objects failed: %s", exception[0])
        return []
    return result


def download_minio_file(object_name: str, bucket: str | None = None) -> bytes | None:
    """Download raw file content from a MinIO bucket (defaults to the RAGCORE
    bucket; pass config.RAGCORE_MINIO_ISSAI_BUCKET for STANDARDS corpus
    files). Not exposed as an LLM tool (binary result)."""
    client = get_minio_client()
    if not client:
        return None
    bucket = bucket or config.RAGCORE_MINIO_BUCKET
    try:
        response = client.get_object(bucket, object_name)
        data = response.read()
        response.close()
        response.release_conn()
        return data
    except Exception as exc:
        logger.error("MinIO get_object failed for '%s': %s", object_name, exc)
        return None


def upload_minio_file(object_name: str, data: bytes, bucket: str | None = None, content_type: str = "application/octet-stream") -> bool:
    """Write raw bytes to a MinIO bucket -- the one write path the corpus
    ingestion scripts (not in this repo) already used; live ingestion is the
    first caller of it from INSIDE this repo. Not exposed as an LLM tool,
    same reasoning as download_minio_file (binary payload, an LLM should
    never construct or receive this directly -- only ingestion/*.py calls
    this)."""
    client = get_minio_client()
    if not client:
        return False
    bucket = bucket or config.RAGCORE_MINIO_BUCKET
    try:
        import io
        client.put_object(bucket, object_name, io.BytesIO(data), length=len(data), content_type=content_type)
        return True
    except Exception as exc:
        logger.error("MinIO put_object failed for '%s': %s", object_name, exc)
        return False


def remove_minio_prefix(prefix: str, bucket: str | None = None) -> int:
    """Deletes every object under `prefix` (e.g. a whole
    live/<user_id>/<doc_id>/ tree) -- used when a live document is deleted
    or evicted (live_db.delete_document/enforce_user_cap/expired_documents only
    remove the DB rows; the caller must also call this so MinIO objects
    don't accumulate unbounded, per the plan's retention design). Returns
    the number of objects removed. Not an LLM tool."""
    client = get_minio_client()
    if not client:
        return 0
    bucket = bucket or config.RAGCORE_MINIO_BUCKET
    try:
        from minio.deleteobjects import DeleteObject
        objects = list(client.list_objects(bucket, prefix=prefix, recursive=True))
        if not objects:
            return 0
        errors = list(client.remove_objects(bucket, [DeleteObject(o.object_name) for o in objects]))
        for err in errors:
            logger.warning("MinIO remove_objects error for prefix '%s': %s", prefix, err)
        return len(objects) - len(errors)
    except Exception as exc:
        logger.error("MinIO remove_objects failed for prefix '%s': %s", prefix, exc)
        return 0


# ═══════════════════════════════════════════════════════════════════════════
# Calculation tools — schema-agnostic post-retrieval data analysis
# ═══════════════════════════════════════════════════════════════════════════

def calculate_aggregate_statistics(
    data: list[dict] | list[float] | None = None,
    numeric_field: str | None = None,
) -> dict[str, Any]:
    """Sum/avg/min/max/count/median/std_dev over retrieved data."""
    values: list[float] = []
    data = data or []
    if isinstance(data, list) and data:
        if isinstance(data[0], dict) and numeric_field:
            values = [float(item.get(numeric_field, 0)) for item in data
                      if numeric_field in item and item[numeric_field] is not None]
        elif isinstance(data[0], (int, float)):
            values = [float(v) for v in data if v is not None]

    return {
        "count":   len(values),
        "sum":     sum(values) if values else 0,
        "average": sum(values) / len(values) if values else 0,
        "min":     min(values) if values else None,
        "max":     max(values) if values else None,
        "median":  statistics.median(values) if values else None,
        "std_dev": statistics.stdev(values) if len(values) > 1 else 0,
        "range":   (max(values) - min(values)) if values else 0,
    }


def calculate_financial_metrics(
    data: list[dict] | None = None,
    revenue_field: str = "revenue",
    expense_field: str = "expense",
    denominator_field: str | None = None,
) -> dict[str, Any]:
    """expense_ratio, margin_percentage, revenue_per_item, efficiency_ratio."""
    data = data or []
    total_revenue = total_expense = denominator_total = 0.0
    count = 0
    for item in data:
        if isinstance(item, dict):
            try:
                total_revenue += float(item.get(revenue_field, 0) or 0)
                total_expense += float(item.get(expense_field, 0) or 0)
                count += 1
                if denominator_field and denominator_field in item:
                    denominator_total += float(item.get(denominator_field, 0) or 0)
            except (ValueError, TypeError):
                pass

    expense_ratio     = total_expense / total_revenue if total_revenue > 0 else 0
    margin_percentage  = ((total_revenue - total_expense) / total_revenue * 100) if total_revenue > 0 else 0
    revenue_per_item   = total_revenue / count if count > 0 else 0
    efficiency_ratio   = (total_revenue / denominator_total) if denominator_total > 0 else 0

    return {
        "total_revenue":     total_revenue,
        "total_expense":     total_expense,
        "expense_ratio":     round(expense_ratio, 4),
        "margin_percentage": round(margin_percentage, 2),
        "revenue_per_item":  round(revenue_per_item, 2),
        "efficiency_ratio":  round(efficiency_ratio, 4),
        "item_count":        count,
    }


def calculate_variance_deviation(
    data: list[dict] | list[float] | None = None,
    numeric_field: str | None = None,
    threshold_sigma: float = 2.0,
) -> dict[str, Any]:
    """Detect outliers via z-score."""
    values: list[float] = []
    data = data or []
    if isinstance(data, list) and data:
        if isinstance(data[0], dict) and numeric_field:
            values = [float(item.get(numeric_field, 0)) for item in data
                      if numeric_field in item and item[numeric_field] is not None]
        elif isinstance(data[0], (int, float)):
            values = [float(v) for v in data if v is not None]

    if not values:
        return {"outliers": [], "normal_values": [], "outlier_count": 0,
                "normal_count": 0, "z_score_threshold": threshold_sigma}

    mean = sum(values) / len(values)
    std_dev = statistics.stdev(values) if len(values) > 1 else 0
    outliers, normal_values = [], []
    if std_dev > 0:
        for v in values:
            z = abs((v - mean) / std_dev)
            (outliers if z > threshold_sigma else normal_values).append(
                {"value": v, "z_score": round(z, 3)} if z > threshold_sigma else v
            )
    else:
        normal_values = values

    return {
        "mean": round(mean, 2), "std_dev": round(std_dev, 2),
        "z_score_threshold": threshold_sigma,
        "outliers": outliers, "outlier_count": len(outliers),
        "normal_values": normal_values, "normal_count": len(normal_values),
        "outlier_percentage": round((len(outliers) / len(values) * 100), 2) if values else 0,
    }


def apply_threshold_analysis(
    data: list[dict] | list[float] | None = None,
    numeric_field: str | None = None,
    low_threshold: float = 0,
    high_threshold: float = 100,
) -> dict[str, Any]:
    """Bucket findings into low/medium/high risk zones."""
    data = data or []
    values = []
    if isinstance(data, list) and data:
        if isinstance(data[0], dict) and numeric_field:
            values = [(item.get(numeric_field, 0), item) for item in data
                      if numeric_field in item and item[numeric_field] is not None]
        elif isinstance(data[0], (int, float)):
            values = [(float(v), v) for v in data if v is not None]

    low_risk, medium_risk, high_risk = [], [], []
    mid_point = (low_threshold + high_threshold) / 2
    for value, item in values:
        try:
            val = float(value)
            entry = {"value": val, "item": item if isinstance(item, dict) else None}
            (low_risk if val < mid_point else medium_risk if val < high_threshold else high_risk).append(entry)
        except (ValueError, TypeError):
            pass

    total = len(values)
    return {
        "low_risk_count": len(low_risk), "medium_risk_count": len(medium_risk), "high_risk_count": len(high_risk),
        "low_risk_percentage":    round(len(low_risk)    / total * 100, 2) if total else 0,
        "medium_risk_percentage": round(len(medium_risk) / total * 100, 2) if total else 0,
        "high_risk_percentage":   round(len(high_risk)   / total * 100, 2) if total else 0,
        "low_threshold": low_threshold, "high_threshold": high_threshold, "total_items": total,
        "risk_distribution": {"low_risk": len(low_risk), "medium_risk": len(medium_risk), "high_risk": len(high_risk)},
    }


def calculate_rates_and_percentages(
    numerator: float | None = None,
    denominator: float | None = None,
    data_list: list[dict] | None = None,
    numerator_field: str = "numerator",
    denominator_field: str = "denominator",
    percentage: bool = True,
) -> dict[str, Any]:
    """Compute a rate/percentage, either from direct values or summed from a list of records."""
    if data_list and isinstance(data_list, list):
        num_sum = sum(float(item.get(numerator_field, 0) or 0) for item in data_list if isinstance(item, dict))
        denom_sum = sum(float(item.get(denominator_field, 0) or 0) for item in data_list if isinstance(item, dict))
    else:
        num_sum = float(numerator or 0)
        denom_sum = float(denominator or 0)

    rate = (num_sum / denom_sum) if denom_sum > 0 else 0
    result_value = (rate * 100) if percentage else rate
    return {
        "numerator": num_sum, "denominator": denom_sum, "rate": round(rate, 4),
        "percentage": round(result_value, 2) if percentage else None,
        "display_format": f"{round(result_value, 2)}%" if percentage else f"{round(result_value, 4)}",
    }


# ═══════════════════════════════════════════════════════════════════════════
# Registration — single source of truth the LLM sees.
#
# Split across three groups, one per pipeline agent, mirroring the old CAG
# bag boundaries exactly (verified against the real schema_*.json files
# before this split):
#   interpret bag  -> understander_agent : build_semantic_query
#   strategize bag -> executor_agent     : build_filters, generate_search_queries,
#                                           get_document_count,
#                                           calculate_* (NOT search_chunks)
#   synthesize bag -> synthesizer_agent  : search_chunks, get_chunk_content,
#                                           search_asset_narrations,
#                                           get_chunk_assets, list_minio_files
# Unlike the old bags (which only narrated tool names into prompt text --
# actual execution ran in a separate execution.py), these are real Yukta
# function-calling tools: each agent genuinely invokes them via agent.run().
# ═══════════════════════════════════════════════════════════════════════════

def _group_corpus_codes_description() -> str:
    """Real, DB-discovered working-group corpus codes for tool descriptions.

    Built from discover_group_tables() (information_schema, not a hardcoded
    list) so a newly-ingested working group shows up here automatically,
    with zero code changes. Falls back to a generic phrase if the DB isn't
    reachable at import time (e.g. during offline unit tests).
    """
    try:
        from ragcore.db.working_groups_db_client import discover_group_tables
        codes = sorted(discover_group_tables())
    except Exception:
        codes = []
    return "/".join(codes) if codes else "any other ingested working-group code"


def _group_corpus_count_description() -> str:
    try:
        from ragcore.db.working_groups_db_client import discover_group_tables
        return str(3 + len(discover_group_tables()))
    except Exception:
        return "all"


_ALL_TOOLS: dict[str, Tool] = {
    "normalize_filters": Tool(
        name="normalize_filters",
        description="Match the raw entity values you just extracted (country, sai_name, doc_type, audit_type, language, publication_month, publication_year, section_level, has_table, has_figure) against the REAL values that actually exist in the database. ALWAYS call this before finalizing your entities/norm_filters output -- it turns an acronym or informal name into the real value stored in document_metadata. Returns the exact matched value (verbatim from the DB) or null per field if nothing clearly matches -- never invents a value that isn't real.",
        parameters=[
            ToolParameter("entities", "object", "Raw entities you extracted from the query, before DB matching", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=normalize_filters,
    ),
    "get_document_count": Tool(
        name="get_document_count",
        description=(
            "Count unique documents (and matching chunks) for the given normalized filters, in whichever corpus you pass -- "
            "'ragcore' (default, audit reports), 'standards' (ISSAI/GUID/STANDARDS-P standards), 'envaudit' (environmental audit reports), "
            f"or one of the currently-ingested working-group reference corpora ({_group_corpus_codes_description()}), discovered "
            "live from the database -- whichever working-group codes are actually ingested right now, not a fixed list. ONE tool "
            "for all of these: pass the corpus the question is about, with that corpus's own normalized filters. For counts from "
            "more than one corpus, call this once per corpus. Also returns 'documents' -- the complete list of every matching "
            "document's doc_id + doc_title, no cap -- so a follow-up asking to list them can be answered from this same result "
            "without another search. For corpus='standards', an ordinary category count should filter on pronouncement_family, the "
            "corpus's real top-level category -- not document_type (a finer sub-classification) and not framework_scope/"
            "ifpp_category (a stricter official-registration axis that disagrees with pronouncement_family for some documents; use "
            "those only when the question itself asks about official IFPP status). If a result carries 'filters_dropped'/"
            "'filters_dropped_note', the filter field or value you passed doesn't exist in this corpus -- the count came back "
            "unfiltered, not zero; use the real field name instead of guessing another, or drop the filter and search instead. "
            "For a breakdown across several values of one field, use get_document_count_by_group instead of calling this once "
            "per value."
        ),
        parameters=[
            ToolParameter("norm_filters", "object", "Normalized filter dict for the given corpus (norm_filters / standards_norm_filters / envaudit_norm_filters, whichever matches `corpus`)", required=False),
            ToolParameter("corpus", "string", f"'ragcore' (default), 'standards', 'envaudit', or one of the currently-ingested working-group codes ({_group_corpus_codes_description()})", required=False, default="ragcore"),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_document_count,
    ),
    "get_document_count_by_group": Tool(
        name="get_document_count_by_group",
        description="Count documents per value of one field in a single call -- every value's count comes back together. Use for any count broken down or compared across several values, instead of calling get_document_count once per value.",
        parameters=[
            ToolParameter("dimension", "string", "Field to count by, e.g. pronouncement_family, doc_type, country, audit_type, domain", required=True),
            ToolParameter("norm_filters", "object", "Normalized filter dict, narrowing the pool before grouping", required=False),
            ToolParameter("corpus", "string", "'ragcore' (default), 'standards', or 'envaudit'", required=False, default="ragcore"),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_document_count_by_group,
    ),
    "get_full_document": Tool(
        name="get_full_document",
        description=(
            "Fetch EVERY chunk of ONE document, in true reading order (page, then paragraph sequence) -- not a search, "
            "no relevance ranking. Use this instead of search_chunks/search_all_corpora_chunks/search_standards_chunks/"
            "search_envaudit_chunks whenever the user asks for a document's actual content sequentially, completely, or "
            "verbatim (\"list all paragraphs\", \"give me the full text\", \"show me the entire document\") -- a "
            "similarity search ranks by relevance to a query and will silently drop real paragraphs that just aren't "
            "keyword-distinctive, which is the wrong behavior for a 'give me everything' request. Still use an ordinary "
            "search for what a document SAYS ABOUT a topic -- this tool is only for the document's own full content. "
            "No cap -- returns every chunk in the document."
        ),
        parameters=[
            ToolParameter("doc_id", "string", "The exact doc_id to fetch (from a prior search hit or get_document_count's 'documents' list)", required=True),
            ToolParameter("corpus", "string", "'ragcore' (default), 'standards', or 'envaudit'", required=False, default="ragcore"),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_full_document,
    ),
    "search_chunks": Tool(
        name="search_chunks",
        description="Vector-search RAGCORE audit-report chunks for the given query text, honoring normalized metadata filters. Returns a ranked list of chunk hits with doc metadata and similarity score. In the default 'key_summary' retrieval mode, hit['content'] is a DETAILED KEY-SUMMARY of that chunk (not the full text) -- read it to judge relevance, then call get_chunk_content(doc_id, chunk_id) to fetch the full text of whichever chunk(s) you decide are actually needed, and answer from that full text. Every hit with has_table=true or has_figure=true already includes its real table/figure content under an 'assets' key -- no extra tool call needed to see it.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized filter dict from build_filters", required=False),
            ToolParameter("top_k", "integer", "Max number of chunks to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_chunks,
    ),
    "list_matching_entities": Tool(
        name="list_matching_entities",
        description="For a query asking for a BREAKDOWN by some dimension -- call this FIRST, before search_chunks, to discover which values of that dimension actually have relevant content. Groups by that dimension and takes each group's OWN best similarity score, so a group only gets dropped for genuinely having nothing relevant, never for losing a ranking contest against other groups. After calling this, run search_chunks once PER returned value -- add that value into norm_filters for that call, AND pass that entry's suggested_top_k as the top_k argument rather than leaving top_k at search_chunks' own default. Never one merged search across all of them.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("dimension", "string", "Which field to break down by: country, sai_name, doc_type, audit_type, publication_year, publication_month, doc_id, doc_title, or language", required=True),
            ToolParameter("norm_filters", "object", "Normalized filter dict already established for this query (narrows the candidate pool before grouping)", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=list_matching_entities,
    ),
    "search_chunks_by_group": Tool(
        name="search_chunks_by_group",
        description="For a query asking for a BREAKDOWN by some dimension -- call this INSTEAD of list_matching_entities + search_chunks. One call discovers which values of that dimension have genuinely relevant content AND fetches each one's own top chunks together, so no group gets starved out by another group's marginally-higher score, and no separate search_chunks call per value is needed. Returns groups, each with its own hits already shaped like search_chunks' hits (assets included).",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("dimension", "string", "Which field to break down by: country, sai_name, doc_type, audit_type, publication_year, publication_month, doc_id, doc_title, or language", required=True),
            ToolParameter("norm_filters", "object", "Normalized filter dict already established for this query (narrows the candidate pool before grouping)", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_chunks_by_group,
    ),
    "intersect_search_results": Tool(
        name="intersect_search_results",
        description="For a query where the ENTITY isn't named and has to be DISCOVERED by satisfying two conditions at once -- runs two independent searches (can span two different corpora) and returns only the join_field values (country/doc_id/sai_name) that appear in BOTH result sets. Use this instead of two ordinary unrelated searches merged by relevance score, which has no way to verify both conditions land on the same entity and will just return whichever single hit scored highest overall.",
        parameters=[
            ToolParameter("query_text_a", "string", "Search query text for condition A", required=True),
            ToolParameter("query_text_b", "string", "Search query text for condition B", required=True),
            ToolParameter("join_field", "string", "Field to intersect on: country, doc_id, or sai_name (default country)", required=False, default="country"),
            ToolParameter("corpus_a", "string", "Corpus for condition A's search: ragcore/standards/envaudit (default ragcore)", required=False, default="ragcore"),
            ToolParameter("corpus_b", "string", "Corpus for condition B's search: ragcore/standards/envaudit (default ragcore)", required=False, default="ragcore"),
            ToolParameter("norm_filters_a", "object", "Normalized filters for condition A's search", required=False),
            ToolParameter("norm_filters_b", "object", "Normalized filters for condition B's search", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=intersect_search_results,
    ),
    "get_chunk_content": Tool(
        name="get_chunk_content",
        description="Fetch the full, untruncated content of one specific chunk by doc_id and chunk_id -- works for ANY corpus (RAGCORE, STANDARDS, ENVAUDIT, or any working group); doc_id alone determines which one automatically, so this is the ONE tool to use no matter which corpus a search hit came from. Use this to 'divert' from a chunk's key-summary (returned by a search_*_chunks tool) to its real full text once you've decided that chunk is actually relevant to the question -- then answer from this result, not the summary. Pass chunk_id exactly as it appeared on the search hit (a bare number or the full 'doc_id-n' form both work).",
        parameters=[
            ToolParameter("doc_id", "string", "The chunk's document id", required=True),
            ToolParameter("chunk_id", "string", "The chunk's chunk_id, exactly as shown on the search hit that pointed you here", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_chunk_content,
    ),
    "get_chunk_assets": Tool(
        name="get_chunk_assets",
        description="Look up the real table/figure content (description, reconstructed table data, MinIO image/HTML location) for one specific chunk by doc_id and chunk_id. Usually unnecessary -- search_chunks already auto-attaches this for any hit with has_table or has_figure true -- use only for a targeted follow-up on a chunk you already have.",
        parameters=[
            ToolParameter("doc_id", "string", "The chunk's document id", required=True),
            ToolParameter("chunk_id", "integer", "The chunk's chunk_id within that document", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_chunk_assets,
    ),
    "search_asset_narrations": Tool(
        name="search_asset_narrations",
        description="Vector-search table/figure descriptions directly, independent of finding a covering text chunk first. Use when the query is specifically about what a chart, graph, or table shows, rather than a general content search. Also use whenever a query asks to 'generate/give me/show me a sample <X>' where X is a named structural artifact (matrix, template, framework, model, flowchart) -- that's very often asking for a real figure/table that already exists in the corpus, not prose to write. Call this alongside search_chunks for that shape of query, not only when the query literally says 'chart' or 'table'.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized filter dict from build_filters", required=False),
            ToolParameter("asset_type", "string", "Restrict to 'table' or 'graph' only", required=False),
            ToolParameter("top_k", "integer", "Max number of assets to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_asset_narrations,
    ),
    "list_minio_files": Tool(
        name="list_minio_files",
        description="List reference files (table XML / document PDFs) stored in the RAGCORE MinIO bucket, optionally filtered by object-name prefix.",
        parameters=[
            ToolParameter("prefix", "string", "Object name prefix to filter by", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=list_minio_files,
    ),
    "calculate_aggregate_statistics": Tool(
        name="calculate_aggregate_statistics",
        description="Compute sum/average/min/max/median/std_dev over a numeric field of retrieved data.",
        parameters=[
            ToolParameter("data", "array", "List of records or numbers to aggregate", required=True),
            ToolParameter("numeric_field", "string", "Field name to aggregate when data is a list of dicts", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=calculate_aggregate_statistics,
    ),
    "calculate_financial_metrics": Tool(
        name="calculate_financial_metrics",
        description="Compute expense_ratio, margin_percentage, revenue_per_item, and efficiency_ratio from a list of financial records.",
        parameters=[
            ToolParameter("data", "array", "List of records with revenue/expense fields", required=True),
            ToolParameter("revenue_field", "string", "Field name for revenue", required=False, default="revenue"),
            ToolParameter("expense_field", "string", "Field name for expense", required=False, default="expense"),
            ToolParameter("denominator_field", "string", "Optional field for an efficiency-ratio denominator", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=calculate_financial_metrics,
    ),
    "calculate_variance_deviation": Tool(
        name="calculate_variance_deviation",
        description="Detect statistical outliers in a numeric field using the z-score method.",
        parameters=[
            ToolParameter("data", "array", "List of records or numbers to analyze", required=True),
            ToolParameter("numeric_field", "string", "Field name to analyze when data is a list of dicts", required=False),
            ToolParameter("threshold_sigma", "number", "Z-score threshold for outlier classification", required=False, default=2.0),
        ],
        tool_type=ToolType.CUSTOM,
        function=calculate_variance_deviation,
    ),
    "apply_threshold_analysis": Tool(
        name="apply_threshold_analysis",
        description="Categorize a numeric field's values into low/medium/high risk buckets against given thresholds.",
        parameters=[
            ToolParameter("data", "array", "List of records or numbers to categorize", required=True),
            ToolParameter("numeric_field", "string", "Field name to categorize when data is a list of dicts", required=False),
            ToolParameter("low_threshold", "number", "Lower risk-bucket boundary", required=False, default=0),
            ToolParameter("high_threshold", "number", "Upper risk-bucket boundary", required=False, default=100),
        ],
        tool_type=ToolType.CUSTOM,
        function=apply_threshold_analysis,
    ),
    "calculate_rates_and_percentages": Tool(
        name="calculate_rates_and_percentages",
        description="Compute a rate or percentage, either from direct numerator/denominator values or summed across a list of records.",
        parameters=[
            ToolParameter("numerator", "number", "Direct numerator value", required=False),
            ToolParameter("denominator", "number", "Direct denominator value", required=False),
            ToolParameter("data_list", "array", "List of records to sum numerator/denominator fields from", required=False),
            ToolParameter("numerator_field", "string", "Field name for numerator when using data_list", required=False, default="numerator"),
            ToolParameter("denominator_field", "string", "Field name for denominator when using data_list", required=False, default="denominator"),
            ToolParameter("percentage", "boolean", "Return as a percentage (True) or a raw rate (False)", required=False, default=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=calculate_rates_and_percentages,
    ),
    "normalize_standards_filters": Tool(
        name="normalize_standards_filters",
        description="Match raw entity values you extracted about the STANDARDS standards corpus (document_type, pronouncement_family, framework_scope, ifpp_category, issai_number, layer, audit_type, doc_id, doc_title, section_level) against the REAL values in the database. ALWAYS call this before finalizing standards_norm_filters -- it turns an informal description into the real audit_type value a document actually carries. pronouncement_family is the real top-level split this corpus's own source folders use -- use it for an ordinary 'how many documents of a kind' count. framework_scope + ifpp_category are a stricter, separate classification of official standing; not every document of a family has it, so use these two ONLY when the query specifically asks about official/formal/current status. document_type is yet another, finer sub-classification, not the same as any of these. Never invents a value that isn't real.",
        parameters=[
            ToolParameter("entities", "object", "Raw STANDARDS-related entities you extracted from the query, before DB matching", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=normalize_standards_filters,
    ),
    "search_standards_chunks": Tool(
        name="search_standards_chunks",
        description="Vector-search the STANDARDS standards corpus (ISSAI/IAASB/STANDARDS-P/GUID pronouncements) for the given query text, honoring normalized metadata filters (document_type, issai_number, layer, audit_type, doc_id, doc_title, section_level). Returns full chunk content directly (no key-summary split, these are short reference sections). Every hit with has_table=true or has_figure=true already includes its real table/figure content under 'assets'. After finding a relevant hit, consider get_related_pronouncements on its doc_id to trace what standards it builds on.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized STANDARDS filter dict from normalize_standards_filters", required=False),
            ToolParameter("top_k", "integer", "Max number of chunks to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_standards_chunks,
    ),
    "get_standards_chunk_content": Tool(
        name="get_standards_chunk_content",
        description="Fetch the full content of one specific STANDARDS chunk by doc_id and chunk_id.",
        parameters=[
            ToolParameter("doc_id", "string", "The chunk's document id, exactly as returned in a search hit", required=True),
            ToolParameter("chunk_id", "string", "The chunk's chunk_id within that document", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_standards_chunk_content,
    ),
    "search_standards_chunks_by_group": Tool(
        name="search_standards_chunks_by_group",
        description="For a query asking for a BREAKDOWN across the STANDARDS corpus by one field -- one call discovers which values have genuinely relevant content AND fetches each one's own top chunks together.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("dimension", "string", "Which field to break down by: document_type, issai_number, layer, audit_type, doc_id, or doc_title", required=True),
            ToolParameter("norm_filters", "object", "Normalized STANDARDS filter dict already established for this query", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_standards_chunks_by_group,
    ),
    "search_standards_asset_narrations": Tool(
        name="search_standards_asset_narrations",
        description="Vector-search table/figure descriptions in the STANDARDS corpus directly, independent of finding a covering text chunk first. Use when the query is specifically about what a diagram or table in a GUID/ISSAI document shows. Also use whenever a query asks to 'generate/give me/show me a sample <X>' where X is a named structural artifact (matrix, template, framework, model, flowchart) -- that's very often asking for a real figure/table that already exists in the corpus, which this tool ranks better than a plain search_standards_chunks call. Call this alongside search_standards_chunks for that shape of query, not only when the query literally says 'diagram' or 'table'.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized STANDARDS filter dict", required=False),
            ToolParameter("asset_type", "string", "Restrict to 'table' or 'figure' only", required=False),
            ToolParameter("top_k", "integer", "Max number of assets to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_standards_asset_narrations,
    ),
    "get_related_pronouncements": Tool(
        name="get_related_pronouncements",
        description="Traverse the real citation graph between STANDARDS pronouncements to find what a document builds on (direction='cites', climbing toward STANDARDS-P, the constitutional layer) or what depends on it (direction='cited_by'). THE way to answer 'what standards does this build on' genuinely -- a flat similarity search can't reconstruct that chain. Each result carries the related doc's layer/audit_type/citation_count and an excerpt of the actual citing text.",
        parameters=[
            ToolParameter("doc_id", "string", "The document id to trace from, exactly as it appears on a search hit", required=True),
            ToolParameter("direction", "string", "'cites', 'cited_by', or 'both' (default)", required=False, default="both"),
            ToolParameter("max_depth", "integer", "How many hops to traverse (default 2)", required=False, default=2),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_related_pronouncements,
    ),
    "normalize_ragcore_manuals_filters": Tool(
        name="normalize_ragcore_manuals_filters",
        description="Match raw entity values you extracted about CAG's own internal procedural audit manuals (doc_id, doc_title -- which manual) against the REAL values in the database. ALWAYS call this before finalizing ragcore_manuals_norm_filters when the query names a specific manual. Never invents a value that isn't real.",
        parameters=[
            ToolParameter("entities", "object", "Raw RAGCORE_manuals-related entities you extracted from the query, before DB matching", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=normalize_ragcore_manuals_filters,
    ),
    "search_ragcore_manuals_chunks": Tool(
        name="search_ragcore_manuals_chunks",
        description="Vector-search CAG's own internal procedural audit manuals (NOT country audit findings, NOT international standards -- CAG's own how-to-audit guidance for its own auditors) for the given query text, honoring normalized metadata filters (doc_id, doc_title, published_on, section_level, has_table, has_figure). Returns full chunk content directly -- no key-summary split, no attached assets.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized RAGCORE_manuals filter dict from normalize_ragcore_manuals_filters", required=False),
            ToolParameter("top_k", "integer", "Max number of chunks to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_ragcore_manuals_chunks,
    ),
    "get_ragcore_manuals_chunk_content": Tool(
        name="get_ragcore_manuals_chunk_content",
        description="Fetch the full content of one specific RAGCORE_manuals chunk by doc_id and chunk_id.",
        parameters=[
            ToolParameter("doc_id", "string", "The chunk's document id, exactly as returned in a search hit", required=True),
            ToolParameter("chunk_id", "string", "The chunk's chunk_id within that document", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_ragcore_manuals_chunk_content,
    ),
    "search_ragcore_manuals_chunks_by_group": Tool(
        name="search_ragcore_manuals_chunks_by_group",
        description="For a query asking for a BREAKDOWN across CAG's manuals by one field (typically doc_title, comparing how each manual treats a topic) -- one call discovers which values have genuinely relevant content AND fetches each one's own top chunks together.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("dimension", "string", "Which field to break down by: doc_id, doc_title, published_on, or section_level", required=True),
            ToolParameter("norm_filters", "object", "Normalized RAGCORE_manuals filter dict already established for this query", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_ragcore_manuals_chunks_by_group,
    ),
    "normalize_envaudit_filters": Tool(
        name="normalize_envaudit_filters",
        description="Match raw entity values you extracted about the ENVAUDIT environmental-audit corpus (country, sai_name, doc_type, audit_type, publication_year, publication_month, doc_id, doc_title, section_level, domain, domain_code) against the REAL values in the database. domain is ENVAUDIT-specific (a thematic category of environmental audit, matched against the real values) -- ALWAYS call this before finalizing envaudit_norm_filters. Never invents a value that isn't real.",
        parameters=[
            ToolParameter("entities", "object", "Raw ENVAUDIT-related entities you extracted from the query, before DB matching", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=normalize_envaudit_filters,
    ),
    "search_envaudit_chunks": Tool(
        name="search_envaudit_chunks",
        description="Vector-search the ENVAUDIT environmental-audit corpus for the given query text, honoring normalized filters (country, sai_name, doc_type, audit_type, publication_year, doc_id, doc_title, domain, domain_code). Every hit with has_table=true or has_figure=true already includes its real table/figure content under 'assets'.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized ENVAUDIT filter dict from normalize_envaudit_filters", required=False),
            ToolParameter("top_k", "integer", "Max number of chunks to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_envaudit_chunks,
    ),
    "search_envaudit_chunks_by_group": Tool(
        name="search_envaudit_chunks_by_group",
        description="For a ENVAUDIT query asking for a BREAKDOWN by some dimension (e.g. by country or by domain) -- call this INSTEAD of calling search_envaudit_chunks once per value. One call discovers which values of that dimension have genuinely relevant content AND fetches each one's own top chunks together, so no value gets starved out by another's marginally-higher score. Returns groups, each with its own hits already shaped like search_envaudit_chunks' hits (assets included).",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("dimension", "string", "Which field to break down by: country, sai_name, doc_type, audit_type, domain, domain_code, publication_year, publication_month, doc_id, doc_title, or section_level", required=True),
            ToolParameter("norm_filters", "object", "Normalized ENVAUDIT filter dict already established for this query (narrows the candidate pool before grouping)", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_envaudit_chunks_by_group,
    ),
    "get_envaudit_chunk_content": Tool(
        name="get_envaudit_chunk_content",
        description="Fetch the full content of one specific ENVAUDIT chunk by doc_id and chunk_id.",
        parameters=[
            ToolParameter("doc_id", "string", "The chunk's document id, exactly as returned in a search hit", required=True),
            ToolParameter("chunk_id", "string", "The chunk's chunk_id within that document, exactly as returned in a search hit", required=True),
        ],
        tool_type=ToolType.CUSTOM,
        function=get_envaudit_chunk_content,
    ),
    "search_envaudit_asset_narrations": Tool(
        name="search_envaudit_asset_narrations",
        description="Vector-search table/figure descriptions in the ENVAUDIT corpus directly, independent of finding a covering text chunk first. Use when the query is specifically about what a chart/table in an environmental audit report shows, or for 'generate/give me a sample <X>' queries where X is a real structural artifact likely to already exist as a figure/table.",
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized ENVAUDIT filter dict", required=False),
            ToolParameter("asset_type", "string", "Restrict to 'table' or 'graph' only", required=False),
            ToolParameter("top_k", "integer", "Max number of assets to return", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_envaudit_asset_narrations,
    ),
    "search_all_corpora_chunks": Tool(
        name="search_all_corpora_chunks",
        description=(
            f"Content search across ALL {_group_corpus_count_description()} currently-ingested corpora at once (RAGCORE country audit "
            "reports, STANDARDS standards/GUID/STANDARDS-P, ENVAUDIT environmental-audit reports, plus every currently-ingested "
            f"working-group reference corpus -- right now that's {_group_corpus_codes_description()}, discovered live from the "
            "database, not a fixed list), pooled into one combined, re-ranked result -- the DEFAULT choice for a content-type query "
            "instead of guessing which single corpus to search, since a topic-based guess can miss real content filed under an "
            "unexpected corpus. Pass whichever of norm_filters/standards_norm_filters/envaudit_norm_filters you actually have real values "
            "for. With no filters, every corpus is searched. With filters, only the corpora you gave filters to are searched -- a "
            "corpus that can't apply your scope is left out rather than searched unscoped. Each hit carries source_corpus so you "
            "know which corpus it came from."
        ),
        parameters=[
            ToolParameter("query_text", "string", "Search query text (embedded automatically)", required=True),
            ToolParameter("norm_filters", "object", "Normalized RAGCORE filter dict from normalize_filters", required=False),
            ToolParameter("standards_norm_filters", "object", "Normalized STANDARDS filter dict from normalize_standards_filters", required=False),
            ToolParameter("envaudit_norm_filters", "object", "Normalized ENVAUDIT filter dict from normalize_envaudit_filters", required=False),
            ToolParameter("top_k", "integer", "Max number of chunks to return after merging all three corpora", required=False),
        ],
        tool_type=ToolType.CUSTOM,
        function=search_all_corpora_chunks,
    ),
}

# Redesigned tool-set split (previous version had filter normalization as a
# deterministic Python step ragcore_pipeline.py called between agent stages,
# and search/retrieval living in the synthesizer). Per explicit direction:
# nothing after query_type classification should be pipeline-level Python
# glue -- every remaining decision is a real tool call an agent makes
# itself:
#   understander_agent -> normalize_filters : entity extraction is the
#     agent's own reasoning; matching those raw values against real
#     document_metadata/audit_chunks values is now a tool call it makes
#     itself, not a separate step ragcore_pipeline.py runs after the agent.
#   executor_agent -> EXECUTES the retrieval: search_chunks (cosine-similarity ranked
#     retrieval against the filtered set), get_chunk_content (the
#     key-summary -> full-text "switch diversion" for chunks it judges
#     relevant), get_chunk_assets (explicit real table/figure image/HTML/
#     narration lookup for any top-scored hit with has_table/has_figure
#     true -- search_chunks auto-attaches this too, but the executor can
#     always call it directly), search_asset_narrations, get_document_count,
#     calculate_* (unchanged), list_minio_files.
#   synthesizer_agent -> no tools. It receives the executor's fully
#     assembled evidence (chunks + real attached assets/narrations)
#     directly in its prompt and writes the final answer from that --
#     pure summarization, no retrieval of its own. This also fully
#     eliminates the tool-calling repetition-loop failure mode for this
#     stage (see module docstring on temperature-0 greedy decoding
#     getting stuck) since there's no multi-turn loop left to get stuck in.
_UNDERSTANDER_TOOLS: list[str] = ["normalize_filters", "normalize_standards_filters", "normalize_envaudit_filters", "normalize_ragcore_manuals_filters"]

# Three corpus-scoped executor tool bags, kept SEPARATE (not one flat list)
# -- a real per-query classify_corpus_llm judgment call (ragcore_pipeline.py)
# decides whether a turn needs the RAGCORE bag, the STANDARDS bag, the ENVAUDIT
# bag, or any combination, and build_executor_tool_processor's corpora=
# param registers accordingly. This is a deliberately different design
# from the now-removed query_type-based scoping within RAGCORE alone (see
# the comment below): RAGCORE/STANDARDS/ENVAUDIT are genuinely different databases
# with disjoint schemas, not variations of one corpus, so routing between
# them is a real reduction in wasted tool-schema tokens, not a repeat of
# the mistake that was removed (a fixed rule silently hiding tools a MIXED
# query needed -- classify_corpus_llm is explicitly allowed to return any
# combination).
_RAGCORE_EXECUTOR_TOOLS = [
    "search_chunks_by_group", "search_chunks",
    "search_asset_narrations", "list_minio_files",
]
_STANDARDS_EXECUTOR_TOOLS = [
    "search_standards_chunks_by_group", "search_standards_chunks",
    "search_standards_asset_narrations", "get_related_pronouncements",
]
_ENVAUDIT_EXECUTOR_TOOLS = [
    "search_envaudit_chunks_by_group", "search_envaudit_chunks", "search_envaudit_asset_narrations",
]
_RAGCORE_MANUALS_EXECUTOR_TOOLS = [
    "search_ragcore_manuals_chunks_by_group", "search_ragcore_manuals_chunks",
]
# get_document_count is corpus-agnostic (takes corpus="ragcore"/"standards"/
# "envaudit" as an argument, see its own docstring for why this is ONE tool
# rather than three separately-named ones) -- always available regardless
# of which corpus bag(s) got registered, same as the calculate_* tools.
# search_all_corpora_chunks is here for the same reason, and for a
# stronger one: classify_corpus_llm's per-query topic guess about which
# corpus bag to register can itself be wrong (see that tool's own
# docstring for the real, confirmed Poland/phishing/ENVAUDIT case) -- so
# content search no longer depends on that guess being right. The
# single-corpus search tools below stay available too, for when the
# executor already knows with certainty which one corpus is relevant.
#
# get_chunk_content/get_chunk_assets/get_standards_chunk_content/
# get_envaudit_chunk_content moved here too (out of their old per-corpus
# bags) for the exact same reason: a hit returned by search_all_corpora_
# chunks can come from ANY of the three corpora regardless of which
# bag(s) classify_corpus_llm registered, so the "divert to full text"/
# asset-lookup step for that hit needs to work no matter which corpus it
# turned out to be from -- gating these behind the same routing guess that
# search_all_corpora_chunks exists to route around would just move the
# blind spot one step later instead of removing it.
# Schema-agnostic post-retrieval math -- named separately (not just inline
# in _SHARED_EXECUTOR_TOOLS below) because these are the ONE subset of
# _SHARED_EXECUTOR_TOOLS that's still safe to hand the executor even when
# every corpus-search tool is deliberately withheld (see
# build_executor_tool_processor's restrict_to_live=True path) -- they
# operate on whatever numbers are already in front of the model, not on
# a live DB connection to either corpus.
_CALCULATION_TOOLS = [
    "calculate_aggregate_statistics", "calculate_financial_metrics",
    "calculate_variance_deviation", "apply_threshold_analysis", "calculate_rates_and_percentages",
]
_SHARED_EXECUTOR_TOOLS = [
    "get_document_count", "get_document_count_by_group", "search_all_corpora_chunks", "get_full_document",
    # intersect_search_results is corpus-agnostic (can span two different
    # corpora in one call, e.g. ragcore+envaudit): it doesn't belong to one corpus's tool bag.
    "intersect_search_results",
    # get_chunk_content is now the ONE "fetch full chunk text" tool, auto-
    # routing by doc_id across every corpus (see its own docstring/the
    # _fetch_chunk_content_routed block above it) -- get_standards_chunk_
    # content/get_envaudit_chunk_content are no longer separately registered
    # here (still exist as plain functions, called internally by the
    # router). Confirmed live as a real, repeated, expensive bug this
    # fixes: with 4 near-identical "fetch chunk" tools and no corpus hint
    # in any of their descriptions, the executor regularly picked the
    # WRONG one (e.g. calling the RAGCORE-only get_chunk_content on an
    # STANDARDS doc_id), which either raised a raw DB type error or
    # silently returned None as a false "success" -- then retried the
    # same wrong call up to 6 times in one turn. One tool that can't be
    # picked wrong removes the whole failure class, not just this one
    # instance of it.
    "get_chunk_content", "get_chunk_assets",
    *_CALCULATION_TOOLS,
]
# Back-compat alias -- some callers/tests may still import the flat name;
# keep it meaning "everything", matching the pre-routing behavior.
_EXECUTOR_TOOLS = _RAGCORE_EXECUTOR_TOOLS + _STANDARDS_EXECUTOR_TOOLS + _ENVAUDIT_EXECUTOR_TOOLS + _SHARED_EXECUTOR_TOOLS
_SYNTHESIZER_TOOLS: list[str] = []

# NOTE on the RAGCORE-internal query_type (content/count/calculate) --
# distinct from the corpus routing above: it used to ALSO scope which
# tools the executor could see (a "count" query got only
# get_document_count, etc.) -- REMOVED, because a hardcoded
# query_type -> tool-list mapping can't represent a query that's genuinely
# more than one type at once (e.g. document count AND findings AND a
# calculation together). Within the RAGCORE bag (and within the STANDARDS bag),
# tool AVAILABILITY and ACTIVATION are still both the executor's own
# judgment call, every time -- it sees every tool ITS assigned corpus/corpora
# bag contains and decides itself which to call. Corpus routing above is a
# different axis: RAGCORE and STANDARDS are different databases, so scoping
# BETWEEN them is a real reduction in wasted schema tokens, not the same
# mistake as scoping within one corpus by query_type -- classify_corpus_llm
# is explicitly allowed to return both corpora for a genuinely mixed query,
# same non-silent-exclusion guarantee the query_type removal was about.


def _build_processor(
    tool_names: list[str],
    parallel: bool,
    num_parallel: int,
    timeout_per_tool: float,
    extra_tools: dict[str, "Tool"] | None = None,
) -> ToolProcessor:
    processor = ToolProcessor(parallel=parallel, num_parallel=num_parallel, timeout_per_tool=timeout_per_tool)
    for name in tool_names:
        processor.add_tool(_ALL_TOOLS[name])
    for tool in (extra_tools or {}).values():
        processor.add_tool(tool)
    return processor


# ═══════════════════════════════════════════════════════════════════════════
# Live-ingestion tools — NOT in _ALL_TOOLS (see below for why)
#
# Every other tool in this file is a static, module-level Tool() built once
# at import time -- safe, because none of them need per-request identity;
# tenancy for the CORPUS tables is enforced by norm_filters the LLM itself
# supplies (country/doc_id/etc., never a security boundary). Live-doc tools
# are different: user_id/session_id MUST come from the verified session,
# never from an LLM-supplied argument (a hallucinated or adversarial
# user_id would read another user's uploaded document) -- see the
# live-ingestion plan's SECURITY section.
#
# So these Tool objects are built FRESH per request, by _build_live_tools,
# called from build_executor_tool_processor(live_scope=(user_id,
# session_id)) -- (user_id, session_id) is closed over in each inner
# function below at BUILD time, never accepted as a tool parameter. This
# mirrors how get_executor_agent() already rebuilds a whole ToolProcessor
# per query (ragcore_agents.py) -- one more per-request construction, not a
# new pattern.
# ═══════════════════════════════════════════════════════════════════════════

_LIVE_TURN_QUESTION: dict = {}


def set_live_question(live_scope: tuple, question: str) -> None:
    """The user's own question for this turn, kept per (user, session) so a full read of an uploaded document can choose its
    passages by it (the executor's tool call carries only a document id)."""
    if live_scope is not None:
        _LIVE_TURN_QUESTION[tuple(live_scope)] = question


def _build_live_tools(user_id: int, session_id: int | None) -> dict[str, "Tool"]:
    def list_live_documents_impl() -> list[dict]:
        # ALL of this user's ready-or-in-progress documents, across every
        # session they've ever uploaded into -- not just this one. Fixed
        # from session-only scoping after a confirmed-live recurring bug:
        # a user uploads a document, starts a NEW chat, then asks about
        # "the report" -- with session-only listing, this tool (and every
        # search tool) saw nothing, so the executor had no way to even
        # discover the document existed, let alone offer to attach it. See
        # attach_live_document below -- this is the discovery half of that
        # fix, each row's own "session_id" field tells the caller which
        # ones are already usable in THIS conversation (== the closed-over
        # session_id) vs. need attach_live_document first.
        from ragcore.live import live_db
        docs = live_db.list_documents(user_id, None)
        for d in docs:
            d["in_this_session"] = d.get("session_id") == session_id
        return docs

    def attach_live_document_impl(filename: str | None = None, doc_id: str | None = None) -> dict:
        # Looks up a document the user uploaded in an EARLIER session (found
        # via list_documents, status=ready, in_this_session=false) -- but no
        # longer re-scopes it into THIS session. That silent cross-session
        # re-scoping (this tool used to call live_db.rescope_document_session,
        # the same mechanism the sha256-dedup path also used) was CONFIRMED
        # LIVE to cause real cross-chat contamination: the executor could
        # decide on its own, from a vague reference like "the report," that
        # the user meant a document from a completely unrelated past
        # conversation, silently pull it into the current one, and in doing
        # so remove it from the session it was actually in use in -- a user
        # in one chat had their query answered from a document that had
        # quietly migrated out of a DIFFERENT chat they'd been using it in.
        # A document now stays scoped to the session it was uploaded into
        # for its whole life; this tool tells the model such a document
        # exists so it can tell the USER to re-upload it into this chat
        # (a couple of clicks) rather than silently acting on their behalf.
        from ragcore.live import live_db
        if not filename and not doc_id:
            return {"success": False, "error": "must provide filename or doc_id"}
        docs = [d for d in live_db.list_documents(user_id, None) if d.get("status") == "ready"]
        match = None
        if doc_id:
            match = next((d for d in docs if str(d.get("doc_id")) == doc_id), None)
        if match is None and filename:
            fl = filename.strip().lower()
            match = next((d for d in docs if (d.get("filename") or "").lower() == fl), None) \
                or next((d for d in docs if fl in (d.get("filename") or "").lower()), None)
        if match is None:
            return {
                "success": False,
                "error": "no matching ready document found for this user",
                "available_documents": [d.get("filename") for d in docs],
            }
        if match.get("session_id") != session_id:
            return {
                "success": False,
                "error": "found, but uploaded in a different chat session -- ask the user to re-upload it into THIS chat; it cannot be attached automatically",
                "filename": match.get("filename"),
            }
        return {"success": True, "doc_id": str(match["doc_id"]), "filename": match.get("filename")}

    def search_live_chunks_impl(query_text: str = "", doc_id: str | None = None, top_k: int | None = None) -> list[dict]:
        from ragcore.live import live_db
        vec = None
        if query_text:
            try:
                from ragcore.core.llm_client import get_embedding
                vec = get_embedding(query_text)
            except Exception:
                logger.warning("search_live_chunks: embedding failed, falling back to FTS-only", exc_info=True)
        # top_k default is live_db.search_live_chunks's own (30, raised
        # from a stale 8 -- see that function's docstring) -- passing
        # top_k=None through explicitly would NOT trigger that default
        # (Python only applies a parameter default when the arg is
        # omitted, not when None is passed), and would instead disable
        # truncation entirely via [:None] slicing -- omit the kwarg
        # outright when the executor didn't specify one.
        kwargs = {"top_k": top_k} if top_k is not None else {}
        return live_db.search_live_chunks(user_id, session_id, query_text, vec, doc_id=doc_id, **kwargs)

    def _other_session_doc_error(doc_id: str) -> ValueError | None:
        # Confirmed live as a real gap: get_chunk/get_all_chunks used to take
        # no session_id at all, filtering only on (doc_id, user_id) -- so a
        # doc_id discovered via list_live_documents (which deliberately lists
        # EVERY session's documents, each flagged in_this_session for display
        # purposes only) could be read in full here even when it belonged to
        # a completely different chat, bypassing both attach_live_document's
        # own cross-session refusal and search_live_chunks's session filter
        # entirely -- the exact cross-chat contamination those two were
        # fixed to prevent, just reachable through a third, unguarded tool.
        # Mirrors attach_live_document_impl's own lookup-and-explain shape.
        from ragcore.live import live_db
        docs = [d for d in live_db.list_documents(user_id, None) if str(d.get("doc_id")) == doc_id]
        if docs and docs[0].get("session_id") != session_id:
            return ValueError(
                f"doc_id {doc_id!r} ({docs[0].get('filename')!r}) was uploaded in a different chat "
                f"session -- ask the user to re-upload it into THIS chat; it cannot be read from here."
            )
        return None

    def get_live_chunk_content_impl(doc_id: str, chunk_id: int) -> dict | None:
        from ragcore.live import live_db
        row = live_db.get_chunk(doc_id, user_id, chunk_id, session_id=session_id)
        if row is None:
            err = _other_session_doc_error(doc_id)
            if err:
                raise err
        return row

    def get_full_live_document_impl(doc_id: str) -> list[dict]:
        from ragcore.live import live_db
        chunks = live_db.get_all_chunks(doc_id, user_id, session_id=session_id)
        if not chunks:
            err = _other_session_doc_error(doc_id)
            if err:
                raise err
        # Confirmed live as a real, concrete failure: a 97-page uploaded
        # handbook has 1,132 chunks -- serializing every one of them into
        # the synthesizer's single completion sent 282,581 tokens against a
        # 131,072-token context window, the call failed outright, and the
        # pipeline's own error-recovery path then answered from unrelated
        # corpus content instead ("There are 2 audit documents for South
        # Africa") -- a completely wrong answer with no visible sign
        # anything had gone wrong. Unlike get_full_document (corpus docs,
        # confirmed to always fit), a live upload's size is unbounded and
        # unverified ahead of time, so this can't rely on the same "never
        # actually fires" assumption. Failing loudly here, BEFORE the
        # synthesizer ever sees it, converts that silent wrong-answer into a
        # visible tool error the executor can react to (fall back to a
        # targeted search_live_chunks instead) -- same reasoning as this
        # project's other "silent success is worse than a visible failure"
        # fixes. 400 chosen as the ceiling since search_live_chunks's own
        # docstring already documents 400+ chunks as the top of the normal
        # range for a real uploaded document -- this only rejects the
        # genuine outliers beyond that.
        if config.RAGCORE_LIVE_BOUNDED_READ:
            from ragcore.core.llm_client import get_embedding
            question = _LIVE_TURN_QUESTION.get((user_id, session_id)) or ""
            vec = get_embedding(question) if question else None
            result = live_db.read_within_budget(doc_id, user_id, session_id, question, vec,
                                                3 * config.RAGCORE_LIVE_READ_BUDGET_TOKENS)
            for c in result["chunks"]:
                c["_live_read_note"] = result["note"]
            return result["chunks"]
        if len(chunks) > 400:
            raise ValueError(
                f"this document has {len(chunks)} chunks -- too many to read in full at once "
                f"(context limit). Use search_live_chunks with a high top_k (e.g. 80-150) "
                f"instead, or narrow the request to one section/topic."
            )
        return chunks

    def search_live_asset_narrations_impl(
        query_text: str = "", doc_id: str | None = None, asset_type: str | None = None, top_k: int | None = None,
    ) -> list[dict]:
        from ragcore.live import live_db
        from ragcore.core.llm_client import get_embedding
        vec = get_embedding(query_text) if query_text else None
        return live_db.search_live_asset_narrations(user_id, session_id, vec, doc_id=doc_id, asset_type=asset_type, top_k=top_k or 8)

    def list_live_requirements_impl(doc_id: str, module: str | None = None, req_type: str | None = None) -> list[dict]:
        from ragcore.live import live_db
        return live_db.list_requirements(doc_id, user_id, module=module, req_type=req_type)

    def generate_adm_impl(doc_id: str) -> dict:
        from adm.orchestrate import run_adm_generation
        return run_adm_generation(doc_id, user_id, session_id)

    return {
        "list_live_documents": Tool(
            name="list_live_documents",
            description="Lists ALL live-ingested documents this user has ever uploaded (any status, any past conversation) -- not just this one, and not just requirements-style documents (a RAGCORE handbook, an audit report, or any other upload is included just the same as an FRS). Each entry has 'in_this_session': true if it's usable here; false means it was uploaded in a DIFFERENT chat and stays scoped to that chat for its whole life -- it can never be attached to this one, only re-uploaded here. Call this whenever the user references 'the uploaded document'/'the report'/'this document' and no document is yet usable in the current conversation, so you can tell them a matching document exists but needs to be re-uploaded into THIS chat -- do not claim it can just be attached.",
            parameters=[],
            tool_type=ToolType.CUSTOM,
            function=list_live_documents_impl,
        ),
        "attach_live_document": Tool(
            name="attach_live_document",
            description="Checks whether a document the user is referring to by name/topic is ALREADY usable in this session. If it matches a document uploaded in THIS session, returns success with its doc_id. If it only matches one from a DIFFERENT, earlier conversation, it does NOT attach it (documents stay permanently scoped to the session they were uploaded into) -- it returns success=false so you can tell the user that document exists but needs to be re-uploaded into this chat. Match by filename (fuzzy, case-insensitive) or exact doc_id.",
            parameters=[
                ToolParameter("filename", "string", "Filename or partial filename to match against the user's past uploads (from list_live_documents)", required=False),
                ToolParameter("doc_id", "string", "Exact doc_id to attach, if already known from list_live_documents", required=False),
            ],
            tool_type=ToolType.CUSTOM,
            function=attach_live_document_impl,
        ),
        "search_live_chunks": Tool(
            name="search_live_chunks",
            description="Hybrid (vector + full-text) search over the user's uploaded live document(s) -- whatever they actually uploaded (an FRS/SRS, a standards handbook, an audit report, any PDF), not the audit-standards corpus. Use this whenever the user's question is about what THEIR uploaded document says, never for audit criteria or standards -- use search_all_corpora_chunks/search_chunks for those. Default top_k=30 -- for a NARROW question (\"what does it say about X\") that default is already plenty. For a BROAD request (\"summarise the document\", \"give me an overview\", \"what are all the requirements\") pass a substantially higher top_k -- the search space here is ONE document, not the whole corpus, and real uploaded documents range from under 10 to 400+ chunks, so the default alone can miss most of a large document's content on a broad ask.",
            parameters=[
                ToolParameter("query_text", "string", "Search query text", required=True),
                ToolParameter("doc_id", "string", "Restrict to one specific uploaded document's doc_id (from list_live_documents); omit to search across every live document in this conversation", required=False),
                ToolParameter("top_k", "integer", "Max number of chunks to return -- raise well above the default 30 for a broad summarise/overview request on a large document (see tool description)", required=False),
            ],
            tool_type=ToolType.CUSTOM,
            function=search_live_chunks_impl,
        ),
        "get_live_chunk_content": Tool(
            name="get_live_chunk_content",
            description="Fetches the full content of one specific chunk from a live-uploaded document by (doc_id, chunk_id) -- the 'switch diversion' full-text fetch for a live-doc hit, same pattern as get_chunk_content for the corpus.",
            parameters=[
                ToolParameter("doc_id", "string", "The live document's doc_id", required=True),
                ToolParameter("chunk_id", "integer", "The chunk_id to fetch", required=True),
            ],
            tool_type=ToolType.CUSTOM,
            function=get_live_chunk_content_impl,
        ),
        "get_full_live_document": Tool(
            name="get_full_live_document",
            description="Every chunk of ONE uploaded live document, in true reading order -- NOT a search: no query_text, no relevance ranking. Use this instead of search_live_chunks whenever the user asks for the document's actual content broadly/completely/verbatim (\"give me the findings and recommendations from this report\", \"summarise the whole document\", \"list every requirement's context\") rather than what it says about one narrow topic. Prefer this over raising search_live_chunks's top_k for that kind of request -- a similarity/FTS search can rank short section-header stub chunks (a heading's own one-line intro) above the actual substantive sibling chunks holding the real content, so a bigger top_k alone does not reliably return everything; reading in order does.",
            parameters=[
                ToolParameter("doc_id", "string", "The live document's doc_id", required=True),
            ],
            tool_type=ToolType.CUSTOM,
            function=get_full_live_document_impl,
        ),
        "search_live_asset_narrations": Tool(
            name="search_live_asset_narrations",
            description="Searches the VLM-generated descriptions of tables, diagrams, and photos extracted from the user's uploaded live document(s) -- e.g. to find an architecture diagram or data-flow diagram by what it depicts.",
            parameters=[
                ToolParameter("query_text", "string", "What kind of table/diagram/photo to look for", required=True),
                ToolParameter("doc_id", "string", "Restrict to one specific uploaded document", required=False),
                ToolParameter("asset_type", "string", "Restrict to 'table', 'graph', or 'photo'", required=False),
                ToolParameter("top_k", "integer", "Max results", required=False),
            ],
            tool_type=ToolType.CUSTOM,
            function=search_live_asset_narrations_impl,
        ),
        "list_live_requirements": Tool(
            name="list_live_requirements",
            description="Lists the extracted requirement inventory (each requirement with its own identifier) for one uploaded live document, when it has one -- use this for questions asking which requirements a document has or lists, rather than free-text search. Returns empty for a document that was never a requirements-style upload in the first place (a handbook, report, or standard genuinely has no requirement inventory to list) -- that's an expected, correct result, not a failure.",
            parameters=[
                ToolParameter("doc_id", "string", "The live document's doc_id", required=True),
                ToolParameter("module", "string", "Restrict to one module/subsystem", required=False),
                ToolParameter("req_type", "string", "Restrict to 'functional', 'non_functional', 'business', 'use_case', 'specification', or 'system'", required=False),
            ],
            tool_type=ToolType.CUSTOM,
            function=list_live_requirements_impl,
        ),
        "generate_adm": Tool(
            name="generate_adm",
            description="Generates (or regenerates) the full Audit Design Matrix with test cases for one uploaded live document -- derives audit areas from its requirements, retrieves matching audit criteria from the standards corpus for each area, and produces ADM rows with test cases, risk scoring, and coverage/gap analysis. This is a multi-step, potentially slow operation (one LLM call per audit area) -- call it when the user explicitly asks for the ADM/checklist/test cases to be built or regenerated, not as a side effect of an ordinary question. Returns the full matrix; the user can also download it as Excel/Word from the UI without calling this tool again once it's been generated.",
            parameters=[
                ToolParameter("doc_id", "string", "The live document's doc_id to generate the ADM for", required=True),
            ],
            tool_type=ToolType.CUSTOM,
            function=generate_adm_impl,
        ),
    }


def build_understander_tool_processor(
    parallel: bool = config.RAGCORE_PARALLEL_TOOLS_ENABLED,
    num_parallel: int = config.RAGCORE_PARALLEL_TOOL_WORKERS,
    timeout_per_tool: float = config.RAGCORE_TOOL_TIMEOUT_SECONDS,
) -> ToolProcessor:
    """Entity extraction is the understander's own reasoning; normalize_filters
    is the one tool it calls to match those raw values against real DB
    values (see _UNDERSTANDER_TOOLS above for the full redesign rationale)."""
    processor = _build_processor(_UNDERSTANDER_TOOLS, parallel, num_parallel, timeout_per_tool)
    logger.info("build_understander_tool_processor → %d tools registered", len(processor.list_tools()))
    return processor


def build_executor_tool_processor(
    parallel: bool = config.RAGCORE_PARALLEL_TOOLS_ENABLED,
    num_parallel: int = config.RAGCORE_PARALLEL_TOOL_WORKERS,
    timeout_per_tool: float = config.RAGCORE_TOOL_TIMEOUT_SECONDS,
    query_type: str | None = None,
    corpora: list[str] | None = None,
    live_scope: tuple[int, int | None] | None = None,
    restrict_to_live: bool = False,
    exclude_tools: list[str] | None = None,
) -> ToolProcessor:
    """The executor both plans/finalizes its retrieval strategy AND
    actually executes it, within whichever corpus bag(s) `corpora` selects:
    'ragcore' -> _RAGCORE_EXECUTOR_TOOLS, 'standards' -> _STANDARDS_EXECUTOR_TOOLS,
    'envaudit' -> _ENVAUDIT_EXECUTOR_TOOLS, any combination -> their union.
    _SHARED_EXECUTOR_TOOLS (the calculate_* tools) are always included
    regardless -- they're schema-agnostic post-retrieval analysis, not
    corpus-specific.

    corpora comes from ragcore_pipeline's classify_corpus_llm step (a real
    per-query judgment call, not a hardcoded rule) -- defaults to
    ["ragcore"] if not given, preserving this pipeline's original behavior
    for any caller that hasn't been updated to pass it yet. Pass every
    corpus the query genuinely needs (e.g. ["ragcore", "envaudit"] for a query
    comparing a RAGCORE IT-audit report against ENVAUDIT environmental-audit
    practice), per classify_corpus_llm's own decision -- never silently
    narrowed to one.

    live_scope=(user_id, session_id), when given, registers the live-doc
    tools (search_live_chunks, generate_adm, etc.) built fresh for THIS
    identity via _build_live_tools -- see that function's docstring for
    why these can't be static _ALL_TOOLS entries. Callers (ragcore_pipeline.
    run_pipeline) should pass this whenever the session has at least one
    `ready` live document, REGARDLESS of what `corpora` classify_corpus_llm
    picked -- whether a document was uploaded is a fact, not a topic guess,
    same reasoning _SHARED_EXECUTOR_TOOLS/search_all_corpora_chunks are
    always registered rather than being routed by the corpus classifier
    (see the comment above _SHARED_EXECUTOR_TOOLS).

    query_type is accepted for logging/signature compatibility only -- it
    no longer scopes tools (see the NOTE above _build_processor for why
    that RAGCORE-internal scoping was removed; corpus routing is a separate,
    intentional axis, not a reinstatement of it). Within whichever bag(s)
    got registered, the executor still decides itself which tool to call.

    restrict_to_live=True is the hard, tool-availability-level enforcement
    of "answer from the uploaded document only, don't search the corpus"
    (see ragcore_pipeline.classify_live_intent_llm) -- when set, EVERY
    corpus-search tool (search_chunks, search_all_corpora_chunks,
    get_document_count, get_chunk_content, all three corpora's bags, etc.)
    is withheld regardless of `corpora`, leaving only the schema-agnostic
    calculate_* tools plus whatever live_scope registers. This is
    deliberately NOT just a prompt instruction: an LLM told "don't use
    tool X" in a system prompt can still call it, especially under a
    misleading or adversarial user query; a tool that was never handed to
    the ToolProcessor at all cannot be called no matter what the model
    decides. `corpora` is accepted but ignored in this mode -- passing
    both is not a contradiction the caller needs to avoid, restrict_to_live
    simply wins.

    exclude_tools: same "withhold at registration, don't just ask nicely"
    reasoning as restrict_to_live, for a narrower case -- ragcore_pipeline's
    deterministic multi-search pre-fetch (_run_deterministic_multi_search)
    already ran every generated query's search itself; a prompt instruction
    telling the executor not to repeat those exact calls was confirmed
    live NOT to hold (it searched them again anyway, doubling the cost the
    pre-fetch was meant to save). Passing the raw search tool names here
    instead makes repeating them structurally impossible, while every
    other tool (get_full_document, get_related_pronouncements, asset
    lookups, get_document_count, calculate_*, ...) stays available for
    genuinely unpredictable residual work the pre-fetch couldn't cover."""
    corpora = corpora or ["ragcore"]
    if restrict_to_live:
        tool_names: list[str] = list(_CALCULATION_TOOLS)
    else:
        tool_names = list(_SHARED_EXECUTOR_TOOLS)
        if "ragcore" in corpora:
            tool_names += _RAGCORE_EXECUTOR_TOOLS
        if "standards" in corpora:
            tool_names += _STANDARDS_EXECUTOR_TOOLS
        if "envaudit" in corpora:
            tool_names += _ENVAUDIT_EXECUTOR_TOOLS
        if "ragcore_manuals" in corpora:
            tool_names += _RAGCORE_MANUALS_EXECUTOR_TOOLS
    if exclude_tools:
        tool_names = [t for t in tool_names if t not in exclude_tools]
    live_tools = _build_live_tools(*live_scope) if live_scope is not None else None
    processor = _build_processor(tool_names, parallel, num_parallel, timeout_per_tool, extra_tools=live_tools)
    logger.info(
        "build_executor_tool_processor(query_type=%r, corpora=%s, live_scope=%s, restrict_to_live=%s) → %d tools registered",
        query_type, corpora, "set" if live_scope else None, restrict_to_live, len(processor.list_tools()),
    )
    return processor


def build_synthesizer_tool_processor(
    parallel: bool = config.RAGCORE_PARALLEL_TOOLS_ENABLED,
    num_parallel: int = config.RAGCORE_PARALLEL_TOOL_WORKERS,
    timeout_per_tool: float = config.RAGCORE_TOOL_TIMEOUT_SECONDS,
) -> ToolProcessor:
    """No tools -- the synthesizer is now a pure summarizer. All retrieval
    (search_chunks, get_chunk_content, get_chunk_assets, etc.) already
    happened in the executor stage; the synthesizer receives that fully
    assembled evidence directly in its prompt and writes the final answer
    from it, in a single completion (no tool-calling loop, so the
    temperature-0 repetition-loop failure mode this deployment has shown
    elsewhere can't happen here at all)."""
    processor = _build_processor(_SYNTHESIZER_TOOLS, parallel, num_parallel, timeout_per_tool)
    logger.info("build_synthesizer_tool_processor → %d tools registered", len(processor.list_tools()))
    return processor
