"""
registry.py -- the canonical metadata registry (registry_countries / registry_sais / registry_documents).

Two jobs:

1. RESOLVE what a user named into canonical values, in code, against the real registry: a country in any of
   its spellings, a supreme audit institution (by name, optionally within a country), an audit type. Nothing is
   guessed: a value that does not resolve is reported as unresolved and the caller decides (the pipeline does not
   filter on it, and says so). "National Audit Office" is the name of several countries' institutions, so a SAI
   name alone can resolve to more than one -- that is returned as ambiguous, never silently picked.

2. TURN attributes into a set of doc_ids (documents_matching). Searches then take that set as a filter
   (`doc_ids` in every corpus's norm_filters), so a country / SAI / year / audit-type filter is applied
   uniformly across every corpus's chunk table, whatever spelling that corpus stores.

Keeping it current: the registry is data, not code. add_document / add_sai / add_alias below are the only
write paths; every one validates its input against the registry's own rules and returns exactly what it
changed. The read cache is refreshed by refresh() (and expires on its own after REFRESH_SECONDS).
"""
from __future__ import annotations

import logging
import threading
import time

from ragcore.core import config

logger = logging.getLogger(__name__)

AUDIT_TYPES = ("financial", "compliance", "performance", "general")
DOCUMENT_KINDS = ("audit_report", "annual_report", "testimony", "standard", "principles", "guidance", "handbook",
                  "research_paper", "training_material", "reference")
REFRESH_SECONDS = 300

_lock = threading.Lock()
_cache: dict | None = None
_cache_at = 0.0


def norm(text) -> str:
    """Lower-case alphanumeric words, a leading 'the' dropped: 'The National Audit Office' == 'national audit office'."""
    words = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text or "")).split()
    if words and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def _query(sql: str, params=()) -> list[dict]:
    from ragcore.db.ragcore_db_client import _query as q
    return q(sql, list(params))


def _load() -> dict:
    countries = _query("SELECT country, aliases FROM registry_countries")
    sais = _query("SELECT id, country, canonical_name, aliases FROM registry_sais")
    country_by_alias: dict[str, str] = {}
    for c in countries:
        for spelling in [c["country"], *c["aliases"]]:
            country_by_alias[norm(spelling)] = c["country"]
    sai_by_alias: dict[str, list[dict]] = {}
    for s in sais:
        for spelling in {s["canonical_name"], *s["aliases"]}:
            entry = {"sai_id": s["id"], "country": s["country"], "canonical_name": s["canonical_name"]}
            bucket = sai_by_alias.setdefault(norm(spelling), [])
            if entry not in bucket:  # two spellings of one institution can normalise to the same key
                bucket.append(entry)
    families = {norm(r["f"]).replace(" ", ""): r["f"] for r in _query("SELECT DISTINCT pronouncement_family AS f FROM registry_documents WHERE pronouncement_family IS NOT NULL")}
    return {"country_by_alias": country_by_alias, "sai_by_alias": sai_by_alias, "countries": [c["country"] for c in countries], "families": families}


def _data() -> dict:
    global _cache, _cache_at
    with _lock:
        if _cache is None or time.time() - _cache_at > REFRESH_SECONDS:
            _cache, _cache_at = _load(), time.time()
        return _cache


def refresh() -> None:
    global _cache
    with _lock:
        _cache = None


# ── resolution ────────────────────────────────────────────────────────────────

def countries() -> list[str]:
    """Every country the registry knows, in its own spelling."""
    return list(_data()["countries"])


def resolve_country(text) -> str | None:
    return _data()["country_by_alias"].get(norm(text)) if text else None


def resolve_sai(text, country: str | None = None) -> list[dict]:
    """Every institution this name can mean; within `country` (any spelling) when it is given."""
    if not text:
        return []
    matches = _data()["sai_by_alias"].get(norm(text), [])
    if country:
        canonical = resolve_country(country) or country
        matches = [m for m in matches if m["country"] == canonical]
    return list(matches)


def resolve_document_family(text) -> str | None:
    """A pronouncement family as the registry stores it, from any spelling (case, hyphens, spaces)."""
    return _data()["families"].get(norm(text).replace(" ", "")) if text else None


def resolve_audit_type(text) -> str | None:
    t = norm(text)
    for a in AUDIT_TYPES:
        if t == a or t == f"{a} audit":
            return a
    return None


# ── attributes -> doc_ids ─────────────────────────────────────────────────────

def canonical_countries(doc_ids) -> list[str]:
    """The registry's one spelling of each country these documents come from. The corpora spell some countries
    differently ("UK" in one, "United Kingdom" in another) and file STANDARDS-body publications under "Global", so a
    country count over their own metadata double-counts and counts a non-country."""
    ids = sorted({str(d) for d in doc_ids or [] if d})
    if not ids:
        return []
    rows = _query("SELECT DISTINCT country FROM registry_documents WHERE doc_id = ANY(%s) AND country IS NOT NULL", [ids])
    return sorted(r["country"] for r in rows)


def publication_years(doc_ids) -> dict[str, int]:
    """{doc_id: publication year} from the registry, for the documents it has a year for. The per-corpus metadata
    tables lack years the registry holds (13 ENVAUDIT documents, confirmed 2026-11-01), so per-year counts read them here."""
    ids = sorted({str(d) for d in doc_ids or [] if d})
    if not ids:
        return {}
    rows = _query("SELECT doc_id, publication_year FROM registry_documents WHERE doc_id = ANY(%s) AND publication_year IS NOT NULL", [ids])
    return {r["doc_id"]: int(r["publication_year"]) for r in rows}


def flagged_documents(doc_ids, same_country: bool = True, limit: int = 40, countries=()) -> list[dict]:
    """Registry rows that carry a data flag -- a duplicate_of pointer, a needs_review remark, or a supersedes lineage --
    for `doc_ids`, for every other document of the same countries (so a duplicate whose own text never reached the
    answer is still seen), and for the documents these ones point at. Plain rows, nothing inferred."""
    ids = sorted({str(d) for d in doc_ids or [] if d})
    countries = sorted({c for c in countries or [] if c})
    if not ids and not countries:
        return []
    cols = "doc_id, country, title, duplicate_of, needs_review, supersedes"
    rows = _query(f"SELECT {cols} FROM registry_documents WHERE (doc_id = ANY(%s) OR duplicate_of = ANY(%s)"
                  + (" OR country IN (SELECT country FROM registry_documents WHERE doc_id = ANY(%s) AND country IS NOT NULL)"
                     " OR pronouncement_family IN (SELECT pronouncement_family FROM registry_documents WHERE doc_id = ANY(%s) AND pronouncement_family IS NOT NULL)" if same_country else "")
                  + " OR country = ANY(%s)"
                  + ") AND (duplicate_of IS NOT NULL OR needs_review IS NOT NULL OR supersedes IS NOT NULL) ORDER BY doc_id LIMIT %s",
                  [ids, ids] + ([ids, ids] if same_country else []) + [countries, limit])
    return rows


def documents_named_in(text: str, limit: int = 8) -> list[dict]:
    """The registry rows of documents whose id the text names. An id may be written with other separators or case
    ("GUID-5100", "guid 5100") or only by its leading part ("BOS-POAPPD" for BOS-POAPPD-379066786): ids are compared
    with separators removed, and a leading part must be at least 6 characters so it cannot match by accident."""
    import re
    seen, rows = set(), []
    toks = (re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+", text or "")        # BOS-POAPPD, GUID-5100, ISSAI_100
            + re.findall(r"\b[A-Za-z]{3,8}\s\d{3,}\b", text or "")                # GUID 5100
            + re.findall(r"\b[A-Za-z]{3,8}\d{2,}\b", text or ""))                  # GUID5100
    for tok in toks:
        key = re.sub(r"[^A-Za-z0-9]", "", tok).upper()
        if len(key) < 6 or key in seen:
            continue
        seen.add(key)
        for r in _query("SELECT doc_id, corpus, country, title, publication_year, document_kind FROM registry_documents "
                        "WHERE upper(regexp_replace(doc_id, '[^A-Za-z0-9]', '', 'g')) LIKE %s ORDER BY doc_id LIMIT 3", [key + "%"]):
            if r["doc_id"] not in {x["doc_id"] for x in rows}:
                rows.append(r)
        if len(rows) >= limit:
            break
    return rows[:limit]


def documents_matching(country=None, sai=None, publication_year=None, audit_type=None, document_kind=None,
                       subject_contains=None, corpus=None, working_group=None, document_family=None) -> tuple[set[str], dict]:
    """(doc_ids, report). Every attribute given must be satisfied; the report says how each one resolved, so a
    caller can tell the user what was and was not applied. Attributes that do not resolve are NOT applied (never
    guessed at) and are listed under 'unresolved'. Duplicate copies of a document are excluded."""
    report: dict = {"applied": {}, "unresolved": {}, "ambiguous": {}}
    clauses, params = ["d.duplicate_of IS NULL"], []
    resolved_country = None
    if country not in (None, "", [], ()):
        # one country, or several: a question can name more than one ("reports from X and Y", or a region the
        # caller has already resolved to its countries) -- documents from any of them
        wanted = list(country) if isinstance(country, (list, tuple, set)) else [country]
        found_c = [resolve_country(c) for c in wanted]
        ok = sorted({c for c in found_c if c})
        bad = [w for w, c in zip(wanted, found_c) if not c]
        if ok:
            clauses.append("d.country = ANY(%s)"); params.append(ok)
            report["applied"]["country"] = ok[0] if len(ok) == 1 else ok
            resolved_country = ok[0] if len(ok) == 1 else None
        if bad:
            report["unresolved"]["country"] = bad[0] if len(bad) == 1 else bad
    if sai not in (None, ""):
        found = resolve_sai(sai, resolved_country)
        countries = sorted({m["country"] for m in found})
        if not found:
            report["unresolved"]["sai"] = sai
        elif len(countries) > 1:
            # the same name belongs to several countries' institutions and nothing narrows it: take all of them, say so
            clauses.append("d.sai_id = ANY(%s)"); params.append([m["sai_id"] for m in found])
            report["applied"]["sai"] = [f'{m["canonical_name"]} ({m["country"]})' for m in found]
            report["ambiguous"]["sai"] = {"name": sai, "countries": countries}
        else:
            clauses.append("d.sai_id = ANY(%s)"); params.append([m["sai_id"] for m in found])
            report["applied"]["sai"] = f'{found[0]["canonical_name"]} ({found[0]["country"]})'
    if publication_year not in (None, "", []):
        from ragcore.db import chunk_tables
        year = chunk_tables.year_clause("d.publication_year", publication_year)  # exact year, span (>= low) or open-ended
        if year is not None:
            clauses.append(year[0]); params.extend(year[1])
            report["applied"]["publication_year"] = year[0].replace("d.publication_year ", "") .replace("%s", str(year[1][0]))
        else:  # fallback-ok: the value is returned in report['unresolved'], which becomes a scope note the answer must state
            report["unresolved"]["publication_year"] = publication_year
    if audit_type not in (None, ""):
        a = resolve_audit_type(audit_type)
        if a:
            clauses.append("d.audit_type = %s"); params.append(a); report["applied"]["audit_type"] = a
        else:
            report["unresolved"]["audit_type"] = audit_type  # a subject or a made-up type, not an audit type
    if document_kind not in (None, ""):
        if document_kind in DOCUMENT_KINDS:
            clauses.append("d.document_kind = %s"); params.append(document_kind); report["applied"]["document_kind"] = document_kind
        else:
            report["unresolved"]["document_kind"] = document_kind
    if document_family not in (None, ""):
        fam = resolve_document_family(document_family)
        if fam:
            clauses.append("d.pronouncement_family = %s"); params.append(fam); report["applied"]["document_family"] = fam
            # Same rule as standards_db_client._build_standards_where: a pronouncement family exists only within the IFPP.
            from ragcore.db.standards_db_client import IFPP_SCOPE
            clauses.append("d.framework_scope = %s"); params.append(IFPP_SCOPE)
        else:
            report["unresolved"]["document_family"] = document_family
    if subject_contains:
        clauses.append("d.subject_area ILIKE %s"); params.append(f"%{subject_contains}%"); report["applied"]["subject_contains"] = subject_contains
    if corpus:
        clauses.append("d.corpus = %s"); params.append(corpus)
    if working_group:
        clauses.append("d.working_group = %s"); params.append(working_group)
    rows = _query("SELECT d.doc_id FROM registry_documents d WHERE " + " AND ".join(clauses), params)
    return {r["doc_id"] for r in rows}, report


# ── maintenance: the only write paths ─────────────────────────────────────────
# Every function validates against the registry's own rules and raises ValueError with the reason when an input
# is not acceptable. dry_run=True (the default) checks and reports what WOULD change without writing.

def _write(sql: str, params=()) -> list[dict]:
    import psycopg2
    import psycopg2.extras
    conn = psycopg2.connect(host=config.RAGCORE_DB_HOST, port=config.RAGCORE_DB_PORT, user=config.RAGCORE_DB_USER,
                            password=config.RAGCORE_DB_PASSWORD, dbname=config.RAGCORE_DB_NAME, connect_timeout=config.RAGCORE_DB_TIMEOUT)
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, list(params))
            rows = [dict(r) for r in cur.fetchall()] if cur.description else []
        conn.commit()
        return rows
    finally:
        conn.close()


def _require_country(country: str) -> str:
    canonical = resolve_country(country)
    if not canonical:
        raise ValueError(f"unknown country {country!r} -- add it first with add_country(), or use one of {sorted(_data()['countries'])}")
    return canonical


def add_country(country: str, aliases=(), dry_run: bool = True) -> dict:
    if resolve_country(country):
        raise ValueError(f"{country!r} already resolves to {resolve_country(country)!r}; add an alias instead")
    change = {"country": country, "aliases": sorted({country, *aliases})}
    if not dry_run:
        _write("INSERT INTO registry_countries (country, aliases, documents) VALUES (%s, %s, 0)", (country, change["aliases"])); refresh()
    return {"action": "add_country", "dry_run": dry_run, **change}


def add_country_alias(country: str, alias: str, dry_run: bool = True) -> dict:
    canonical = _require_country(country)
    existing = resolve_country(alias)
    if existing and existing != canonical:
        raise ValueError(f"{alias!r} already means {existing!r}, not {canonical!r}")
    if not dry_run and not existing:
        _write("UPDATE registry_countries SET aliases = array_append(aliases, %s) WHERE country = %s", (alias, canonical)); refresh()
    return {"action": "add_country_alias", "dry_run": dry_run, "country": canonical, "alias": alias, "already_present": bool(existing)}


def add_sai(country: str, canonical_name: str, aliases=(), dry_run: bool = True) -> dict:
    canonical_country = _require_country(country)
    if resolve_sai(canonical_name, canonical_country):
        raise ValueError(f"{canonical_name!r} already resolves within {canonical_country}; add an alias instead")
    spellings = sorted({canonical_name, *aliases})
    if not dry_run:
        _write("INSERT INTO registry_sais (country, canonical_name, aliases, documents) VALUES (%s, %s, %s, 0)",
               (canonical_country, canonical_name, spellings)); refresh()
    return {"action": "add_sai", "dry_run": dry_run, "country": canonical_country, "canonical_name": canonical_name, "aliases": spellings}


def add_sai_alias(country: str, sai: str, alias: str, dry_run: bool = True) -> dict:
    canonical_country = _require_country(country)
    found = resolve_sai(sai, canonical_country)
    if len(found) != 1:
        raise ValueError(f"{sai!r} does not identify exactly one institution in {canonical_country} (found {len(found)})")
    clash = [m for m in resolve_sai(alias, canonical_country) if m["sai_id"] != found[0]["sai_id"]]
    if clash:
        raise ValueError(f"{alias!r} already names a different institution in {canonical_country}: {clash[0]['canonical_name']!r}")
    already = bool(resolve_sai(alias, canonical_country))
    if not dry_run and not already:
        _write("UPDATE registry_sais SET aliases = array_append(aliases, %s) WHERE id = %s", (alias, found[0]["sai_id"])); refresh()
    return {"action": "add_sai_alias", "dry_run": dry_run, "sai": found[0]["canonical_name"], "country": canonical_country, "alias": alias, "already_present": already}


def upsert_document(doc_id: str, fields: dict, dry_run: bool = True) -> dict:
    """Add a document, or update the given fields of an existing one. `fields` may contain: title, corpus,
    working_group, country, sai (a name, resolved within the country), publication_year, publication_month,
    audit_type, subject_area, arrangement, document_kind, document_type_original, duplicate_of, needs_review,
    supersedes, effective_from. Values are checked; nothing is guessed."""
    allowed = {"title", "corpus", "working_group", "country", "sai", "institution_spelling", "publisher_kind", "publication_year",
               "publication_month", "audit_type", "subject_area", "arrangement", "document_kind", "document_type_original",
               "duplicate_of", "needs_review", "supersedes", "effective_from"}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"unknown field(s): {sorted(unknown)}")
    row = dict(fields)
    if row.get("audit_type") is not None and row["audit_type"] not in AUDIT_TYPES:
        raise ValueError(f"audit_type must be one of {AUDIT_TYPES}, got {row['audit_type']!r} (a subject belongs in subject_area)")
    if row.get("document_kind") is not None and row["document_kind"] not in DOCUMENT_KINDS:
        raise ValueError(f"document_kind must be one of {DOCUMENT_KINDS}, got {row['document_kind']!r}")
    if row.get("country") is not None:
        row["country"] = _require_country(row["country"])
    sai_name = row.pop("sai", None)
    if sai_name is not None:
        found = resolve_sai(sai_name, row.get("country"))
        if len(found) != 1:
            raise ValueError(f"{sai_name!r} does not identify exactly one institution" + (f" in {row.get('country')}" if row.get("country") else " -- give the country")
                             + (f" (could be: {sorted({m['country'] for m in found})})" if found else " -- add it with add_sai() first"))
        row["sai_id"] = found[0]["sai_id"]
        row["country"] = row.get("country") or found[0]["country"]
    exists = bool(_query("SELECT 1 FROM registry_documents WHERE doc_id = %s", [doc_id]))
    if not exists and (not row.get("corpus") or not row.get("document_kind")):
        raise ValueError("a new document needs at least corpus and document_kind")
    if not dry_run:
        if exists:
            sets = ", ".join(f"{k} = %s" for k in row)
            _write(f"UPDATE registry_documents SET {sets} WHERE doc_id = %s", [*row.values(), doc_id])
        else:
            cols = ", ".join(["doc_id", *row]); marks = ", ".join(["%s"] * (len(row) + 1))
            _write(f"INSERT INTO registry_documents ({cols}) VALUES ({marks})", [doc_id, *row.values()])
    return {"action": "update_document" if exists else "add_document", "dry_run": dry_run, "doc_id": doc_id, "fields": row}
