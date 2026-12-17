"""
wgita_filter_normalizer.py — Live DB metadata cache + plain factual parsing
for WGITA filter values.

The fuzzy-matching that used to live here (fuzzywuzzy token-ratio scoring,
hardcoded thresholds 60/65/70/80, a hardcoded acronym stopword list) has
been removed entirely: deciding whether "ANAO" means "Australian National
Audit Office" is a semantic judgment call, not something a fixed
similarity-score cutoff should own -- confirmed live that plain
character-similarity scoring scores "anao" vs "australian national audit
office" at only 22 (token_sort_ratio) / 50 (partial_ratio), both well under
any reasonable threshold, despite being an obvious match to a human. That
matching now happens via a real, single-shot LLM call
(wgita_agents.match_filters_to_db_llm / build_filters_llm), using the real
DB values this module still loads and caches.

What stays here, and why it's NOT a judgment call the LLM needs to own:
  - MetadataCache: loads real country/sai_name/doc_type/audit_type/language
    values from the DB at startup (via wgita_db_client.get_unique_values).
    Still needed -- it's what supplies the candidate list the LLM matches
    against; removing it would leave the LLM with nothing to match to.
  - Month name / year / boolean parsing: "March" is calendar month 3 and
    "true" is boolean True, unambiguously and universally -- fixed facts,
    not a heuristic that could be subjectively wrong the way string-
    similarity scoring can be.

Chunk metadata schema (produced by the extraction/chunking pipeline):
    chunk_id, doc_id, doc_title, doc_type, audit_type, country, title,
    subtitle, content, figures, table, language, section_id, section_level,
    publication_month, publication_year, has_table, has_figure, SAI_name
"""
import re
import logging
from typing import Optional, Set

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r'\b(19|20)\d{2}\b')
# A query naming a SPAN of years ("2023-2024", "2023 to 2024", "2023–2025")
# used to silently lose every year but the first: _YEAR_RE.search() (used by
# the old _parse_year) only ever returns its first match, so "publication_year"
# got normalized down to just 2023 and any 2024 finding was excluded from
# every query's WHERE clause with no visible error -- confirmed live on a
# real "...since 2023-2024..." query. _YEAR_RANGE_RE below is tried first so
# a genuine two-year span returns both ends (see _parse_year); a lone year is
# still handled the same single-value way as before.
_YEAR_RANGE_RE = re.compile(r'\b((?:19|20)\d{2})\s*(?:-|–|—|to|and)\s*((?:19|20)\d{2})\b', re.IGNORECASE)


# ============================================================================
# DYNAMIC METADATA CACHE (loaded at startup)
# ============================================================================

class MetadataCache:
    """
    Caches unique field values from the Wagita DB -- the candidate list an
    LLM call matches raw entity values against (see wgita_agents.
    match_filters_to_db_llm). No hardcoded keywords -- uses whatever is
    actually in the database.

    Works against any object exposing get_unique_values(field_name) -> set
    (wagita_db_client satisfies this contract).
    """

    def __init__(self, metadata_client=None):
        self.metadata_client = metadata_client
        self.countries:   Set[str] = set()
        self.sai_names:   Set[str] = set()
        # sai_name -> countries using it (see get_sai_name_countries)
        self.sai_name_countries: dict[str, list[str]] = {}
        self.doc_types:   Set[str] = set()
        self.audit_types: Set[str] = set()
        self.languages:   Set[str] = set()
        self.doc_ids:     Set[str] = set()
        self.doc_titles:  Set[str] = set()
        self.cached = False

    def load_metadata(self):
        """Pull unique field values from the Wagita DB. Call once at startup."""
        if not self.metadata_client:
            logger.warning("MetadataCache: no metadata client — skipping metadata load")
            return

        try:
            self.countries = self.metadata_client.get_unique_values("country")
            logger.info(f"Loaded {len(self.countries)} countries from DB")

            self.sai_names = self.metadata_client.get_unique_values("SAI_name")
            logger.info(f"Loaded {len(self.sai_names)} SAI names from DB")

            getter = getattr(self.metadata_client, "get_sai_name_countries", None)
            if getter:
                self.sai_name_countries = getter()
                logger.info(f"Loaded countries for {len(self.sai_name_countries)} SAI names from DB")

            self.doc_types = self.metadata_client.get_unique_values("doc_type")
            logger.info(f"Loaded {len(self.doc_types)} doc types from DB")

            self.audit_types = self.metadata_client.get_unique_values("audit_type")
            logger.info(f"Loaded {len(self.audit_types)} audit types from DB")

            self.languages = self.metadata_client.get_unique_values("language")
            logger.info(f"Loaded {len(self.languages)} languages from DB")

            # doc_id/doc_title: lets a user narrow down to ONE specific
            # document (e.g. picking one of several same-country/same-type
            # documents) -- confirmed live as a real missing capability
            # before this: doc_type/country alone can't distinguish two
            # documents that share both.
            self.doc_ids = self.metadata_client.get_unique_values("doc_id")
            logger.info(f"Loaded {len(self.doc_ids)} doc IDs from DB")

            self.doc_titles = self.metadata_client.get_unique_values("doc_title")
            logger.info(f"Loaded {len(self.doc_titles)} doc titles from DB")

            self.cached = True
        except Exception as exc:
            logger.error(f"Failed to load metadata cache: {exc}")
            self.cached = False


# ── Global cache instance ─────────────────────────────────────────────────────

_metadata_cache = MetadataCache()


def initialize_metadata_cache(metadata_client):
    """
    Call once at application startup.

    Expects any object exposing get_unique_values(field_name) -> set
    (wagita_db_client satisfies this contract directly).
    """
    global _metadata_cache
    _metadata_cache = MetadataCache(metadata_client)
    _metadata_cache.load_metadata()


class IntosaiMetadataCache:
    """
    Same contract/purpose as MetadataCache, scoped to the INTOSAI standards
    corpus's own fields instead of WGITA's (see intosai_db_client.py's
    _FIELD_TO_TABLE_COLUMN for the source of truth these mirror): no
    country/sai_name/language/publication_year -- those don't apply to a
    standards corpus. document_type/issai_number/layer/audit_type are
    intosai_doc_metadata columns; doc_id/doc_title let a query narrow to
    one specific pronouncement (e.g. "GUID-5100" or its full title).

    Works against any object exposing get_unique_values(field_name) -> set
    (intosai_db_client satisfies this contract).
    """

    def __init__(self, metadata_client=None):
        self.metadata_client = metadata_client
        self.document_types: Set[str] = set()
        self.pronouncement_families: Set[str] = set()
        self.framework_scopes: Set[str] = set()
        self.ifpp_categories:  Set[str] = set()
        self.issai_numbers:  Set[str] = set()
        self.layers:         Set[str] = set()
        self.audit_types:    Set[str] = set()
        self.doc_ids:        Set[str] = set()
        self.doc_titles:     Set[str] = set()
        self.cached = False

    def load_metadata(self):
        if not self.metadata_client:
            logger.warning("IntosaiMetadataCache: no metadata client — skipping metadata load")
            return
        try:
            self.document_types = self.metadata_client.get_unique_values("document_type")
            logger.info(f"Loaded {len(self.document_types)} INTOSAI document types from DB")

            # pronouncement_family is a real, backfilled intosai_doc_
            # metadata column (added directly from this corpus's own
            # source folder structure -- Documents_WG/INTOSAI pronouncements
            # /{GUID,INTOSAI P,ISSAI}, all 49 documents matched by filename)
            # holding the three real top-level categories: "GUID" (27),
            # "INTOSAI-P" (5), "ISSAI" (17). Kept as its OWN cached field,
            # separate from document_types, because it's a genuinely
            # different classification axis -- document_type is the finer
            # sub-type (Principles/Standards/GUID/INTOSAI-P/etc.), while
            # pronouncement_family is which of the three real source
            # folders a document came from. A "how many ISSAI/GUID/
            # INTOSAI-P documents" query should match against this field.
            self.pronouncement_families = self.metadata_client.get_unique_values("pronouncement_family")
            logger.info(f"Loaded {len(self.pronouncement_families)} INTOSAI pronouncement families from DB")

            # framework_scope/ifpp_category implement the IFPP/Non-IFPP
            # authority taxonomy (see IFPP_and_Non_IFPP_Taxonomy_for_RAG.md
            # at the project root) -- framework_scope is "IFPP" (a current,
            # official INTOSAI professional pronouncement) or "NON_IFPP".
            # ifpp_category is which of the three real IFPP categories
            # (INTOSAI-P/ISSAI/GUID) an IFPP document belongs to. NOT the
            # same split as pronouncement_family: only 11 of the 17
            # "ISSAI-folder" documents are actually IFPP-ISSAI (the ones
            # with a real ISSAI number) -- the other 6 (5 IAASB Handbook
            # volumes + the general "Financial Auditing Standards" doc) are
            # source material those standards are built from, not
            # themselves a numbered pronouncement, so framework_scope=
            # NON_IFPP for those 6 per the taxonomy's own rule.
            self.framework_scopes = self.metadata_client.get_unique_values("framework_scope")
            logger.info(f"Loaded {len(self.framework_scopes)} INTOSAI framework scopes from DB")

            self.ifpp_categories = self.metadata_client.get_unique_values("ifpp_category")
            logger.info(f"Loaded {len(self.ifpp_categories)} INTOSAI ifpp categories from DB")

            self.issai_numbers = self.metadata_client.get_unique_values("issai_number")
            logger.info(f"Loaded {len(self.issai_numbers)} ISSAI/GUID numbers from DB")

            self.layers = self.metadata_client.get_unique_values("layer")
            logger.info(f"Loaded {len(self.layers)} INTOSAI layers from DB")

            self.audit_types = self.metadata_client.get_unique_values("audit_type")
            logger.info(f"Loaded {len(self.audit_types)} INTOSAI pronouncement audit types from DB")

            self.doc_ids = self.metadata_client.get_unique_values("doc_id")
            logger.info(f"Loaded {len(self.doc_ids)} INTOSAI doc IDs from DB")

            self.doc_titles = self.metadata_client.get_unique_values("doc_title")
            logger.info(f"Loaded {len(self.doc_titles)} INTOSAI doc titles from DB")

            self.cached = True
        except Exception as exc:
            logger.error(f"Failed to load INTOSAI metadata cache: {exc}")
            self.cached = False


_intosai_metadata_cache = IntosaiMetadataCache()


def initialize_intosai_metadata_cache(metadata_client):
    """Call once at application startup, alongside initialize_metadata_cache
    -- expects intosai_db_client (or anything exposing the same
    get_unique_values(field_name) -> set contract)."""
    global _intosai_metadata_cache
    _intosai_metadata_cache = IntosaiMetadataCache(metadata_client)
    _intosai_metadata_cache.load_metadata()


class WgitaManualsMetadataCache:
    """
    Same contract/purpose as MetadataCache, scoped to the WGITA_manuals
    corpus's own fields (see wgita_manuals_db_client.py's
    _FIELD_TO_TABLE_COLUMN for the source of truth these mirror). No
    country/sai_name/language/audit_type sets -- this is a single-SAI
    (India's CAG), single-country corpus, so those columns are constant
    across every row and can't narrow a query; caching them would just be
    dead weight. published_on/section_level/doc_id/doc_title are the real
    differentiating axes (6 manuals, 4 distinct publication years).

    Works against any object exposing get_unique_values(field_name) -> set
    (wgita_manuals_db_client satisfies this contract).
    """

    def __init__(self, metadata_client=None):
        self.metadata_client = metadata_client
        self.published_ons:  Set[str] = set()
        self.section_levels: Set[str] = set()
        self.doc_ids:        Set[str] = set()
        self.doc_titles:     Set[str] = set()
        self.cached = False

    def load_metadata(self):
        if not self.metadata_client:
            logger.warning("WgitaManualsMetadataCache: no metadata client — skipping metadata load")
            return
        try:
            self.published_ons = self.metadata_client.get_unique_values("published_on")
            logger.info(f"Loaded {len(self.published_ons)} WGITA_manuals publication years from DB")

            self.section_levels = self.metadata_client.get_unique_values("section_level")
            logger.info(f"Loaded {len(self.section_levels)} WGITA_manuals section levels from DB")

            self.doc_ids = self.metadata_client.get_unique_values("doc_id")
            logger.info(f"Loaded {len(self.doc_ids)} WGITA_manuals doc IDs from DB")

            self.doc_titles = self.metadata_client.get_unique_values("doc_title")
            logger.info(f"Loaded {len(self.doc_titles)} WGITA_manuals doc titles from DB")

            self.cached = True
        except Exception as exc:  # fallback-ok: cached stays False, and the manuals filter matcher records a degraded turn event when it is False
            logger.error(f"Failed to load WGITA_manuals metadata cache: {exc}")
            self.cached = False


_wgita_manuals_metadata_cache = WgitaManualsMetadataCache()


def initialize_wgita_manuals_metadata_cache(metadata_client):
    """Call once at application startup, alongside initialize_metadata_cache
    -- expects wgita_manuals_db_client (or anything exposing the same
    get_unique_values(field_name) -> set contract)."""
    global _wgita_manuals_metadata_cache
    _wgita_manuals_metadata_cache = WgitaManualsMetadataCache(metadata_client)
    _wgita_manuals_metadata_cache.load_metadata()


class WgeaMetadataCache:
    """
    Same contract/purpose as MetadataCache, scoped to the WGEA
    environmental-audit corpus's own fields (see wgea_db_client.py's
    _FIELD_TO_TABLE_COLUMN for the source of truth these mirror): country/
    sai_name/doc_type/audit_type/doc_id/doc_title mirror WGITA's own fields
    exactly (same document_metadata shape, just WGEA_-prefixed), PLUS
    domain/domain_code -- the one field WGITA's own cache doesn't have,
    added this session specifically for WGEA's 15 environmental domains
    (e.g. "Climate Change & Emissions", "Forestry & Afforestation").

    Works against any object exposing get_unique_values(field_name) -> set
    (wgea_db_client satisfies this contract).
    """

    def __init__(self, metadata_client=None):
        self.metadata_client = metadata_client
        self.countries:    Set[str] = set()
        self.sai_names:    Set[str] = set()
        # sai_name -> countries using it (see get_sai_name_countries)
        self.sai_name_countries: dict[str, list[str]] = {}
        self.doc_types:    Set[str] = set()
        self.audit_types:  Set[str] = set()
        self.doc_ids:      Set[str] = set()
        self.doc_titles:   Set[str] = set()
        self.domains:      Set[str] = set()
        self.domain_codes: Set[str] = set()
        self.cached = False

    def load_metadata(self):
        if not self.metadata_client:
            logger.warning("WgeaMetadataCache: no metadata client — skipping metadata load")
            return
        try:
            self.countries = self.metadata_client.get_unique_values("country")
            logger.info(f"Loaded {len(self.countries)} WGEA countries from DB")

            self.sai_names = self.metadata_client.get_unique_values("SAI_name")
            logger.info(f"Loaded {len(self.sai_names)} WGEA SAI names from DB")

            getter = getattr(self.metadata_client, "get_sai_name_countries", None)
            if getter:
                self.sai_name_countries = getter()
                logger.info(f"Loaded countries for {len(self.sai_name_countries)} SAI names from DB")

            self.doc_types = self.metadata_client.get_unique_values("doc_type")
            logger.info(f"Loaded {len(self.doc_types)} WGEA doc types from DB")

            self.audit_types = self.metadata_client.get_unique_values("audit_type")
            logger.info(f"Loaded {len(self.audit_types)} WGEA audit types from DB")

            self.doc_ids = self.metadata_client.get_unique_values("doc_id")
            logger.info(f"Loaded {len(self.doc_ids)} WGEA doc IDs from DB")

            self.doc_titles = self.metadata_client.get_unique_values("doc_title")
            logger.info(f"Loaded {len(self.doc_titles)} WGEA doc titles from DB")

            self.domains = self.metadata_client.get_unique_values("domain")
            logger.info(f"Loaded {len(self.domains)} WGEA domains from DB")

            self.domain_codes = self.metadata_client.get_unique_values("domain_code")
            logger.info(f"Loaded {len(self.domain_codes)} WGEA domain codes from DB")

            self.cached = True
        except Exception as exc:
            logger.error(f"Failed to load WGEA metadata cache: {exc}")
            self.cached = False


_wgea_metadata_cache = WgeaMetadataCache()


def initialize_wgea_metadata_cache(metadata_client):
    """Call once at application startup, alongside initialize_metadata_cache/
    initialize_intosai_metadata_cache -- expects wgea_db_client (or anything
    exposing the same get_unique_values(field_name) -> set contract)."""
    global _wgea_metadata_cache
    _wgea_metadata_cache = WgeaMetadataCache(metadata_client)
    _wgea_metadata_cache.load_metadata()


# ============================================================================
# Plain factual parsing (not judgment calls -- see module docstring)
# ============================================================================

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _parse_month(raw) -> Optional[int]:
    """Accepts an int (1-12), a numeric string, or a month name/abbreviation."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw if 1 <= raw <= 12 else None

    s = str(raw).strip().lower()
    if not s or s in ("none", "null"):
        return None

    if s.isdigit():
        n = int(s)
        return n if 1 <= n <= 12 else None

    return _MONTH_MAP.get(s)


def _parse_year(raw) -> Optional[int] | Optional[tuple[int, int]]:
    """Publication year, or a (min, max) tuple when the input names a span
    ("2023-2024", "2023 to 2024") -- see _YEAR_RANGE_RE's note above for the
    real bug this fixes. A single year still returns a plain int, unchanged
    from before, so every existing exact-match caller keeps working; only a
    genuine two-year span returns the tuple, which _build_wagita_where (see
    wgita_db_client.py) turns into a BETWEEN instead of an "=" clause."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw

    s = str(raw).strip()
    if not s or s.lower() in ("none", "null"):
        return None

    from wgita.db import chunk_tables
    cond = chunk_tables.parse_year_condition(s)
    if isinstance(cond, tuple):
        return cond  # a comparison: one end open
    range_m = _YEAR_RANGE_RE.search(s)
    if range_m:
        lo, hi = int(range_m.group(1)), int(range_m.group(2))
        return (lo, hi) if lo <= hi else (hi, lo)

    m = _YEAR_RE.search(s)
    return int(m.group()) if m else None


def _parse_section_level(raw) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    return int(s) if s.isdigit() else None


_TRUE_WORDS  = {"true", "yes", "y", "1"}
_FALSE_WORDS = {"false", "no", "n", "0"}


def _parse_bool(raw) -> Optional[bool]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in _TRUE_WORDS:
        return True
    if s in _FALSE_WORDS:
        return False
    return None
