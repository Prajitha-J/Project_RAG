"""
chunk_tables.py -- one switch for which generation of chunk tables the read path uses.

RAGCORE_CHUNK_TABLES=v1 (default): the original per-chunk tables, untouched.
RAGCORE_CHUNK_TABLES=v2          : the repaired corpus (merged sections, table text in the text index,
                                 duplicate documents left out) in the additive "<name>_v2" tables.

Every DB client passes its SQL through resolve() right before executing it, so switching is a
config change, not an edit at each of the ~70 places that name a chunk table. Only whole table
names are swapped -- a name inside a longer identifier ("ENVAUDIT_key_audit_chunks", "audit_chunks_v2")
is left alone -- and only the tables that have a _v2 twin.
"""
import re

from ragcore.core import config

# tables that have a "_v2" twin: the 3 corpus tables, the 7 working-group tables, and the 2 key-summary tables. A passage's
# summary row exists when it is an intact original chunk (old summary copied) or when it was long enough to be worth
# summarising and the summary passed its checks; any other passage has no row and uses its own text (LEFT JOIN + COALESCE).
V2_TABLES = (
    "audit_chunks", "standards_chunks", "ENVAUDIT_audit_chunks",
    "GROUPA_chunks", "GROUPB_chunks", "GROUPC_chunks", "GROUPD_chunks", "GROUPE_chunks", "GROUPF_chunks", "GROUPG_KSDI_chunks",
    "key_audit_chunks", "ENVAUDIT_key_audit_chunks",
)

# a table name counts only when neither neighbour can continue an identifier
_PATTERN = re.compile(r"(?<![\w])(" + "|".join(sorted(V2_TABLES, key=len, reverse=True)) + r")(?![\w])")


def use_v2() -> bool:
    return getattr(config, "RAGCORE_CHUNK_TABLES", "v1") == "v2"


def asset_join(chunk_alias: str, asset_alias: str) -> str:
    """Join condition between a chunk row and the asset rows that belong to it. Asset rows key on the
    ORIGINAL chunk id; a v2 passage may have merged several, so it lists them in asset_chunk_ids."""
    if use_v2():
        return f"{chunk_alias}.doc_id = {asset_alias}.doc_id AND {asset_alias}.chunk_id = ANY({chunk_alias}.asset_chunk_ids)"
    return f"{chunk_alias}.doc_id = {asset_alias}.doc_id AND {chunk_alias}.chunk_id = {asset_alias}.chunk_id"


def title_match_sql(col: str) -> str:
    """SQL condition: column `col` names the same title as the %s parameter, ignoring letter case and typographic
    quote style. A filter on a document title is an exact string match, and titles are stored with whichever quotes
    the source used -- 22 titles carry curly quotes, and two different reports share one title differing only by a
    straight vs curly apostrophe. An exact match on the title the understander copied silently dropped the other
    report (the one the question meant). Matching every document that carries the title leaves the choice between
    them to the ranking."""
    fold = "translate(lower({x}), '‘’‚‛“”„‟', '''''''''\"\"\"\"')"
    return f"{fold.format(x=col)} = {fold.format(x='%s')}"


def citation_select(alias: str = "c") -> str:
    """Select-list fragment adding the stored `citation` column. Only the _v2 tables have it; on the original tables the
    fragment is empty, so a hit simply has no citation and nothing else changes."""
    return f", {alias}.citation" if use_v2() else ""


def reading_order(alias: str, fallback: str) -> str:
    """ORDER BY fragment for a document's chunks in reading order. The _v2 tables carry `seq` (reading order within a
    document, spaced so a split piece can sit right after its original); the original tables keep their old ordering."""
    return f"{alias}.seq NULLS LAST, {fallback}" if use_v2() else fallback


def stitch_split_pieces(query, table: str, row: dict) -> None:
    """A chunk too large to embed as one vector is stored as consecutive pieces (part 1..n) sharing the original's
    merged_chunk_ids. Fetching any one piece in full returns the whole original passage, in order. `query` is the
    caller's own query function (it resolves table names); `table` is the unresolved table name as the caller writes it."""
    if not use_v2():
        return
    parts = query(
        f"""
        SELECT c.chunk_id, c.content, c.part
        FROM {table} c
        WHERE c.doc_id = %s AND c.part IS NOT NULL
          AND c.merged_chunk_ids && (SELECT merged_chunk_ids FROM {table} WHERE doc_id = %s AND chunk_id = %s)
        ORDER BY c.part
        """,
        [row["doc_id"], row["doc_id"], row["chunk_id"]],
    )
    if len(parts) < 2:
        return
    row["content"] = "\n".join(p["content"] for p in parts)
    row["stitched_from_pieces"] = [p["chunk_id"] for p in parts]


def resolve(sql: str) -> str:
    if not use_v2():
        return sql
    return _PATTERN.sub(r"\1_v2", sql)


_YEAR_CMP_RE = re.compile(r"^\s*(>=|<=|>|<)\s*((?:19|20)\d{2})\s*$")
_YEAR_SPAN_RE = re.compile(r"^\s*((?:19|20)\d{2})\s*[-\u2013\u2014]\s*((?:19|20)\d{2})\s*$")


def parse_year_condition(val):
    """A publication-year filter value as an exact year (int) or a (low, high) range where either end may be None.
    Accepts an int, a year string, a comparison written as an operator and a year (">", ">=", "<", "<="), or an
    existing (low, high) pair. None when the value is no year condition. A comparison such as ">2015" used to be
    compared as text against an integer column and failed the whole count (confirmed live 2026-10-30)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (val[0], val[1])
    m = _YEAR_CMP_RE.match(str(val))
    if m:
        op, y = m.group(1), int(m.group(2))
        return {">": (y + 1, None), ">=": (y, None), "<": (None, y - 1), "<=": (None, y)}[op]
    span = _YEAR_SPAN_RE.match(str(val))
    if span:
        lo, hi = sorted((int(span.group(1)), int(span.group(2))))
        return (lo, hi)
    t = str(val).strip()
    return int(t) if t.isdigit() else None


def year_clause(col: str, val):
    """(sql, params) for a publication-year filter, or None when the value is no year condition. A closed span keeps
    the corpus clients' long-standing open lower bound (">= low", see ragcore_db_client._eq_or_range); an open end
    bounds only the side it names."""
    cond = parse_year_condition(val)
    if cond is None:
        return None
    if isinstance(cond, int):
        return f"{col} = %s", [cond]
    lo, hi = cond
    if lo is not None:
        return f"{col} >= %s", [int(lo)]
    if hi is not None:
        return f"{col} <= %s", [int(hi)]
    return None
