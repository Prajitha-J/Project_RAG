"""
corpus_bm25.py -- IDF-weighted full-text scoring: the BM25 leg of every
corpus search's ANN + BM25 + RRF ranking.

WHY: Postgres ts_rank counts how often query words occur in a chunk but
has no inverse document frequency, so a word that occurs in thousands of
chunks weighs as much as one that occurs in three. Measured live
(2026-09-28, chunk-level recall test, one question per ISSAI 130 chunk):
questions name their document, those words are in every chunk of it
(content_tsv includes the title) and in much of the standards corpus, and
they drowned out the few words that identify the passage -- plain ts_rank
put the source chunk first for 5% of questions; weighting each query word
by its IDF raised that to 33%, above cosine similarity alone (27%).

Document frequencies come from Postgres itself (ts_stat over every chunk
table's content_tsv, the same lexemes the search matches on), summed
across ALL corpora -- IDF describes the whole corpus, not whatever rows a
search happened to fetch, and a text score means the same thing in every
table (search_all_corpora_chunks fuses hits from several tables on it).
Read-only; held in memory, loaded lazily (~1s for the whole corpus) and
refreshed hourly so newly ingested documents are picked up without a
restart.
"""
import logging
import math
import threading
import time

from ragcore.core import turn_ledger

logger = logging.getLogger(__name__)

_REFRESH_SECONDS = 3600
_RETRY_AFTER_FAILURE_SECONDS = 60
_stats_lock = threading.Lock()
_stats: dict = {"df": {}, "n": 0, "loaded_at": 0.0}

# One lookup per distinct query text. Held under a lock so the ~10
# concurrent sub-searches of one search_all_corpora_chunks pass don't each
# miss at once -- confirmed live (2026-09-28): 3 concurrent turns sent ~60
# simultaneous lookups through the RAGCORE connection pool (max 10) and
# exhausted it, failing whole sub-searches.
_LEXEME_CACHE_MAX = 4096
_lexeme_lock = threading.Lock()
_lexeme_cache: dict[str, tuple[str, ...]] = {}


def _chunk_tables() -> list[str]:
    from ragcore.db.working_groups_db_client import discover_group_tables
    return ["audit_chunks", "standards_chunks", '"ENVAUDIT_audit_chunks"', '"RAGCORE_manuals"'] + [f'"{t}"' for t in discover_group_tables().values()]


def _load() -> tuple[dict[str, int], int]:
    from ragcore.db.ragcore_db_client import _query
    df: dict[str, int] = {}
    n = 0
    for table in _chunk_tables():
        n += _query(f"SELECT count(*) AS n FROM {table}", [])[0]["n"]
        for r in _query(f"SELECT word, ndoc FROM ts_stat('SELECT content_tsv FROM {table}')", []):
            df[r["word"]] = df.get(r["word"], 0) + r["ndoc"]
    return df, n


_refresh = {"running": False}
_STALE_AFTER_SECONDS = 3 * _REFRESH_SECONDS


def _refresh_in_background() -> None:
    """Reload the statistics without making any search wait. Searches keep using the previous ones until this finishes."""
    try:
        df, n = _load()
        with _stats_lock:
            _stats.update(df=df, n=n, loaded_at=time.time())
        logger.info("corpus_bm25: document frequencies refreshed -- %d lexemes over %d chunks", len(df), n)
    except Exception:  # fallback-ok: the previous statistics keep serving; query_terms records "stale" in the turn ledger once they are older than _STALE_AFTER_SECONDS
        logger.exception("corpus_bm25: refreshing document frequencies failed -- keeping the previous ones")
        with _stats_lock:
            _stats["loaded_at"] = time.time() - _REFRESH_SECONDS + _RETRY_AFTER_FAILURE_SECONDS  # try again in a minute
    finally:
        with _stats_lock:
            _refresh["running"] = False


def _document_frequencies() -> tuple[dict[str, int], int]:
    """The corpus-wide statistics. The first load happens inline (there is nothing to serve before it) and raises if it fails,
    so the caller can say so; every later refresh runs in a background thread. Retries after a failed first load are
    spaced _RETRY_AFTER_FAILURE_SECONDS apart rather than made on every call."""
    with _stats_lock:
        age = time.time() - _stats["loaded_at"] if _stats["loaded_at"] else None
        if not _stats["df"]:
            if age is not None and age < _RETRY_AFTER_FAILURE_SECONDS:
                raise RuntimeError("corpus word statistics are not loaded (the last attempt failed; retrying shortly)")
            _stats["loaded_at"] = time.time()          # throttles retries even when the load below fails
            df, n = _load()
            _stats.update(df=df, n=n, loaded_at=time.time())
            logger.info("corpus_bm25: document frequencies loaded -- %d lexemes over %d chunks", len(df), n)
        elif age is not None and age > _REFRESH_SECONDS and not _refresh["running"]:
            _refresh["running"] = True
            threading.Thread(target=_refresh_in_background, name="bm25-refresh", daemon=True).start()
        return _stats["df"], _stats["n"]


def statistics_age_seconds() -> float | None:
    return time.time() - _stats["loaded_at"] if _stats["loaded_at"] else None


def _lexemes(query_text: str) -> tuple[str, ...]:
    with _lexeme_lock:
        cached = _lexeme_cache.get(query_text)
        if cached is not None:
            return cached
        from ragcore.db.ragcore_db_client import _query
        rows = _query("SELECT unnest(tsvector_to_array(to_tsvector('english', %s))) AS lex", [query_text])
        if len(_lexeme_cache) >= _LEXEME_CACHE_MAX:
            _lexeme_cache.clear()
        _lexeme_cache[query_text] = tuple(r["lex"] for r in rows)
        return _lexeme_cache[query_text]


def query_terms(query_text: str) -> list[tuple[str, float]]:
    """(lexeme, idf) for each distinct query word that occurs somewhere in
    the corpus. idf = ln(1 + (N - df + 0.5) / (df + 0.5)), the BM25 form.

    Never raises: if the statistics or the lookup are unavailable, returns
    no terms and the search runs on its vector leg alone, and the turn ledger
    records that exact-term matching was off."""
    if not query_text:
        return []
    try:
        df, n = _document_frequencies()
        lexemes = _lexemes(query_text)
    except Exception as exc:
        # Never raises -- a missing text leg costs some ranking quality, a failed sub-search costs the whole corpus's
        # results -- but the loss is written to the turn ledger so the answer can say that exact-term matching was off.
        logger.exception("corpus_bm25: query terms unavailable -- searching on the vector leg only")
        turn_ledger.degrade("keyword_search", f"Exact-term matching was unavailable for part of this search ({type(exc).__name__}).",
                            "ranking used meaning only, so a passage that is found by a precise term, number or name may be missing or ranked low")
        return []
    age = statistics_age_seconds()
    if age is not None and age > _STALE_AFTER_SECONDS:
        turn_ledger.degrade("keyword_search", "The word statistics behind exact-term matching are out of date.",
                            "words that only occur in recently added documents may not count in the ranking")
    terms = []
    for lex in lexemes:
        d = df.get(lex, 0)
        if d:
            terms.append((lex, math.log(1 + (n - d + 0.5) / (d + 0.5))))
    return terms


def text_leg_sql(query_text: str, tsv: str = "c.content_tsv") -> tuple[str, list, str, list]:
    """SQL for the BM25 leg: (match_sql, match_params, score_sql, score_params).

    match_sql is true for a chunk containing ANY query word -- a generated
    search query is a topic description, not a boolean AND, so requiring
    every word would drop a chunk holding the one precise term (measured:
    an all-words match found nothing at all for 128 of 151 test
    questions). score_sql sums idf(word) * ts_rank(content_tsv, word, 1)
    over the query words; normalisation 1 divides by 1 + log(chunk
    length), so a long chunk doesn't win on length alone. A query with no
    corpus word gets a leg that matches nothing."""
    terms = query_terms(query_text)
    if not terms:
        return "false", [], "(0.0::real)", []  # a cast, since ORDER BY rejects a bare constant
    lexemes = [lex for lex, _ in terms]
    match_sql = f"{tsv} @@ (" + " || ".join("quote_literal(%s)::tsquery" for _ in terms) + ")"
    score_sql = "(" + " + ".join(f"{idf:.6f} * ts_rank({tsv}, quote_literal(%s)::tsquery, 1)" for _, idf in terms) + ")"
    return match_sql, lexemes, score_sql, lexemes
