"""
unified_search.py -- one ranking over every corpus's chunks.

WHY: search_all_corpora_chunks used to search each corpus on its own (its own candidate pool, its own RRF), then
re-rank the pooled candidates together, plus an unfiltered "guard" pass so a wrong filter could not remove the right
document. Measured on 185 replayed searches (2026-10-29): that design lost passages the scoped search had ranked
3rd-6th (the merge re-ranked them below guard hits from other corpora), never reached the CAG manuals unless a
manuals filter was set (they were left out of the guard pass), and needed the guard pass at all only because corpora
were chosen before searching. Ranking every chunk of every corpus in ONE pass -- vector similarity and IDF-weighted
BM25 (corpus_bm25's IDF already spans every table) fused by RRF, filters applied as a scope -- reached the gold
passage in 175 of 185 cases vs 164 for the old design with the merge fix and 156 without.

Same ranking family as every per-corpus search (ANN + BM25 + RRF, no cross-encoder). Filters keep their meaning:
each corpus's own where-builder turns its filters into the set of documents it selects, and only those documents'
chunks are ranked (a filter narrows the search; it is never ignored).

Hits are then filled in by each corpus's own select columns, joins and asset attachment, so callers get exactly the
hit shape that corpus's search returns, plus source_corpus and the unified RRF score.
"""
import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor

from ragcore.core import config
from ragcore.retrieval import corpus_bm25
from ragcore.db import standards_db_client as _standards
from ragcore.db import envaudit_db_client as _envaudit
from ragcore.db import ragcore_db_client as _ragcore
from ragcore.db import ragcore_manuals_db_client as _manuals
from ragcore.db import working_groups_db_client as _groups

logger = logging.getLogger(__name__)

RRF_K = 60  # same constant as every per-corpus hybrid query

_FILTER_KEYS = {  # search_all_corpora_chunks argument -> corpus whose where-builder reads it
    "norm_filters": "ragcore",
    "standards_norm_filters": "standards",
    "envaudit_norm_filters": "envaudit",
    "ragcore_manuals_norm_filters": "ragcore_manuals",
}


def _named_corpora() -> dict[str, dict]:
    """corpus -> how to scope it (doc_ids its filters select) and how to fill in its hits."""
    mode = config.RAGCORE_RETRIEVAL_MODE
    return {
        "ragcore": dict(
            table="audit_chunks",
            from_sql="audit_chunks c JOIN document_metadata dm ON dm.doc_id = c.doc_id"
                     + (" LEFT JOIN key_audit_chunks k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id" if mode == "key_summary" else ""),
            cols=_ragcore._HIT_SELECT_COLUMNS_KEY_SUMMARY if mode == "key_summary" else _ragcore._HIT_SELECT_COLUMNS,
            where=_ragcore._build_ragcore_where, query=_ragcore._query, attach=_ragcore._attach_assets,
            scope_from="audit_chunks c JOIN document_metadata dm ON dm.doc_id = c.doc_id"),
        "standards": dict(
            table="standards_chunks",
            from_sql="standards_chunks c JOIN standards_doc_metadata d ON d.doc_id = c.doc_id",
            cols=_standards._HIT_SELECT_COLUMNS,
            where=_standards._build_standards_where, query=_standards._query, attach=_standards._attach_assets,
            scope_from="standards_chunks c JOIN standards_doc_metadata d ON d.doc_id = c.doc_id"),
        "envaudit": dict(
            table='"ENVAUDIT_audit_chunks"',
            from_sql='"ENVAUDIT_audit_chunks" c JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id'
                     + (' LEFT JOIN "ENVAUDIT_key_audit_chunks" k ON k.doc_id = c.doc_id AND k.chunk_id = c.chunk_id' if mode == "key_summary" else ""),
            cols=_envaudit._HIT_SELECT_COLUMNS_KEY_SUMMARY if mode == "key_summary" else _envaudit._HIT_SELECT_COLUMNS,
            where=_envaudit._build_envaudit_where, query=_envaudit._query, attach=_envaudit._attach_assets,
            scope_from='"ENVAUDIT_audit_chunks" c JOIN "ENVAUDIT_document_metadata" dm ON dm.doc_id = c.doc_id'),
        "ragcore_manuals": dict(
            table=_manuals.TABLE,
            from_sql=f"{_manuals.TABLE} c",
            cols=_manuals._HIT_SELECT_COLUMNS_KEY_SUMMARY if mode == "key_summary" else _manuals._HIT_SELECT_COLUMNS,
            where=_manuals._build_ragcore_manuals_where, query=_manuals._query, attach=None,
            scope_from=f"{_manuals.TABLE} c"),
    }


def _all_corpora() -> dict[str, dict]:
    corpora = _named_corpora()
    for code, table in _groups.discover_group_tables().items():
        corpora[code.lower()] = dict(
            table=f'"{table}"', from_sql=f'"{table}" c', cols=_groups._HIT_SELECT_COLUMNS,
            where=None, query=_groups._query, attach=(lambda rows, query_vector=None, _g=code: _groups._attach_group_assets(_g, rows)),
            scope_from=None)
    return corpora


def _real_filter(f: dict | None) -> bool:
    return any(v not in (None, "", [], {}) for v in (f or {}).values())


def scope(filters: dict) -> set[str] | None:
    """The documents the given filters select, across every corpus that was given one; None = no filter at all.
    Each corpus's own where-builder decides, so a filter means exactly what it means in that corpus's own search."""
    corpora = _named_corpora()
    docs: set[str] | None = None
    # A top-level "doc_ids" scopes the search to exactly those documents, whatever corpus table holds them (the four per-corpus filter
    # keys below cannot reach the working-group tables). Callers passed it before it was read, so their "search inside this document"
    # ranked every chunk of the corpus and kept the few that happened to belong to the document.
    only = {str(d) for d in filters["doc_ids"]} if _real_filter({"doc_ids": filters.get("doc_ids")}) else None
    for key, corpus in _FILTER_KEYS.items():
        f = filters.get(key)
        if not _real_filter(f):
            continue
        spec = corpora[corpus]
        where_sql, params = spec["where"](f)
        rows = spec["query"](f"SELECT DISTINCT c.doc_id::text AS doc_id FROM {spec['scope_from']} {where_sql}", params)
        docs = (docs or set()) | {r["doc_id"] for r in rows}
    if only is not None:
        docs = only if docs is None else docs & only
    return docs


def _ranked_ids(query_vector: list[float], query_text: str, doc_ids: set[str] | None, pool: int) -> list[tuple[str, str, str, float]]:
    """(corpus, doc_id, chunk_id, rrf_score), best first: RRF of the vector ranking and the BM25 ranking, each taken
    over every chunk of every corpus (restricted to doc_ids when given)."""
    corpora = _all_corpora()
    union = " UNION ALL ".join(
        f"SELECT '{name}'::text AS corpus, doc_id::text AS doc_id, chunk_id::text AS chunk_id, embedding, content_tsv FROM {spec['table']}"
        for name, spec in corpora.items())
    in_scope, scope_params = ("doc_id = ANY(%s)", [sorted(doc_ids)]) if doc_ids is not None else ("true", [])
    vec = _ragcore._vector_literal(query_vector)
    vector_rows = _ragcore._query(
        f"SELECT corpus, doc_id, chunk_id FROM ({union}) u WHERE {in_scope} ORDER BY embedding <=> %s::vector LIMIT %s",
        [*scope_params, vec, pool])
    if config.RAGCORE_META_KEYWORDS:
        # A passage's words include its document's title and country. Passages rarely repeat the name of the report they belong
        # to (the BBC report's passages do not say "BBC"; a standard's passages rarely its number), so a question that refers to
        # a document by its title or country could only find it by luck. The same IDF weighting applies: a rare title word
        # ("audiences", "kosovo") counts, a common one ("audit") barely does. Read from the registry at search time; the stored
        # chunk index is unchanged.
        tsv = "(u.content_tsv || coalesce(m.meta_tsv, ''::tsvector))"
        meta_join = ("LEFT JOIN (SELECT doc_id::text AS doc_id, to_tsvector('english', coalesce(title, '') || ' ' || coalesce(country, ''))"
                     " AS meta_tsv FROM registry_documents) m ON m.doc_id = u.doc_id")
    else:
        tsv, meta_join = "u.content_tsv", ""
    match_sql, match_params, score_sql, score_params = corpus_bm25.text_leg_sql(query_text, tsv=tsv)
    text_rows = _ragcore._query(
        f"SELECT u.corpus, u.doc_id, u.chunk_id FROM ({union}) u {meta_join} WHERE {match_sql} AND {in_scope.replace('doc_id', 'u.doc_id')} "
        f"ORDER BY {score_sql} DESC LIMIT %s",
        [*match_params, *scope_params, *score_params, pool]) if match_params else []
    score: dict[tuple, float] = {}
    for rows in (vector_rows, text_rows):
        for pos, r in enumerate(rows, start=1):
            key = (r["corpus"], r["doc_id"], r["chunk_id"])
            score[key] = score.get(key, 0.0) + 1.0 / (RRF_K + pos)
    return [(*key, s) for key, s in sorted(score.items(), key=lambda kv: -kv[1])]


def _hydrate(corpus: str, spec: dict, pairs: list[tuple[str, str]], query_vector: list[float], query_text: str) -> dict[tuple, dict]:
    """Full hits for (doc_id, chunk_id) pairs of one corpus, through that corpus's own columns, joins and assets."""
    _, _, bm25_score, score_params = corpus_bm25.text_leg_sql(query_text)
    vec = _ragcore._vector_literal(query_vector)
    rows = spec["query"](
        f"""SELECT {spec['cols']}, 0.0 AS score, 1 - (c.embedding <=> %s::vector) AS vector_similarity, {bm25_score} AS text_rank
            FROM {spec['from_sql']}
            WHERE (c.doc_id::text, c.chunk_id::text) IN (SELECT * FROM unnest(%s::text[], %s::text[]))""",
        [vec, *score_params, [d for d, _ in pairs], [ch for _, ch in pairs]])
    for r in rows:
        r["vector_similarity"] = float(r["vector_similarity"])
        r["text_rank"] = float(r["text_rank"] or 0.0)
        r.setdefault("assets", [])
    if spec.get("attach") and rows:
        spec["attach"](rows, query_vector=query_vector)
    return {(str(r["doc_id"]), str(r["chunk_id"])): r for r in rows}


def _outside_scope(query_vector: list[float], query_text: str, doc_ids: set[str]) -> list[tuple[str, str, str, float]]:
    """Premise check for a filtered search. The filter usually comes from a document the question names; when the
    question names the wrong one, a hard scope can only ever return that wrong document. So rank the whole corpus
    once without the filter: if none of the scoped documents' passages is among the first
    RAGCORE_PREMISE_CHECK_DEPTH, the topic lives mainly elsewhere and the best RAGCORE_PREMISE_CHECK_PASSAGES passages
    from outside the scope are returned too (marked, so the answer can say where the point actually comes from).
    Measured 2026-10-29 (eval_premise.py): with a correct filter a scoped passage ranks within the first 11 in 90% of
    searches (first in half), so the check fires on ~13% of them; with a wrongly named standard it fires on ~74%."""
    ranked = _ranked_ids(query_vector, query_text, None, config.RAGCORE_UNIFIED_POOL)
    if any(doc_id in doc_ids for _, doc_id, _, _ in ranked[:config.RAGCORE_PREMISE_CHECK_DEPTH]):
        if not config.RAGCORE_PREMISE_TOP_OUTSIDE:
            return []
        # The filter is a cue (a country, a year), not proof that the answer lies inside it: a document ABOUT an Australian audit
        # need not be published by Australia. A passage from outside the scope that ranks among the best overall for the question
        # is therefore kept too, after the scoped ones and marked, whether or not the scope also has a passage up there.
        return [r for r in ranked[:config.RAGCORE_PREMISE_CHECK_DEPTH] if r[1] not in doc_ids][:config.RAGCORE_PREMISE_CHECK_PASSAGES]
    return [r for r in ranked if r[1] not in doc_ids][:config.RAGCORE_PREMISE_CHECK_PASSAGES]


# ── Boosts (RAGCORE_NAMED_DOC_BOOST) ──────────────────────────────────────────────────────────────────────────────────────
# A document the question names is a ranking signal for the turn, not its scope. A question that names a standard by number and
# describes a report in its own words ("how does Kosovo's IT audit of the Civil Status Information System measure against ISSAI
# 3000?") lost the report whenever the standard became every search's scope (2026-12-09 coverage check: 6 of 8). With boosts on,
# every search keeps the scope its filters give it, and each named document's own passages, ranked by the same hybrid search as
# if it were the whole corpus, are merged in at full weight -- so every named document is represented in every search and nothing
# else is excluded. Two variants measured worse (2026-12-09 coverage check, 106 questions): turning document-identifying filters
# (a doc id, a standard number, a title) into boosts spread one report's search over every report of its country and the report
# was trimmed at the writer's passage cap; giving narrowed searches no boosts lost the second named standard whenever the
# question's filters narrowed every search to the first one, or mixed a standard with a country's reports into a filter that
# matched nothing. (A single extra RRF list shared by all named documents was too weak: one of two named standards was crowded
# out of its own list.)

# Documents the question names, found by the registry lookup (named_documents.find); set by the pipeline for the turn.
BOOST_DOC_IDS: contextvars.ContextVar[tuple] = contextvars.ContextVar("unified_search_boost_doc_ids", default=())


def _merge_named(base: list[tuple], legs: list[list[tuple]]) -> list[tuple]:
    """Each named document's own ranking (its passages ranked by the same hybrid search, as if it were the whole corpus) merged
    into the corpus-wide ranking: a passage keeps the higher of its two scores. Both are RRF over a vector and a keyword ranking,
    so they are on one scale -- a named document's best passage competes with the best passage anywhere, at full weight."""
    score = {(c, d, ch): s for c, d, ch, s in base}
    for leg in legs:
        for c, d, ch, s in leg:
            score[(c, d, ch)] = max(score.get((c, d, ch), 0.0), s)
    return [(*key, s) for key, s in sorted(score.items(), key=lambda kv: -kv[1])]


# Most passages one document may contribute to a search's results (0 = no limit). The pipeline sets it for a question that asks for
# documents to be listed: a few large documents with dozens of matching passages otherwise fill every slot and a document with one
# short passage falls just past the cut (the broadband listing, 2026-11-19: the sixth report ranked 3rd-8th among documents and
# 53rd among passages). The ranking is unchanged; a document's weaker passages simply make room. Applied to every broad question it
# cost facts on questions that need depth in one document, so it is tied to the listing signal only.
PER_DOC_LIMIT: contextvars.ContextVar[int] = contextvars.ContextVar("unified_search_per_doc_limit", default=0)


def _limit_per_doc(ranked: list, limit: int, per_doc: int) -> list:
    """The best `limit` rows with at most `per_doc` per document; when that leaves slots empty (fewer documents than slots), the
    best of the rows left out fill them, so the limit only ever decides who gets a slot first. Rank order is kept."""
    if per_doc <= 0:
        return ranked[:limit]
    seen: dict = {}
    chosen: set = set()
    for i, row in enumerate(ranked):
        key = (row[0], row[1])                      # (corpus, doc_id)
        if seen.get(key, 0) >= per_doc:
            continue
        seen[key] = seen.get(key, 0) + 1
        chosen.add(i)
        if len(chosen) >= limit:
            break
    for i in range(len(ranked)):
        if len(chosen) >= limit:
            break
        chosen.add(i)
    return [ranked[i] for i in sorted(chosen)]


def search(query_text: str, query_vector: list[float], filters: dict, limit: int) -> list[dict]:
    """Up to `limit` hits from all corpora, best first, each with source_corpus and the unified score -- plus, for a
    filtered search that fails the premise check (_outside_scope), a few passages from outside the scope, after all
    the scoped ones and marked _outside_scope.

    With RAGCORE_NAMED_DOC_BOOST, every search -- however its filters scope it, and also when they select nothing -- gets each
    document the question names (BOOST_DOC_IDS) merged in at full weight (_merge_named). Except a caller's top-level doc_ids:
    the pipeline's own "rank the passages of these documents" calls (capping a document read in full, searching within a
    document) pass the exact documents and take a limit sized to them, so passages added from elsewhere would only push the
    documents' own passages off the end."""
    pool = max(limit, config.RAGCORE_UNIFIED_POOL)
    exact_documents = _real_filter({"doc_ids": filters.get("doc_ids")})
    named = sorted({str(d) for d in BOOST_DOC_IDS.get()}) if config.RAGCORE_NAMED_DOC_BOOST and not exact_documents else []
    # one ranking per named document, so two named documents never compete for one list's places
    named_legs = [_ranked_ids(query_vector, query_text, {d}, pool) for d in named]
    if named:
        logger.info("unified_search: named documents ranked at full weight: %s", named)
    docs = scope(filters)
    # The premise check asks whether a user's FILTER (a country, a year, a title) matched anything relevant. A search scoped only by
    # document ids has no such premise -- the caller already chose the documents -- so it fetches no passages from outside them.
    has_filter = any(_real_filter(filters.get(k)) for k in _FILTER_KEYS)
    misfire = docs is not None and not docs
    if misfire and not (config.RAGCORE_FILTER_MISFIRE and has_filter and query_text):
        logger.warning("unified_search: the filters %s select no document -- %s", filters,
                       "only the documents the question names are ranked" if named else "nothing to rank")
        if not named:
            return []
        ranked, outside = _limit_per_doc(_merge_named([], named_legs), limit, PER_DOC_LIMIT.get()), []
    elif misfire:
        # A filter that selects no document at all is a cue that misfired (a title, type or place read out of the question that
        # matches nothing in the library), not evidence that nothing relevant exists. Rank without it; every passage is marked as
        # outside the named scope, so the answer says where the point actually comes from, and the turn ledger records it.
        from ragcore.core import turn_ledger
        turn_ledger.record("filter_misfire", turn_ledger.DEGRADED,
                           "the filters read from the question select no document in the library; the search ran without them",
                           "passages are marked as outside the scope the question seemed to name")
        logger.warning("unified_search: the filters %s select no document -- ranking without them, passages marked outside the scope", filters)
        # The documents the question names are not outside any scope the question set, so their passages stay unmarked.
        ranked = _limit_per_doc(_merge_named([], named_legs), limit, PER_DOC_LIMIT.get()) if named else []
        taken = {r[:3] for r in ranked}
        outside = [r for r in _ranked_ids(query_vector, query_text, None, pool) if r[:3] not in taken][:limit]
    else:
        base = _ranked_ids(query_vector, query_text, docs, pool)
        if named:
            base = _merge_named(base, named_legs)
        ranked = _limit_per_doc(base, limit, PER_DOC_LIMIT.get())
        outside = (_outside_scope(query_vector, query_text, docs)
                   if docs is not None and has_filter and query_text and config.RAGCORE_PREMISE_CHECK else [])
    corpora = _all_corpora()
    by_corpus: dict[str, list[tuple[str, str]]] = {}
    for corpus, doc_id, chunk_id, _ in ranked + outside:
        by_corpus.setdefault(corpus, []).append((doc_id, chunk_id))
    filled: dict[tuple, dict] = {}
    # One fill-in query per corpus, concurrently; .result() re-raises, so a failed corpus is never silently missing.
    with ThreadPoolExecutor(max_workers=max(1, len(by_corpus))) as pool:
        futures = {c: pool.submit(_hydrate, c, corpora[c], by_corpus[c], query_vector, query_text) for c in by_corpus}
        for corpus, future in futures.items():
            for (doc_id, chunk_id), hit in future.result().items():
                filled[(corpus, doc_id, chunk_id)] = hit
    hits = []
    for corpus, doc_id, chunk_id, rrf in ranked:
        hit = filled.get((corpus, doc_id, chunk_id))
        if hit is None:
            continue
        hit["source_corpus"] = corpus
        hit["score"] = rrf
        hits.append(hit)
    if outside:
        # Scored just below the last scoped hit, in their own order: score decides citation order and which hits
        # survive an over-long prompt, and these must never displace a passage from the documents asked about.
        floor = min((h["score"] for h in hits), default=outside[0][3])
        top = outside[0][3]
        # By default the outside passages sit just below the last scoped hit. With RAGCORE_PREMISE_OUTSIDE_RANK they are scaled so that
        # the best one ties the best scoped hit and the order is by score: when the check fired, no scoped document has a passage among
        # the best overall, so a scoped hit above them is the weaker evidence (S03, 2026-11-13: the passages that held the answer
        # were retrieved, ranked after every scoped hit, and cut).
        ceiling = max((h["score"] for h in hits), default=top) if config.RAGCORE_PREMISE_OUTSIDE_RANK else floor * 0.99
        for corpus, doc_id, chunk_id, rrf in outside:
            hit = filled.get((corpus, doc_id, chunk_id))
            if hit is None:
                continue
            hit["source_corpus"] = corpus
            hit["score"] = ceiling * rrf / top
            hit["_outside_scope"] = True
            hits.append(hit)
        if config.RAGCORE_PREMISE_OUTSIDE_RANK:
            hits.sort(key=lambda h: (-h["score"], 0 if h.get("_outside_scope") else 1))   # a tie goes to the outside passage
        logger.warning("unified_search: premise check -- no passage of the %d scoped document(s) among the top %d "
                       "overall for %r; added %d passage(s) from outside the scope: %s", len(docs),
                       config.RAGCORE_PREMISE_CHECK_DEPTH, query_text, len(outside),
                       sorted({doc_id for _, doc_id, _, _ in outside}))
    logger.info("unified_search -> %d hit(s) from %d corpora (scope: %s documents)", len(hits), len(by_corpus),
                "all" if docs is None else len(docs))
    return hits
