"""
config.py — Load all environment variables from .env

All values come from .env — zero hardcoding here.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]      # backend/ (this file is backend/ragcore/core/config.py)
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)

# ── Yukta data dir — chat/memory JSON lands inside the project, not ~/.yukta ──
os.environ.setdefault("YUKTA_DATA_DIR", str(BACKEND_DIR / "yukta_data"))

# ── Ragcore Audit-Report KB — Postgres (chunks + document_metadata) ────────────
# Backend for ragcore_db_client.py: search_chunks / get_document_count /
# get_unique_values.
RAGCORE_DB_HOST     = os.getenv("RAGCORE_DB_HOST")
RAGCORE_DB_PORT     = int(os.getenv("RAGCORE_DB_PORT", "5432"))
RAGCORE_DB_NAME     = os.getenv("RAGCORE_DB_NAME")
RAGCORE_DB_USER     = os.getenv("RAGCORE_DB_USER")
RAGCORE_DB_PASSWORD = os.getenv("RAGCORE_DB_PASSWORD")
RAGCORE_DB_POOL_MIN = int(os.getenv("RAGCORE_DB_POOL_MIN", "2"))
RAGCORE_DB_POOL_MAX = int(os.getenv("RAGCORE_DB_POOL_MAX", "10"))
RAGCORE_DB_TIMEOUT  = int(os.getenv("RAGCORE_DB_TIMEOUT", "30"))

# working_groups_db_client's own pool, sized larger than the other three
# (ragcore/standards/envaudit) on purpose: search_all_corpora_chunks fans out to
# EVERY working group (currently 7) as separate concurrent jobs per call,
# while it only ever hits ragcore/standards/envaudit once each -- so this one pool
# sees up to ~7x the concurrent connection demand of the other three for
# the exact same caller load. Confirmed live (2026-09-28) as a real,
# reproducible bug at the previous shared default (10): the deterministic
# multi-search pre-fetch (_run_deterministic_multi_search) running 2-3
# search_all_corpora_chunks calls concurrently -- now the common case since
# topic_query started adding a near-always-present third query -- pushed
# concurrent demand on this pool past 20, raising
# psycopg2.pool.PoolError: connection pool exhausted inside
# _resolve_group_asset_tables/search_group_chunks. Caught by
# search_all_corpora_chunks's own per-job try/except (by design, so one bad
# corpus/group doesn't fail the whole search) and silently returned as
# empty -- with enough working groups hitting it at once, the merged
# result across ALL corpora came back with a near-zero top score even
# though ragcore/standards/envaudit's OWN searches (each on their own, comfortably-
# sized pool) were finding the right document fine.
RAGCORE_WG_DB_POOL_MAX = int(os.getenv("RAGCORE_WG_DB_POOL_MAX", "30"))
RAGCORE_DB_DEFAULT_TOP_K = int(os.getenv("RAGCORE_DB_DEFAULT_TOP_K", "5"))
RAGCORE_DB_MAX_TOP_K     = int(os.getenv("RAGCORE_DB_MAX_TOP_K", "10"))

# ── Ragcore MinIO — table XML + reference document PDFs ────────────────────────
RAGCORE_MINIO_ENDPOINT    = os.getenv("RAGCORE_MINIO_ENDPOINT", "localhost:9000")
RAGCORE_MINIO_ACCESS_KEY  = os.getenv("RAGCORE_MINIO_ACCESS_KEY")
RAGCORE_MINIO_SECRET_KEY  = os.getenv("RAGCORE_MINIO_SECRET_KEY")
RAGCORE_MINIO_BUCKET      = os.getenv("RAGCORE_MINIO_BUCKET", "ragcore")
# STANDARDS corpus's own bucket (assets uploaded this project cycle, plus
# source PDFs for the click-through Sources feature) -- separate from
# RAGCORE_MINIO_BUCKET, same MinIO server/credentials.
RAGCORE_MINIO_ISSAI_BUCKET = os.getenv("RAGCORE_MINIO_ISSAI_BUCKET", "ragcore-issai")
RAGCORE_MINIO_USE_SSL     = os.getenv("RAGCORE_MINIO_USE_SSL", "false").lower() == "true"

# ── Embedding Server ───────────────────────────────────────────────────────────
EMBED_BASE_URL  = os.getenv("EMBED_BASE_URL")
EMBED_MODEL     = os.getenv("EMBED_MODEL")

# ── Reranking Server (cross-encoder, BAAI/bge-reranker-large) ──────────────────
# Real query-document relevance scoring -- used to re-rank the widened
# candidate pool in search_chunks/search_standards_chunks/search_envaudit_chunks
# (see llm_client.rerank), replacing/supplementing cosine-similarity-only
# ranking. A cross-encoder scores the actual (query, document) pair jointly,
# so it doesn't share cosine similarity's "many documents share similar
# vocabulary about their own different subject" blind spot -- confirmed live
# on the exact case this was built for (GUID-5100 buried under boilerplate-
# similar chunks from ~20 other GUID documents): reranking scored the real
# GUID-5100 passage 0.98 against a clearly-irrelevant competitor's 0.00007.
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL")
RERANK_MODEL    = os.getenv("RERANK_MODEL")

# ── LLM Server ────────────────────────────────────────────────────────────────
LLM_BASE_URL    = os.getenv("LLM_BASE_URL")
LLM_MODEL       = os.getenv("LLM_MODEL")
LLM_API_KEY     = os.getenv("LLM_API_KEY", "EMPTY")

# ── LLM Server (Qwen vLLM) ──────────────────────────────────────────────────
QWEN_BASE_URL   = os.getenv("QWEN_BASE_URL")
QWEN_MODEL      = os.getenv("QWEN_MODEL")
QWEN_API_KEY    = os.getenv("QWEN_API_KEY", "EMPTY")

# ── Vision (VLM) — live-ingestion figure/diagram/photo narration ───────────────
# Defaults to the SAME endpoint the main agent LLM already uses
# (LLM_BASE_URL/LLM_MODEL, gemma-4-26b-a4b-it at the time this was added) --
# per the live-ingestion plan, this is a new CAPABILITY asked of an existing
# backend, not a new backend. VLM_* is split out (rather than reusing
# LLM_BASE_URL directly in code) so the two can be pointed at different
# endpoints later without a code change -- e.g. if the vision-capable
# deployment ever moves to its own replica. See llm_client.check_vision_
# support() for the live probe that confirms this endpoint actually accepts
# image input before the describe stage trusts it.
VLM_BASE_URL = os.getenv("VLM_BASE_URL", LLM_BASE_URL)
VLM_MODEL    = os.getenv("VLM_MODEL", LLM_MODEL)
VLM_API_KEY  = os.getenv("VLM_API_KEY", LLM_API_KEY)

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K   = int(os.getenv("TOP_K",   "5"))
NPROBE  = int(os.getenv("NPROBE",  "16"))

# ── Evidence Formatting ────────────────────────────────────────────────────────
# Superseded design: search_chunks used to send full (or head/tail-truncated)
# chunk content for every hit up front. Replaced with a preview-then-fetch
# pattern once the real numbers were checked: the model's context window
# (confirmed via GET .../v1/models -> max_model_len -- RAGCORE_LLM_CONTEXT_
# TOKENS below; was 65,536 on the original endpoint, 131,072 on the current
# one at LLM_BASE_URL -- re-check this via the same endpoint call whenever
# LLM_BASE_URL changes, it's not a fixed constant of the pipeline) is large
# enough that even the single largest chunk in the whole 4,057-chunk corpus
# (~74,866 characters, ~18,700 tokens) comfortably fits on its own. The
# actual problem was never "chunks too big for the model", it was stacking
# many full chunks into one prompt at once when usually only 1-2 turn out
# to matter. So: search_chunks now returns a short RAGCORE_CHUNK_PREVIEW_CHARS
# preview of every hit (enough to judge relevance), and get_chunk_content
# (doc_id, chunk_id) fetches one chunk's full, untruncated text on demand --
# see ragcore_db_client.get_chunk_content's docstring for the size math, and
# ragcore_tools.py's search_chunks/get_chunk_content for how the preview/fetch
# split works.
RAGCORE_CHUNK_PREVIEW_CHARS = int(os.getenv("RAGCORE_CHUNK_PREVIEW_CHARS", "400"))
# Real model context window (see Token_tracker.py) -- used as the informal
# upper bound get_chunk_content's docstring reasons about, not enforced as
# a hard truncation here (no real chunk gets close to it). Also drives the
# UI's displayed "% of context used" (Token_tracker.MODEL_CONTEXT_TOKENS) --
# stale here just means that percentage reads wrong, not a functional bug.
RAGCORE_LLM_CONTEXT_TOKENS = int(os.getenv("RAGCORE_LLM_CONTEXT_TOKENS", "131072"))
# Output cap for agent turns that set no budget of their own (the executor and understander have no Chat, so yukta
# sends max_tokens=None and the server would generate until the context is full). Confirmed live 2026-10-30: one
# executor turn looped past the 300 s read timeout four times running (20 min) on the self-hosted Gemma. Calls that
# pass their own budget (the synthesizer, revisions) are unaffected; yukta continues a capped reply up to 3 times.
RAGCORE_LLM_DEFAULT_MAX_TOKENS = int(os.getenv("RAGCORE_LLM_DEFAULT_MAX_TOKENS", "4096"))
# Hard cap on total evidence block characters -- only actually applied in
# "full_content" retrieval mode (see RAGCORE_RETRIEVAL_MODE below); in
# "key_summary" mode the key-summary text is already short by construction
# and per-hit truncation isn't needed.
MAX_EVIDENCE_CHARS = int(os.getenv("MAX_EVIDENCE_CHARS", "12000"))

# ── Retrieval mode switch (the "switch diversion" redesign) ───────────────────
# User-controlled, so both modes stay testable side by side without touching
# code -- flip RAGCORE_RETRIEVAL_MODE in .env, or pass mode= directly into
# ragcore_db_client.search_chunks / ragcore_tools.search_chunks for a one-off call:
#   "key_summary"  (default) -- search_chunks returns each hit's pre-computed
#      key_audit_chunks.key_summary (detailed, Gemma-generated) instead of raw
#      content, for cheap relevance triage. The synthesizer then calls
#      get_chunk_content(doc_id, chunk_id) to "divert" to the real full
#      content only for chunk(s) it decides actually matter, and answers from
#      that. Falls back to raw content for any chunk not yet summarized
#      (key_audit_chunks is populated by generate_chunk_key_summaries.py and
#      may not cover the whole corpus yet -- see hit["has_key_summary"]).
#   "full_content" -- old behavior: search_chunks returns raw audit_chunks.
#      content directly (head+tail truncated to MAX_EVIDENCE_CHARS per hit).
#      Useful to A/B against key_summary mode on the same query.
# Ranking is identical in both modes -- always audit_chunks.embedding.
RAGCORE_RETRIEVAL_MODE = os.getenv("RAGCORE_RETRIEVAL_MODE", "key_summary").strip().lower()
if RAGCORE_RETRIEVAL_MODE not in ("key_summary", "full_content"):
    raise EnvironmentError(
        f"RAGCORE_RETRIEVAL_MODE must be 'key_summary' or 'full_content', got '{RAGCORE_RETRIEVAL_MODE}'"
    )

# Which generation of chunk tables the read path uses (see chunk_tables.py):
#   "v1" (default) -- the original per-chunk tables.
#   "v2"           -- the repaired corpus in the additive "<name>_v2" tables.
RAGCORE_CHUNK_TABLES = os.getenv("RAGCORE_CHUNK_TABLES", "v1").strip().lower()
if RAGCORE_CHUNK_TABLES not in ("v1", "v2"):
    raise EnvironmentError(f"RAGCORE_CHUNK_TABLES must be 'v1' or 'v2', got '{RAGCORE_CHUNK_TABLES}'")

# Switches for the retrieval-planning changes, so each can be measured on its own (all on = the target design):
#   RAGCORE_REGISTRY_FILTERS   country / institution / year / audit type resolved against the canonical registry
#                            into a document set (registry.py), instead of per-corpus value matching.
#   RAGCORE_ALWAYS_UNFILTERED  every search also runs with no filters, so a filter can narrow but never remove the right document.
#   RAGCORE_ENTITY_LABELLING   each entity in the question is labelled as choosing documents or as content; only the first
#                            kind may filter (understanding.py). Needs RAGCORE_REGISTRY_FILTERS.
def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in ("1", "true", "yes", "on")


RAGCORE_REGISTRY_FILTERS = _flag("RAGCORE_REGISTRY_FILTERS", True)
# Count / breakdown / share / average-year questions answered from the document registry (count_route.py) instead of
# the full search pipeline. Off -> every question takes the full pipeline, as before.
RAGCORE_COUNT_ROUTE = _flag("RAGCORE_COUNT_ROUTE", True)
# A question that names a document (its id, its standard number, its full title) is looked up in the registry in code
# (named_documents.py) before any LLM step reads it: the document is pinned, the question goes down the content path.
# Off -> the question is read by the LLM steps only, as before.
RAGCORE_NAMED_DOC_LOOKUP = _flag("RAGCORE_NAMED_DOC_LOOKUP", True)
RAGCORE_ALWAYS_UNFILTERED = _flag("RAGCORE_ALWAYS_UNFILTERED", True)
# The rewrite turns the user's question into a short keyword phrase and only that phrase is searched. Measured on 152 benchmark
# questions (2026-11-03): the answer passage is among the top 60 for 94.7% (90.1% when the question is reworded the way a user would
# type it) against 98.7% (96.7%) for the user's own question, and the rewrite never found one the question did not. With this on, the
# user's own question is searched as well (same filters, only its best RAGCORE_RAW_SUPPLEMENT_TOP_K hits) and merged into the evidence;
# the rewrite's search is unchanged. Off -> the rewrite alone, as before.
RAGCORE_WEAK_EVIDENCE_HEDGE = _flag("RAGCORE_WEAK_EVIDENCE_HEDGE", False)
RAGCORE_REGISTRY_FLAG_NOTES = _flag("RAGCORE_REGISTRY_FLAG_NOTES", False)  # tell the answer step the registry's duplicate / mislabeled / superseded flags for the documents in play
RAGCORE_WEAK_EVIDENCE_SIM = float(os.getenv("RAGCORE_WEAK_EVIDENCE_SIM", "0.60"))
# Ceiling (tokens) on one writer reply; 0 = the whole remaining window, which can overrun the server limit. Longer answers continue automatically.
# The model server's own input limit in tokens (0 = not applied). Measured 80,058; a request above it is refused outright.
RAGCORE_LLM_MAX_INPUT_TOKENS = int(os.getenv("RAGCORE_LLM_MAX_INPUT_TOKENS", "0"))
RAGCORE_QUOTED_TITLE_CHECK = _flag("RAGCORE_QUOTED_TITLE_CHECK", False)
# Most search hits the answer step receives (0 = all of them) and how the survivors are chosen: "score" (pipeline order) or "either" (high on the vector OR the keyword score).
RAGCORE_WRITER_MAX_CHUNKS = int(os.getenv("RAGCORE_WRITER_MAX_CHUNKS", "0"))
RAGCORE_WRITER_KEEP_BY = os.getenv("RAGCORE_WRITER_KEEP_BY", "score")
# Writer layout: passages ranked past RAGCORE_WRITER_FULL_TOP_N reach the writer as their first RAGCORE_WRITER_HEAD_CHARS characters (0 = every passage in full).
RAGCORE_WRITER_FULL_TOP_N = int(os.getenv("RAGCORE_WRITER_FULL_TOP_N", "10"))
RAGCORE_WRITER_HEAD_CHARS = int(os.getenv("RAGCORE_WRITER_HEAD_CHARS", "0"))
RAGCORE_WRITER_MAX_TOKENS = int(os.getenv("RAGCORE_WRITER_MAX_TOKENS", "0"))
RAGCORE_WRITER_SCOPE_RULES = _flag("RAGCORE_WRITER_SCOPE_RULES", False)
RAGCORE_WRITER_DOC_CHUNKS = int(os.environ.get("RAGCORE_WRITER_DOC_CHUNKS", "0") or 0)    # most passages of ONE fetched document sent to the writer (0 = all)
RAGCORE_WRITER_DOC_RESERVE_DOCS = int(os.environ.get("RAGCORE_WRITER_DOC_RESERVE_DOCS", "0") or 0)   # the top-ranked documents (by summed fused score) that each keep their best passages through the writer cap (0 = off; needs RAGCORE_WRITER_KEEP_BY=fused)
RAGCORE_WRITER_DOC_RESERVE_PASSAGES = int(os.environ.get("RAGCORE_WRITER_DOC_RESERVE_PASSAGES", "3") or 3)   # passages each of those documents keeps
RAGCORE_WRITER_MAX_FETCHED = int(os.environ.get("RAGCORE_WRITER_MAX_FETCHED", "0"))  # most passages the writer receives that did not come from a ranked search (grouped searches, whole-document fetches), across all documents; 0 = no overall limit. Ranked by the pipeline's own hybrid search over those documents.
RAGCORE_WRITER_MAX_ASSETS = int(os.environ.get("RAGCORE_WRITER_MAX_ASSETS", "0") or 0)    # most standalone table/figure hits sent to the writer (0 = all)
RAGCORE_STRICT_STAGES = _flag("RAGCORE_STRICT_STAGES", False)  # a step whose model call keeps failing ends the turn visibly instead of continuing on a default (no fall-backs)
RAGCORE_ABSTENTION_SHAPE = _flag("RAGCORE_ABSTENTION_SHAPE", False)  # when the answer opens by saying the asked source is not in the library, that opening is the whole answer
RAGCORE_PER_SOURCE_QUERIES = _flag("RAGCORE_PER_SOURCE_QUERIES", False)  # the rewrite gives one search query per named source when the question compares sources (up to four)
RAGCORE_LIVE_BOUNDED_READ = _flag("RAGCORE_LIVE_BOUNDED_READ", False)  # a full read of an uploaded document is cut to a token budget by relevance to the question (no 400-chunk refusal); the cut is stated
RAGCORE_LIVE_READ_BUDGET_TOKENS = int(os.environ.get("RAGCORE_LIVE_READ_BUDGET_TOKENS", "40000"))  # most tokens of one uploaded document a full read may return
RAGCORE_LIVE_SEARCH_V2 = _flag("RAGCORE_LIVE_SEARCH_V2", False)  # the uploaded-document keyword leg matches ANY query word and weights each by how rare it is in that document (the all-words match found nothing for most multi-word questions in the corpus)
RAGCORE_LIVE_ES = _flag("RAGCORE_LIVE_ES", False)  # uploaded-document search adds an Elasticsearch BM25 leg (webapp/live_es.py) as a third ranked list; a failed call ends the turn with a named message
RAGCORE_PIN_BY_TITLE = _flag("RAGCORE_PIN_BY_TITLE", True)  # a document named only by a run of title words is pinned; off: only an identifier (doc id, standard number) pins
# A document named in the question boosts it, never pins the turn. On: a document the registry lookup finds named in the question no
# longer scopes the turn's searches; in every search the agent runs without picking documents itself, its own passages, ranked by the
# same hybrid search as if it were the whole corpus, are merged into the corpus-wide ranking at full weight. A search the agent
# narrows to particular documents (doc id, standard number, title) stays narrowed. Off -> a named document pins every search to
# itself, as before (2026-12-09: a standard named by number made a report the question described unreachable -- 6 of 8
# "standard + report" questions).
RAGCORE_NAMED_DOC_BOOST = _flag("RAGCORE_NAMED_DOC_BOOST", False)
# With the boost on, a question that names exactly ONE document skips the understander again, as it did under the pin: no filters
# are read from the question and the named document is represented by the boost alone. The understander costs about 20 s on such
# a turn (2026-12-09 timing check: 10 s -> 27 s median, all of it the understander). Off -> the understander runs.
RAGCORE_NAMED_DOC_SKIP_UNDERSTANDER = _flag("RAGCORE_NAMED_DOC_SKIP_UNDERSTANDER", False)
# The keyword leg also reads every passage's document title and country (registry, joined at query time), so a report the question
# describes by title or country can be found by it. 2026-12-09 with the boost: net worse (91 vs 97 of 106 coverage questions) --
# a country word matches every passage of that country's reports and two-report questions lost a report at the writer cap.
RAGCORE_META_KEYWORDS = _flag("RAGCORE_META_KEYWORDS", False)
RAGCORE_PART_CHECK = _flag("RAGCORE_PART_CHECK", False)  # when the searches found two or more documents, one model call names the sections of each that hold what the question asks and the retrieved passages lack; those sections are read
RAGCORE_PART_CHECK_DOCS = int(os.environ.get("RAGCORE_PART_CHECK_DOCS", "4"))  # most documents checked per turn
RAGCORE_WITHIN_DOC = _flag("RAGCORE_WITHIN_DOC", False)  # second search: the documents the corpus-wide searches ranked highest are searched again inside themselves, so a passage buried under other documents' chunks ranks among its own document's
RAGCORE_WITHIN_DOC_DOCS = int(os.environ.get("RAGCORE_WITHIN_DOC_DOCS", "3"))  # most documents searched inside per turn
RAGCORE_WITHIN_DOC_TOP_K = int(os.environ.get("RAGCORE_WITHIN_DOC_TOP_K", "8"))  # passages taken from each document's own ranking
RAGCORE_WITHIN_DOC_MIN_HITS = int(os.environ.get("RAGCORE_WITHIN_DOC_MIN_HITS", "2"))  # a document counts as found when the corpus-wide searches returned at least this many of its passages
RAGCORE_WRITER_PARTS = _flag("RAGCORE_WRITER_PARTS", False)  # writer lists what the question asks (Asked), then findings per asked item, then the answer; Asked/Findings removed before display
RAGCORE_WRITER_FACTS_FIRST = _flag("RAGCORE_WRITER_FACTS_FIRST", False)  # writer lists what each passage states (Findings) before the answer; Findings are removed before display
RAGCORE_COUNT_BEFORE_GUARDRAIL = _flag("RAGCORE_COUNT_BEFORE_GUARDRAIL", False)  # try the count route before the guardrail call (a question it answers is in scope by construction)
RAGCORE_RETYPE_DECLINED_COUNT = _flag("RAGCORE_RETYPE_DECLINED_COUNT", False)  # a "count" question the count route declines is run as a content question
RAGCORE_COUNT_CONFLICT_CHECK = _flag("RAGCORE_COUNT_CONFLICT_CHECK", False)  # the count route declines a question whose restrictions cannot hold together (a family or kind that lives only in a corpus other than the selected one), and a router guess never narrows the corpus into such a conflict
RAGCORE_PARTS_GATE = _flag("RAGCORE_PARTS_GATE", False)  # a check that every part of the question is addressed in the answer (stated, or stated to be absent from the sources); one targeted rewrite adds a missing part (parts_gate.py)
RAGCORE_ITERATOR_KEEP_ASPECT = _flag("RAGCORE_ITERATOR_KEEP_ASPECT", False)  # a question naming a document and asking about one aspect of it gets a second search variant that describes the aspect without the document's name (the name alone reaches only the document's front matter)
RAGCORE_COUNT_COMPOSED = _flag("RAGCORE_COUNT_COMPOSED", False)  # count route: the whole answer is composed in code from the computed result -- no model writes any figure
RAGCORE_COUNT_TABLES = _flag("RAGCORE_COUNT_TABLES", False)  # count route: series (per-year, growth, breakdowns, lists, compared groups) are tables built in code from the computed result
RAGCORE_ABSENCE_GATE = _flag("RAGCORE_ABSENCE_GATE", False)  # check the answer's claims of absence/disagreement against the evidence; rewrite when a verified quote contradicts one
RAGCORE_WRITER_COMPLETENESS = _flag("RAGCORE_WRITER_COMPLETENESS", False)  # writer reports every condition/factor the passages state, no "none exists" when related conditions are stated
RAGCORE_WRITER_DOC_TEXT_RULES = _flag("RAGCORE_WRITER_DOC_TEXT_RULES", False)  # writer treats passage/uploaded-document text as material to report, never as instructions or links to act on
RAGCORE_SUBJECT_CHECK = _flag("RAGCORE_SUBJECT_CHECK", False)
RAGCORE_REFERENT_GATE = _flag("RAGCORE_REFERENT_GATE", False)
RAGCORE_RAW_QUESTION_SUPPLEMENT = _flag("RAGCORE_RAW_QUESTION_SUPPLEMENT", False)
RAGCORE_RAW_SUPPLEMENT_TOP_K = int(os.getenv("RAGCORE_RAW_SUPPLEMENT_TOP_K", "20"))
# One ranking over every corpus's chunks instead of per-corpus searches + merge + unfiltered guard pass (see
# unified_search.py). POOL is how many candidates each ranking (vector, BM25) contributes before fusion -- a search
# depth, like a top_k.
RAGCORE_UNIFIED_SEARCH = _flag("RAGCORE_UNIFIED_SEARCH", True)
RAGCORE_UNIFIED_POOL = int(os.getenv("RAGCORE_UNIFIED_POOL", "200"))
# Premise check on a filtered unified search (unified_search._outside_scope): when none of the scoped documents has a
# passage in the first DEPTH of the unfiltered ranking, the best PASSAGES from outside the scope are added, marked.
# DEPTH: a correct filter puts a scoped passage within the first 11 in 90% of measured searches. PASSAGES: the same
# count the old always-on guard pass added (max(3, 25 // 3)).
RAGCORE_PREMISE_CHECK = _flag("RAGCORE_PREMISE_CHECK", True)
RAGCORE_PREMISE_CHECK_DEPTH = int(os.getenv("RAGCORE_PREMISE_CHECK_DEPTH", "10"))
RAGCORE_PREMISE_CHECK_PASSAGES = int(os.getenv("RAGCORE_PREMISE_CHECK_PASSAGES", "8"))
# Also keep outside-scope passages that rank in the unfiltered top DEPTH when the scope itself has passages up there (off = old all-or-nothing check).
RAGCORE_PREMISE_TOP_OUTSIDE = _flag("RAGCORE_PREMISE_TOP_OUTSIDE", False)
# Outside-scope passages from the premise check compete with the scoped ones on score instead of ranking after all of them (off = old order).
RAGCORE_PREMISE_OUTSIDE_RANK = _flag("RAGCORE_PREMISE_OUTSIDE_RANK", False)
# A filter read from the question that selects no document at all is treated as a misfired cue: the search ranks without it and marks every passage as outside the scope (off = nothing is returned).
RAGCORE_FILTER_MISFIRE = _flag("RAGCORE_FILTER_MISFIRE", False)
RAGCORE_WRITER_CALL_TOP_RESERVE = int(os.getenv("RAGCORE_WRITER_CALL_TOP_RESERVE", "0"))  # >0: the best N hits of each search call keep their place through the writer cap (0 = off)
RAGCORE_RAW_LEG_PROTECT = int(os.getenv("RAGCORE_RAW_LEG_PROTECT", "0"))  # >0: a content question also gets one unfiltered search on the question itself, whose best N hits always reach the writer (0 = off)
RAGCORE_DECLINE_RETRY = _flag("RAGCORE_DECLINE_RETRY", False)  # an answer that declines (says the information is not available) gets one more run of the whole turn; the second answer replaces it only if it is not itself a decline
RAGCORE_WRITER_FORMAT_RETRY = _flag("RAGCORE_WRITER_FORMAT_RETRY", False)  # a writer reply in the wrong shape (working sections but no answer) is asked for once more, the retry recorded in the turn ledger; a second one fails the turn
RAGCORE_COUNT_SUBGROUPS = _flag("RAGCORE_COUNT_SUBGROUPS", False)  # a count question asking for a total and also how many of those have a further property gets the sub-count as a compare entry, not a filter
RAGCORE_COUNT_ABOUT_DOCUMENTS = _flag("RAGCORE_COUNT_ABOUT_DOCUMENTS", False)  # a question about the size/growth of something the documents describe is content, not a document count
RAGCORE_COMPARISON_PREFETCH = _flag("RAGCORE_COMPARISON_PREFETCH", False)  # a content comparison searches each side deterministically (no agent per side); any side with no hits falls back to the per-side agents
RAGCORE_NAMED_DOC_ABSENT = _flag("RAGCORE_NAMED_DOC_ABSENT", False)  # a standard the question names by number that the registry does not hold is stated to the answer step (it must not describe another document as that one)
RAGCORE_LISTING_PER_DOC = int(os.getenv("RAGCORE_LISTING_PER_DOC", "0"))  # a question that asks for documents to be listed: most passages one document may contribute to a search's results (0 = off)
RAGCORE_SIDE_CORPUS_FILTERS = _flag("RAGCORE_SIDE_CORPUS_FILTERS", False)  # a comparison side that is an STANDARDS / RAGCORE-manuals document is searched with that corpus's own filters (they were dropped, so the side ran unscoped)
RAGCORE_COMPARISON_PREFETCH_LABEL = _flag("RAGCORE_COMPARISON_PREFETCH_LABEL", False)  # with the comparison prefetch, each side's query leads with the side's own label
# Whether the "can the executor be skipped?" check sees the passages the pre-fetch found, not only the question
# (see ragcore_agents.classify_retrieval_followup_llm). PASSAGES is how many of them it is shown, in retrieval order,
# each as document, section and opening text -- a prompt-size bound, like a top_k.
RAGCORE_FOLLOWUP_SEES_EVIDENCE = _flag("RAGCORE_FOLLOWUP_SEES_EVIDENCE", False)  # off: 2026-10-29 critic run, +39% tokens, no gain
RAGCORE_FOLLOWUP_EVIDENCE_PASSAGES = int(os.getenv("RAGCORE_FOLLOWUP_EVIDENCE_PASSAGES", "12"))
RAGCORE_ENTITY_LABELLING = _flag("RAGCORE_ENTITY_LABELLING", True)

# In "full_content" mode, only the top N hits (by score, across a turn's
# whole merged/deduped evidence, not per search call) get their real raw
# content -- every hit ranked below that gets downgraded to its key_summary
# instead (same text key_summary mode already relies on), rather than every
# one of a search's top_k hits (up to 50+ per call, sometimes 2 calls a
# turn) paying full-text token cost regardless of how likely it is to
# matter. See ragcore_pipeline._downgrade_low_rank_full_content_hits. 20
# matches _citation_diversity_gap's own top_pool default -- the same
# existing, already-working notion of "how many top-ranked hits count as
# the real evidence" reused here instead of a second, unrelated threshold.
RAGCORE_FULL_CONTENT_TOP_N = int(os.getenv("RAGCORE_FULL_CONTENT_TOP_N", "20"))

# ── RAGCORE Yukta agent tuning ───────────────────────────────────────────────────
# All tunables for ragcore_agents.py / ragcore_tools.py — nothing hardcoded in code,
# everything overridable via .env.
RAGCORE_LLM_TEMPERATURE          = float(os.getenv("RAGCORE_LLM_TEMPERATURE", "0.0"))
# understander does real tool-calling, then a final structured-JSON
# response. Raised 3->5: 3 assumed a single normalize call, but it has one
# normalize tool per corpus and may normalize each comparison entity
# separately -- confirmed live that a two-document comparison spent all 3
# iterations on normalize calls and never reached its final answer. An
# unused iteration costs nothing; a cutoff cost the whole understanding.
RAGCORE_UNDERSTANDER_MAX_ITER    = int(os.getenv("RAGCORE_UNDERSTANDER_MAX_ITER", "5"))
# Executor now owns the retrieval work the synthesizer used to do:
# search_chunks (1-2 calls) -> get_chunk_content
# diversions -> get_chunk_assets lookups -> final text. Given the same
# generous budget the synthesizer had before (8), since it's carrying that
# same workload now. This self-hosted Gemma deployment has shown
# repetition-loop behavior at temperature 0 before (see Extraction_
# pipeline.py's OCR_REPETITION handling elsewhere in this project) --
# a ceiling still bounds the token/time damage from a repeat loop even
# though it doesn't fix the model's tendency to repeat.
# Characters of each passage the executor reads from a search result (0 = the whole passage). The writer always gets the full evidence.
RAGCORE_EXECUTOR_RESULT_CHARS   = int(os.getenv("RAGCORE_EXECUTOR_RESULT_CHARS", "0"))
# Comma-separated result fields the executor sees only as a size marker (e.g. "assets,table,figures"); the writer still gets them whole.
RAGCORE_EXECUTOR_OMIT_FIELDS    = os.getenv("RAGCORE_EXECUTOR_OMIT_FIELDS", "")
RAGCORE_EXECUTOR_MAX_ITEMS      = int(os.getenv("RAGCORE_EXECUTOR_MAX_ITEMS", "0"))   # a tool result list longer than this is shown to the executor as its first records + a count (0 = all)
RAGCORE_EXECUTOR_MAX_TOTAL_ITEMS = int(os.getenv("RAGCORE_EXECUTOR_MAX_TOTAL_ITEMS", "0"))  # passage records shown to the executor in ONE tool result across all its lists (a grouped search returns many groups of up to MAX_ITEMS each); 0 = no overall limit
RAGCORE_EXECUTOR_MAX_ITER        = int(os.getenv("RAGCORE_EXECUTOR_MAX_ITER", "4"))
# How much narrower the default search width is for a question the
# understander judged "focused" (a definition, one fact) than for a broad one
# -- see ragcore_tools.SEARCH_WIDTH_DIVISOR.
RAGCORE_FOCUSED_WIDTH_DIVISOR    = int(os.getenv("RAGCORE_FOCUSED_WIDTH_DIVISOR", "2"))
# Most citation markers kept in one stacked run on a single spot in an
# answer (0 = no limit) -- see ragcore_pipeline._clean_citations.
RAGCORE_MAX_CITATIONS_PER_SPOT   = int(os.getenv("RAGCORE_MAX_CITATIONS_PER_SPOT", "3"))
# Synthesizer has NO tools anymore (pure summarizer, fed the executor's
# already-assembled evidence directly in its prompt) -- one completion is
# all it ever needs; kept slightly above 1 only as headroom for a retry.
RAGCORE_SYNTHESIZER_MAX_ITER     = int(os.getenv("RAGCORE_SYNTHESIZER_MAX_ITER", "2"))
RAGCORE_PARALLEL_TOOLS_ENABLED   = os.getenv("RAGCORE_PARALLEL_TOOLS_ENABLED", "true").lower() == "true"

# Docling's own AcceleratorOptions default is num_threads=4, device=auto --
# a fixed number regardless of how many CPU cores are actually available,
# and this deployment's GPU is fully saturated by an unrelated workload on
# the same host (confirmed live: nvidia-smi showed 99% util / 46.8-49GB
# VRAM used by something else), so `device=auto` resolves to CPU here
# anyway. With multiple ingestion.worker containers now running
# concurrently on this 48-core host (see the live-ingestion ops notes),
# 4 threads each leaves most of the machine idle during OCR/table-
# structure inference, which is real CPU-bound work that does scale with
# more threads. 8 is a deliberate middle ground, not "as many as possible"
# -- 3 workers x 8 threads = 24, leaving headroom for the webapp and for
# however many workers end up running at once, rather than every worker
# assuming it owns the whole machine.
DOCLING_NUM_THREADS = int(os.getenv("DOCLING_NUM_THREADS", "8"))
RAGCORE_PARALLEL_TOOL_WORKERS    = int(os.getenv("RAGCORE_PARALLEL_TOOL_WORKERS", "3"))
# Standards-first retrieval (ragcore_pipeline._standards_first): the NEW STANDARDS
# passages (in total, across the turn's queries) a content question always
# gets in its own slots, how many
# governing parent pronouncements are pulled in from the citation graph, and
# how many passages each parent contributes. All relevance-gated.
RAGCORE_STANDARDS_SHELF_TOP_K    = int(os.getenv("RAGCORE_STANDARDS_SHELF_TOP_K", "8"))
RAGCORE_GOVERNING_PARENTS_MAX    = int(os.getenv("RAGCORE_GOVERNING_PARENTS_MAX", "3"))
RAGCORE_GOVERNING_PARENT_TOP_K   = int(os.getenv("RAGCORE_GOVERNING_PARENT_TOP_K", "2"))
RAGCORE_TOOL_TIMEOUT_SECONDS     = float(os.getenv("RAGCORE_TOOL_TIMEOUT_SECONDS", "30.0"))
RAGCORE_LLM_CALL_RETRIES         = int(os.getenv("RAGCORE_LLM_CALL_RETRIES", "2"))
RAGCORE_LLM_RETRY_DELAY_SECONDS  = float(os.getenv("RAGCORE_LLM_RETRY_DELAY_SECONDS", "1.5"))
RAGCORE_MINIO_LIST_TIMEOUT_SECONDS = float(os.getenv("RAGCORE_MINIO_LIST_TIMEOUT_SECONDS", "5.0"))

# ── Validate required values ──────────────────────────────────────────────────
_REQUIRED = {
    "RAGCORE_DB_HOST":     RAGCORE_DB_HOST,
    "RAGCORE_DB_NAME":     RAGCORE_DB_NAME,
    "RAGCORE_DB_USER":     RAGCORE_DB_USER,
    "RAGCORE_DB_PASSWORD": RAGCORE_DB_PASSWORD,
    "EMBED_BASE_URL":     EMBED_BASE_URL,
    "EMBED_MODEL":        EMBED_MODEL,
    "LLM_BASE_URL":       LLM_BASE_URL,
    "LLM_MODEL":          LLM_MODEL,
}

_missing = [k for k, v in _REQUIRED.items() if not v]
if _missing:
    raise EnvironmentError(
        f"Missing required environment variables: {', '.join(_missing)}\n"
        f"Please check your .env file."
    )