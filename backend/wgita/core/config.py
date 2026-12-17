"""
config.py — Load all environment variables from .env

All values come from .env — zero hardcoding here.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]      # backend/ (this file is backend/wgita/core/config.py)
load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=True)

# ── Yukta data dir — chat/memory JSON lands inside the project, not ~/.yukta ──
os.environ.setdefault("YUKTA_DATA_DIR", str(BACKEND_DIR / "yukta_data"))

# ── Wagita Audit-Report KB — Postgres (chunks + document_metadata) ────────────
# Backend for wagita_db_client.py: search_chunks / get_document_count /
# get_unique_values.
WAGITA_DB_HOST     = os.getenv("WAGITA_DB_HOST")
WAGITA_DB_PORT     = int(os.getenv("WAGITA_DB_PORT", "5432"))
WAGITA_DB_NAME     = os.getenv("WAGITA_DB_NAME")
WAGITA_DB_USER     = os.getenv("WAGITA_DB_USER")
WAGITA_DB_PASSWORD = os.getenv("WAGITA_DB_PASSWORD")
WAGITA_DB_POOL_MIN = int(os.getenv("WAGITA_DB_POOL_MIN", "2"))
WAGITA_DB_POOL_MAX = int(os.getenv("WAGITA_DB_POOL_MAX", "10"))
WAGITA_DB_TIMEOUT  = int(os.getenv("WAGITA_DB_TIMEOUT", "30"))

# working_groups_db_client's own pool, sized larger than the other three
# (wgita/intosai/wgea) on purpose: search_all_corpora_chunks fans out to
# EVERY working group (currently 7) as separate concurrent jobs per call,
# while it only ever hits wgita/intosai/wgea once each -- so this one pool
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
# though wgita/intosai/wgea's OWN searches (each on their own, comfortably-
# sized pool) were finding the right document fine.
WAGITA_WG_DB_POOL_MAX = int(os.getenv("WAGITA_WG_DB_POOL_MAX", "30"))
WAGITA_DB_DEFAULT_TOP_K = int(os.getenv("WAGITA_DB_DEFAULT_TOP_K", "5"))
WAGITA_DB_MAX_TOP_K     = int(os.getenv("WAGITA_DB_MAX_TOP_K", "10"))

# ── Wagita MinIO — table XML + reference document PDFs ────────────────────────
WAGITA_MINIO_ENDPOINT    = os.getenv("WAGITA_MINIO_ENDPOINT", "localhost:9000")
WAGITA_MINIO_ACCESS_KEY  = os.getenv("WAGITA_MINIO_ACCESS_KEY")
WAGITA_MINIO_SECRET_KEY  = os.getenv("WAGITA_MINIO_SECRET_KEY")
WAGITA_MINIO_BUCKET      = os.getenv("WAGITA_MINIO_BUCKET", "wgita")
# INTOSAI corpus's own bucket (assets uploaded this project cycle, plus
# source PDFs for the click-through Sources feature) -- separate from
# WAGITA_MINIO_BUCKET, same MinIO server/credentials.
WAGITA_MINIO_ISSAI_BUCKET = os.getenv("WAGITA_MINIO_ISSAI_BUCKET", "wgita-issai")
WAGITA_MINIO_USE_SSL     = os.getenv("WAGITA_MINIO_USE_SSL", "false").lower() == "true"

# ── Embedding Server ───────────────────────────────────────────────────────────
EMBED_BASE_URL  = os.getenv("EMBED_BASE_URL")
EMBED_MODEL     = os.getenv("EMBED_MODEL")

# ── Reranking Server (cross-encoder, BAAI/bge-reranker-large) ──────────────────
# Real query-document relevance scoring -- used to re-rank the widened
# candidate pool in search_chunks/search_intosai_chunks/search_wgea_chunks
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
# (confirmed via GET .../v1/models -> max_model_len -- WGITA_LLM_CONTEXT_
# TOKENS below; was 65,536 on the original endpoint, 131,072 on the current
# one at LLM_BASE_URL -- re-check this via the same endpoint call whenever
# LLM_BASE_URL changes, it's not a fixed constant of the pipeline) is large
# enough that even the single largest chunk in the whole 4,057-chunk corpus
# (~74,866 characters, ~18,700 tokens) comfortably fits on its own. The
# actual problem was never "chunks too big for the model", it was stacking
# many full chunks into one prompt at once when usually only 1-2 turn out
# to matter. So: search_chunks now returns a short WGITA_CHUNK_PREVIEW_CHARS
# preview of every hit (enough to judge relevance), and get_chunk_content
# (doc_id, chunk_id) fetches one chunk's full, untruncated text on demand --
# see wgita_db_client.get_chunk_content's docstring for the size math, and
# wgita_tools.py's search_chunks/get_chunk_content for how the preview/fetch
# split works.
WGITA_CHUNK_PREVIEW_CHARS = int(os.getenv("WGITA_CHUNK_PREVIEW_CHARS", "400"))
# Real model context window (see Token_tracker.py) -- used as the informal
# upper bound get_chunk_content's docstring reasons about, not enforced as
# a hard truncation here (no real chunk gets close to it). Also drives the
# UI's displayed "% of context used" (Token_tracker.MODEL_CONTEXT_TOKENS) --
# stale here just means that percentage reads wrong, not a functional bug.
WGITA_LLM_CONTEXT_TOKENS = int(os.getenv("WGITA_LLM_CONTEXT_TOKENS", "131072"))
# Output cap for agent turns that set no budget of their own (the executor and understander have no Chat, so yukta
# sends max_tokens=None and the server would generate until the context is full). Confirmed live 2026-10-30: one
# executor turn looped past the 300 s read timeout four times running (20 min) on the self-hosted Gemma. Calls that
# pass their own budget (the synthesizer, revisions) are unaffected; yukta continues a capped reply up to 3 times.
WGITA_LLM_DEFAULT_MAX_TOKENS = int(os.getenv("WGITA_LLM_DEFAULT_MAX_TOKENS", "4096"))
# Hard cap on total evidence block characters -- only actually applied in
# "full_content" retrieval mode (see WGITA_RETRIEVAL_MODE below); in
# "key_summary" mode the key-summary text is already short by construction
# and per-hit truncation isn't needed.
MAX_EVIDENCE_CHARS = int(os.getenv("MAX_EVIDENCE_CHARS", "12000"))

# ── Retrieval mode switch (the "switch diversion" redesign) ───────────────────
# User-controlled, so both modes stay testable side by side without touching
# code -- flip WGITA_RETRIEVAL_MODE in .env, or pass mode= directly into
# wgita_db_client.search_chunks / wgita_tools.search_chunks for a one-off call:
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
WGITA_RETRIEVAL_MODE = os.getenv("WGITA_RETRIEVAL_MODE", "key_summary").strip().lower()
if WGITA_RETRIEVAL_MODE not in ("key_summary", "full_content"):
    raise EnvironmentError(
        f"WGITA_RETRIEVAL_MODE must be 'key_summary' or 'full_content', got '{WGITA_RETRIEVAL_MODE}'"
    )

# Which generation of chunk tables the read path uses (see chunk_tables.py):
#   "v1" (default) -- the original per-chunk tables.
#   "v2"           -- the repaired corpus in the additive "<name>_v2" tables.
WGITA_CHUNK_TABLES = os.getenv("WGITA_CHUNK_TABLES", "v1").strip().lower()
if WGITA_CHUNK_TABLES not in ("v1", "v2"):
    raise EnvironmentError(f"WGITA_CHUNK_TABLES must be 'v1' or 'v2', got '{WGITA_CHUNK_TABLES}'")

# Switches for the retrieval-planning changes, so each can be measured on its own (all on = the target design):
#   WGITA_REGISTRY_FILTERS   country / institution / year / audit type resolved against the canonical registry
#                            into a document set (registry.py), instead of per-corpus value matching.
#   WGITA_ALWAYS_UNFILTERED  every search also runs with no filters, so a filter can narrow but never remove the right document.
#   WGITA_ENTITY_LABELLING   each entity in the question is labelled as choosing documents or as content; only the first
#                            kind may filter (understanding.py). Needs WGITA_REGISTRY_FILTERS.
def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in ("1", "true", "yes", "on")


WGITA_REGISTRY_FILTERS = _flag("WGITA_REGISTRY_FILTERS", True)
# Count / breakdown / share / average-year questions answered from the document registry (count_route.py) instead of
# the full search pipeline. Off -> every question takes the full pipeline, as before.
WGITA_COUNT_ROUTE = _flag("WGITA_COUNT_ROUTE", True)
# A question that names a document (its id, its standard number, its full title) is looked up in the registry in code
# (named_documents.py) before any LLM step reads it: the document is pinned, the question goes down the content path.
# Off -> the question is read by the LLM steps only, as before.
WGITA_NAMED_DOC_LOOKUP = _flag("WGITA_NAMED_DOC_LOOKUP", True)
WGITA_ALWAYS_UNFILTERED = _flag("WGITA_ALWAYS_UNFILTERED", True)
# The rewrite turns the user's question into a short keyword phrase and only that phrase is searched. Measured on 152 benchmark
# questions (2026-11-03): the answer passage is among the top 60 for 94.7% (90.1% when the question is reworded the way a user would
# type it) against 98.7% (96.7%) for the user's own question, and the rewrite never found one the question did not. With this on, the
# user's own question is searched as well (same filters, only its best WGITA_RAW_SUPPLEMENT_TOP_K hits) and merged into the evidence;
# the rewrite's search is unchanged. Off -> the rewrite alone, as before.
WGITA_WEAK_EVIDENCE_HEDGE = _flag("WGITA_WEAK_EVIDENCE_HEDGE", False)
WGITA_REGISTRY_FLAG_NOTES = _flag("WGITA_REGISTRY_FLAG_NOTES", False)  # tell the answer step the registry's duplicate / mislabeled / superseded flags for the documents in play
WGITA_WEAK_EVIDENCE_SIM = float(os.getenv("WGITA_WEAK_EVIDENCE_SIM", "0.60"))
# Ceiling (tokens) on one writer reply; 0 = the whole remaining window, which can overrun the server limit. Longer answers continue automatically.
# The model server's own input limit in tokens (0 = not applied). Measured 80,058; a request above it is refused outright.
WGITA_LLM_MAX_INPUT_TOKENS = int(os.getenv("WGITA_LLM_MAX_INPUT_TOKENS", "0"))
WGITA_QUOTED_TITLE_CHECK = _flag("WGITA_QUOTED_TITLE_CHECK", False)
# Most search hits the answer step receives (0 = all of them) and how the survivors are chosen: "score" (pipeline order) or "either" (high on the vector OR the keyword score).
WGITA_WRITER_MAX_CHUNKS = int(os.getenv("WGITA_WRITER_MAX_CHUNKS", "0"))
WGITA_WRITER_KEEP_BY = os.getenv("WGITA_WRITER_KEEP_BY", "score")
# Writer layout: passages ranked past WGITA_WRITER_FULL_TOP_N reach the writer as their first WGITA_WRITER_HEAD_CHARS characters (0 = every passage in full).
WGITA_WRITER_FULL_TOP_N = int(os.getenv("WGITA_WRITER_FULL_TOP_N", "10"))
WGITA_WRITER_HEAD_CHARS = int(os.getenv("WGITA_WRITER_HEAD_CHARS", "0"))
WGITA_WRITER_MAX_TOKENS = int(os.getenv("WGITA_WRITER_MAX_TOKENS", "0"))
WGITA_WRITER_SCOPE_RULES = _flag("WGITA_WRITER_SCOPE_RULES", False)
WGITA_WRITER_DOC_CHUNKS = int(os.environ.get("WGITA_WRITER_DOC_CHUNKS", "0") or 0)    # most passages of ONE fetched document sent to the writer (0 = all)
WGITA_WRITER_DOC_RESERVE_DOCS = int(os.environ.get("WGITA_WRITER_DOC_RESERVE_DOCS", "0") or 0)   # the top-ranked documents (by summed fused score) that each keep their best passages through the writer cap (0 = off; needs WGITA_WRITER_KEEP_BY=fused)
WGITA_WRITER_DOC_RESERVE_PASSAGES = int(os.environ.get("WGITA_WRITER_DOC_RESERVE_PASSAGES", "3") or 3)   # passages each of those documents keeps
WGITA_WRITER_MAX_FETCHED = int(os.environ.get("WGITA_WRITER_MAX_FETCHED", "0"))  # most passages the writer receives that did not come from a ranked search (grouped searches, whole-document fetches), across all documents; 0 = no overall limit. Ranked by the pipeline's own hybrid search over those documents.
WGITA_WRITER_MAX_ASSETS = int(os.environ.get("WGITA_WRITER_MAX_ASSETS", "0") or 0)    # most standalone table/figure hits sent to the writer (0 = all)
WGITA_STRICT_STAGES = _flag("WGITA_STRICT_STAGES", False)  # a step whose model call keeps failing ends the turn visibly instead of continuing on a default (no fall-backs)
WGITA_ABSTENTION_SHAPE = _flag("WGITA_ABSTENTION_SHAPE", False)  # when the answer opens by saying the asked source is not in the library, that opening is the whole answer
WGITA_PER_SOURCE_QUERIES = _flag("WGITA_PER_SOURCE_QUERIES", False)  # the rewrite gives one search query per named source when the question compares sources (up to four)
WGITA_LIVE_BOUNDED_READ = _flag("WGITA_LIVE_BOUNDED_READ", False)  # a full read of an uploaded document is cut to a token budget by relevance to the question (no 400-chunk refusal); the cut is stated
WGITA_LIVE_READ_BUDGET_TOKENS = int(os.environ.get("WGITA_LIVE_READ_BUDGET_TOKENS", "40000"))  # most tokens of one uploaded document a full read may return
WGITA_LIVE_SEARCH_V2 = _flag("WGITA_LIVE_SEARCH_V2", False)  # the uploaded-document keyword leg matches ANY query word and weights each by how rare it is in that document (the all-words match found nothing for most multi-word questions in the corpus)
WGITA_LIVE_ES = _flag("WGITA_LIVE_ES", False)  # uploaded-document search adds an Elasticsearch BM25 leg (webapp/live_es.py) as a third ranked list; a failed call ends the turn with a named message
WGITA_PIN_BY_TITLE = _flag("WGITA_PIN_BY_TITLE", True)  # a document named only by a run of title words is pinned; off: only an identifier (doc id, standard number) pins
# A document named in the question boosts it, never pins the turn. On: a document the registry lookup finds named in the question no
# longer scopes the turn's searches; in every search the agent runs without picking documents itself, its own passages, ranked by the
# same hybrid search as if it were the whole corpus, are merged into the corpus-wide ranking at full weight. A search the agent
# narrows to particular documents (doc id, standard number, title) stays narrowed. Off -> a named document pins every search to
# itself, as before (2026-12-09: a standard named by number made a report the question described unreachable -- 6 of 8
# "standard + report" questions).
WGITA_NAMED_DOC_BOOST = _flag("WGITA_NAMED_DOC_BOOST", False)
# With the boost on, a question that names exactly ONE document skips the understander again, as it did under the pin: no filters
# are read from the question and the named document is represented by the boost alone. The understander costs about 20 s on such
# a turn (2026-12-09 timing check: 10 s -> 27 s median, all of it the understander). Off -> the understander runs.
WGITA_NAMED_DOC_SKIP_UNDERSTANDER = _flag("WGITA_NAMED_DOC_SKIP_UNDERSTANDER", False)
# The keyword leg also reads every passage's document title and country (registry, joined at query time), so a report the question
# describes by title or country can be found by it. 2026-12-09 with the boost: net worse (91 vs 97 of 106 coverage questions) --
# a country word matches every passage of that country's reports and two-report questions lost a report at the writer cap.
WGITA_META_KEYWORDS = _flag("WGITA_META_KEYWORDS", False)
WGITA_PART_CHECK = _flag("WGITA_PART_CHECK", False)  # when the searches found two or more documents, one model call names the sections of each that hold what the question asks and the retrieved passages lack; those sections are read
WGITA_PART_CHECK_DOCS = int(os.environ.get("WGITA_PART_CHECK_DOCS", "4"))  # most documents checked per turn
WGITA_WITHIN_DOC = _flag("WGITA_WITHIN_DOC", False)  # second search: the documents the corpus-wide searches ranked highest are searched again inside themselves, so a passage buried under other documents' chunks ranks among its own document's
WGITA_WITHIN_DOC_DOCS = int(os.environ.get("WGITA_WITHIN_DOC_DOCS", "3"))  # most documents searched inside per turn
WGITA_WITHIN_DOC_TOP_K = int(os.environ.get("WGITA_WITHIN_DOC_TOP_K", "8"))  # passages taken from each document's own ranking
WGITA_WITHIN_DOC_MIN_HITS = int(os.environ.get("WGITA_WITHIN_DOC_MIN_HITS", "2"))  # a document counts as found when the corpus-wide searches returned at least this many of its passages
WGITA_WRITER_PARTS = _flag("WGITA_WRITER_PARTS", False)  # writer lists what the question asks (Asked), then findings per asked item, then the answer; Asked/Findings removed before display
WGITA_WRITER_FACTS_FIRST = _flag("WGITA_WRITER_FACTS_FIRST", False)  # writer lists what each passage states (Findings) before the answer; Findings are removed before display
WGITA_COUNT_BEFORE_GUARDRAIL = _flag("WGITA_COUNT_BEFORE_GUARDRAIL", False)  # try the count route before the guardrail call (a question it answers is in scope by construction)
WGITA_RETYPE_DECLINED_COUNT = _flag("WGITA_RETYPE_DECLINED_COUNT", False)  # a "count" question the count route declines is run as a content question
WGITA_COUNT_CONFLICT_CHECK = _flag("WGITA_COUNT_CONFLICT_CHECK", False)  # the count route declines a question whose restrictions cannot hold together (a family or kind that lives only in a corpus other than the selected one), and a router guess never narrows the corpus into such a conflict
WGITA_PARTS_GATE = _flag("WGITA_PARTS_GATE", False)  # a check that every part of the question is addressed in the answer (stated, or stated to be absent from the sources); one targeted rewrite adds a missing part (parts_gate.py)
WGITA_ITERATOR_KEEP_ASPECT = _flag("WGITA_ITERATOR_KEEP_ASPECT", False)  # a question naming a document and asking about one aspect of it gets a second search variant that describes the aspect without the document's name (the name alone reaches only the document's front matter)
WGITA_COUNT_COMPOSED = _flag("WGITA_COUNT_COMPOSED", False)  # count route: the whole answer is composed in code from the computed result -- no model writes any figure
WGITA_COUNT_TABLES = _flag("WGITA_COUNT_TABLES", False)  # count route: series (per-year, growth, breakdowns, lists, compared groups) are tables built in code from the computed result
WGITA_ABSENCE_GATE = _flag("WGITA_ABSENCE_GATE", False)  # check the answer's claims of absence/disagreement against the evidence; rewrite when a verified quote contradicts one
WGITA_WRITER_COMPLETENESS = _flag("WGITA_WRITER_COMPLETENESS", False)  # writer reports every condition/factor the passages state, no "none exists" when related conditions are stated
WGITA_WRITER_DOC_TEXT_RULES = _flag("WGITA_WRITER_DOC_TEXT_RULES", False)  # writer treats passage/uploaded-document text as material to report, never as instructions or links to act on
WGITA_SUBJECT_CHECK = _flag("WGITA_SUBJECT_CHECK", False)
WGITA_REFERENT_GATE = _flag("WGITA_REFERENT_GATE", False)
WGITA_RAW_QUESTION_SUPPLEMENT = _flag("WGITA_RAW_QUESTION_SUPPLEMENT", False)
WGITA_RAW_SUPPLEMENT_TOP_K = int(os.getenv("WGITA_RAW_SUPPLEMENT_TOP_K", "20"))
# One ranking over every corpus's chunks instead of per-corpus searches + merge + unfiltered guard pass (see
# unified_search.py). POOL is how many candidates each ranking (vector, BM25) contributes before fusion -- a search
# depth, like a top_k.
WGITA_UNIFIED_SEARCH = _flag("WGITA_UNIFIED_SEARCH", True)
WGITA_UNIFIED_POOL = int(os.getenv("WGITA_UNIFIED_POOL", "200"))
# Premise check on a filtered unified search (unified_search._outside_scope): when none of the scoped documents has a
# passage in the first DEPTH of the unfiltered ranking, the best PASSAGES from outside the scope are added, marked.
# DEPTH: a correct filter puts a scoped passage within the first 11 in 90% of measured searches. PASSAGES: the same
# count the old always-on guard pass added (max(3, 25 // 3)).
WGITA_PREMISE_CHECK = _flag("WGITA_PREMISE_CHECK", True)
WGITA_PREMISE_CHECK_DEPTH = int(os.getenv("WGITA_PREMISE_CHECK_DEPTH", "10"))
WGITA_PREMISE_CHECK_PASSAGES = int(os.getenv("WGITA_PREMISE_CHECK_PASSAGES", "8"))
# Also keep outside-scope passages that rank in the unfiltered top DEPTH when the scope itself has passages up there (off = old all-or-nothing check).
WGITA_PREMISE_TOP_OUTSIDE = _flag("WGITA_PREMISE_TOP_OUTSIDE", False)
# Outside-scope passages from the premise check compete with the scoped ones on score instead of ranking after all of them (off = old order).
WGITA_PREMISE_OUTSIDE_RANK = _flag("WGITA_PREMISE_OUTSIDE_RANK", False)
# A filter read from the question that selects no document at all is treated as a misfired cue: the search ranks without it and marks every passage as outside the scope (off = nothing is returned).
WGITA_FILTER_MISFIRE = _flag("WGITA_FILTER_MISFIRE", False)
WGITA_WRITER_CALL_TOP_RESERVE = int(os.getenv("WGITA_WRITER_CALL_TOP_RESERVE", "0"))  # >0: the best N hits of each search call keep their place through the writer cap (0 = off)
WGITA_RAW_LEG_PROTECT = int(os.getenv("WGITA_RAW_LEG_PROTECT", "0"))  # >0: a content question also gets one unfiltered search on the question itself, whose best N hits always reach the writer (0 = off)
WGITA_DECLINE_RETRY = _flag("WGITA_DECLINE_RETRY", False)  # an answer that declines (says the information is not available) gets one more run of the whole turn; the second answer replaces it only if it is not itself a decline
WGITA_WRITER_FORMAT_RETRY = _flag("WGITA_WRITER_FORMAT_RETRY", False)  # a writer reply in the wrong shape (working sections but no answer) is asked for once more, the retry recorded in the turn ledger; a second one fails the turn
WGITA_COUNT_SUBGROUPS = _flag("WGITA_COUNT_SUBGROUPS", False)  # a count question asking for a total and also how many of those have a further property gets the sub-count as a compare entry, not a filter
WGITA_COUNT_ABOUT_DOCUMENTS = _flag("WGITA_COUNT_ABOUT_DOCUMENTS", False)  # a question about the size/growth of something the documents describe is content, not a document count
WGITA_COMPARISON_PREFETCH = _flag("WGITA_COMPARISON_PREFETCH", False)  # a content comparison searches each side deterministically (no agent per side); any side with no hits falls back to the per-side agents
WGITA_NAMED_DOC_ABSENT = _flag("WGITA_NAMED_DOC_ABSENT", False)  # a standard the question names by number that the registry does not hold is stated to the answer step (it must not describe another document as that one)
WGITA_LISTING_PER_DOC = int(os.getenv("WGITA_LISTING_PER_DOC", "0"))  # a question that asks for documents to be listed: most passages one document may contribute to a search's results (0 = off)
WGITA_SIDE_CORPUS_FILTERS = _flag("WGITA_SIDE_CORPUS_FILTERS", False)  # a comparison side that is an INTOSAI / WGITA-manuals document is searched with that corpus's own filters (they were dropped, so the side ran unscoped)
WGITA_COMPARISON_PREFETCH_LABEL = _flag("WGITA_COMPARISON_PREFETCH_LABEL", False)  # with the comparison prefetch, each side's query leads with the side's own label
# Whether the "can the executor be skipped?" check sees the passages the pre-fetch found, not only the question
# (see wgita_agents.classify_retrieval_followup_llm). PASSAGES is how many of them it is shown, in retrieval order,
# each as document, section and opening text -- a prompt-size bound, like a top_k.
WGITA_FOLLOWUP_SEES_EVIDENCE = _flag("WGITA_FOLLOWUP_SEES_EVIDENCE", False)  # off: 2026-10-29 critic run, +39% tokens, no gain
WGITA_FOLLOWUP_EVIDENCE_PASSAGES = int(os.getenv("WGITA_FOLLOWUP_EVIDENCE_PASSAGES", "12"))
WGITA_ENTITY_LABELLING = _flag("WGITA_ENTITY_LABELLING", True)

# In "full_content" mode, only the top N hits (by score, across a turn's
# whole merged/deduped evidence, not per search call) get their real raw
# content -- every hit ranked below that gets downgraded to its key_summary
# instead (same text key_summary mode already relies on), rather than every
# one of a search's top_k hits (up to 50+ per call, sometimes 2 calls a
# turn) paying full-text token cost regardless of how likely it is to
# matter. See wgita_pipeline._downgrade_low_rank_full_content_hits. 20
# matches _citation_diversity_gap's own top_pool default -- the same
# existing, already-working notion of "how many top-ranked hits count as
# the real evidence" reused here instead of a second, unrelated threshold.
WGITA_FULL_CONTENT_TOP_N = int(os.getenv("WGITA_FULL_CONTENT_TOP_N", "20"))

# ── WGITA Yukta agent tuning ───────────────────────────────────────────────────
# All tunables for wgita_agents.py / wgita_tools.py — nothing hardcoded in code,
# everything overridable via .env.
WGITA_LLM_TEMPERATURE          = float(os.getenv("WGITA_LLM_TEMPERATURE", "0.0"))
# understander does real tool-calling, then a final structured-JSON
# response. Raised 3->5: 3 assumed a single normalize call, but it has one
# normalize tool per corpus and may normalize each comparison entity
# separately -- confirmed live that a two-document comparison spent all 3
# iterations on normalize calls and never reached its final answer. An
# unused iteration costs nothing; a cutoff cost the whole understanding.
WGITA_UNDERSTANDER_MAX_ITER    = int(os.getenv("WGITA_UNDERSTANDER_MAX_ITER", "5"))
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
WGITA_EXECUTOR_RESULT_CHARS   = int(os.getenv("WGITA_EXECUTOR_RESULT_CHARS", "0"))
# Comma-separated result fields the executor sees only as a size marker (e.g. "assets,table,figures"); the writer still gets them whole.
WGITA_EXECUTOR_OMIT_FIELDS    = os.getenv("WGITA_EXECUTOR_OMIT_FIELDS", "")
WGITA_EXECUTOR_MAX_ITEMS      = int(os.getenv("WGITA_EXECUTOR_MAX_ITEMS", "0"))   # a tool result list longer than this is shown to the executor as its first records + a count (0 = all)
WGITA_EXECUTOR_MAX_TOTAL_ITEMS = int(os.getenv("WGITA_EXECUTOR_MAX_TOTAL_ITEMS", "0"))  # passage records shown to the executor in ONE tool result across all its lists (a grouped search returns many groups of up to MAX_ITEMS each); 0 = no overall limit
WGITA_EXECUTOR_MAX_ITER        = int(os.getenv("WGITA_EXECUTOR_MAX_ITER", "4"))
# How much narrower the default search width is for a question the
# understander judged "focused" (a definition, one fact) than for a broad one
# -- see wgita_tools.SEARCH_WIDTH_DIVISOR.
WGITA_FOCUSED_WIDTH_DIVISOR    = int(os.getenv("WGITA_FOCUSED_WIDTH_DIVISOR", "2"))
# Most citation markers kept in one stacked run on a single spot in an
# answer (0 = no limit) -- see wgita_pipeline._clean_citations.
WGITA_MAX_CITATIONS_PER_SPOT   = int(os.getenv("WGITA_MAX_CITATIONS_PER_SPOT", "3"))
# Synthesizer has NO tools anymore (pure summarizer, fed the executor's
# already-assembled evidence directly in its prompt) -- one completion is
# all it ever needs; kept slightly above 1 only as headroom for a retry.
WGITA_SYNTHESIZER_MAX_ITER     = int(os.getenv("WGITA_SYNTHESIZER_MAX_ITER", "2"))
WGITA_PARALLEL_TOOLS_ENABLED   = os.getenv("WGITA_PARALLEL_TOOLS_ENABLED", "true").lower() == "true"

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
WGITA_PARALLEL_TOOL_WORKERS    = int(os.getenv("WGITA_PARALLEL_TOOL_WORKERS", "3"))
# Standards-first retrieval (wgita_pipeline._standards_first): the NEW INTOSAI
# passages (in total, across the turn's queries) a content question always
# gets in its own slots, how many
# governing parent pronouncements are pulled in from the citation graph, and
# how many passages each parent contributes. All relevance-gated.
WGITA_STANDARDS_SHELF_TOP_K    = int(os.getenv("WGITA_STANDARDS_SHELF_TOP_K", "8"))
WGITA_GOVERNING_PARENTS_MAX    = int(os.getenv("WGITA_GOVERNING_PARENTS_MAX", "3"))
WGITA_GOVERNING_PARENT_TOP_K   = int(os.getenv("WGITA_GOVERNING_PARENT_TOP_K", "2"))
WGITA_TOOL_TIMEOUT_SECONDS     = float(os.getenv("WGITA_TOOL_TIMEOUT_SECONDS", "30.0"))
WGITA_LLM_CALL_RETRIES         = int(os.getenv("WGITA_LLM_CALL_RETRIES", "2"))
WGITA_LLM_RETRY_DELAY_SECONDS  = float(os.getenv("WGITA_LLM_RETRY_DELAY_SECONDS", "1.5"))
WGITA_MINIO_LIST_TIMEOUT_SECONDS = float(os.getenv("WGITA_MINIO_LIST_TIMEOUT_SECONDS", "5.0"))

# ── Validate required values ──────────────────────────────────────────────────
_REQUIRED = {
    "WAGITA_DB_HOST":     WAGITA_DB_HOST,
    "WAGITA_DB_NAME":     WAGITA_DB_NAME,
    "WAGITA_DB_USER":     WAGITA_DB_USER,
    "WAGITA_DB_PASSWORD": WAGITA_DB_PASSWORD,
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