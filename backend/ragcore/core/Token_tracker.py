"""
token_tracker.py — Tracks LLM token usage per bag, per query, and per session.

Also tracks elapsed time (in minutes) for each pipeline stage.

Usage
-----
Every call to get_completion() records its token usage here automatically.
At the end of each query, call get_query_summary() to get a breakdown.
At session end, call get_session_summary() for totals across all queries.

Timing:
  - Call start_stage(stage_name) when entering a pipeline stage
  - Call end_stage(stage_name) when exiting a pipeline stage
  - Timings are accumulated per stage per query

Thread-safe (uses a threading.Lock) AND concurrency-safe across overlapping
requests: the "current in-progress query" state lives in a contextvars.
ContextVar, not a plain module global. This matters because webapp/server.py
runs each /api/chat call via Starlette's run_in_threadpool -- a real OS
thread, reused across calls. A bare module global for "current query" was
confirmed live to cause exactly this: two overlapping requests (e.g. two
browser tabs, or a user re-submitting before the first reply finished --
each query can take 20s-150s+ against the self-hosted LLM) would race on
the same `_current` object. Whichever request's new_query() ran second
would silently reset the first request's in-progress totals; the loser's
finalize_query() then read back `_current is None` and returned None,
which the webapp turns into a token_summary of all zeros -- even though
that request's actual answer was completely correct (the answer text
never went through this module). ContextVar fixes this because anyio (what
run_in_threadpool uses under the hood) copies the current context per
call before running it in the worker thread, so each request's ContextVar
value is isolated even though the underlying OS thread is shared/reused.
"""

import contextvars
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class BagUsage:
    bag:              str
    prompt_tokens:    int = 0
    completion_tokens: int = 0
    elapsed_seconds:  float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
    
    @property
    def elapsed_minutes(self) -> float:
        return self.elapsed_seconds / 60.0


@dataclass
class StageUsage:
    """Everything one pipeline stage spent: every LLM call recorded while the stage was running (the stage's own agent AND the
    single-shot checks it runs: guardrail, classifiers, query rewriting, filter matching, revisions), so the tokens and the
    seconds shown for a stage describe the same work. `labels` keeps each call site's own total for the breakdown."""
    stage:             str
    prompt_tokens:     int = 0
    completion_tokens: int = 0
    labels:            Dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class QueryUsage:
    query_num:  int
    query_text: str
    bags:       Dict[str, BagUsage] = field(default_factory=dict)
    stage_timers: Dict[str, float] = field(default_factory=dict)  # start times per stage
    stages:     Dict[str, StageUsage] = field(default_factory=dict)   # tokens by the stage that was running when they were spent
    current_stage: Optional[str] = None

    @property
    def total_prompt(self) -> int:
        return sum(b.prompt_tokens for b in self.bags.values())

    @property
    def total_completion(self) -> int:
        return sum(b.completion_tokens for b in self.bags.values())

    @property
    def total_tokens(self) -> int:
        return self.total_prompt + self.total_completion
    
    @property
    def total_elapsed_seconds(self) -> float:
        return sum(b.elapsed_seconds for b in self.bags.values())
    
    @property
    def total_elapsed_minutes(self) -> float:
        return self.total_elapsed_seconds / 60.0


# ── Module-level state ─────────────────────────────────────────────────────────

_lock:          threading.Lock  = threading.Lock()
_query_history: List[QueryUsage] = []
# Per-request "current in-progress query" -- see the module docstring for why
# this is a ContextVar and not a plain module global.
_current_var: "contextvars.ContextVar[QueryUsage | None]" = contextvars.ContextVar(
    "ragcore_token_tracker_current_query", default=None
)


# ── Public API ─────────────────────────────────────────────────────────────────

def new_query(query_num: int, query_text: str) -> None:
    """
    Call this at the START of each query (before any bag runs).
    Initialises a fresh QueryUsage slot for the calling request only.
    """
    _current_var.set(QueryUsage(query_num=query_num, query_text=query_text))


def record(bag: str, prompt_tokens: int, completion_tokens: int) -> None:
    """
    Call this after every successful LLM completion.
    `bag` is a short label: 'router', 'interpret', 'strategize', 'synthesize'.
    Accumulates if the same bag is called more than once in a query.
    """
    current = _current_var.get()
    if current is None:
        return
    with _lock:
        if bag not in current.bags:
            current.bags[bag] = BagUsage(bag=bag)
        current.bags[bag].prompt_tokens    += prompt_tokens
        current.bags[bag].completion_tokens += completion_tokens
        # Also by the stage that is running now ("other" when none is), so a stage's tokens include its single-shot calls.
        stage = current.current_stage or "other"
        if stage not in current.stages:
            current.stages[stage] = StageUsage(stage=stage)
        su = current.stages[stage]
        su.prompt_tokens += prompt_tokens
        su.completion_tokens += completion_tokens
        su.labels[bag] = su.labels.get(bag, 0) + prompt_tokens + completion_tokens


def start_stage(stage: str) -> None:
    """
    Call this at the START of a pipeline stage (e.g., 'interpret', 'strategize').
    Records the current time for timing calculations.
    """
    current = _current_var.get()
    if current is None:
        return
    with _lock:
        current.stage_timers[stage] = time.time()
        current.current_stage = stage


def end_stage(stage: str) -> None:
    """
    Call this at the END of a pipeline stage.
    Calculates elapsed time and accumulates it in the BagUsage for this stage.
    """
    current = _current_var.get()
    if current is None or stage not in current.stage_timers:
        return
    with _lock:
        start_time = current.stage_timers.pop(stage)
        elapsed = time.time() - start_time
        if current.current_stage == stage:
            current.current_stage = None

        if stage not in current.bags:
            current.bags[stage] = BagUsage(bag=stage)
        current.bags[stage].elapsed_seconds += elapsed


def get_current_query_usage() -> dict | None:
    """
    Read-only snapshot of the IN-PROGRESS query's running token totals --
    unlike finalize_query(), does not clear the ContextVar. Used by
    ragcore_pipeline.run_pipeline to attach real token-count metrics to the
    Phoenix root span before the query has fully finished (finalize_query()
    only happens after run_pipeline returns, in the caller)."""
    current = _current_var.get()
    if current is None:
        return None
    with _lock:
        return {
            "prompt_tokens": current.total_prompt,
            "completion_tokens": current.total_completion,
            "total_tokens": current.total_tokens,
        }


def finalize_query() -> QueryUsage | None:
    """
    Call this at the END of each query.
    Saves the current (calling request's own) query into the shared session
    history and returns it.
    """
    current = _current_var.get()
    if current is None:
        return None
    _current_var.set(None)
    with _lock:
        _query_history.append(current)
        return current


# Model context window. Was hardcoded to 4096 -- a made-up placeholder that
# was never the real ceiling -- then fixed to a value confirmed live against
# the deployed model's real GET .../v1/models -> max_model_len. That fix
# used its own `os.environ.get("RAGCORE_LLM_CONTEXT_TOKENS", ...)` read
# directly, independent of config.py's RAGCORE_LLM_CONTEXT_TOKENS -- which
# silently broke the moment config.RAGCORE_LLM_CONTEXT_TOKENS's *default*
# changed (65536 -> 131072, when LLM_BASE_URL moved to a new endpoint with a
# larger context window): confirmed live that server.py and ragcore_pipeline.py
# both `import Token_tracker` BEFORE `import config`, so this line used to
# run before config.py's load_dotenv() had populated os.environ at all --
# meaning THIS module's own hardcoded "65536" fallback always won,
# regardless of what .env or config.py said. Importing config directly and
# reading its already-resolved value removes the ordering hazard entirely --
# one source of truth, not two copies of the same default that can drift.
from ragcore.core import config as _config
MODEL_CONTEXT_TOKENS = _config.RAGCORE_LLM_CONTEXT_TOKENS

# Step label → description shown in table. Matches the current RAGCORE
# pipeline's actual stage names (ragcore_pipeline.run_pipeline calls
# start_stage("understand")/start_stage("execute")/start_stage("synthesize"))
# -- NOT the old CAG bag names (router/interpret/strategize), which this
# used to be and left "understand" falling into an unordered bucket printed
# last, and "synthesize" sorted before "execute" despite running after it.
_STEP_LABELS = {
    "understand": "① Understand",
    "execute":    "② Execute",
    "synthesize": "③ Synthesize",
}


def get_query_summary(q: QueryUsage | None = None) -> str:
    """
    Returns a formatted per-step token-usage and timing table for one query,
    with context-window utilization bars.
    """
    with _lock:
        if q is None:
            if not _query_history:
                return "  No query data yet."
            q = _query_history[-1]

    BAG_ORDER = ["understand", "execute", "synthesize"]
    ordered = [q.bags[b] for b in BAG_ORDER if b in q.bags]
    other   = [v for k, v in q.bags.items() if k not in BAG_ORDER]
    rows    = ordered + other

    BAR_W = 12  # width of the utilization bar

    def bar(tokens: int) -> str:
        pct = min(tokens / MODEL_CONTEXT_TOKENS, 1.0)
        filled = int(pct * BAR_W)
        return "█" * filled + "░" * (BAR_W - filled)

    lines = [
        f"  Context window: {MODEL_CONTEXT_TOKENS:,} tokens per call",
        "  ┌──────────────────┬──────────┬─────────────┬──────────┬──────────────────┬───────────────┐",
        "  │ Step             │  Prompt  │  Completion │  Total   │ Ctx used         │  Time (secs)  │",
        "  ├──────────────────┼──────────┼─────────────┼──────────┼──────────────────┼───────────────┤",
    ]
    for r in rows:
        label = _STEP_LABELS.get(r.bag, r.bag)
        pct   = r.total_tokens / MODEL_CONTEXT_TOKENS * 100
        b     = bar(r.total_tokens)
        time_str = f"{r.elapsed_seconds:.3f}" if r.elapsed_seconds > 0 else "0.000"
        lines.append(
            f"  │ {label:<16} │ {r.prompt_tokens:>8,} │ {r.completion_tokens:>11,} │ {r.total_tokens:>8,} │ {b} {pct:>4.1f}% │ {time_str:>13} │"
        )

    total_time_str = f"{q.total_elapsed_seconds:.3f}"
    lines += [
        "  ├──────────────────┼──────────┼─────────────┼──────────┼──────────────────┼───────────────┤",
        f"  │ {'TOTAL':<16} │ {q.total_prompt:>8,} │ {q.total_completion:>11,} │ {q.total_tokens:>8,} │ {'(all calls combined)':<16} │ {total_time_str:>13} │",
        "  └──────────────────┴──────────┴─────────────┴──────────┴──────────────────┴───────────────┘",
    ]
    return "\n".join(lines)


def get_session_summary() -> str:
    """
    Returns a formatted per-query and grand-total token table for the session,
    including timing information.
    """
    with _lock:
        history = list(_query_history)

    if not history:
        return "  No queries completed yet."

    # Per-query rows
    lines = [
        "",
        "  ══════════════════════════════════════════════════════════════════",
        "    SESSION TOKEN & TIMING USAGE SUMMARY",
        "  ══════════════════════════════════════════════════════════════════",
        "  ┌───────┬──────────────────────────────────────┬──────────────┬────────────────┬─────────────┬──────────────┐",
        "  │  Q#   │ Query (truncated)                    │ Prompt toks  │ Completion toks│ Total toks  │ Time (secs)  │",
        "  ├───────┼──────────────────────────────────────┼──────────────┼────────────────┼─────────────┼──────────────┤",
    ]
    for q in history:
        short = (q.query_text[:36] + "…") if len(q.query_text) > 37 else q.query_text.ljust(37)
        time_str = f"{q.total_elapsed_seconds:.3f}"
        lines.append(
            f"  │ Q{q.query_num:<5}│ {short}│ {q.total_prompt:>12,} │ {q.total_completion:>14,} │ {q.total_tokens:>11,} │ {time_str:>12} │"
        )

    total_p = sum(q.total_prompt      for q in history)
    total_c = sum(q.total_completion   for q in history)
    total_t = sum(q.total_tokens       for q in history)
    total_time = sum(q.total_elapsed_seconds for q in history)

    lines += [
        "  ├───────┼──────────────────────────────────────┼──────────────┼────────────────┼─────────────┼──────────────┤",
        f"  │ {'TOTAL':<6}│ {'':<37}│ {total_p:>12,} │ {total_c:>14,} │ {total_t:>11,} │ {total_time:>12.3f} │",
        "  └───────┴──────────────────────────────────────┴──────────────┴────────────────┴─────────────┴──────────────┘",
        "",
    ]

    # Per-step breakdown across session
    bag_totals: Dict[str, BagUsage] = {}
    BAG_ORDER = ["understand", "execute", "synthesize"]
    for q in history:
        for bag, bu in q.bags.items():
            if bag not in bag_totals:
                bag_totals[bag] = BagUsage(bag=bag)
            bag_totals[bag].prompt_tokens    += bu.prompt_tokens
            bag_totals[bag].completion_tokens += bu.completion_tokens
            bag_totals[bag].elapsed_seconds  += bu.elapsed_seconds

    ordered_totals = [bag_totals[b] for b in BAG_ORDER if b in bag_totals]
    other_totals   = [v for k, v in bag_totals.items() if k not in BAG_ORDER]
    all_totals     = ordered_totals + other_totals

    lines += [
        "  Per-step totals across session:",
        "  ┌──────────────────┬──────────────┬────────────────┬─────────────┬────────┬──────────────┐",
        "  │ Step             │ Prompt toks  │ Completion toks│ Total toks  │ Share  │ Time (secs)  │",
        "  ├──────────────────┼──────────────┼────────────────┼─────────────┼────────┼──────────────┤",
    ]
    for r in all_totals:
        label = _STEP_LABELS.get(r.bag, r.bag)
        pct   = (r.total_tokens / total_t * 100) if total_t else 0
        time_str = f"{r.elapsed_seconds:.3f}"
        lines.append(
            f"  │ {label:<16} │ {r.prompt_tokens:>12,} │ {r.completion_tokens:>14,} │ {r.total_tokens:>11,} │ {pct:>5.1f}% │ {time_str:>12} │"
        )
    lines.append(
        "  └──────────────────┴──────────────┴────────────────┴─────────────┴────────┴──────────────┘"
    )
    return "\n".join(lines)