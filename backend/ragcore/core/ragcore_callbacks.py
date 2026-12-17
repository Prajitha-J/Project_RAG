"""
ragcore_callbacks.py — bridges Yukta's AgentCallbackHandler events into the
existing Token_tracker.py, so per-turn token/timing reporting keeps working
without Token_tracker.py needing agent-loop-internal changes.

Does NOT also emit a Phoenix span per turn (an earlier version did, via
ragcore_tracing.record_llm_turn) -- confirmed live, by reading yukta/
instrumentation/decorators.py and inspecting a real trace, that Yukta's own
@trace_yukta(kind=LLM) decorator (applied directly to RemoteEndpointClient.
generate()) already creates a real LLM span with token counts for every
single completion inside an agent.run() loop, on its own. The removed
version was creating a second, purely duplicate span for the exact same
call -- confirmed by matching span durations in a live trace (e.g. two
spans both reading 2,225ms for what was actually one completion). Nothing
extra needs adding here for Phoenix; Token_tracker still needs this
callback since it isn't itself wired into Yukta's tracing.

Usage: one RagcoreTrackerCallback instance per pipeline run, tagged with a
`stage` label ("understand" | "execute" | "synthesize") and attached to the
corresponding agent for the duration of that stage.

Optional `on_event` (added for live progress streaming, see
webapp/server.py's api_chat_stream): a plain callable, NOT itself async or
thread-aware -- it's invoked synchronously from whatever thread the agent
loop runs in (the same thread that already calls Token_tracker.record
above), so callers needing to hand events off to another thread/event loop
(a queue.Queue.put, say) do that themselves via the callable they pass in.
Kept fully optional (default None, no-op) so every existing caller that
only wants Token_tracker bookkeeping is unaffected.
"""
import logging

from yukta import AgentCallbackHandler

from ragcore.core import Token_tracker

logger = logging.getLogger(__name__)


class RagcoreTrackerCallback(AgentCallbackHandler):
    """Records LLM token usage for `stage` into Token_tracker.record(bag=stage, ...);
    optionally also forwards tool-call/error events to `on_event` for live UI progress."""

    def __init__(self, stage: str, on_event=None):
        self.stage = stage
        self.on_event = on_event

    def _emit(self, evt: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event({"stage": self.stage, **evt})
        except Exception:
            # A UI-progress hiccup (e.g. the browser already disconnected
            # and the queue's consumer is gone) must never take down the
            # actual pipeline run -- this callback is best-effort only.
            logger.debug("[%s] on_event callback failed", self.stage, exc_info=True)

    def on_llm_end(self, response) -> None:
        usage = getattr(response, "usage", None) or {}
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        if prompt_tokens or completion_tokens:
            Token_tracker.record(self.stage, prompt_tokens, completion_tokens)

    def on_tool_start(self, tool_name: str, args: dict) -> None:
        logger.debug("[%s] tool_start %s(%s)", self.stage, tool_name, args)
        self._emit({"type": "tool_start", "tool": tool_name, "args": args})

    def on_tool_end(self, tool_name: str, result: dict, duration_ms: float) -> None:
        ok = result.get("success") if isinstance(result, dict) else None
        logger.debug("[%s] tool_end %s success=%s (%.1fms)", self.stage, tool_name, ok, duration_ms)
        self._emit({"type": "tool_end", "tool": tool_name, "ok": bool(ok), "duration_ms": duration_ms})

    def on_error(self, error, context) -> None:
        logger.warning("[%s] agent error: %s (context=%s)", self.stage, error, context)
        self._emit({"type": "error", "message": str(error), "context": context})
