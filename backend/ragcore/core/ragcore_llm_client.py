"""
ragcore_llm_client.py — Yukta LLM client bound to the RAGCORE vLLM backend.

The existing vLLM deployment (LLM_BASE_URL / LLM_MODEL in config.py) already
speaks OpenAI-compatible chat completions (llm_client.py talks to it via the
`openai` SDK). Yukta ships a ready-made client for exactly that shape of
backend — `RemoteEndpointClient` — so no custom BaseLLMClient subclass is
needed for the happy path.

Embeddings are NOT routed through Yukta (it has no embedding abstraction);
tools that need embeddings keep calling llm_client.get_embedding() directly.

Whether the self-hosted model actually emits OpenAI-style `tool_calls` (vs.
just describing a tool call in plain text) can only be confirmed against the
live endpoint — see ragcore_llm_client_check() below, used by the verification
step. If it turns out not to, swap `get_ragcore_llm_client()`'s return value
for a custom BaseLLMClient subclass that prompts for JSON tool selection and
translates it into a synthetic `tool_calls` list on the returned LLMResponse.
"""
import logging
import os

from yukta.core.Clients.remote_client import RemoteEndpointClient

from ragcore.core import config

logger = logging.getLogger(__name__)

_client: RemoteEndpointClient | None = None


class _RagcoreRemoteEndpointClient(RemoteEndpointClient):
    """
    RemoteEndpointClient has no get_context_window() of its own, so yukta's
    Agent.__init__ (see agent.py's `if hasattr(self.llm_client,
    'get_context_window')` check) silently falls back to its hardcoded
    default of 8192 tokens for any agent that enables a Chat (auto_save_chat
    / auto_save_chat_history) -- nowhere near this backend's real
    RAGCORE_LLM_CONTEXT_TOKENS (131072). That default-context-window fallback
    is harmless for agents that never enable a Chat (dynamic per-turn
    max_tokens budgeting and auto-continuation-on-incomplete-response both
    require self.chat), but the synthesizer now needs a Chat (see
    get_synthesizer_agent) specifically so those two things work for
    reproducing a long verbatim document -- so it needs this client to
    report the REAL context window, not the 8192 fallback.
    """

    def get_context_window(self) -> int:
        return config.RAGCORE_LLM_CONTEXT_TOKENS


def _chat_completions_endpoint(base_url: str) -> str:
    """
    Yukta's RemoteEndpointClient appends its `endpoint` config verbatim to
    base_url. Whatever LLM_BASE_URL is configured as (with or without a
    trailing "/v1"), derive the endpoint so the two never double up (e.g.
    base_url="http://host:port/v1" + default endpoint "/v1/chat/completions"
    would 404 on ".../v1/v1/chat/completions").
    """
    return "/chat/completions" if base_url.rstrip("/").endswith("/v1") else "/v1/chat/completions"


def get_ragcore_llm_client(temperature: float | None = None) -> RemoteEndpointClient:
    """Return a (cached) Yukta LLM client pointed at the RAGCORE vLLM backend."""
    global _client
    if _client is None:
        _client = _RagcoreRemoteEndpointClient(
            model_name=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
            api_key=os.getenv("LLM_API_KEY", config.LLM_API_KEY) or "not-needed",
            temperature=temperature if temperature is not None else config.RAGCORE_LLM_TEMPERATURE,
            max_tokens=config.RAGCORE_LLM_DEFAULT_MAX_TOKENS,  # only for calls that pass no budget (see config)
            endpoint=_chat_completions_endpoint(config.LLM_BASE_URL),
        )
        logger.info(
            "ragcore_llm_client: RemoteEndpointClient → %s (model=%s)",
            config.LLM_BASE_URL, config.LLM_MODEL,
        )
    return _client


def check_tool_calling_support() -> dict:
    """
    Live smoke test: does the configured backend return OpenAI-style
    `tool_calls` for a trivial one-tool prompt? Used by the verification
    step, not by the pipeline itself.

    Returns {"reachable": bool, "returned_tool_call": bool, "error": str|None,
             "raw_content": str|None}.
    """
    client = get_ragcore_llm_client()
    probe_tool = [{
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current time",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }]
    messages = [
        {"role": "system", "content": "You must call the get_current_time tool to answer."},
        {"role": "user", "content": "What time is it right now?"},
    ]
    try:
        response = client.generate(messages=messages, tools=probe_tool, max_tokens=200)
        return {
            "reachable": True,
            "returned_tool_call": bool(response.has_tool_calls()),
            "error": None,
            "raw_content": response.content,
        }
    except Exception as exc:  # noqa: BLE001 — this is a diagnostic probe
        return {"reachable": False, "returned_tool_call": False, "error": str(exc), "raw_content": None}
