"""
ragcore_tracing.py — Arize Phoenix / OpenTelemetry tracing for the RAGCORE
pipeline, so every query's full decision path (query iteration ->
classification -> understanding -> filter matching -> planning -> search ->
synthesis, including every LLM call and every tool call within it) is
visible in the Phoenix UI (http://localhost:6006), not just printed to the
terminal.

Requires a running Phoenix collector -- start one with:
    docker run -d --name ragcore-phoenix -p 6006:6006 -p 4317:4317 arizephoenix/phoenix:latest

If Phoenix isn't reachable, tracing degrades to a no-op (spans are created
locally but never exported) rather than crashing the pipeline -- observability
should never be a hard dependency for the pipeline actually answering a query.

Usage: import this module once (ragcore_pipeline.py does, at the top) before
any spans are created; every other module just does
`from ragcore_tracing import tracer` and wraps calls in
`with tracer.start_as_current_span(...) as span:`.
"""
import json
import logging
import os

from openinference.instrumentation import get_retriever_attributes
from openinference.semconv.trace import SpanAttributes, OpenInferenceSpanKindValues
from opentelemetry import trace as trace_api

logger = logging.getLogger(__name__)

PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")
PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "ragcore-rag")
# Explicit opt-out, on top of the try/except degrade-gracefully behavior
# below. Needed because register()'s default SimpleSpanProcessor exports
# each span SYNCHRONOUSLY with its own retry/backoff -- confirmed live in
# the Docker deployment that when the collector is unreachable (or, as
# found there, when the endpoint resolution silently falls back to a bare
# "localhost:4317" that env-var overrides didn't reach -- a yukta-side
# instrumentation/setup.py quirk, not this module's own register() call),
# every single span adds real seconds of blocking retry delay, stacking up
# to 60-90s+ per query. This flag lets a deployment skip registration
# entirely rather than depend on a graceful-degradation path that isn't
# actually fast to fail.
TRACING_ENABLED = os.getenv("RAGCORE_TRACING_ENABLED", "true").strip().lower() not in ("false", "0", "no")

_tracer_provider = None
if not TRACING_ENABLED:
    logger.info("Phoenix tracing disabled via RAGCORE_TRACING_ENABLED=false -- running untraced.")
else:
    try:
        from phoenix.otel import register
        _tracer_provider = register(
            project_name=PHOENIX_PROJECT_NAME,
            endpoint=PHOENIX_ENDPOINT,
            protocol="grpc",
            auto_instrument=False,  # manual spans only -- yukta's custom client isn't auto-instrumentable
            verbose=False,
        )
        logger.info("Phoenix tracing registered -> project=%s endpoint=%s", PHOENIX_PROJECT_NAME, PHOENIX_ENDPOINT)
    except Exception:
        logger.warning(
            "Phoenix tracing unavailable (collector not reachable at %s?) -- "
            "pipeline will run without tracing, not fail", PHOENIX_ENDPOINT,
            exc_info=True,
        )

tracer = trace_api.get_tracer(__name__, tracer_provider=_tracer_provider)


def _safe_json(value) -> str:
    """Span attribute values must be strings -- dumps whatever was given,
    falling back to str() for anything not JSON-serializable."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def set_io(span, input_value=None, output_value=None) -> None:
    """Sets the standard OpenInference input/output attributes Phoenix's UI
    renders directly (as opposed to a generic attribute Phoenix wouldn't
    know to show as "input"/"output")."""
    if input_value is not None:
        span.set_attribute(SpanAttributes.INPUT_VALUE, _safe_json(input_value))
        span.set_attribute(SpanAttributes.INPUT_MIME_TYPE, "application/json")
    if output_value is not None:
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, _safe_json(output_value))
        span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, "application/json")


def set_llm_attrs(span, model: str | None = None, prompt_tokens: int | None = None, completion_tokens: int | None = None) -> None:
    if model:
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, model)
    if prompt_tokens is not None:
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt_tokens)
    if completion_tokens is not None:
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, completion_tokens)


def llm_span(name: str):
    """Context manager for a single-shot LLM call span (classify_query_type_llm,
    iterate_query_llm, match_document_metadata_filters_llm, match_language_llm)."""
    return tracer.start_as_current_span(
        name, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value},
    )


def agent_span(name: str):
    """Context manager for an agent-loop stage span (understander/executor/synthesizer)."""
    return tracer.start_as_current_span(
        name, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value},
    )


def guardrail_span(name: str):
    """
    Context manager for the pre-retrieval guardrail (assess_query_llm) --
    a dedicated OpenInference span kind, not a generic LLM call, so
    Phoenix's UI can group/filter guardrail decisions (answerable vs.
    out_of_scope) distinctly from the pipeline's other single-shot LLM
    judgment calls (classifier, query iterator, filter matching).
    """
    return tracer.start_as_current_span(
        name, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.GUARDRAIL.value},
    )


def retriever_span(name: str):
    """Context manager for a real retrieval call (search_chunks,
    search_asset_narrations) -- see set_retrieval_documents for attaching
    the actual per-document scores Phoenix needs to treat this as
    retrieval (not just a generic tool call)."""
    return tracer.start_as_current_span(
        name, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.RETRIEVER.value},
    )


def set_retrieval_documents(span, hits: list[dict]) -> None:
    """
    Attaches real per-document id/content/score/metadata to a RETRIEVER
    span, via OpenInference's official get_retriever_attributes flattening
    helper -- this is what actually makes Phoenix treat a span as
    retrieval (relevance/score visualization, not just a generic tool call
    with an opaque JSON blob as its output). `hits` is search_chunks' or
    search_asset_narrations' real return shape.
    """
    documents = []
    for h in hits or []:
        doc_id = h.get("doc_id") or h.get("asset_id")
        chunk_id = h.get("chunk_id")
        documents.append({
            "id": f"{doc_id}:{chunk_id}" if chunk_id is not None else str(doc_id),
            "content": h.get("content") or h.get("narration") or "",
            "score": h.get("score"),
            "metadata": {
                "doc_id": doc_id, "doc_title": h.get("doc_title"), "country": h.get("country"),
                "chunk_id": chunk_id,
                # Where inside the document this came from -- section_id/
                # section_level/title/subtitle only exist on search_chunks
                # hits (chunks), not search_asset_narrations hits (assets,
                # asset_type/caption below instead) -- None values are
                # dropped per-key by _document_attributes, so mixing both
                # shapes through this one dict is safe.
                "section_title": h.get("title"), "section_subtitle": h.get("subtitle"),
                "section_id": h.get("section_id"), "section_level": h.get("section_level"),
                "doc_type": h.get("doc_type"), "audit_type": h.get("audit_type"),
                "sai_name": h.get("SAI_name"),
                "asset_type": h.get("asset_type"), "asset_caption": h.get("caption"),
                "has_key_summary": h.get("has_key_summary"), "has_table": h.get("has_table"),
                "has_figure": h.get("has_figure"),
            },
        })
    if documents:
        span.set_attributes(get_retriever_attributes(documents=documents))


def chain_span(name: str):
    """Context manager for a non-LLM orchestration step (the overall pipeline
    run, or a deterministic step that groups several spans)."""
    return tracer.start_as_current_span(
        name, attributes={SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value},
    )


_RETRIEVAL_TOOLS = {"search_chunks", "search_asset_narrations"}


def record_tool_calls(tool_calls: list[dict]) -> None:
    """
    Given an agent.run() result's tool_calls list (from Yukta), emits ONE
    span per call -- but ONLY for search_chunks/search_asset_narrations.

    Confirmed live (real Phoenix trace inspection, corroborated by reading
    yukta/instrumentation/decorators.py): Yukta's own @trace_yukta(kind=TOOL)
    decorator, already applied to its internal tool-execution method,
    creates a "tool:<name>" span for EVERY tool call inside agent.run() --
    plan_execution, get_chunk_content, get_document_count, calculate_*,
    normalize_filters, get_chunk_assets, list_minio_files all already get a
    real span with input/output/success from Yukta itself, for free. This
    function used to ALSO emit a plain sibling span for every one of those
    tools -- confirmed as pure duplication (same call, two spans) via a
    real trace: previous version showed both "tool:plan_execution" (Yukta's,
    nested inside the agent's own span) and "plan_execution" (this
    function's, as a sibling) for the identical call.

    search_chunks/search_asset_narrations are the one real exception worth
    keeping a second span for: Yukta's generic tool span has no idea these
    are retrieval calls, so it can't tag them RETRIEVER-kind or extract
    per-document scores (see set_retrieval_documents) -- that's real added
    value Yukta's own instrumentation doesn't and can't provide, not a
    duplicate of it.
    """
    for call in tool_calls or []:
        tool_name = call.get("tool", "unknown_tool")
        if tool_name not in _RETRIEVAL_TOOLS:
            continue
        outcome = call.get("result") or {}
        result_value = outcome.get("result") if outcome.get("success") else None
        with retriever_span(tool_name) as span:
            span.set_attribute("tool.name", tool_name)
            set_io(span, input_value=call.get("arguments"), output_value=result_value if outcome.get("success") else outcome.get("error"))
            if isinstance(result_value, list):
                set_retrieval_documents(span, result_value)
                span.set_attribute("retrieval.hit_count", len(result_value))
            if not outcome.get("success"):
                span.set_status(trace_api.StatusCode.ERROR, str(outcome.get("error")))
