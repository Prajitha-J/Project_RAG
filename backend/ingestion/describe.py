"""
ingestion/describe.py — VLM narration for every extracted graph/diagram/
photo crop, mirroring the existing asset_narrations pattern (see
ragcore_db_client.py's docstring: prose narration embeds far better than raw
chart labels — 0.66 vs 0.55 in the corpus's own confirmed case,
standards_db_client.py:501-513).

Per the plan's "retry hard on this endpoint" requirement: this runs in two
passes. describe_assets() is the main pass over every asset just extracted;
retry_missing_narrations() is a SEPARATE, later pass (called again by
worker.py, or by an explicit "retry narrations" admin action) over whatever
still lacks an 'ok' narration afterward, per live_db.
get_assets_missing_narration. Two independent attempt windows, not one
attempt with a tighter internal retry loop — see llm_client.
get_vlm_description's docstring for why: the known flake on this endpoint
is about WHICH replica answers a given request, not a transient blip a
tight retry reliably dodges, so spacing attempts across the whole document
(rather than immediately retrying the same call) gives a better chance of
landing on a replica that has the model loaded.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_TABLE_PROMPT = (
    "This image is a table extracted from a Functional Requirements Specification. "
    "Describe what the table shows in 2-4 sentences of fluent prose: its subject, "
    "the kind of information in its columns, and any notable rows. Do not just list "
    "the cell values — write a description someone could find via a text search."
)
_GRAPH_PROMPT = (
    "This image is a diagram or chart extracted from a Functional Requirements "
    "Specification (it may be an architecture diagram, a data-flow diagram, a "
    "sequence diagram, or a UI mockup/screenshot). Describe in 3-5 sentences of "
    "fluent prose: what kind of diagram it is, the components/actors/systems shown, "
    "and any external interfaces, data flows, or trust boundaries visible. Write a "
    "description someone could find via a text search, not a caption."
)
_PHOTO_PROMPT = (
    "This image is a photo embedded in a Functional Requirements Specification. "
    "Describe in 2-3 sentences what it shows and why it might be included in a "
    "specification document."
)

_PROMPTS = {"table": _TABLE_PROMPT, "graph": _GRAPH_PROMPT, "photo": _PHOTO_PROMPT}


def describe_asset(image_bytes: bytes, asset_type: str, caption: str | None = None) -> str:
    from ragcore.core import llm_client

    prompt = _PROMPTS.get(asset_type, _GRAPH_PROMPT)
    if caption:
        prompt += f"\n\nThe document's own caption for this figure is: \"{caption}\""
    return llm_client.get_vlm_description(image_bytes, prompt, mime="image/webp")


def describe_assets(assets: list[dict], image_bytes_by_asset: dict[int, bytes], deadline=None) -> dict[int, dict]:
    """assets: live_assets-shaped dicts (must have asset_id, asset_type,
    caption). image_bytes_by_asset: asset_id -> raw image bytes (the caller
    -- worker.py -- is responsible for having already uploaded these to
    MinIO; this function only needs the bytes to call the VLM, it doesn't
    touch MinIO itself).

    Returns {asset_id: {"status": "ok"|"failed", "narration": str|None,
    "error": str|None}} -- one entry per asset in `assets`, so the caller
    (emit.py) can persist every result via live_db.upsert_narration,
    including the failures, per the plan's "record per-asset success so
    partial failure shows up in the quality report" requirement."""
    from ragcore.core import llm_client

    results: dict[int, dict] = {}
    for asset in assets:
        if deadline is not None:
            deadline.check("describing the figures")
        asset_id = asset["asset_id"]
        image_bytes = image_bytes_by_asset.get(asset_id)
        if not image_bytes:
            results[asset_id] = {"status": "failed", "narration": None, "error": "no image bytes available"}
            continue
        try:
            narration = describe_asset(image_bytes, asset["asset_type"], asset.get("caption"))
            results[asset_id] = {"status": "ok", "narration": narration, "error": None}
        except Exception as exc:
            logger.warning("describe_assets: VLM call failed for asset_id=%s: %s", asset_id, exc)
            results[asset_id] = {"status": "failed", "narration": None, "error": repr(exc)}
    ok_count = sum(1 for r in results.values() if r["status"] == "ok")
    logger.info("describe_assets: %d/%d narrations succeeded on this pass", ok_count, len(assets))
    return results
