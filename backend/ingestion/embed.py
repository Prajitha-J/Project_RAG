"""
ingestion/embed.py — batch-embeds chunk content and asset narrations, using
llm_client.get_embeddings_batch (added for this feature — get_embedding is
single-text only, and a document produces hundreds of chunks/narrations;
see llm_client.py's docstring for the "hundreds of sequential round-trips
otherwise" reasoning).

Batches at a bounded size rather than one giant request, since the
embedding endpoint's own request-size limits aren't documented anywhere in
this codebase and a single 500-chunk request is an easy way to discover
them the hard way in production.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


def _batched(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def embed_chunks(chunks: list[dict], deadline=None) -> list[dict]:
    """Returns `chunks` with an "embedding" key added to each dict
    (mutates and returns the same list for convenience). A chunk whose
    batch fails is left with embedding=None rather than aborting the whole
    document -- search_live_chunks already degrades to FTS-only for rows
    with a NULL embedding (see live_db.search_live_chunks), so a partial
    embedding failure degrades retrieval quality for those specific chunks
    rather than failing ingestion outright."""
    from ragcore.core import llm_client

    for batch in _batched(chunks, EMBED_BATCH_SIZE):
        if deadline is not None:
            deadline.check("embedding the passages")
        texts = [c["content"] for c in batch]
        try:
            vectors = llm_client.get_embeddings_batch(texts)
            for c, v in zip(batch, vectors):
                c["embedding"] = v
        except Exception:
            logger.warning("embed_chunks: batch of %d failed, leaving embeddings unset", len(batch), exc_info=True)
            for c in batch:
                c["embedding"] = None
    n_ok = sum(1 for c in chunks if c.get("embedding") is not None)
    logger.info("embed_chunks: %d/%d chunks embedded", n_ok, len(chunks))
    return chunks


def embed_narrations(narrations: dict[int, dict]) -> dict[int, dict]:
    """narrations: {asset_id: {"status", "narration", ...}} as returned by
    ingestion.describe.describe_assets. Adds "narration_embedding" to each
    'ok' entry in place; 'failed' entries are left alone (nothing to
    embed)."""
    from ragcore.core import llm_client

    ok_items = [(aid, r) for aid, r in narrations.items() if r.get("status") == "ok" and r.get("narration")]
    for batch in _batched(ok_items, EMBED_BATCH_SIZE):
        texts = [r["narration"] for _, r in batch]
        try:
            vectors = llm_client.get_embeddings_batch(texts)
            for (aid, r), v in zip(batch, vectors):
                narrations[aid]["narration_embedding"] = v
        except Exception:
            logger.warning("embed_narrations: batch of %d failed, leaving embeddings unset", len(batch), exc_info=True)
            for aid, _ in batch:
                narrations[aid]["narration_embedding"] = None
    return narrations
