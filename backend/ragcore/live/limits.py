"""
limits.py -- what an uploaded document may cost, and the plain message the user gets when it goes over.

WHY: the only limit was the file size (50 MB). A scanned 800-page PDF fits in that, and would hold a worker for hours (there are two) while
other uploads queue behind it, producing thousands of passages and hundreds of figure descriptions. And a document whose embedding calls
failed was accepted as "ready" with whole stretches searchable by keyword only, silently. Every limit here fails the document with a message
that says what to do; none is a silent cut.

Each is an environment setting so it can be changed without a release. The web route and the worker share this module: the route refuses an
oversized PDF at upload, the worker checks again (authoritative) before it renders anything.
"""
from __future__ import annotations

import os
import time


def _num(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return float(default)


MAX_PAGES = int(_num("RAGCORE_LIVE_MAX_PAGES", 300))
MAX_CHUNKS = int(_num("RAGCORE_LIVE_MAX_CHUNKS", 3000))
TIME_BUDGET_MINUTES = _num("RAGCORE_LIVE_DOC_TIME_BUDGET_MINUTES", 90)
MIN_EMBED_COVERAGE = _num("RAGCORE_LIVE_MIN_EMBED_COVERAGE", 0.95)

_SPLIT = "Split it into parts and upload each part."


class LimitExceeded(RuntimeError):
    """A document went over a limit. str(exc) is written to the document's status detail as it is: it is for the user."""


def pages_message(pages: int, limit: int | None = None) -> str:
    return f"This document has {pages} pages; the limit is {limit if limit is not None else MAX_PAGES}. {_SPLIT}"


def check_pages(pages: int, limit: int | None = None) -> None:
    if pages > (limit if limit is not None else MAX_PAGES):
        raise LimitExceeded(pages_message(pages, limit))


def check_chunks(chunks: int, limit: int | None = None) -> None:
    cap = limit if limit is not None else MAX_CHUNKS
    if chunks > cap:
        raise LimitExceeded(f"This document produced {chunks} passages; the limit is {cap}. {_SPLIT}")


def check_embedding(embedded: int, total: int, minimum: float | None = None) -> None:
    """A document with too few embedded passages is partly invisible to meaning-based search; it is failed, not accepted."""
    floor = MIN_EMBED_COVERAGE if minimum is None else minimum
    if total and embedded / total < floor:
        raise LimitExceeded(
            f"The embedding service failed for {total - embedded} of {total} passages, so the document would be only partly searchable. "
            "Please upload it again later.")


class Deadline:
    """A wall-clock budget for one document, checked between stages and inside the long loops (figure descriptions, embedding batches).
    A single call that cannot be interrupted (the layout conversion) can overrun it; the page limit bounds that call."""

    def __init__(self, minutes: float | None = None):
        self.minutes = TIME_BUDGET_MINUTES if minutes is None else minutes
        self._end = time.monotonic() + self.minutes * 60

    def check(self, stage: str) -> None:
        if time.monotonic() > self._end:
            raise LimitExceeded(f"Processing used up its {self.minutes:g}-minute time limit while {stage}. {_SPLIT}")
