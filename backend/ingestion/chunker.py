"""
ingestion/chunker.py — turns a flat list of document elements (as produced
by ingestion/convert.py from Docling's layout output) into live_chunks-
shaped dicts, carrying the same heading-breadcrumb idea the finance-LLM
design used, plus an FRS-specific layer on top.

Deliberately NOT a hand-rolled blank-line splitter (that's what the finance
design used, for financial statements). Per the plan's deviation #5: the
heading-context/breadcrumb tracking below is this module's own
implementation of exactly what docling-core's HierarchicalChunker already
does — convert.py is expected to hand this module Docling's own layout
elements (already segmented into heading/paragraph/list-item/table blocks
by Docling's layout model), so this module's job is strictly the
FRS-specific layer: numbered-section normalization, requirement-ID
tagging, oversized-table row-grouping, and building the heading_path
breadcrumb + section_id/section_level/chunk_id contract live_chunks
expects (mirroring audit_chunks — see ragcore_db_client.py's docstring).

Input contract (`Element`): what convert.py must produce per page, in
reading order. This boundary is what makes this module independently
testable without Docling/torch installed (see the plan's verification
section — "unit tests on a synthetic FRS").

    kind: "heading" | "text" | "list_item" | "table"
    text: str                    (for "table", the markdown table text)
    level: int | None            (heading level, 1 = top; None otherwise)
    page: int
    caption: str | None          (table caption, if any)

Output: list of live_chunks-shaped dicts (chunk_id, title, subtitle,
content, section_id, section_level, heading_path, chunk_kind,
parent_chunk_id, source_pages, has_table, has_figure, requirement_ids).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Requirement ID schemes ─────────────────────────────────────────────────
# Covers the common FRS conventions: FR-001, REQ-12, NFR-3, BR_045,
# UC-01-02, SRS-4.2. Deliberately permissive (matches inside running text,
# not just at line-start) since requirement IDs are frequently referenced
# inline ("see FR-014") as well as declared as a table row/heading.
_REQUIREMENT_ID_RE = re.compile(
    r"\b(?:FR|NFR|REQ|BR|UC|SRS|SYS)[-_]\d{1,4}(?:[-_.]\d{1,3})?\b",
    re.IGNORECASE,
)

# Numbered-section heading, e.g. "4.2.1 Login Module", "4.2  Login Module".
_NUMBERED_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})\.?\s+(.+)$")

# "Notes to Financial Statements" was a special-cased root anchor in the
# finance-LLM design because that heading was often plain text, not a real
# heading, in that corpus. The FRS analogue: a document's own repeating
# title/header line printed on every page (same reasoning as
# ragcore_db_client's page-header exclusion) — detected structurally below
# (same text appearing as a heading-kind element on >= 3 different pages),
# not via a hardcoded string, since an FRS's title varies per document.
_REPEATED_HEADER_MIN_PAGES = 3

# A table with more rows than this gets split into row-groups (see
# _split_oversized_table) rather than embedded as one giant chunk that
# would match almost nothing well.
MAX_TABLE_ROWS_PER_CHUNK = 25

# Token cap for the general chunker's greedy packing (chunk_document
# below). CRMS's own two general-purpose chunkers (chunk_docs.py,
# chunk_docs_hocr.py) validated 500 for their corpus; 1500 chosen here
# instead to pack more aggressively -- fewer, larger chunks means fewer
# embed_chunks() calls per document, which is the actual mechanism that
# cuts live-ingestion time (see chunk_document's own docstring for the
# real numbers this was measured against). Token count is a cheap
# char-count estimate (len // 4), not a real tokenizer -- consistent with
# how the rest of this codebase already estimates tokens for budget/cap
# purposes (see ragcore_agents.py's own dynamic-budget code), and precise
# enough for a size cap that only needs to be "roughly right," not exact.
_CHUNK_TOKEN_CAP = 1500


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Element:
    kind: str                 # heading | text | list_item | table
    text: str
    level: int | None = None
    page: int = 1
    caption: str | None = None
    # bbox/label added for the general-purpose, label-driven chunker (see
    # convert.py's own docstring on why these are populated for every
    # element now, not just assets) -- both optional/additive so the
    # existing FRS-specific chunking logic in this module, which only
    # ever reads kind/text/level/page/caption, keeps working unchanged.
    # bbox: {"l", "t", "r", "b"} in Docling's own coordinate space, same
    # shape convert.py already used for ExtractedAsset.bbox.
    bbox: dict | None = None
    # label: the raw Docling DocItemLabel value (e.g. "text",
    # "section_header", "list_item", "page_header", "footnote") --
    # kept alongside the narrower `kind` (which convert.py already
    # collapses several raw labels into) so a chunker that wants finer-
    # grained per-label rules doesn't have to guess from `kind` alone.
    label: str | None = None
    # tree_level: the hierarchical depth DoclingDocument.iterate_items()
    # already computes from the document's own parent/child item tree --
    # a fallback depth signal for a heading whose own SectionHeaderItem.
    # level is ever missing/inconsistent. `level` (above, from the item
    # itself) is the primary signal; this was already being computed by
    # convert.py's iterate_items() loop and discarded, so it costs
    # nothing to keep.
    tree_level: int | None = None


@dataclass
class _HeadingFrame:
    text: str
    level: int
    section_id: str | None


def _extract_requirement_ids(text: str) -> list[str]:
    return sorted(set(m.upper() for m in _REQUIREMENT_ID_RE.findall(text)))


def _normalize_heading(text: str) -> tuple[str | None, str]:
    """Splits a numbered heading into (section_id, title). Returns
    (None, text) for a heading with no numeric prefix (e.g. "Introduction")
    — those still become breadcrumb entries, just without a section_id."""
    m = _NUMBERED_SECTION_RE.match(text.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, text.strip()


def _find_repeated_headers(elements: list[Element]) -> set[str]:
    """Any heading-kind text that appears verbatim as a heading on
    _REPEATED_HEADER_MIN_PAGES+ distinct pages is almost certainly a
    running page header (document title, footer-as-header artifact from
    OCR/layout), not a real section boundary — excluding it from becoming
    a breadcrumb entry is what stops it from wiping out the real heading
    stack every single page, mirroring ragcore's own documented reason for
    excluding the repeating company-name header in the finance-LLM design."""
    pages_by_text: dict[str, set[int]] = {}
    for el in elements:
        if el.kind != "heading":
            continue
        key = el.text.strip()
        pages_by_text.setdefault(key, set()).add(el.page)
    return {text for text, pages in pages_by_text.items() if len(pages) >= _REPEATED_HEADER_MIN_PAGES}


def _split_table_rows(markdown_table: str) -> tuple[list[str], list[str]]:
    """Splits a markdown table's text into (header_lines, body_row_lines).
    header_lines is the header row + the `---|---` separator row (the first
    two non-blank lines); everything after is a body row. Returns ([], all
    lines) if the table doesn't look like GFM pipe-table markdown (e.g. an
    image-only table with no reconstructed markdown) — callers should then
    just keep it as one chunk."""
    lines = [ln for ln in markdown_table.splitlines() if ln.strip()]
    if len(lines) < 3 or "|" not in lines[0]:
        return [], lines
    return lines[:2], lines[2:]


def _split_oversized_table(text: str, caption: str | None) -> list[str]:
    """Splits a table's markdown into row-groups of MAX_TABLE_ROWS_PER_CHUNK
    body rows each, with the header repeated on every group — per the
    plan's deviation #6, a 200-row requirements table embeds into one
    vector that matches nothing well. Returns [text] unchanged if the table
    is small enough or not real GFM markdown to split safely."""
    header, body_rows = _split_table_rows(text)
    if not header or len(body_rows) <= MAX_TABLE_ROWS_PER_CHUNK:
        return [text]

    groups: list[str] = []
    for i in range(0, len(body_rows), MAX_TABLE_ROWS_PER_CHUNK):
        chunk_rows = body_rows[i:i + MAX_TABLE_ROWS_PER_CHUNK]
        piece = "\n".join(header + chunk_rows)
        if caption:
            piece = f"{caption} (rows {i + 1}-{i + len(chunk_rows)})\n\n{piece}"
        groups.append(piece)
    return groups


def _chunk_document_frs(elements: list[Element]) -> list[dict]:
    """The ORIGINAL FRS-specific chunker (numbered-section normalization,
    requirement-ID tagging, one chunk per text/list_item element with no
    packing) -- kept, not deleted, in case a genuinely FRS-shaped upload
    ever needs this again, but no longer called by ingestion/worker.py
    (see chunk_document below, which replaced it as the live path).
    Walks `elements` in reading order, maintaining a nested heading stack
    (breadcrumb) the same way the finance-LLM design's chunker does, and
    emits one live_chunks-shaped dict per body block (text/list_item) or
    table/table_part. chunk_id is assigned sequentially in the same
    reading order the elements arrived in, so doc_id_p{page}_c{n}-style
    IDs (built by the caller from chunk_id) sort back into correct
    reading order for free."""
    repeated_headers = _find_repeated_headers(elements)

    stack: list[_HeadingFrame] = []
    chunks: list[dict] = []
    chunk_id = 0

    def breadcrumb() -> list[str]:
        return [f.text for f in stack]

    def current_section_id() -> str | None:
        for f in reversed(stack):
            if f.section_id:
                return f.section_id
        return None

    def current_level() -> int | None:
        return stack[-1].level if stack else None

    for el in elements:
        if el.kind == "heading":
            if el.text.strip() in repeated_headers:
                continue  # never enters the breadcrumb — see _find_repeated_headers
            section_id, title = _normalize_heading(el.text)
            level = el.level if el.level is not None else (len(section_id.split(".")) if section_id else 1)
            # Pop back to the right depth: a heading at level N replaces
            # anything at depth >= N on the stack, same "nested table of
            # contents" behavior the finance design describes.
            while stack and stack[-1].level >= level:
                stack.pop()
            stack.append(_HeadingFrame(text=title, level=level, section_id=section_id))
            continue

        if el.kind in ("text", "list_item"):
            if not el.text.strip():
                continue
            requirement_ids = _extract_requirement_ids(el.text)
            chunks.append({
                "chunk_id": chunk_id,
                "title": stack[-1].text if stack else None,
                "subtitle": None,
                "content": el.text.strip(),
                "section_id": current_section_id(),
                "section_level": current_level(),
                "heading_path": breadcrumb(),
                "chunk_kind": "list" if el.kind == "list_item" else "text",
                "parent_chunk_id": None,
                "source_pages": [el.page],
                "has_table": False,
                "has_figure": False,
                "requirement_ids": requirement_ids,
            })
            chunk_id += 1
            continue

        if el.kind == "table":
            pieces = _split_oversized_table(el.text, el.caption)
            is_split = len(pieces) > 1
            parent_id = chunk_id if is_split else None
            if is_split:
                # A lightweight parent chunk holding just the caption, so
                # the viewer can still show "this table" as one entity and
                # the parts can point back to it via parent_chunk_id.
                chunks.append({
                    "chunk_id": chunk_id,
                    "title": stack[-1].text if stack else None,
                    "subtitle": el.caption,
                    "content": el.caption or "(table)",
                    "section_id": current_section_id(),
                    "section_level": current_level(),
                    "heading_path": breadcrumb(),
                    "chunk_kind": "table",
                    "parent_chunk_id": None,
                    "source_pages": [el.page],
                    "has_table": True,
                    "has_figure": False,
                    "requirement_ids": [],
                })
                chunk_id += 1
            for piece in pieces:
                chunks.append({
                    "chunk_id": chunk_id,
                    "title": stack[-1].text if stack else None,
                    "subtitle": el.caption,
                    "content": piece,
                    "section_id": current_section_id(),
                    "section_level": current_level(),
                    "heading_path": breadcrumb(),
                    "chunk_kind": "table_part" if is_split else "table",
                    "parent_chunk_id": parent_id,
                    "source_pages": [el.page],
                    "has_table": True,
                    "has_figure": False,
                    "requirement_ids": _extract_requirement_ids(piece),
                })
                chunk_id += 1
            continue

    return chunks


def chunk_document(elements: list[Element]) -> list[dict]:
    """Main entry point ingestion/worker.py calls -- general-purpose,
    Docling-label-driven chunker for live-uploaded documents of ANY type
    (audit reports, standards, legal acts, whatever an auditor uploads),
    not FRS-specific. Replaced _chunk_document_frs (above, kept but no
    longer called) as the live path.

    Section boundaries and heading depth come directly from Docling's own
    structural classification -- each Element's `label`/`level`,
    populated by convert.py straight from the real DoclingDocument item's
    own label and (for a real SectionHeaderItem) its own `.level` field --
    not text-pattern heuristics like the FRS version's numbered-section
    regex, which only ever matched one specific convention.

    Two phases, same overall shape as the FRS version:
      1. Walk elements in reading order, maintaining a nested heading
         stack (breadcrumb), keyed off el.level (falling back to
         el.tree_level -- the hierarchical depth DoclingDocument.
         iterate_items() already computes -- only if el.level is ever
         None, then to a flat 1 if both are missing).
      2. UNLIKE the FRS version (one chunk per text/list_item element, no
         packing at all), this packs consecutive text/list_item elements
         under the SAME heading into one chunk up to _CHUNK_TOKEN_CAP
         tokens, hard boundary, no overlap -- the same greedy strategy
         CRMS's own two general-purpose chunkers already validated for
         this exact job. This is also the actual mechanism that cuts
         live-ingestion time: a real 1954-element, non-FRS document
         (a Jharkhand legal act, used as a structurally-unrelated smoke
         test) produced 1527 individual FRS-style chunks -- one full
         embed_chunks() call each, the dominant per-chunk cost in
         worker.py's pipeline. Packing to ~1500 tokens each cuts that
         count by roughly an order of magnitude for the same content.

    Tables are NEVER packed with surrounding text -- a heading OR a table
    always flushes whatever text/list_item elements were pending first,
    then a table is handled exactly as the FRS version already did
    (kept atomic, or split into row-groups via _split_oversized_table,
    unchanged) -- every chunker examined for this design agreed tables
    should stay atomic.

    requirement_ids is always [] here -- FRS-specific requirement-ID
    tagging doesn't apply to arbitrary audit-report/standard/legal-act
    content; ingestion/requirements.py already treats an empty list as
    "no requirements found," the correct answer for a document that was
    never a requirements spec to begin with.
    """
    repeated_headers = _find_repeated_headers(elements)
    # Secondary safety net only -- convert.py already drops real
    # PAGE_HEADER/PAGE_FOOTER items at the source via Docling's own
    # label, more reliable than this text-repetition heuristic. This
    # only catches the rare case of a heading-labeled item (Docling
    # mislabeled it SECTION_HEADER/TITLE instead of PAGE_HEADER) that
    # still happens to repeat verbatim across pages.

    stack: list[_HeadingFrame] = []
    chunks: list[dict] = []
    chunk_id = 0
    pending: list[Element] = []
    pending_tokens = 0

    def breadcrumb() -> list[str]:
        return [f.text for f in stack]

    def current_section_id() -> str | None:
        for f in reversed(stack):
            if f.section_id:
                return f.section_id
        return None

    def current_level() -> int | None:
        return stack[-1].level if stack else None

    def flush_pending() -> None:
        nonlocal chunk_id, pending, pending_tokens
        if not pending:
            return
        combined = "\n\n".join(e.text.strip() for e in pending if e.text.strip())
        kinds = {e.kind for e in pending}
        chunk_kind = "list" if kinds == {"list_item"} else ("text" if kinds == {"text"} else "mixed")
        pages = sorted({e.page for e in pending})
        chunks.append({
            "chunk_id": chunk_id,
            "title": stack[-1].text if stack else None,
            "subtitle": None,
            "content": combined,
            "section_id": current_section_id(),
            "section_level": current_level(),
            "heading_path": breadcrumb(),
            "chunk_kind": chunk_kind,
            "parent_chunk_id": None,
            "source_pages": pages,
            "has_table": False,
            "has_figure": False,
            "requirement_ids": [],
        })
        chunk_id += 1
        pending = []
        pending_tokens = 0

    for el in elements:
        if el.kind == "heading":
            flush_pending()  # a new heading always closes out whatever was being packed
            if el.text.strip() in repeated_headers:
                continue
            section_id, title = _normalize_heading(el.text)
            if el.level is not None:
                level = el.level
            elif el.tree_level is not None:
                level = el.tree_level
            else:
                level = 1
            # Pop back to the right depth: a heading at level N replaces
            # anything at depth >= N on the stack, same "nested table of
            # contents" behavior the FRS version used.
            while stack and stack[-1].level >= level:
                stack.pop()
            stack.append(_HeadingFrame(text=title, level=level, section_id=section_id))
            continue

        if el.kind in ("text", "list_item"):
            if not el.text.strip():
                continue
            el_tokens = _approx_tokens(el.text)
            if pending and pending_tokens + el_tokens > _CHUNK_TOKEN_CAP:
                flush_pending()
            pending.append(el)
            pending_tokens += el_tokens
            continue

        if el.kind == "table":
            flush_pending()  # a table never merges with surrounding text
            pieces = _split_oversized_table(el.text, el.caption)
            is_split = len(pieces) > 1
            parent_id = chunk_id if is_split else None
            if is_split:
                chunks.append({
                    "chunk_id": chunk_id,
                    "title": stack[-1].text if stack else None,
                    "subtitle": el.caption,
                    "content": el.caption or "(table)",
                    "section_id": current_section_id(),
                    "section_level": current_level(),
                    "heading_path": breadcrumb(),
                    "chunk_kind": "table",
                    "parent_chunk_id": None,
                    "source_pages": [el.page],
                    "has_table": True,
                    "has_figure": False,
                    "requirement_ids": [],
                })
                chunk_id += 1
            for piece in pieces:
                chunks.append({
                    "chunk_id": chunk_id,
                    "title": stack[-1].text if stack else None,
                    "subtitle": el.caption,
                    "content": piece,
                    "section_id": current_section_id(),
                    "section_level": current_level(),
                    "heading_path": breadcrumb(),
                    "chunk_kind": "table_part" if is_split else "table",
                    "parent_chunk_id": parent_id,
                    "source_pages": [el.page],
                    "has_table": True,
                    "has_figure": False,
                    "requirement_ids": [],
                })
                chunk_id += 1
            continue

    flush_pending()
    return chunks


def build_chunk_id_string(doc_id: str, page: int, n: int) -> str:
    """doc_id_p{page}_c{n} — sorts back into correct reading order lexically
    as long as page/n are zero-padded, matching the finance-LLM design's ID
    scheme."""
    return f"{doc_id}_p{page:04d}_c{n:04d}"
