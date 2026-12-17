"""
ingestion/qa_checks.py — post-chunking verification for the general
chunker (ingestion/chunker.chunk_document). Mirrors CRMS's own
check_coverage gate (chunk_docs_hocr.py's sibling qa_checks.py): does
every piece of real source text actually appear somewhere in the chunk
output, so a chunking bug (or an unreviewed misclassification -- see
ingestion/label_review.py) can shuffle/re-group content, but can never
silently DROP it.

Unlike CRMS's pipeline, a failure here is a SOFT warning, not a hard
gate: ingestion/worker.py logs it and records it in the document's
quality report, but still marks the document ready. A real document a
person is actively trying to use is more valuable partially-flagged than
blocked outright over what might be a false positive in this check --
see the scoping discussion for why this was chosen over CRMS's own
mandatory-hard-gate posture.
"""
from __future__ import annotations

from ingestion.chunker import Element


def check_coverage(elements: list[Element], chunks: list[dict]) -> dict:
    """Exhaustive, not a sample: every non-empty text/list_item/heading
    Element's text must appear somewhere in the chunk output (content,
    title, subtitle, or heading_path -- a heading's own text surfaces
    there, not in `content`, so checking `content` alone would false-
    positive on every real heading). Returns {"passed": bool,
    "total_checked": int, "missing_count": int, "missing": [...]} --
    `missing` capped at 20 samples, not every miss, since this is a
    quality signal to look at, not a data dump."""
    haystacks = []
    for c in chunks:
        haystacks.append(c.get("content") or "")
        if c.get("title"):
            haystacks.append(c["title"])
        if c.get("subtitle"):
            haystacks.append(c["subtitle"])
        haystacks.extend(c.get("heading_path") or [])
    combined = "\n".join(haystacks)

    missing: list[str] = []
    total = 0
    for el in elements:
        text = el.text.strip()
        if not text:
            continue
        total += 1
        if text not in combined:
            missing.append(text[:120])

    return {
        "passed": not missing,
        "total_checked": total,
        "missing_count": len(missing),
        "missing": missing[:20],
    }
