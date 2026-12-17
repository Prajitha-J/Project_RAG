"""
ingestion/label_review.py — pre-chunking correction pass for Docling's own
heading classification, using Gemma (ragcore_llm_client's already-
authenticated endpoint, no separate client needed) as a second opinion on
genuinely ambiguous cases.

Why this exists: chunk_document() (ingestion/chunker.py) trusts Docling's
own label/level classification (SECTION_HEADER vs TEXT, heading depth) as
the chunking boundary signal, deliberately WITHOUT a second, independent
OCR/layout tool to cross-check it against (unlike CRMS's own three-source
hocr+md reconciliation in chunk_docs_hocr.py -- going Docling-native was
the whole point of this design, no extra pipeline). Docling's layout model
is generally reliable but not infallible, especially on unusual heading
styles, dense layouts, or noisy scans, and nothing else in this pipeline
would catch a misclassification before it silently shapes chunk
boundaries.

Three failure directions, each funnelled into ONE Gemma verdict call per
candidate (one call per candidate, not a single batched prompt covering a
whole document -- chosen so one candidate's context/verdict can't affect
another's, at the cost of more calls on a heavily-ambiguous document):

  - OVER-promotion (heading): an Element labeled "heading" that probably
    isn't a real section heading -- a repeating running title Docling
    mislabeled SECTION_HEADER instead of PAGE_HEADER, an unusually long
    "heading", or one ending in sentence-ending punctuation (real
    headings rarely do).
  - UNDER-promotion (heading): a "text" Element that's short and doesn't
    end in sentence-ending punctuation -- a candidate for a missed
    heading. NOTE: TextItem.formatting (bold/italic) would be a much
    stronger signal here, but confirmed live (real document test,
    0/275 TEXT items had it populated) that Docling doesn't actually
    report it in practice -- so this relies on text-shape alone, same
    fallback tier CRMS's own chunk_docs.py uses when no stronger
    structural signal is available.
  - OVER-detection (table): an Element labeled "table" whose extracted
    content doesn't look like real tabular data (no GFM pipe-table
    structure at all -- TableFormer likely failed to find a real grid,
    or the region wasn't a table to begin with, e.g. an image/diagram
    mis-detected as one). FULLY correctable: demoted back to "text"
    using the same raw content Docling already extracted.
  - UNDER-detection (table): a "text" Element whose content looks
    tabular by shape (multiple lines with repeated tab/multi-space
    column gaps) that was never routed through TableFormer at all.
    FLAG-ONLY, not correctable here -- reconstructing real row/column
    structure needs TableFormer to actually run on that region, which a
    text-level correction pass has no way to trigger. Recorded in the
    report so a document with real missed tables is visible, rather
    than silently treated as if nothing needs a second look.

Cheap heuristics (_gather_heading_candidates, _gather_table_candidates)
narrow the full element stream down to a small set of genuinely ambiguous
candidates FIRST -- Gemma is never called on every element in a document,
only on those, keeping this pass fast enough not to undo the ingestion-
time savings the packed chunker (chunk_document's own docstring) was
built for. _is_junk filters out OCR debris (a fragment with 3 or fewer
characters, or no letters/digits at all) before it can even become a
candidate -- confirmed live as a real, large cost on a poorly-OCR'd
document: hundreds of single-character/punctuation fragments ("'", "-",
"4 '") were inflating the candidate count without being genuinely
ambiguous about anything.

Surviving candidates' Gemma calls run CONCURRENTLY (ThreadPoolExecutor,
capped at _MAX_CONCURRENT_VERDICTS, same fan-out pattern ragcore_tools.
search_all_corpora_chunks already uses), not sequentially one-at-a-time
-- confirmed live as the other major cost: even after junk-filtering,
591 sequential calls at ~1s each would still take ~10 minutes. This
doesn't change the "one call per candidate" design itself (each
candidate still gets its own isolated verdict, no batched prompt) --
only how many of those isolated calls are in flight at once.

Any Gemma call failure (timeout, malformed JSON, endpoint error) leaves
that ONE candidate's original Docling classification untouched -- never
lets a broken LLM call corrupt the pipeline; the rest of the document's
candidates are unaffected.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from ingestion.chunker import Element, _find_repeated_headers, _split_table_rows

logger = logging.getLogger(__name__)

_SENTENCE_END_RE = re.compile(r"[.!?]\s*$")
_ALNUM_RE = re.compile(r"[a-zA-Z0-9]")
_JUNK_MAX_LEN = 3               # a text fragment this short (or with no letters/digits at all) is OCR noise, never a real candidate -- confirmed live: a poor-quality scan produced hundreds of single-character/punctuation fragments ("'", "-", "4 '") that were never genuine heading candidates, just debris inflating the candidate count
_OVER_PROMOTION_MAX_LEN = 150   # a "heading" longer than this is suspicious
_UNDER_PROMOTION_MAX_LEN = 80   # "text" this short with no trailing sentence punctuation is a candidate for a missed heading
_CONTEXT_RADIUS = 1             # elements of surrounding context on each side, sent to Gemma
_TABULAR_MIN_LINES = 2          # a "text" element needs at least this many column-gap-shaped lines to be a table-detection candidate
_MAX_CONCURRENT_VERDICTS = 16   # Gemma verdict calls run concurrently (ThreadPoolExecutor, same pattern search_all_corpora_chunks already uses), not sequentially -- confirmed live as a real, large cost: 1012 sequential one-call-per-candidate verdicts took 1082s (~18 minutes) for one poorly-OCR'd document, entirely undoing the ingestion-time win the packed chunker was built for. A fixed worker cap, not len(candidates), since a real document can produce hundreds of candidates -- spawning one thread each would hammer the LLM backend far harder than the corpus-fan-out case this pattern was copied from (at most ~10 corpora there, potentially hundreds of candidates here).

_HEADING_VERDICT_PROMPT = """You are reviewing ONE candidate line from a real document. An automated layout model has already classified every line in this document, and this specific line's classification is uncertain enough to need a second opinion.

Decide: is the line marked with >>> genuinely a SECTION HEADING (a short title introducing the content that follows it), or is it ordinary body text, a sentence, or a list item -- NOT a heading?

Context (the candidate line is marked with >>>):
{context}

Respond with ONLY a JSON object, no other text, no markdown fences:
{{"is_heading": true or false, "level": <int 1-6 if is_heading is true, else null>}}
"""

_TABLE_VERDICT_PROMPT = """You are reviewing ONE candidate block from a real document. An automated layout model has already classified every block in this document, and this specific block's classification is uncertain enough to need a second opinion.

Decide: does the block below genuinely contain TABULAR DATA (organized rows and columns of related values), or is it something else (a diagram/image caption, a list, ordinary prose, a heading) -- NOT a real table?

Block:
{content}

Respond with ONLY a JSON object, no other text, no markdown fences:
{{"is_table": true or false}}
"""


def _context_snippet(elements: list[Element], idx: int) -> str:
    lines = []
    lo = max(0, idx - _CONTEXT_RADIUS)
    hi = min(len(elements), idx + _CONTEXT_RADIUS + 1)
    for j in range(lo, hi):
        marker = ">>> " if j == idx else "    "
        text = elements[j].text.strip().replace("\n", " ")[:200]
        lines.append(f"{marker}{text}")
    return "\n".join(lines)


def _is_junk(text: str) -> bool:
    """OCR debris, never a real candidate for anything -- see
    _JUNK_MAX_LEN's own comment. A fragment this short, or with no
    letters/digits at all (pure punctuation), was confirmed live to be
    the dominant source of candidate-count blowup on a poorly-OCR'd
    document, not genuine ambiguity."""
    return len(text) <= _JUNK_MAX_LEN or not _ALNUM_RE.search(text)


def _gather_heading_candidates(elements: list[Element]) -> list[int]:
    """Indices into `elements` that are genuinely ambiguous headings --
    NOT the full element list. See module docstring for the two
    directions (over/under-promotion)."""
    repeated = _find_repeated_headers(elements)
    candidates: list[int] = []
    for i, el in enumerate(elements):
        text = el.text.strip()
        if not text or _is_junk(text):
            continue
        if el.kind == "heading":
            if text in repeated or len(text) > _OVER_PROMOTION_MAX_LEN or _SENTENCE_END_RE.search(text):
                candidates.append(i)
        elif el.kind == "text":
            if len(text) <= _UNDER_PROMOTION_MAX_LEN and not _SENTENCE_END_RE.search(text):
                candidates.append(i)
    return candidates


def _looks_tabular(text: str) -> bool:
    """Cheap shape check for the UNDER-detection (table) direction: does
    this plain-text block have the column-gap artifacts of a table that
    got extracted as running text instead of routed through TableFormer
    (repeated tabs or multi-space gaps on more than one line)? Not a
    proof, just enough to be worth a Gemma opinion."""
    tabular_lines = 0
    for line in text.splitlines():
        if "\t" in line or re.search(r"\S {2,}\S", line):
            tabular_lines += 1
    return tabular_lines >= _TABULAR_MIN_LINES


def _gather_table_candidates(elements: list[Element]) -> tuple[list[int], list[int]]:
    """Returns (over_detection_indices, under_detection_indices) -- see
    module docstring for the two table directions. Over-detection
    candidates are real chunker.py Element indices (kind == "table")
    whose content doesn't look like a real GFM pipe-table (reuses
    chunker._split_table_rows's own "does this look like real markdown"
    check, rather than a second implementation of the same test).
    Under-detection candidates are "text" elements that look tabular by
    shape (see _looks_tabular)."""
    over: list[int] = []
    under: list[int] = []
    for i, el in enumerate(elements):
        text = el.text.strip()
        if not text:
            continue
        if el.kind == "table":
            header, _ = _split_table_rows(el.text)
            if not header:
                over.append(i)
        elif el.kind == "text" and _looks_tabular(text):
            under.append(i)
    return over, under


def _parse_verdict(raw: str) -> dict | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def _call_gemma(prompt: str, candidate_desc: str) -> dict | None:
    from ragcore.core.ragcore_llm_client import get_ragcore_llm_client
    client = get_ragcore_llm_client(temperature=0.0)
    try:
        response = client.generate(messages=[{"role": "user", "content": prompt}], max_tokens=60)
    except Exception:
        logger.warning("label_review: Gemma call failed for %s, keeping original label", candidate_desc, exc_info=True)
        return None
    verdict = _parse_verdict(response.content)
    if verdict is None:
        logger.warning("label_review: unparseable verdict for %s: %r", candidate_desc, response.content)
    return verdict


def _get_heading_verdict(elements: list[Element], idx: int) -> dict | None:
    prompt = _HEADING_VERDICT_PROMPT.format(context=_context_snippet(elements, idx))
    return _call_gemma(prompt, f"heading candidate idx={idx}")


def _get_table_verdict(el: Element, idx: int) -> dict | None:
    prompt = _TABLE_VERDICT_PROMPT.format(content=el.text.strip()[:1500])
    return _call_gemma(prompt, f"table candidate idx={idx}")


def review_labels(elements: list[Element]) -> tuple[list[Element], dict]:
    """Returns (corrected_elements, report). `report` is a small JSON-safe
    dict for the document's quality record:
        {"heading": {"candidates_reviewed", "promoted", "demoted", "verdict_failures"},
         "table": {"over_detection_reviewed", "demoted", "under_detection_flagged", "verdict_failures"}}
    Elements not flagged as candidates pass through UNCHANGED (same
    object) -- a document with no ambiguous cases costs nothing beyond
    the cheap heuristic scan (no Gemma calls at all)."""
    heading_candidates = _gather_heading_candidates(elements)
    table_over, table_under = _gather_table_candidates(elements)

    report = {
        "heading": {"candidates_reviewed": len(heading_candidates), "promoted": 0, "demoted": 0, "verdict_failures": 0},
        "table": {"over_detection_reviewed": len(table_over), "demoted": 0, "under_detection_flagged": [], "verdict_failures": 0},
    }
    if not heading_candidates and not table_over and not table_under:
        return elements, report

    corrected = list(elements)

    # All three candidate groups' verdict calls run in ONE shared thread
    # pool, concurrently, not sequentially -- see _MAX_CONCURRENT_VERDICTS'
    # own comment for why (confirmed live: sequential one-call-per-
    # candidate review took 18 minutes on one real document, entirely
    # undoing the packed chunker's ingestion-time win). Each job is
    # tagged with (check, idx) so results can be routed back to the right
    # correction logic once every call has returned -- applying
    # corrections itself stays single-threaded/sequential (cheap, no I/O)
    # so there's no risk of two threads racing on `corrected`.
    jobs: list[tuple[str, int]] = (
        [("heading", idx) for idx in heading_candidates]
        + [("table_over", idx) for idx in table_over]
        + [("table_under", idx) for idx in table_under]
    )

    def _run_job(job: tuple[str, int]) -> tuple[str, int, dict | None]:
        check, idx = job
        if check == "heading":
            return check, idx, _get_heading_verdict(elements, idx)
        return check, idx, _get_table_verdict(elements[idx], idx)

    with ThreadPoolExecutor(max_workers=min(_MAX_CONCURRENT_VERDICTS, len(jobs))) as pool:
        results = list(pool.map(_run_job, jobs))

    for check, idx, verdict in results:
        if check == "heading":
            if verdict is None:
                report["heading"]["verdict_failures"] += 1
                continue
            el = corrected[idx]
            is_heading = bool(verdict.get("is_heading"))
            if el.kind == "heading" and not is_heading:
                corrected[idx] = dataclasses.replace(el, kind="text", level=None)
                report["heading"]["demoted"] += 1
            elif el.kind == "text" and is_heading:
                level = verdict.get("level")
                level = level if isinstance(level, int) and 1 <= level <= 6 else 2
                corrected[idx] = dataclasses.replace(el, kind="heading", level=level)
                report["heading"]["promoted"] += 1
            # else: verdict confirms Docling's original classification -- no change

        elif check == "table_over":
            if verdict is None:
                report["table"]["verdict_failures"] += 1
                continue
            if not bool(verdict.get("is_table")):
                corrected[idx] = dataclasses.replace(corrected[idx], kind="text", label="text")
                report["table"]["demoted"] += 1
            # else: verdict confirms this really is a table -- no change

        else:  # table_under
            if verdict is None:
                report["table"]["verdict_failures"] += 1
                continue
            if bool(verdict.get("is_table")):
                # Flag only -- see module docstring for why this can't be
                # auto-corrected (no real row/column structure to promote
                # it WITH; that needs TableFormer to actually run on the
                # region).
                report["table"]["under_detection_flagged"].append(idx)

    return corrected, report
