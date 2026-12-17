"""corpus_clean.py -- document-level chunk clean-up shared by BOTH ingestion paths:

  1. batch preprocessing (audit reports -> VLM extraction -> chunking -> load): call clean_document() on each document's
     ordered chunks after chunking, before embedding/loading;
  2. live ingestion (ingestion/worker.py, real time): called after chunk_document() and the coverage check, before
     requirements/identify/embed.

Every rule here is the deterministic, code-only form of a fix applied to the v2 corpus on 2026-10-05 and verified there
(backups in .tmp_scratch/v2_fix/backups). No model call, no database, no regex; milliseconds per document.
The model-assisted cut-sentence join is deliberately NOT here (it needs a model call; see .tmp_scratch/v2_fix).

Input: a document's chunks in reading order, as dicts with at least `content`; optional `heading_path` (list of strings,
as the live chunker produces, or one " > "-joined string, as the v2 tables store), `chunk_kind`, `has_table`,
`has_figure`, `source_pages`, `metadata`. Output: (chunks, report). Chunks keep their own dict type and extra keys;
`heading_path` keeps its input type. report = {"actions": [...], "counts": {...}} -- every change is listed.
"""
from __future__ import annotations

import collections
import copy

from ragcore.corpus import chunk_clean

# ── shared tests ────────────────────────────────────────────────────────────
PLACEHOLDER_PREFIXES = ("Table:", "Flowchart:", "Figure:", "Chart:", "Map:", "Photo:", "Graph:", "Image:", "Picture:", "(Picture:", "Diagram:")
BULLETS = ("•", "-", "–", "▪", "●", "○", "■", "*", "·")
CONTENTS_WORDS = ("contents", "table of contents", "sisällys", "sisallys", "inhoud", "inhaltsverzeichnis", "table des matières",
                  "sommaire", "índice", "list of figures", "list of tables", "list of abbreviations")
INDEX_WORDS = ("index", "subject index")
FORM_LINES = {"to be filled in by the auditor", "to be filled by the auditor", "to be filled in by auditor",
              "audit conclusion:\nto be filled in by auditor", "audit conclusion:\nto be filled in by the auditor",
              "please print on recycled paper.", "intentionally left blank", "this page is intentionally left blank",
              "page intentionally left blank"}
LOGO_CUES = ("the logo", "logo for", "logo of", "logo consists", "logos side-by-side", "contains two logos", "official seal of", "national emblem of")
BLANK_CUES = ("scanning artifact", "no text, lines, or other markings")
TINY = 150
MERGE_CAP = 6000


def _path_list(hp) -> list[str]:
    if hp is None:
        return []
    if isinstance(hp, list):
        return [str(s) for s in hp]
    return [s.strip() for s in str(hp).split(" > ")] if str(hp).strip() else []


def _is_placeholder(ch: dict) -> bool:
    s = (ch.get("content") or "").strip()
    return bool(ch.get("chunk_kind") in ("table", "table_part") or ch.get("has_table") or ch.get("has_figure")
                or s.startswith(PLACEHOLDER_PREFIXES) or "_figure_" in s[:200] or "_table_" in s[:200])


def _is_page_number(line: str) -> bool:
    s = line.strip()
    return s.isdigit() and len(s) <= 4


def _leader(line: str) -> bool:
    return "...." in line or ". . . ." in line or "……" in line


def _words(text: str) -> list[str]:
    out, cur = [], []
    for ch in (text or "").lower():
        if ch.isalpha():
            cur.append(ch)
        elif cur:
            out.append("".join(cur)); cur = []
    if cur:
        out.append("".join(cur))
    return out


# ── 1. text repair (soft hyphens, PUA glyphs, ligatures, split words, bullets) ─────────────────────────────────────
def repair_text(chunks: list[dict], vocab: chunk_clean.Vocabulary, report: dict) -> None:
    for ch in chunks:
        for field in ("content",):
            t = ch.get(field)
            if not t:
                continue
            new, fired, ambiguous = chunk_clean.repair(t, vocab)
            if new != t:
                ch[field] = new
                report["actions"].append({"rule": "text_repair", "chunk_id": ch.get("chunk_id"), "fired": fired})
            if ambiguous:
                report["actions"].append({"rule": "text_repair_ambiguous", "chunk_id": ch.get("chunk_id"), "spots": ambiguous[:5]})


# ── 2. noise chunks: contents/index pages, page furniture ───────────────────────────────────────────────────────────
def noise_kind(ch: dict) -> str | None:
    """Why a whole chunk is noise (it is then dropped), or None."""
    s = (ch.get("content") or "").strip()
    if _is_placeholder(ch):
        return None
    if not s:
        return "empty"
    lines = [l.strip() for l in s.split("\n") if l.strip()]
    lead = sum(_leader(l) for l in lines)
    if lead == len(lines) or lead / len(lines) >= 0.7:
        return "contents_page"
    if lead and len(s) < 600 and s.count(".") / max(len(s), 1) >= 0.35:
        return "contents_page"
    segs = [x.lower().strip("# ") for x in _path_list(ch.get("heading_path"))]
    last = segs[-1] if segs else ""
    if any(last == w or last.startswith(w) for w in CONTENTS_WORDS) and len(s) < 400:
        return "contents_page"
    toks = s.replace(",", " ").split()
    nums = sum(1 for w in toks if w.strip(".;–-").replace("-", "").replace("–", "").isdigit())
    if segs and segs[0] in INDEX_WORDS and len(toks) > 6 and nums / len(toks) > 0.35:
        return "index_page"
    flat = "".join(s.split())
    if "\n" not in s and len(s) <= 12 and all(c in "0123456789.-–," for c in flat):
        return "page_number"
    if all(c in "_-–—.=*·• " for c in flat):
        return "rule_line"
    if s.lower() in FORM_LINES:
        return "form_line"
    words = s.replace("[", " ").replace("]", " ").split()
    if (len(s) < 40 and words and any(w.lower().strip("().,:") in ("page", "p.", "pg") for w in words)
            and all(w.lower().strip("().,:") in ("page", "of", "p.", "pg") or w.strip("().,:").isdigit() for w in words)):
        return "page_marker"
    lw = s.lower().split()
    if "page" in lw and "of" in lw and len(s) < 120 and sum(1 for w in lw if w.isdigit()) >= 2 and "reff." in lw:
        return "running_header_block"
    return None


def drop_noise(chunks: list[dict], report: dict) -> list[dict]:
    keep = []
    for ch in chunks:
        k = noise_kind(ch)
        if k:
            report["actions"].append({"rule": "drop_" + k, "chunk_id": ch.get("chunk_id"), "content": (ch.get("content") or "")[:120]})
        else:
            keep.append(ch)
    return keep


# ── 3. heading paths: drop page-number and contents-line segments ───────────────────────────────────────────────────
def _bad_segment(s: str) -> bool:
    s = s.strip()
    core = s.replace(".", "").replace(",", "").replace("-", "").replace("–", "").replace(" ", "")
    if not core:
        return True
    if core.isdigit() and len(core) == 4 and core[:2] in ("19", "20") and "." not in s:
        return False  # a year
    if core.isdigit() and len(core) <= 4:
        return True
    if s.lower().startswith("page ") and s[5:].strip().isdigit():
        return True
    return core.lower() in ("xx", "xxx")


def clean_headings(chunks: list[dict], report: dict) -> None:
    for ch in chunks:
        hp = ch.get("heading_path")
        segs = _path_list(hp)
        new = [s for s in segs if not _leader(s) and not _bad_segment(s)]
        if new != segs:
            ch["heading_path"] = new if isinstance(hp, list) else " > ".join(new)
            report["actions"].append({"rule": "heading_path", "chunk_id": ch.get("chunk_id"), "before": segs, "after": new})


# ── 4. running page titles inside text ─────────────────────────────────────────────────────────────────────────────
def _norm_line(l: str) -> str:
    return " ".join(l.split()).strip().lower()


def find_running_titles(chunks: list[dict]) -> set[tuple[str, ...]]:
    """Title blocks (1-2 lines) that sit next to a page-number line in >= 3 chunks of the document, have >= 4 words,
    and do not end a sentence. Real repeated headings ('Requirement', 'Audit Objective') are too short to qualify."""
    seen = collections.Counter()
    for ch in chunks:
        lines = (ch.get("content") or "").split("\n")
        found = set()
        for i, l in enumerate(lines):
            if not _is_page_number(l):
                continue
            for a, b in ((i - 2, i), (i - 1, i), (i + 1, i + 2), (i + 1, i + 3)):
                block = tuple(_norm_line(x) for x in lines[max(a, 0):max(b, 0)] if x.strip())
                if block and 1 <= len(block) <= 2:
                    text = " ".join(block)
                    if len(text.split()) >= 4 and not text.endswith((".", ";", "?", "!")) and not any(_is_page_number(x) for x in block):
                        found.add(block)
        seen.update(found)
    return {b for b, n in seen.items() if n >= 3}


def strip_running_titles(chunks: list[dict], report: dict) -> list[dict]:
    titles = find_running_titles(chunks)
    if not titles:
        return chunks
    keep = []
    for ch in chunks:
        text = ch.get("content") or ""
        lines = text.split("\n"); drop = [False] * len(lines); hits = 0
        i = 0
        while i < len(lines):
            for t in sorted(titles, key=len, reverse=True):
                n = len(t)
                if tuple(_norm_line(x) for x in lines[i:i + n]) == t:
                    for k in range(i, i + n):
                        drop[k] = True
                    if i + n < len(lines) and _is_page_number(lines[i + n]):
                        drop[i + n] = True
                    if i > 0 and _is_page_number(lines[i - 1]):
                        drop[i - 1] = True
                    hits += 1; i += n - 1
                    break
            i += 1
        if not hits:
            keep.append(ch); continue
        out, k = [], 0
        while k < len(lines):
            if drop[k]:
                j = k
                while j < len(lines) and drop[j]:
                    j += 1
                if out and j < len(lines) and out[-1].rstrip()[-1:] not in ".:;!?" and lines[j][:1].islower():
                    out[-1] = out[-1].rstrip() + " " + lines[j].lstrip(); k = j + 1
                else:
                    k = j
                continue
            out.append(lines[k]); k += 1
        new = "\n".join(out).strip()
        report["actions"].append({"rule": "running_title", "chunk_id": ch.get("chunk_id"), "removed": hits, "emptied": not new})
        if new:
            ch["content"] = new; keep.append(ch)
    return keep


# ── 5. machine descriptions of logos and blank scanned pages ────────────────────────────────────────────────────────
def _image_noise(p: str) -> bool:
    l = p.lower().lstrip()
    if l.startswith(("a photograph", "the photograph", "photograph", "a photo ", "the photo ", "photo:")):
        return False  # subject photos stay
    return any(k in l for k in BLANK_CUES) or (any(k in l for k in LOGO_CUES) and len(p) < 700)


def strip_image_noise(chunks: list[dict], report: dict) -> list[dict]:
    keep = []
    for ch in chunks:
        paras = (ch.get("content") or "").split("\n")
        if not any(_image_noise(p) for p in paras):
            keep.append(ch); continue
        new = "\n".join(p for p in paras if not _image_noise(p)).strip()
        while "\n\n\n" in new:
            new = new.replace("\n\n\n", "\n\n")
        report["actions"].append({"rule": "image_noise", "chunk_id": ch.get("chunk_id"), "emptied": not new})
        if new:
            ch["content"] = new; keep.append(ch)
    return keep


# ── 6. footnote-link chunks -> metadata of the citing chunk ─────────────────────────────────────────────────────────
def _is_url(w: str) -> bool:
    return w.lower().startswith(("http://", "https://", "www."))


def _footnote_entries(text: str) -> list[dict] | None:
    """Parse a chunk that is ONLY footnote numbers / 'Source:' + URLs; None if it carries anything else."""
    toks = text.replace("|", " ").split()
    if not toks or not any(_is_url(t) for t in toks) or len(text) > 600:
        return None
    entries, marker, pending = [], None, None
    for w in toks:
        if w.lower().rstrip(":") == "source":
            marker = "source"; continue
        if w.isdigit() and len(w) <= 3:
            pending = w; continue
        if _is_url(w):
            if pending is not None:
                marker, pending = pending, None
            entries.append({"marker": marker, "url": w}); continue
        if entries and entries[-1]["url"].endswith(("-", "/", "_")):
            entries[-1]["url"] += w; continue
        return None
    return entries or None


def _has_marker(text: str, m: str) -> bool:
    if not m or m == "source":
        return False
    k = 0
    while True:
        k = text.find(m, k)
        if k < 0:
            return False
        before = text[k - 1] if k else " "
        after = text[k + len(m)] if k + len(m) < len(text) else " "
        if (before.isalpha() or before in '.,;:)”"’]') and not after.isdigit():
            return True
        k += 1


def move_footnotes(chunks: list[dict], report: dict) -> list[dict]:
    keep = []
    for ch in chunks:
        entries = _footnote_entries(ch.get("content") or "")
        if not entries or not keep:
            keep.append(ch); continue
        for e in entries:
            window = keep[-6:]
            tgt = next((c for c in reversed(window) if _has_marker(c.get("content") or "", e["marker"])), None)
            placed = "marker" if tgt else ("source_of_preceding" if e["marker"] == "source" else "preceding_chunk")
            tgt = tgt or keep[-1]
            meta = tgt.setdefault("metadata", {}) if isinstance(tgt.get("metadata", {}), dict) else tgt.get("metadata")
            meta.setdefault("footnotes", []).append({"marker": e["marker"], "url": e["url"], "placed": placed})
        report["actions"].append({"rule": "footnote_to_metadata", "chunk_id": ch.get("chunk_id"), "links": len(entries)})
    return keep


# ── 7. word-per-line re-flow (only whitespace changes; checked) ─────────────────────────────────────────────────────
_FUNC = {"a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with", "by", "from", "at", "as", "into", "that", "which",
         "who", "its", "their", "our", "is", "are", "was", "were", "be", "been", "has", "have", "not", "under", "over", "between",
         "within", "such", "per", "than", "both"}


def _list_marker_line(l: str) -> bool:
    w = l.split()[0] if l.split() else ""
    core = w.rstrip(".)")
    return l.startswith(BULLETS) or (len(w) <= 5 and w != core and (core.isdigit() or (core.isalpha() and len(core) <= 3)))


def reflow(text: str) -> str:
    out = []
    for l in (x.strip() for x in text.split("\n")):
        if not l:
            out.append(""); continue
        if out and out[-1]:
            prev = out[-1]; last = prev.split()[-1].lower().strip(",")
            if prev[-1] not in ".:;?!" and (l[:1].islower() or prev.endswith("-") or last in _FUNC) and not _list_marker_line(l):
                out[-1] = prev + ("" if prev.endswith("-") else " ") + l; continue
        out.append(l)
    new = "\n".join(out)
    while "\n\n\n" in new:
        new = new.replace("\n\n\n", "\n\n")
    return new.strip()


def reflow_word_per_line(chunks: list[dict], report: dict) -> None:
    for ch in chunks:
        x = ch.get("content") or ""
        lines = [l for l in x.split("\n") if l.strip()]
        if len(lines) < 12 or sum(1 for l in lines if len(l.split()) <= 2) / len(lines) <= 0.6:
            continue
        new = reflow(x)
        if new != x and "".join(new.split()) == "".join(x.split()):
            ch["content"] = new
            report["actions"].append({"rule": "reflow", "chunk_id": ch.get("chunk_id"), "lines": [len(lines), len([l for l in new.split("\n") if l.strip()])]})


# ── 8. tiny fragments -> same-heading neighbour ─────────────────────────────────────────────────────────────────────
def _clean_fragment(x: str) -> str:
    """Drop page-number lines from a fragment -- but a fragment made ONLY of numbers is data (e.g. a table's year row), kept whole."""
    lines = (x or "").strip().split("\n")
    if all(_is_page_number(l) for l in lines if l.strip()):
        return (x or "").strip()
    return "\n".join(l for l in lines if not _is_page_number(l)).strip()


def _headingish(x: str) -> bool:
    s = _clean_fragment(x)
    if not s:
        return False
    if s.endswith(":"):
        return True
    if len(s) > 110 or s[-1] in '.,;?!)"’”':
        return False
    words = s.replace("\n", " ").split()
    if len(words) > 14:
        return False
    first = words[0]
    starts_num = first.rstrip(".)").replace(".", "").isdigit() or (len(first) <= 4 and first.rstrip(".").isupper() and first.rstrip(".").isalpha())
    return starts_num or sum(1 for w in words if w[:1].isupper()) / len(words) >= 0.6


def _join(a: str, b: str) -> str:
    return a.rstrip() + (" " if a.rstrip().endswith(("•", "·", "▪", "●")) else "\n") + b


def merge_tiny(chunks: list[dict], report: dict) -> list[dict]:
    """A tiny (< TINY chars) non-placeholder chunk joins a neighbour under the SAME heading path: a heading-like or
    colon-ended fragment joins the next chunk, any other joins the previous one; 'Source:' lines only join backwards;
    nothing crosses a placeholder; merged size <= MERGE_CAP. Heading-like fragments with no next chunk stay."""
    n = len(chunks)
    tiny = [len((c.get("content") or "").strip()) < TINY and not _is_placeholder(c) for c in chunks]
    same = lambda i, j: _path_list(chunks[i].get("heading_path")) == _path_list(chunks[j].get("heading_path"))
    pre, post, gone = collections.defaultdict(list), collections.defaultdict(list), set()
    for k in range(n):
        if not tiny[k]:
            continue
        frag = _clean_fragment(chunks[k].get("content"))
        if not frag:
            gone.add(k); continue
        is_source = frag.lower().startswith(("source:", "sources:", "(source:", "note:"))
        want_next = _headingish(frag) and not is_source
        prev = next((j for j in range(k - 1, -1, -1) if not tiny[j]), None)
        nxt = next((j for j in range(k + 1, n) if not tiny[j]), None)
        ok_prev = prev is not None and same(prev, k) and not any(_is_placeholder(chunks[j]) for j in range(prev + 1, k)) and not _is_placeholder(chunks[prev])
        ok_next = nxt is not None and same(nxt, k) and not any(_is_placeholder(chunks[j]) for j in range(k + 1, nxt)) and not _is_placeholder(chunks[nxt])
        if want_next and ok_next:
            pre[nxt].append(k)
        elif not want_next and ok_prev:
            post[prev].append(k)
        elif not want_next and not is_source and ok_next:
            pre[nxt].append(k)
        else:
            continue
        gone.add(k)
    for a in set(pre) | set(post):
        base = chunks[a].get("content") or ""
        new = base
        for k in pre[a][::-1]:
            new = _join(_clean_fragment(chunks[k].get("content")), new)
        for k in post[a]:
            new = _join(new, _clean_fragment(chunks[k].get("content")))
        if len(new) > MERGE_CAP:
            for k in pre[a] + post[a]:
                gone.discard(k)
            continue
        chunks[a]["content"] = new
        ids = [chunks[k].get("chunk_id") for k in pre[a] + post[a]]
        mids = chunks[a].setdefault("merged_chunk_ids", [chunks[a].get("chunk_id")]) if isinstance(chunks[a].get("merged_chunk_ids", []), list) else None
        if mids is not None:
            mids.extend(i for i in ids if i not in mids)
        for k in pre[a] + post[a]:  # an absorbed chunk's footnotes (and other metadata lists) move with its text
            for key, val in (chunks[k].get("metadata") or {}).items():
                if isinstance(val, list):
                    chunks[a].setdefault("metadata", {}).setdefault(key, []).extend(val)
        pages = set(chunks[a].get("source_pages") or [])
        for k in pre[a] + post[a]:
            pages.update(chunks[k].get("source_pages") or [])
        if pages:
            chunks[a]["source_pages"] = sorted(pages)
        report["actions"].append({"rule": "merge_tiny", "chunk_id": chunks[a].get("chunk_id"), "absorbed": ids})
    for k in sorted(gone):
        if not any(k in v for v in list(pre.values()) + list(post.values())):
            report["actions"].append({"rule": "drop_empty_fragment", "chunk_id": chunks[k].get("chunk_id")})
    return [c for k, c in enumerate(chunks) if k not in gone]


# ── the whole pass ──────────────────────────────────────────────────────────────────────────────────────────────────
def clean_document(chunks: list[dict], vocab: chunk_clean.Vocabulary | None = None) -> tuple[list[dict], dict]:
    """Run every rule in a fixed order on one document's chunks (reading order). Never mutates the input list's dicts."""
    chunks = [copy.deepcopy(c) for c in chunks]
    report = {"actions": [], "counts": {}}
    if vocab is None:
        vocab = chunk_clean.Vocabulary.from_texts(c.get("content") or "" for c in chunks)
    before = len(chunks)
    repair_text(chunks, vocab, report)
    chunks = drop_noise(chunks, report)
    clean_headings(chunks, report)
    chunks = strip_running_titles(chunks, report)
    chunks = strip_image_noise(chunks, report)
    chunks = move_footnotes(chunks, report)
    reflow_word_per_line(chunks, report)
    chunks = merge_tiny(chunks, report)
    report["counts"] = dict(collections.Counter(a["rule"] for a in report["actions"]))
    report["counts"]["chunks_in"], report["counts"]["chunks_out"] = before, len(chunks)
    return chunks, report
