"""
citations.py -- the one place a passage's citation string is built.

A citation must NAME SOMETHING A READER CAN LOOK UP: the standard or the report, where in it, and which page. It is built
in code from the passage's own metadata, never written by a model, so it cannot be mis-assembled or invented.

    standard / guidance   "ISA 720 §A10, p.707"      "GUID 5330 §3, p.29-30"      "STANDARDS-P 50, p.4"
    report / paper        "<title> (India, 2018), p.92"      "<title> (GROUPB, 2022), pp.12, 14"

Rules, all class-level (no document is special-cased):
  * an instrument number that is only digits ("5330") names nothing on its own; it is prefixed with its family
    ("GUID 5330"). The family comes from the document's registry record.
  * a passage whose instrument number is empty falls back to the document title -- it is never left blank.
  * titles are cleaned of file-name habits (underscores, slug hyphens, extensions); nothing else about them is altered.
  * the paragraph reference is the passage's own section number or clause; it is not invented when the source has none.
  * pages are written in one shape: p.54 | p.29-30 | pp.12, 14, 17.
  * year and origin are omitted when unknown, never guessed.
"""
from __future__ import annotations

import re

_DIGITS_ONLY = re.compile(r"^\d+$")
_FILE_EXT = re.compile(r"\.(pdf|docx?|pptx?|xlsx?|txt|html?)$", re.IGNORECASE)
_NUMBER_AS_NAME = re.compile(r"^\d+(\.\d+)*\s*(§|,|\(|$)")   # "5330 §3", "50 §1.1.1 (1)": a number standing where a name belongs
# Values that say "no particular place" -- not an origin a reader could use.
NOT_A_PLACE = {"global", "international", "multiple", "various", "n/a", "na", "unknown", "none"}
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")


def clean_title(title: str | None) -> str | None:
    """File-name habits out of a title: extension, underscores, and a hyphen-joined slug ("A-B-C" with no spaces)."""
    t = " ".join(str(title or "").split())
    if not t:
        return None
    t = _FILE_EXT.sub("", t)
    if " " not in t and t.count("-") >= 2:
        t = t.replace("-", " ")
    t = " ".join(t.replace("_", " ").split())
    return t or None


def format_pages(*raw) -> str | None:
    """Pages in one shape from any of the forms the sources use: 54, '29-30', '[324, 325, 326]', '{12,14}', 'iv'.
    The first raw value that contains digits wins."""
    for value in raw:
        nums = sorted({int(n) for n in re.findall(r"\d+", str(value))}) if value not in (None, "") else []
        if not nums:
            continue
        if len(nums) == 1:
            return f"p.{nums[0]}"
        consecutive = nums[-1] - nums[0] + 1 == len(nums)
        written_as_range = len(nums) == 2 and "-" in str(value)
        if consecutive or written_as_range:
            return f"p.{nums[0]}-{nums[-1]}"
        return "pp." + ", ".join(str(n) for n in nums)
    return None


def year_of(*values) -> int | None:
    """A four-digit year from the first value that has one (an int, '2019', '2019-01-16', 'September 2020')."""
    for v in values:
        m = _YEAR.search(str(v)) if v not in (None, "") else None
        if m:
            return int(m.group(1))
    return None


_MAX_PARAGRAPH_SPAN = 40


def paragraph_label(token: str | None) -> tuple[str, int] | None:
    """'A62' -> ('A', 62); '48' -> ('', 48); anything else (None, '4.2', 'iv', '') -> None. Plain string handling."""
    t = str(token or "").strip()
    prefix = ""
    while t and t[0].isalpha():
        prefix, t = prefix + t[0], t[1:]
    return (prefix, int(t)) if t.isdigit() and len(prefix) <= 2 else None


def numbered_line_starts(text: str | None) -> list[tuple[str, str]]:
    """Every line of `text` that begins with a number followed by ')' or '.', as (label, the line's first words). A label is
    digits with an optional one- or two-letter prefix ('48', 'A62'). These are only CANDIDATES for paragraph numbers: a
    list item or a figure caption looks the same. Plain string handling."""
    found = []
    for line in str(text or "").splitlines():
        t = line.lstrip(" *\t")
        i = 0
        while i < len(t) and t[i].isalpha() and i < 2:
            i += 1
        j = i
        while j < len(t) and t[j].isdigit():
            j += 1
        if j > i and j - i <= 3 and j < len(t) + 0 and t[j:j + 1] in (")", ".") and (j + 1 >= len(t) or t[j + 1].isspace()):
            found.append((t[:j], " ".join(t[j + 1:].split())[:70]))
    return found


def starts_a_line(token: str, text: str | None) -> bool:
    """The token is printed at the start of some line of `text` (after optional markdown emphasis) and is followed by a
    closing mark -- the shape of a paragraph number. Plain string handling."""
    for line in str(text or "").splitlines():
        t = line.lstrip(" *\t")
        if t.startswith(token) and t[len(token):len(token) + 1] in (")", "."):
            return True
    return False


def valid_range(first: str | None, last: str | None, text: str | None) -> bool:
    """A paragraph range proposed for a passage (by the extraction step) is accepted only if both ends are paragraph
    labels with the same prefix, in order, not spanning more than _MAX_PARAGRAPH_SPAN, and BOTH printed at the start of a
    line of the passage itself -- so a number that is not there can never be accepted."""
    f, l = paragraph_label(first), paragraph_label(last)
    return bool(f and l and f[0] == l[0] and 0 <= l[1] - f[1] <= _MAX_PARAGRAPH_SPAN
                and starts_a_line(str(first).strip(), text) and starts_a_line(str(last).strip(), text))


def paragraphs_by_document(passages) -> dict:
    """Paragraph ranges to ADD for passages whose metadata gives none. `passages` is an iterable of
    (document id, passage key, has_paragraph_metadata, proposed (first, last) or None) in reading order; a proposal must
    already have passed valid_range. A document qualifies only when its proposals form one running sequence -- no passage
    starts below where the previous one ended -- and at least _MIN_DERIVED passages carry one. A document whose
    numbering restarts (inside lists, per section) is left out entirely: a page-only citation is right, and a wrong
    paragraph number would mislead. Returns {passage key: (first, last)}."""
    per_doc: dict = {}
    for doc, key, has_meta, proposed in passages:
        if has_meta or not proposed:
            continue
        per_doc.setdefault(doc, []).append((key, proposed))
    out = {}
    for doc, items in per_doc.items():
        prev = None
        ordered = True
        for _, (first, last) in items:
            f, l = paragraph_label(first), paragraph_label(last)
            if prev is not None and f[0] == prev[0] and f[1] < prev[1]:
                ordered = False
                break
            prev = l
        if ordered and len(items) >= _MIN_DERIVED:
            out.update({k: r for k, r in items})
    return out


_MIN_DERIVED = 3


def instrument_label(number: str | None, family: str | None, title: str | None) -> str | None:
    """'ISA 720' stays; '5330' becomes 'GUID 5330'; empty falls back to the cleaned title."""
    n = " ".join(str(number or "").split())
    if n and _DIGITS_ONLY.match(n):
        f = " ".join(str(family or "").split())
        return f"{f} {n}" if f else None       # a bare number with no family names nothing: fall through to the title
    return n or None


def standard_citation(number: str | None, family: str | None, title: str | None, section: str | None = None,
                      clause: str | None = None, pages: str | None = None, paragraph: tuple[str, str] | None = None) -> str | None:
    """`section`/`clause` come from the passage's metadata and are written "§A62". `paragraph` is a (first, last) range read
    from the passage's own numbering (see paragraphs_by_document), written "¶48" or "¶48-51"; used only when the metadata
    gives none."""
    name = instrument_label(number, family, title) or clean_title(title)
    if not name:
        return None
    para = " ".join(str(section or "").split()) or " ".join(str(clause or "").split())
    where = f" §{para}" if para else ""
    if not para and paragraph:
        first, last = paragraph
        where = f" ¶{first}" if first == last else f" ¶{first}-{last}"
    return name + where + (f", {pages}" if pages else "")


def report_citation(title: str | None, origin: str | None = None, year: int | None = None, pages: str | None = None) -> str | None:
    name = clean_title(title)
    if not name:
        return None
    tag = ", ".join(str(x) for x in (origin, year) if x not in (None, ""))
    return name + (f" ({tag})" if tag else "") + (f", {pages}" if pages else "")


def origin_of(*candidates) -> str | None:
    """The first candidate that names a place or body; "Global" and similar are skipped."""
    for c in candidates:
        t = " ".join(str(c or "").split())
        if t and t.lower() not in NOT_A_PLACE:
            return t
    return None


def looks_like_file_slug(title: str | None) -> bool:
    """A cleaned title that is still a file name in spirit: no capital letter anywhere (a real title has at least one)."""
    t = clean_title(title)
    return bool(t) and t == t.lower() and not any(ch.isupper() for ch in t)


def names_something_lookupable(citation: str | None) -> bool:
    """The gate: a citation exists, does not open with a bare number standing in for a name, and has no file-name habits."""
    if not citation or not citation.strip():
        return False
    return not (_NUMBER_AS_NAME.match(citation.strip()) or "_" in citation or _FILE_EXT.search(citation.split(",")[0]))
