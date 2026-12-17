"""
chunk_clean.py -- deterministic repair of text damaged by PDF extraction. Pure functions, no database, no model.

One module, two users: the one-off repair of the stored v2 chunks, and the chunker/loader for every new document, so
damage that has been repaired once cannot come back with tomorrow's data (see tests/test_chunk_clean.py).

Every rule is a plain character/word rule; nothing is guessed:
  * soft hyphens                      -> removed, with the space the line break left behind
  * private-use bullet glyphs         -> "•" (a dash glyph -> "-")
  * stray list-marker characters      -> "•"
  * a bullet alone on its line        -> joined with the item text on the next line
  * font-ligature stand-ins           -> the letters they stood for. The stand-in is a character like "Ɵ" or a control
    character; the candidates ("ti", "tt", "ff", ...) are tried in turn and one is accepted only when it turns the
    surrounding letters into a word the corpus itself uses. When none or several do, the text is left alone and the
    spot is reported as ambiguous -- never guessed.
  * a space left behind a ligature    -> removed when the joined word is a corpus word and the halves are not
  * a control character used as a space -> a space

A repair returns (new_text, list_of_rule_names_that_fired, list_of_ambiguous_spots).
"""
from __future__ import annotations

import re
from collections import Counter

SOFT_HYPHEN = "­"
PUA_ARROWS = ("\uf0e0", "\uf0e2", "\uf0e9", "\uf0f0", "\uf0e8")      # Wingdings arrows
PUA_BULLETS = {"": "•", "": "•", "": "•", "": "•", "": "•", "": "•", "": "•", "": "-"}
LIGATURE_CANDIDATES = ("ti", "tt", "tti", "ff", "fi", "fl", "ffi", "ffl", "ft", "tf", "th", "ct", "st")
LIGATURE_CHARS = {"\u019f": ("ti",), "\ue000": ("ff",)}                       # a character that is known to stand for one specific ligature
CONTROL_LIGATURES = "\x08\x0b\x0c\x0e\x0f\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f"   # stand-ins whose letters vary by font
CONTROL_SPACE = "\x03"
CONTROL_BULLETS = "\x01\x07\x83"
LIST_MARKERS = "▫₋▸➤▶"
WORD = re.compile(r"[A-Za-z]+")


class Vocabulary:
    """Words the corpus itself uses, with how often. Built once from the stored text."""

    def __init__(self, counts: Counter, min_count: int = 5):
        self.counts = counts
        self.min_count = min_count

    @classmethod
    def from_texts(cls, texts, min_count: int = 5) -> "Vocabulary":
        counts: Counter = Counter()
        for t in texts:
            counts.update(w.lower() for w in WORD.findall(t or ""))
        return cls(counts, min_count)

    def has(self, word: str) -> bool:
        return self.counts.get(word.lower(), 0) >= self.min_count

    def count(self, word: str) -> int:
        return self.counts.get(word.lower(), 0)

    def is_join(self, parts: list[str]) -> bool:
        """True when running `parts` together gives a word the corpus uses far more often than any of the pieces alone.
        Damaged fragments also occur in the stored text, so "is it a word" is not enough: the whole must clearly
        outnumber its pieces ("up to" is two ordinary words; "upto" is nothing)."""
        whole = "".join(parts)
        if len(whole) < 5 or any(p.isupper() for p in parts):
            return False
        return self.count(whole) >= self.min_count and self.count(whole) >= 3 * max(self.count(p) for p in parts)


def _letters_around(text: str, i: int, j: int) -> tuple[str, str]:
    """The run of letters ending at i and the run starting at j."""
    a = i
    while a > 0 and text[a - 1].isalpha():
        a -= 1
    b = j
    while b < len(text) and text[b].isalpha():
        b += 1
    return text[a:i], text[j:b]


def _resolve_ligature(text: str, pos: int, candidates, vocab: Vocabulary):
    """Letters for the stand-in at text[pos]: the one candidate that makes a corpus word of its neighbours, else None."""
    left, right = _letters_around(text, pos, pos + 1)
    good = [c for c in candidates if vocab.has(left + c + right)]
    if len(good) == 1:
        return good[0]
    if len(good) > 1:                                       # prefer the shortest when it is the only one the corpus uses most
        ranked = sorted(good, key=lambda c: vocab.counts.get((left + c + right).lower(), 0), reverse=True)
        if vocab.counts[(left + ranked[0] + right).lower()] >= 3 * max(vocab.counts[(left + ranked[1] + right).lower()], 1):
            return ranked[0]
    return None


def _join_split_words(text: str, vocab: Vocabulary) -> str:
    """Join words the extraction broke with a space: a run of 2-3 letter-only pieces separated by single spaces whose
    concatenation clearly outnumbers its pieces in the corpus ("di ff erence", "pa tients"). Three pieces are tried
    before two, and every position is tried (windows overlap)."""
    runs = list(re.finditer(r"[A-Za-z]+", text))
    out, i, last = [], 0, 0
    while i < len(runs):
        done = False
        for width in (3, 2):
            if i + width > len(runs):
                continue
            window = runs[i:i + width]
            if all(text[window[k].end():window[k + 1].start()] == " " for k in range(width - 1)):
                pieces = [m.group() for m in window]
                if vocab.is_join(pieces):
                    out.append(text[last:window[0].start()])
                    out.append("".join(pieces))
                    last = window[-1].end()
                    i += width
                    done = True
                    break
        if not done:
            i += 1
    out.append(text[last:])
    return "".join(out)


def repair(text: str, vocab: Vocabulary) -> tuple[str, list[str], list[str]]:
    if not text:
        return text, [], []
    fired: list[str] = []
    ambiguous: list[str] = []
    out = text

    if SOFT_HYPHEN in out:
        out = re.sub(SOFT_HYPHEN + r"[ \t]*\n?[ \t]*", "", out)
        fired.append("soft_hyphen")

    for glyph, repl in PUA_BULLETS.items():
        if glyph in out:
            out = out.replace(glyph, repl)
            if "pua_bullet" not in fired:
                fired.append("pua_bullet")

    for glyph in PUA_ARROWS:
        if glyph in out:
            out = out.replace(glyph, "→")
            if "pua_arrow" not in fired:
                fired.append("pua_arrow")

    if CONTROL_SPACE in out:
        out = out.replace(CONTROL_SPACE, " ")
        fired.append("control_space")

    if any(ch in out for ch in CONTROL_BULLETS):
        out = re.sub(r"(?<![^\s.:;•])[" + CONTROL_BULLETS + r"]+[ \t]*", "• ", out)
        for ch in CONTROL_BULLETS:                          # any left in the middle of a word is not a bullet: report, keep
            if ch in out:
                ambiguous.append(f"control character U+{ord(ch):04X} not at the start of an item")
        fired.append("control_bullet")

    # ligature stand-ins
    pattern = re.compile("[" + "".join(LIGATURE_CHARS) + CONTROL_LIGATURES + "]")
    start = 0
    while True:
        m = pattern.search(out, start)
        if not m:
            break
        ch, pos = m.group(), m.start()
        letters = _resolve_ligature(out, pos, LIGATURE_CHARS.get(ch, LIGATURE_CANDIDATES), vocab)
        if letters is None and ch in LIGATURE_CHARS and len(LIGATURE_CHARS[ch]) == 1:
            letters = LIGATURE_CHARS[ch][0]                 # a stand-in with exactly one meaning needs no vocabulary vote
        if letters is None:
            left, right = _letters_around(out, pos, pos + 1)
            ambiguous.append(f"ligature U+{ord(ch):04X} in '{left}{ch}{right}'")
            start = pos + 1                                 # left as it is, and reported
            continue
        out = out[:pos] + letters + out[pos + 1:]
        start = pos + len(letters)
        if "ligature" not in fired:
            fired.append("ligature")

    # a space left behind a ligature or a hyphenation: join when the whole is a corpus word and the halves are not
    joined = _join_split_words(out, vocab)
    if joined != out:
        fired.append("split_word")
        out = joined

    if any(mk in out for mk in LIST_MARKERS):
        out = re.sub(r"(^|\n|\s)[" + LIST_MARKERS + r"]+[ \t]*", lambda m: m.group(1) + "• ", out)
        fired.append("list_marker")
    if "»»" in out:
        out = re.sub(r"(^|\n|\s)»»[ \t]*", lambda m: m.group(1) + "• ", out)
        fired.append("list_marker")

    leftovers = re.findall("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", out)
    if leftovers:                                           # control characters no rule above could place carry no letters: dropped, and said so
        ambiguous.append(f"dropped {len(leftovers)} control character(s): " + ",".join(sorted({f'U+{ord(ch):04X}' for ch in leftovers})))
        out = re.sub("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", out)
        fired.append("control_dropped")

    joined = re.sub(r"(?m)^([ \t]*[•·▪●])[ \t]*\n[ \t]*(?=\S)", r"\1 ", out)
    if joined != out:
        fired.append("bullet_alone")
        out = joined
    return out, fired, ambiguous


def has_damage(text: str) -> bool:
    """A cheap test for the gate: does the text still carry any damage this module repairs or reports?"""
    if not text:
        return False
    if SOFT_HYPHEN in text or any(g in text for g in PUA_BULLETS) or "Ɵ" in text:
        return True
    if any(ch in text for ch in CONTROL_LIGATURES + CONTROL_SPACE + CONTROL_BULLETS):
        return True
    return bool(re.search(r"(?m)^[ \t]*[•·▪●][ \t]*\n", text))
