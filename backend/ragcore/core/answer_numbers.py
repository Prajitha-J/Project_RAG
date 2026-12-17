"""
answer_numbers.py -- every figure an answer states must be a figure its sources state.

WHY: the answer step restates figures from the evidence and can restate them wrongly (a count tool's total
reported as a different number, a percentage copied with a digit changed). A prompt instruction can't guarantee
exact copying, so the finished answer is checked deterministically and any figure its sources don't state goes to
one targeted revision with the source text in front of the model (ragcore_pipeline's numbers gate).

The rule: a figure in a sentence that cites sources must appear in one of THOSE sources; a figure in a sentence that
cites nothing must appear in a source the answer cites somewhere. Figures in the question, the conversation and the
computed counts/calculations are always allowed. "Sources" means what the answer step read -- passage text, tables,
titles -- never internal numbering such as citation indices or page locators. Only the WRITING of numbers and of
citation markers is parsed here; nothing about any document's content is encoded.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

# A number as written: optional thousands separators, optional decimal part; not part of a word or identifier.
# A number followed by another ".digits" group is part of a code or a section number ("24.30.66", "2.5.1"), not a
# figure: read as one, its first two parts once made an invented "24.3%" look supported (confirmed 2026-11-01).
_NUM_RE = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w]|[.,]\d)")
_DIGIT_RUN_RE = re.compile(r"\d+")
_PCT_AFTER = re.compile(r"\s*(?:%|per\s?cent\b|percent\b)", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]")  # the answer's own markers: [3], [3, 7], [3-5]
_LIST_MARKER_RE = re.compile(r"^(\s*)\d+[.)](?=\s)")                # an ordered-list marker at a line start
# a full stop followed by a digit is a decimal point, not a sentence end ("23.1%" was being split into "23" and "1")
_SENTENCE_RE = re.compile(r"(?:[^.!?]|[.!?](?=\d))*(?:[.!?](?!\d)|$)")


def normalize(token: str) -> str | None:
    """One canonical spelling per value, so formatting differences don't count as different figures."""
    try:
        d = Decimal(token.replace(",", "")).normalize()
    except InvalidOperation:
        return None
    return format(d.quantize(Decimal(1)) if d == d.to_integral_value() else d, "f")


def evidence_numbers(texts) -> set[str]:
    """Every figure the given texts state. Each digit group counts on its own too, so a date or range written with
    separators supports its parts."""
    found: set[str] = set()
    for text in texts:
        if not text:
            continue
        text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
        found.update(n for n in (normalize(m.group(1)) for m in _NUM_RE.finditer(text)) if n is not None)
        # a figure the source states as a percentage is also recorded as one ("23.46%"), so a percentage in an answer
        # is matched only by a source percentage, never by an amount that happens to share its digits
        found.update(normalize(m.group(1)) + "%" for m in _NUM_RE.finditer(text)
                     if _PCT_AFTER.match(text, m.end()) and normalize(m.group(1)) is not None)
        found.update(n for n in (normalize(r) for r in _DIGIT_RUN_RE.findall(text)) if n is not None)
    return found


def _cited(text: str) -> list[int]:
    return sorted({int(n) for c in _CITATION_RE.findall(text) for n in re.findall(r"\d+", c)})


def _without_names(text: str, names: list[str]) -> str:
    """The text with every given name (a document title or id the answer was given) blanked out: digits inside a
    name are part of what something is called, not a figure the answer states."""
    for name in names:
        if name in text:
            text = text.replace(name, " ")
    return text


def unsupported_numbers(answer: str, by_citation: dict[int, set[str]], always: set[str],
                        names: list[str] | None = None, labelled: dict[str, set[str]] | None = None) -> list[dict]:
    """Figures the answer states that its sources don't: [{"number", "sentence", "cited"}], one per (figure, sentence).
    `by_citation`: the figures each cited source states, by citation index. `always`: figures allowed anywhere.
    `names`: document titles and ids the answer was given, longest first; numbers inside them are not checked.
    `labelled`: figures that hold only for a label (a tally per year, per country, per group): such a figure is
    supported only in a sentence that names one of its labels."""
    labelled = labelled or {}
    names = sorted({n for n in (names or []) if n and any(ch.isdigit() for ch in n)}, key=len, reverse=True)
    answer = _without_names(answer or "", names)
    cited_anywhere = _cited(answer or "")
    pool = set().union(*(by_citation.get(i, set()) for i in cited_anywhere)) if cited_anywhere else set()
    out, seen = [], set()
    for line in (answer or "").splitlines():
        for s in _SENTENCE_RE.finditer(_LIST_MARKER_RE.sub(r"\1", line)):
            raw = s.group(0)
            if not raw.strip():
                continue
            cited = [i for i in _cited(raw) if i in by_citation]
            allowed = (set().union(*(by_citation[i] for i in cited)) if cited else pool) | always
            body = _CITATION_RE.sub(" ", raw)
            for m in _NUM_RE.finditer(body):
                n = normalize(m.group(1))
                if n is None or (n, raw) in seen:
                    continue
                if _PCT_AFTER.match(body, m.end()):
                    # a percentage: supported by a source percentage, or by a computed result (a calculation the
                    # answer showed and that checked out, a calculator result, a computed share) -- confirmed live
                    # 2026-11-01: an invented "23.1%" passed on a table amount of EUR 23.1 million
                    if n + "%" in allowed or n in always:
                        continue
                elif n in allowed:
                    continue
                if any(label.lower() in raw.lower() for label in labelled.get(n, ())):
                    continue
                seen.add((n, raw))
                out.append({"number": m.group(1), "sentence": body.strip(), "cited": cited})
    return out


def figures_near(text: str, values: set[str] | None = None, width: int = 90, limit: int = 8) -> list[str]:
    """Short windows around the figures a source states (only those equal to `values`, when given) -- the source
    text a revision needs to restore exact figures."""
    windows, last_end = [], -1
    for m in _NUM_RE.finditer(text or ""):
        if m.start() < last_end or (values is not None and normalize(m.group(1)) not in values):
            continue
        a, b = max(0, m.start() - width), min(len(text), m.end() + width)
        windows.append(re.sub(r"\s+", " ", text[a:b]).strip())
        last_end = b
        if len(windows) >= limit:
            break
    return windows


# A calculation written out in the answer: numbers joined by arithmetic operators (brackets allowed), "=", a result.
_OPERAND = r"[\[(]*\s*[-\u2212]?\d[\d,]*(?:\.\d+)?\s*[\])]*"
_EXPR_RE = re.compile(r"(" + _OPERAND + r"(?:\s*[-+\u2212\u00d7x*/\u00f7]\s*" + _OPERAND + r")+)\s*=\s*([-+\u2212]?\d[\d,]*(?:\.\d+)?)(\s*%)?")


# A result shown beside its calculation, in brackets: "447.8% (calculated as (a - b) / b x 100)", "447.8% ( (a - b) / b * 100 )".
_RESULT_FIRST_RE = re.compile(r"([-+\u2212]?\d[\d,]*(?:\.\d+)?)(\s*%)?\s*\(\s*(?:[A-Za-z][A-Za-z ,;:\-]*?)?\s*(" + _OPERAND + r"(?:\s*[-+\u2212\u00d7x*/\u00f7]\s*" + _OPERAND + r")+)\s*\)")

# The same shape without the "= result": numbers joined by operators, at least two operands.
_BARE_EXPR_RE = re.compile(r"(" + _OPERAND + r"(?:\s*[-+\u2212\u00d7x*/\u00f7]\s*" + _OPERAND + r")+)")

_CITATION_RE = re.compile(r"\[\d+(?:\s*[,;\u2013-]\s*\d+)*\]")


def _balanced(expr: str) -> str:
    """The expression without brackets that have no partner: one found inside a sentence's own parentheses ("(calculated as (a - b) / b)")
    takes the sentence's closing bracket along."""
    depth, keep = 0, []
    for ch in expr:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            if depth == 0:
                keep.append(None)
                continue
            depth -= 1
        keep.append(ch)
    out, need = [], depth
    for ch in reversed(keep):
        if ch is None:
            continue
        if ch in "([" and need:
            need -= 1
            continue
        out.append(ch)
    return "".join(reversed(out))


def _evaluate(expr: str) -> float | None:
    clean = (_balanced(expr).replace("\u00d7", "*").replace("x", "*").replace("\u00f7", "/").replace("\u2212", "-")
             .replace("[", "(").replace("]", ")").replace(",", ""))
    if not re.fullmatch(r"[\d.+\-*/() ]+", clean):
        return None
    try:
        return float(eval(clean, {"__builtins__": {}}, {}))   # digits, operators and brackets only (checked above)
    except Exception:
        return None


def fix_arithmetic(answer: str, supported: set[str]) -> tuple[str, list[dict], set[str]]:
    """Every calculation the answer writes out ("(a - b) / b x 100 = r%", or a result shown beside its calculation, "r% (calculated as
    (a - b) / b x 100)") recomputed: a wrong result is replaced by the right one, rounded to the decimals the answer used. Returns
    (answer, corrections, results) -- `results` are the normalized results whose inputs are all `supported` figures, so the figure
    check can accept them: a figure derived from source figures by a shown, checked calculation is supported. The model's own
    arithmetic is never trusted (confirmed live 2026-11-01: (400 - 324) / 324 stated as 24.3% instead of 23.46%; 2026-11-11:
    447.0% stated beside a calculation that gives 447.76%)."""
    fixes, results = [], set()

    def repl(original, start, end, expr, stated, pct, s_start, s_end):
        value = _evaluate(expr)
        if value is None:
            return original[start:end]
        stated_v = float(stated.replace(",", "").replace("\u2212", "-"))
        if pct and "100" not in expr:
            value *= 100      # "(new - old) / old = r%" leaves the x 100 implicit
        decimals = len(stated.split(".")[1]) if "." in stated else 0
        right = round(value, decimals)
        inputs = [normalize(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", expr)]
        shown = stated
        if abs(right - stated_v) > 0.5 * 10 ** -decimals + 1e-9:
            shown = f"{right:.{decimals}f}"
            fixes.append({"calculation": expr.strip(), "stated": stated, "correct": shown, "percent": bool(pct)})
        if all(i in supported or i == "100" for i in inputs if i):
            results.add(normalize(shown))
            if "100" in inputs:
                results.add("100")      # the x 100 of a percentage, in a calculation that checked out
        return original[start:s_start] + shown + original[s_end:end]

    # A citation marker ("[17]", "[4][17]") is not an arithmetic bracket: read as one it turns "26.8 [4] x 100 = 447.8" into
    # 4 x 100 and "corrects" a right result. The expressions are found in a copy with the markers blanked out, and only the
    # result is replaced in the original.
    text = answer or ""
    masked = _CITATION_RE.sub(lambda c: " " * len(c.group(0)), text)
    found = [(m.start(), m.end(), m.group(1), m.group(2), m.group(3) or "", m.start(2), m.end(2)) for m in _EXPR_RE.finditer(masked)]
    # A result shown BESIDE its calculation: only when the calculation multiplies or divides, so a range or a sum in brackets after a
    # number ("12 (2015-2019)", "pp. 5-7") is never read as arithmetic.
    for m in _RESULT_FIRST_RE.finditer(masked):
        if re.search(r"[*/\u00d7\u00f7]|\dx\d|\sx\s", m.group(3)) and not any(m.start() < e and m.end() > b for b, e, *_ in found):
            found.append((m.start(), m.end(), m.group(3), m.group(1), m.group(2) or "", m.start(1), m.end(1)))
    out, last = [], 0
    for start, end, expr, stated, pct, s_start, s_end in sorted(found):
        out.append(text[last:start])
        out.append(repl(text, start, end, expr, stated, pct, s_start, s_end))
        last = end
    out.append(text[last:])
    fixed = "".join(out)
    # The same wrong percentage stated elsewhere in the answer (the headline sentence repeats what the table's calculation gives) is the
    # same error: corrected too, wherever it is followed by a percent sign.
    for fx in fixes:
        if fx.get("percent"):
            fixed = re.sub(r"(?<![\d.])" + re.escape(fx["stated"]) + r"(?=\s*%)", fx["correct"], fixed)
    # A calculation shown WITHOUT "= result" ("... is 447.8% (calculated as (a - b) / b x 100)", "x, from (a - b) / b") still derives its
    # figure from source figures. The stated figure sits beside the expression, not after an equals sign, so the pass above never saw
    # it, the figure check flagged a correct result as unsupported, and the revision step then sometimes replaced the figure with the
    # formula (confirmed live 2026-11-11, FIN_02). Every such expression whose inputs are all supported figures makes its own value
    # -- to the decimals a reader might round it to -- a supported result. A stated figure that is NOT one of those values stays
    # unsupported: nothing here corrects or accepts a wrong figure, it only recognises a right one.
    masked = _CITATION_RE.sub(lambda c: " " * len(c.group(0)), fixed)
    done = [(m.start(), m.end()) for m in _EXPR_RE.finditer(masked)]
    for m in _BARE_EXPR_RE.finditer(masked):
        if any(m.start() < e and m.end() > b for b, e in done):
            continue
        inputs = [normalize(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", m.group(1))]
        if not inputs or not all(i in supported or i == "100" for i in inputs if i):
            continue
        value = _evaluate(_balanced(m.group(1)))
        if value is None:
            continue
        for v in ({value} if "100" in inputs else {value, value * 100}):
            for decimals in range(0, 4):
                results.add(normalize(f"{round(v, decimals):.{decimals}f}"))
        if "100" in inputs:
            results.add("100")
    return fixed, fixes, results
