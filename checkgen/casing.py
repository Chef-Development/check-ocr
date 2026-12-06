"""Case styles for hand-printed text, and the policy for writers who lack a letter in one case.

A NIST writer may have only one case of a letter (the either-case rule). For
each field the policy picks all capitals, lower case, or capitalised words,
among the styles whose letters the writer has. If none covers the text, the
caller picks another text (payees, memos, dates); for amounts, as a last
resort, the missing letters are taken from the other case and the check is
flagged mixed_case.
"""

STYLES = ("upper", "lower", "capitalized")
STYLE_WEIGHTS = {"upper": 0.45, "lower": 0.2, "capitalized": 0.35}


def _capitalize_word(w: str) -> str:
    if "/" in w:  # fractions such as xx/100 keep their small letters
        return w.lower()
    if len(w) > 1 and w.isupper():  # acronyms such as LLC stay capitals
        return w
    for i, ch in enumerate(w):
        if ch.isalpha():
            return w[:i] + ch.upper() + w[i + 1:].lower()
    return w


def apply(text: str, style: str) -> str:
    if style == "upper":
        return text.upper()
    if style == "lower":
        return text.lower()
    if style == "capitalized":
        return " ".join(_capitalize_word(w) for w in text.split(" "))
    raise ValueError(f"unknown case style {style!r}")


def letters(text: str) -> set:
    return {c for c in text if c.isalpha()}


def covered_styles(text: str, have: set) -> list:
    """Styles in which every letter of the text is among the writer's letters."""
    return [s for s in STYLES if letters(apply(text, s)) <= have]


def borrow(text: str, style: str, have: set):
    """Apply a style, swapping the case of letters the writer lacks. Returns (text, mixed)."""
    styled = apply(text, style)
    out = []
    for c in styled:
        if c.isalpha() and c not in have and c.swapcase() in have:
            out.append(c.swapcase())
        else:
            out.append(c)
    result = "".join(out)
    if not letters(result) <= have:
        raise ValueError("the writer lacks a letter in both cases")
    return result, result != styled


def missing(text: str, style: str, have: set) -> int:
    return len(letters(apply(text, style)) - have)
