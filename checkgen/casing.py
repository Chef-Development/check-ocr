"""Case styles for hand-printed text.

A NIST writer may lack a letter in one case (the either-case rule, and letters
whose shape disagrees with their label are set aside by shapes.vet). For each
field the policy picks all capitals, lower case, or capitalised words, among
the styles whose letters the writer has; texts are redrawn or rephrased first.
When no style covers the text, the style missing the fewest letters is used and
those letters are borrowed from a donor in that same case. Words never mix
cases: each word is all capitals, all small, or capitalised.
"""

STYLES = ("upper", "lower", "capitalized")
STYLE_WEIGHTS = {"upper": 0.45, "lower": 0.2, "capitalized": 0.35}


def _capitalize_word(w: str) -> str:
    if "/" in w:  # fractions such as xx/100 keep their small letters
        return w.lower()
    if len(w) > 1 and w.isupper():  # acronyms such as LLC stay capitals
        return w
    if w[:1].isdigit():  # ordinals such as 5th stay small
        return w.lower()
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


def missing(text: str, style: str, have: set) -> int:
    return len(letters(apply(text, style)) - have)


def fewest_missing(text: str, have: set) -> str:
    """The style needing the fewest borrowed letters; ties go to the more common style."""
    return min(STYLES, key=lambda s: (missing(text, s, have), -STYLE_WEIGHTS[s]))


def word_case_ok(word: str) -> bool:
    """A word is all capitals, all small, or (starting with a letter) one capital then small letters."""
    cased = [c for c in word if c.isalpha()]
    if not cased or all(c.isupper() for c in cased) or all(c.islower() for c in cased):
        return True
    return word[0].isalpha() and cased[0].isupper() and all(c.islower() for c in cased[1:])
