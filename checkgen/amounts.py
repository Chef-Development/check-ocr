"""Check amounts: the true value, the figures and the words, and deliberate mismatches.

Usage:
    python -m checkgen.amounts --fixture node/test/fixtures/amounts.json [--count 1000]

Every form written here parses to the same cents under node/rules.js
(numericCents for figures, writtenCents for words). When the two amounts
differ, the words carry the true amount and the figures the altered one.
Text is produced in lower case; casing.py applies the writer's case style.

One phrasing is kept out of training: the cents fraction straight after the
dollars, with no "and" ("two hundred six 82/100"). Evaluation sets use it on
a share of their checks, which are marked unseen_format.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from checkgen.seeding import choice, rng, weighted

# (low, high] in cents, and the share of checks. The first band starts at $1.00.
# The brief's shares add up to 101%; they are used as weights, i.e. each divided by 1.01.
BANDS = [
    ((99, 5_000), 0.35),
    ((5_000, 10_000), 0.17),
    ((10_000, 50_000), 0.30),
    ((50_000, 100_000), 0.08),
    ((100_000, 250_000), 0.06),
    ((250_000, 500_000), 0.02),
    ((500_000, 5_000_000), 0.03),
]
BAND_NAMES = ["<=50", "50-100", "100-500", "500-1000", "1000-2500", "2500-5000", ">5000"]
MISMATCH_SHARE = 0.20
MISMATCH_KINDS = ("digit_changed", "digits_swapped", "factor_of_ten", "cents_differ")
# Brief 06, training only: half of the mismatches change one digit, the kind the first trained
# models most often copied from one amount into the other; the other kinds share the rest.
TRAINING_MISMATCH_WEIGHTS = {"digit_changed": 0.5, "digits_swapped": 1 / 6, "factor_of_ten": 1 / 6,
                             "cents_differ": 1 / 6}
EVALUATION_ONLY_PHRASING = "fraction without and"
FIXTURE_UNSEEN = 200   # samples of the evaluation-only phrasing added to the fixture

ONES = "zero one two three four five six seven eight nine".split()
TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

# Public seed for the committed fixture; the sealed seed is never used for committed output.
FIXTURE_SEED = "amount-fixture-public"


def band_of(cents: int) -> str:
    for ((lo, hi), _), name in zip(BANDS, BAND_NAMES):
        if lo < cents <= hi:
            return name
    raise ValueError(f"{cents} cents is outside every band")


def sample_cents(r) -> int:
    lo, hi = weighted(r, dict(BANDS))
    dollars_lo, dollars_hi = lo // 100 + 1, hi // 100
    if hi > 100_000:  # wide bands: log-uniform, as large checks thin out
        dollars = int(round(float(np.exp(r.uniform(np.log(dollars_lo), np.log(dollars_hi))))))
    else:
        dollars = int(r.integers(dollars_lo, dollars_hi + 1))
    roundness = r.random()
    if roundness < 0.25 and dollars >= 20:
        dollars = max(dollars_lo, dollars - dollars % (10 if dollars < 1000 else 50))
    whole = r.random() < 0.45 or (dollars >= 2000 and r.random() < 0.6)
    cents = 0 if whole else int(r.integers(1, 100))
    return min(max(dollars * 100 + cents, lo + 1), hi)


# ------------------------------------------------------------------ words

def _under_100(n: int, hyphen: bool) -> str:
    if n < 10:
        return ONES[n]
    if n < 20:
        return TEENS[n - 10]
    tens, ones = divmod(n, 10)
    return TENS[tens] + ("" if not ones else ("-" if hyphen else " ") + ONES[ones])


def _under_1000(n: int, hyphen: bool, and_after_hundred: bool) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{ONES[hundreds]} hundred")
        if rest and and_after_hundred:
            parts.append("and")
    if rest or not hundreds:
        parts.append(_under_100(rest, hyphen))
    return " ".join(parts)


def number_words(n: int, hyphen=True, hundreds_style=False, and_after_hundred=False) -> str:
    """Whole dollars in words. hundreds_style writes 1,250 as 'twelve hundred fifty'."""
    if n == 0:
        return "zero"
    if hundreds_style and 1100 <= n <= 9999 and (n // 100) % 10:
        rest = n % 100
        head = f"{_under_100(n // 100, hyphen)} hundred"
        if not rest:
            return head
        return f"{head} {'and ' if and_after_hundred else ''}{_under_100(rest, hyphen)}"
    thousands, rest = divmod(n, 1000)
    parts = []
    if thousands:
        parts.append(f"{_under_1000(thousands, hyphen, False)} thousand")
    if rest:
        parts.append(_under_1000(rest, hyphen, and_after_hundred))
    return " ".join(parts)


def _head(dollars: int, r) -> str:
    return number_words(dollars, hyphen=r.random() < 0.6, hundreds_style=r.random() < 0.5,
                        and_after_hundred=r.random() < 0.15)


def unseen_words_form(cents: int, r) -> str:
    """The evaluation-only phrasing: the cents fraction follows the dollars with no "and"."""
    dollars, c = divmod(cents, 100)
    cents_text = f"{c:02d}" if c else weighted(r, {"00": 0.6, "no": 0.2, "xx": 0.2})
    text = f"{_head(dollars, r)} {cents_text}/100"
    return text + " dollars" if r.random() < 0.12 else text


def words_form(cents: int, r) -> str:
    """One way a person writes the amount in words, in lower case."""
    dollars, c = divmod(cents, 100)
    head = _head(dollars, r)
    dollars_word = r.random() < 0.12
    if c == 0:
        tail = weighted(r, {"and 00/100": 0.40, "and no/100": 0.22, "and xx/100": 0.18,
                            "only": 0.10, "": 0.10})
    else:
        tail = weighted(r, {f"and {c:02d}/100": 0.80, f"and {c}/100": 0.08,
                            f"and {c:02d} cents": 0.06, f"and {_under_100(c, True)} cents": 0.06})
    if dollars_word:
        if tail.startswith("and") and r.random() < 0.5:
            text = f"{head} dollars {tail}"
        else:
            text = f"{head} {tail} dollars" if tail else f"{head} dollars"
    else:
        text = f"{head} {tail}" if tail else head
    if c and r.random() < 0.04:
        text += " only"
    return " ".join(text.split())


# ------------------------------------------------------------------ figures

def _group(dollars: int, commas: bool) -> str:
    return f"{dollars:,}" if commas else str(dollars)


# Layouts of the figures, by name, with their shares. The order is part of the draw: keep it.
FIGURE_LAYOUTS = {
    "whole": {"point": 0.55, "bare": 0.12, "dash": 0.06, "fraction": 0.15, "xx": 0.07, "no": 0.05},
    "cents": {"point": 0.85, "fraction": 0.15},
}
# Brief 06, training only: more of the layouts the first trained models misread
# (fractions over 100 after a space, "no/100" and "xx/100", and the trailing dash).
TRAINING_FIGURE_LAYOUTS = {
    "whole": {"point": 0.30, "bare": 0.10, "dash": 0.14, "fraction": 0.18, "xx": 0.14, "no": 0.14},
    "cents": {"point": 0.65, "fraction": 0.35},
}


def _layout_text(layout: str, whole: str, c: int) -> str:
    cents = f"{c:02d}"
    return {"point": f"{whole}.{cents}", "bare": whole, "dash": f"{whole}.-", "fraction": f"{whole} {cents}/100",
            "xx": f"{whole} xx/100", "no": f"{whole} no/100"}[layout]


def figures_form(cents: int, r, dollar_sign=False, layouts=None) -> str:
    """The amount in figures as written in the box, in lower case.

    layouts replaces FIGURE_LAYOUTS' shares; the draws are the same either way.
    """
    layouts = FIGURE_LAYOUTS if layouts is None else layouts
    dollars, c = divmod(cents, 100)
    whole = _group(dollars, dollars >= 1000 and r.random() < 0.6)
    layout = weighted(r, layouts["whole"] if c == 0 else layouts["cents"])
    return ("$" if dollar_sign else "") + _layout_text(layout, whole, c)


# ------------------------------------------------------------------ mismatches

def _digits(cents: int) -> str:
    return f"{cents // 100}{cents % 100:02d}"


def _from_digits(d: str) -> int:
    return int(d)


def mismatch_cents(cents: int, kind: str, r):
    """The figures' cents for a mismatch of this kind, or None if the kind cannot apply."""
    d = _digits(cents)
    if kind == "digit_changed":
        i = int(r.integers(len(d)))
        options = [x for x in "0123456789" if x != d[i] and not (i == 0 and x == "0")]
        if not options:
            return None
        out = _from_digits(d[:i] + choice(r, options) + d[i + 1:])
    elif kind == "digits_swapped":
        pairs = [i for i in range(len(d) - 1) if d[i] != d[i + 1] and not (i == 0 and d[1] == "0")]
        if not pairs:
            return None
        i = choice(r, pairs)
        out = _from_digits(d[:i] + d[i + 1] + d[i] + d[i + 2:])
    elif kind == "factor_of_ten":
        up = r.random() < 0.6 or cents % 10 or cents < 1000
        out = cents * 10 if up else cents // 10
    elif kind == "cents_differ":
        options = [x for x in range(100) if x != cents % 100]
        out = cents - cents % 100 + choice(r, options)
    else:
        raise ValueError(f"unknown mismatch kind {kind!r}")
    return out if out != cents and out >= 1 else None


@dataclass
class Amount:
    cents: int              # the true amount; follows the words
    figure_cents: int       # what the figures say
    mismatch: object        # None or one of MISMATCH_KINDS


def sample_amount(r, mismatch_share=MISMATCH_SHARE, kind=None, weights=None) -> Amount:
    """A true amount and its figures. With kind, the figures always differ in that way.

    weights ({kind: weight}) picks the kind of a mismatch; without them the kinds are shuffled
    and the first that applies is used, as every set did before brief 06.
    """
    cents = sample_cents(r)
    if kind is not None:
        for _ in range(100):
            fig = mismatch_cents(cents, kind, r)
            if fig is not None:
                return Amount(cents, fig, kind)
            cents = sample_cents(r)
        raise AssertionError(f"no amount admitted {kind}")
    if r.random() >= mismatch_share:
        return Amount(cents, cents, None)
    kinds = list(MISMATCH_KINDS)
    if weights is not None:
        first = weighted(r, weights)
        kinds = [first] + [k for k in kinds if k != first]
    else:
        r.shuffle(kinds)
    for kind in kinds:
        fig = mismatch_cents(cents, kind, r)
        if fig is not None:
            return Amount(cents, fig, kind)
    raise AssertionError("every amount admits a cents change")


# ------------------------------------------------------------------ fixture

def fixture(count: int, unseen: int = FIXTURE_UNSEEN, seed=FIXTURE_SEED):
    """count samples of the training phrasings, then unseen samples of the evaluation-only one."""
    from checkgen.casing import STYLES, apply
    out = []
    for i in range(count + unseen):
        held_out = i >= count
        r = rng(seed, "amount-unseen" if held_out else "amount", i)
        a = sample_amount(r)
        style = choice(r, STYLES)
        figures = figures_form(a.figure_cents, r)
        words = (unseen_words_form if held_out else words_form)(a.cents, r)
        out.append({
            "figures": apply(figures, style),
            "words": apply(words, style),
            "cents": a.cents,
            "figures_cents": a.figure_cents,
            "mismatch": a.mismatch,
            "unseen_format": EVALUATION_ONLY_PHRASING if held_out else None,
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the amount fixture for node/test/amounts.test.js")
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--count", type=int, default=1000)
    args = ap.parse_args(argv)
    args.fixture.parent.mkdir(parents=True, exist_ok=True)
    samples = fixture(args.count)
    rows = [json.dumps(s, ensure_ascii=False) for s in samples]
    args.fixture.write_text("[\n" + ",\n".join(rows) + "\n]\n")
    print(f"wrote {len(samples)} samples to {args.fixture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
