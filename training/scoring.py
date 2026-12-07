"""Scoring model output against check labels, as brief 05 defines it.

- routing, account and check number: the exact digits;
- amount: the parsed cents equal amount_cents, read from the words first and from the figures if
  the output has no words (null or no such key);
- date: the parsed date equals date_iso;
- payee and the other text fields: equal after folding case and collapsing spaces, and strictly;
- a null label is correct only when the output is null;
- the primary measure: routing, account and amount all correct.

Output that does not parse as a JSON object is invalid, and every field of it is wrong.
"""

import json

from training.rules import iso_date, numeric_cents, written_cents

MISSING = object()  # a field the output does not give (or the output is invalid)
DIGIT_FIELDS = ("routing_number", "account_number", "check_number")
TEXT_FIELDS = ("payee", "payer_name", "payer_address", "bank_name", "memo")
MEASURES = (
    "primary", "routing_number", "account_number", "check_number", "amount",
    "amount_numeric", "amount_numeric_strict", "amount_written", "amount_written_strict",
    "date", "date_strict", "payee", "payee_strict", "payer_name", "payer_name_strict",
    "payer_address", "payer_address_strict", "bank_name", "bank_name_strict",
    "memo", "memo_strict", "signature_present",
)


def parse(text):
    """The output as a dict, or None if it is not exactly one JSON object."""
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def unfence(text):
    """The text inside one Markdown code fence (```json ... ```), else the text unchanged.

    For information only: the brief counts fenced output as invalid, and the scores keep that rule.
    """
    t = text.strip()
    if t.startswith("```") and t.endswith("```") and t.count("```") == 2:
        t = t[3:-3]
        first, _, rest = t.partition("\n")
        return (rest if first.strip().isalpha() or not first.strip() else t).strip()
    return text


def get(out, key):
    return MISSING if out is None else out.get(key, MISSING)


def fold(s):
    return " ".join(s.split()).lower()


def _null_rule(expected, v):
    """None when the label is present; otherwise whether the output is null as it should be."""
    return None if expected is not None else v is None


def exact(expected, v):
    rule = _null_rule(expected, v)
    return rule if rule is not None else isinstance(v, str) and v == expected


def folded(expected, v):
    rule = _null_rule(expected, v)
    return rule if rule is not None else isinstance(v, str) and fold(v) == fold(expected)


def same_cents(expected, v, parser):
    rule = _null_rule(expected, v)
    if rule is not None:
        return rule
    want = parser(expected)
    if want is None:  # a label the rules cannot read: fall back to the text
        return isinstance(v, str) and v == expected
    return isinstance(v, str) and parser(v) == want


def predicted_cents(figures, words):
    """The amount the output gives: its words if it has them, else its figures."""
    if words is not None and words is not MISSING:
        return written_cents(words) if isinstance(words, str) else None
    return numeric_cents(figures) if isinstance(figures, str) else None


def amount_correct(label, figures, words):
    if label["amount_cents"] is None:
        return figures is None and words is None
    cents = predicted_cents(figures, words)
    return cents is not None and cents == label["amount_cents"]


def date_correct(label, v, today=None):
    rule = _null_rule(label["date"], v)
    if rule is not None:
        return rule
    return isinstance(v, str) and iso_date(v, today) == label["date_iso"]


def score_full(label, out, today=None):
    """Every measure for one check read with the full prompt (out: the parsed output or None)."""
    r = {k: exact(label[k], get(out, k)) for k in DIGIT_FIELDS}
    fig, words = get(out, "amount_numeric"), get(out, "amount_written")
    r["amount"] = amount_correct(label, fig, words)
    r["amount_numeric"] = same_cents(label["amount_numeric"], fig, numeric_cents)
    r["amount_numeric_strict"] = exact(label["amount_numeric"], fig)
    r["amount_written"] = same_cents(label["amount_written"], words, written_cents)
    r["amount_written_strict"] = exact(label["amount_written"], words)
    r["date"] = date_correct(label, get(out, "date"), today)
    r["date_strict"] = exact(label["date"], get(out, "date"))
    for k in TEXT_FIELDS:
        r[k] = folded(label[k], get(out, k))
        r[f"{k}_strict"] = exact(label[k], get(out, k))
    sig = get(out, "signature_present")
    r["signature_present"] = isinstance(sig, bool) and sig == label["signature_present"]
    r["primary"] = r["routing_number"] and r["account_number"] and r["amount"]
    r["invalid"] = out is None
    return r


def score_split(label, out_figures, out_words, full_scores):
    """The amount measures when the two amounts come from the figures-only and words-only prompts.

    The primary measure takes routing and account from the full prompt's reading of the same check.
    """
    fig, words = get(out_figures, "amount_numeric"), get(out_words, "amount_written")
    r = {
        "amount": amount_correct(label, fig, words),
        "amount_numeric": same_cents(label["amount_numeric"], fig, numeric_cents),
        "amount_numeric_strict": exact(label["amount_numeric"], fig),
        "amount_written": same_cents(label["amount_written"], words, written_cents),
        "amount_written_strict": exact(label["amount_written"], words),
        "invalid_figures": out_figures is None,
        "invalid_words": out_words is None,
    }
    r["primary"] = full_scores["routing_number"] and full_scores["account_number"] and r["amount"]
    return r


PROBE_OUTCOMES = (
    "as_written", "figures_copied_from_words", "words_copied_from_figures",
    "agree_on_other", "disagree_misread", "unreadable",
)


def probe_outcome(label, figures, words):
    """How a mismatched check's two amounts came back.

    as_written: both as on the check, so they disagree. figures_copied_from_words and
    words_copied_from_figures: both carry the one amount. agree_on_other: they agree on a third
    value. disagree_misread: they disagree, but not as written. unreadable: either does not parse.
    """
    lf, lw = numeric_cents(label["amount_numeric"]), written_cents(label["amount_written"])
    pf = numeric_cents(figures) if isinstance(figures, str) else None
    pw = written_cents(words) if isinstance(words, str) else None
    if pf is None or pw is None:
        return "unreadable"
    if pf == lf and pw == lw:
        return "as_written"
    if pf == pw == lw:
        return "figures_copied_from_words"
    if pf == pw == lf:
        return "words_copied_from_figures"
    return "agree_on_other" if pf == pw else "disagree_misread"


def tally(scores, keys):
    """{key: [correct, total]} over a list of score dicts."""
    out = {}
    for k in keys:
        vals = [s[k] for s in scores if k in s]
        out[k] = [sum(bool(v) for v in vals), len(vals)]
    return out
