"""What one check says: printed details, handwritten fields, true values and case styles.

Hand-printed fields follow the case policy in casing.py against the letters
the unit's NIST writer actually has; letters still missing are borrowed from a
donor when the check is drawn. Names, memos and years come only from the given
half ("training" or "evaluation"). Rules carries what differs between sets:
the mismatch share or a forced mismatch kind, and whether the check is written
in a format training never sees.
"""

import datetime as dt
from dataclasses import dataclass, field

from checkgen import amounts, casing, dates, micr
from checkgen import wordlists as wl
from checkgen.seeding import choice, weighted

PAYEE_BUSINESS_SHARE = 0.6
MEMO_SHARE = 0.5
UNSIGNED_SHARE = 0.03
MISSING_SHARE = {"date": 0.02, "payee": 0.02, "amount_written": 0.02}
MEMO_SOURCES = {"cvl": 0.5, "cvl_digits": 0.15, "nist": 0.35}
MAX_TRIES = 200
UNSEEN_FIELDS = {"date": 2 / 3, "amount_written": 1 / 3}   # one held-out format each, per format


@dataclass(frozen=True)
class Rules:
    mismatch_share: float = amounts.MISMATCH_SHARE
    mismatch_kind: object = None    # forces this kind of mismatch on every check (probes)
    unseen: bool = False            # write one field in an evaluation-only format
    # Brief 06, training only; the defaults draw exactly as before.
    mismatch_weights: object = None  # {kind: weight} for the kind of a mismatch
    figure_layouts: object = None    # shares of the figures' layouts
    coined_payee_share: float = 0.0  # share of payees built from random syllables


@dataclass
class Content:
    amount: amounts.Amount
    amount_numeric: str
    amount_written: object      # str, or None when absent
    date: object                # datetime.date or None
    date_text: object
    payee: object
    memo: object
    memo_source: object         # cvl | cvl_digits | nist | None
    signed: bool
    payer_name: object = None
    payer_address: object = None   # list of lines
    bank_name: object = None
    bank_city: object = None
    routing: object = None
    account: object = None
    check_number: object = None
    fraction: object = None
    cases: dict = field(default_factory=dict)   # field -> case style, for fields with letters
    unseen_format: object = None                # name of the evaluation-only format used, if any


def _pick_style(r, styles):
    return weighted(r, {s: casing.STYLE_WEIGHTS[s] for s in styles})


def cased(r, have, make_text, tries=MAX_TRIES):
    """(styled text, style or None) for the first of up to `tries` texts a style covers.

    When none is covered, the first text is written in the style missing the
    fewest letters; the drawing borrows those letters from a donor, in that case.
    """
    first = None
    for _ in range(tries):
        text = make_text()
        if not casing.letters(text):
            return text, None
        styles = casing.covered_styles(text, have)
        if styles:
            style = _pick_style(r, styles)
            return casing.apply(text, style), style
        first = first or text
    style = casing.fewest_missing(first, have)
    return casing.apply(first, style), style


def amount_words(r, have, cents, tries=12, unseen=False):
    """(text, style): other phrasings are tried before letters are borrowed."""
    form = amounts.unseen_words_form if unseen else amounts.words_form
    return cased(r, have, lambda: form(cents, r), tries)


# ------------------------------------------------------------------ names

def person(r, half) -> str:
    first, last = choice(r, wl.part("first_names", half)), choice(r, wl.part("last_names", half))
    form = weighted(r, {"plain": 0.72, "initial": 0.13, "comma": 0.04, "dr": 0.05, "jr": 0.06})
    if form == "initial":
        return f"{first} {choice(r, wl.part('first_names', half))[0]}. {last}"
    if form == "comma":
        return f"{last}, {first}"
    if form == "dr":
        return f"Dr. {first} {last}"
    if form == "jr":
        return f"{first} {last} Jr."
    return f"{first} {last}"


def business(r, half) -> str:
    word = choice(r, wl.part("business_words", half))
    kind = choice(r, wl.part("business_kinds", half))
    last = choice(r, wl.part("last_names", half))
    form = weighted(r, {"word_kind": 0.3, "word_kind_suffix": 0.25, "last_kind": 0.2,
                        "last_and_last": 0.08, "city_of": 0.07, "town_kind": 0.1})
    if form == "word_kind_suffix":
        return f"{word} {kind} {choice(r, wl.BUSINESS_SUFFIXES)}"
    if form == "last_kind":
        return f"{last} {kind}"
    if form == "last_and_last":
        return f"{last} and {choice(r, wl.part('last_names', half))}"
    if form == "city_of":
        return f"City of {choice(r, wl.part('towns', half))}"
    if form == "town_kind":
        return f"{choice(r, wl.part('towns', half))} {kind}"
    return f"{word} {kind}"


def payee(r, half) -> str:
    return business(r, half) if r.random() < PAYEE_BUSINESS_SHARE else person(r, half)


# Pronounceable syllables for coined payees: an optional onset, a vowel and an optional coda.
# Mostly single consonants and vowels, so the words read like names rather than tongue-twisters.
ONSETS = {"single": 0.8, "cluster": 0.2}
SINGLE_ONSETS = "b c d f g h j k l m n p r s t v w y z".split()
CLUSTER_ONSETS = "bl br ch cl cr dr fl fr gl gr pl pr sh st tr th".split()
VOWELS = {"single": 0.85, "pair": 0.15}
SINGLE_VOWELS = "a e i o u".split()
VOWEL_PAIRS = "ai au ea ee ia io oa oo ou".split()
CODA_SHARE = 0.35
CODAS = "b d g k l m n p r s t x nd nt rk rn rt st ck".split()
COINED_WORDS = {1: 0.25, 2: 0.6, 3: 0.15}
COINED_SYLLABLES = {1: 0.15, 2: 0.6, 3: 0.25}


def coined_word(r) -> str:
    """A word of random syllables that reads aloud but is (almost always) not a real word."""
    parts = []
    for i in range(weighted(r, COINED_SYLLABLES)):
        if i == 0 and r.random() < 0.2:
            onset = ""
        else:
            onset = choice(r, SINGLE_ONSETS if weighted(r, ONSETS) == "single" else CLUSTER_ONSETS)
        vowel = choice(r, SINGLE_VOWELS if weighted(r, VOWELS) == "single" else VOWEL_PAIRS)
        coda = choice(r, CODAS) if r.random() < CODA_SHARE else ""
        parts.append(onset + vowel + coda)
    return "".join(parts).capitalize()


def coined_payee(r) -> str:
    """A payee built only from random syllables, so it can be copied but not recalled."""
    return " ".join(coined_word(r) for _ in range(weighted(r, COINED_WORDS)))


def address(r, half) -> list:
    street = f"{int(r.integers(1, 9999))} {choice(r, wl.part('streets', half))} {choice(r, wl.STREET_TYPES)}"
    if r.random() < 0.15:
        street += f" Apt {int(r.integers(1, 40))}{choice(r, ['', '', 'A', 'B'])}"
    town = f"{choice(r, wl.part('towns', half))}, {choice(r, wl.part('states', half))} {int(r.integers(10000, 99999))}"
    return [street, town]


def bank(r, half):
    for _ in range(MAX_TRIES):
        coined = choice(r, wl.part("bank_first", half)) + choice(r, wl.part("bank_second", half))
        kind = choice(r, wl.BANK_KINDS)
        form = weighted(r, {"name_kind": 0.7, "bank_of": 0.15, "the": 0.15})
        name = {"name_kind": f"{coined} {kind}", "bank_of": f"Bank of {coined}",
                "the": f"The {coined} {kind}"}[form]
        if not wl.is_real_bank(name):
            city = f"{choice(r, wl.part('towns', half))}, {choice(r, wl.part('states', half))}"
            return name, city
    raise ValueError("could not coin a bank name that is not a real bank")


def nist_memo(r, half) -> str:
    text = choice(r, wl.part("memos", half))
    return text.replace("#", str(int(r.integers(100, 999999))))


def memo(r, half, hand):
    """(text, source). CVL memos use the paired CVL writer's own words or digit strings."""
    source = weighted(r, MEMO_SOURCES)
    if source == "cvl":
        options = [m for m in wl.part("cvl_memos", half) if set(m.split(" ")) <= hand.vocabulary]
        if options:
            return choice(r, options), "cvl"
    if source == "cvl_digits" and hand.strings:
        return choice(r, hand.strings), "cvl_digits"
    return None, "nist"


# ------------------------------------------------------------------ the check

def sample(r, half: str, hand, business_check: bool, plain: bool, rules: Rules = Rules()) -> Content:
    have = hand.letters
    amt = amounts.sample_amount(r, rules.mismatch_share, rules.mismatch_kind, rules.mismatch_weights)
    missing = {k: r.random() < p for k, p in MISSING_SHARE.items()}
    if rules.mismatch_kind is not None:
        missing["amount_written"] = False   # a forced mismatch needs both amounts
    if missing["amount_written"]:
        amt = amounts.Amount(amt.cents, amt.cents, None)
    unseen = None
    if rules.unseen:
        options = {k: w for k, w in UNSEEN_FIELDS.items() if not missing[k]}
        unseen = weighted(r, options) if options else None

    cases = {}
    figures, style = cased(r, have, lambda: amounts.figures_form(amt.figure_cents, r, dollar_sign=plain,
                                                                 layouts=rules.figure_layouts))
    if style:
        cases["amount_numeric"] = style
    words = None
    if not missing["amount_written"]:
        words, style = amount_words(r, have, amt.cents, unseen=unseen == "amount_written")
        cases["amount_written"] = style

    date = date_text = None
    unseen_format = amounts.EVALUATION_ONLY_PHRASING if unseen == "amount_written" else None
    if not missing["date"]:
        date = dates.sample_date(r, half)
        fmt = dates.sample_format(r, unseen=unseen == "date")
        if unseen == "date":
            unseen_format = fmt
        date_text, style = cased(r, have, lambda: dates.format_date(
            date, fmt if unseen == "date" else dates.sample_format(r)))
        if style:
            cases["date"] = style

    payee_text = None
    if not missing["payee"]:
        # Decided once, before any redraw for the writer's letters, so the share holds. No draw at all
        # when the share is zero, so the evaluation sets draw exactly as before.
        coined = rules.coined_payee_share > 0 and r.random() < rules.coined_payee_share
        payee_text, cases["payee"] = cased(r, have, (lambda: coined_payee(r)) if coined else (lambda: payee(r, half)))

    memo_text, memo_source = None, None
    if r.random() < MEMO_SHARE:
        memo_text, memo_source = memo(r, half, hand)
        if memo_source == "nist":
            memo_text, style = cased(r, have, lambda: nist_memo(r, half))
            if style:
                cases["memo"] = style

    c = Content(amt, figures, words, date, date_text, payee_text, memo_text, memo_source,
                signed=r.random() >= UNSIGNED_SHARE, cases=cases, unseen_format=unseen_format)
    if plain:
        return c
    c.payer_name = business(r, half) if business_check else person(r, half)
    c.payer_address = address(r, half)
    c.bank_name, c.bank_city = bank(r, half)
    c.routing = micr.sample_routing(r)
    c.account = micr.sample_account(r)
    c.check_number = micr.sample_check_number(r, business_check)
    c.fraction = f"{int(r.integers(1, 99))}-{int(r.integers(1, 9999))}/{c.routing[:4]}"
    return c


def iso(d) -> object:
    return d.isoformat() if isinstance(d, dt.date) else None
