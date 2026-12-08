"""Python port of numericCents, writtenCents and isoDate from node/rules.js.

Kept line for line with the JavaScript so both languages read amounts and dates the same way;
tests/test_training_rules.py holds both to the Node fixtures. Where Python's regular expressions
differ from JavaScript's, the patterns spell out the JavaScript meaning: `[0-9]` for `\\d` (ASCII
only in JavaScript), `\\Z` for `$` (Python's `$` also matches before a final newline), and JB for
`\\b` (an ASCII word boundary in JavaScript).
"""

import datetime as _dt
import re

_numbered = lambda words, first, step=1: {w: first + i * step for i, w in enumerate(words.split(" "))}  # noqa: E731
ONES = _numbered("one two three four five six seven eight nine", 1)
TEENS = _numbered("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen", 10)
TENS = _numbered("twenty thirty forty fifty sixty seventy eighty ninety", 20, 10)
SCALES = {"thousand": 1_000, "million": 1_000_000}
FILLER = {"dollars", "dollar", "only", "exactly", "even"}
_MONTH_NAMES = "january february march april may june july august september october november december".split(" ")
MONTHS = {**{n: i + 1 for i, n in enumerate(_MONTH_NAMES)}, **{n[:3]: i + 1 for i, n in enumerate(_MONTH_NAMES)}, "sept": 9}

# JavaScript's \b: a boundary between an ASCII word character and anything else.
_W = "[A-Za-z0-9_]"
JB = f"(?:(?<={_W})(?!{_W})|(?<!{_W})(?={_W}))"
# JavaScript's String.prototype.trim also removes U+FEFF, which str.strip keeps.
_JS_SPACE = "﻿"

WHOLE = r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
DECIMAL = re.compile(rf"^{WHOLE}?(?:\.([0-9]{{2}}))?\Z")
OVER_100 = re.compile(rf"^{WHOLE}\s+([0-9]{{1,2}}|xx|no)\s*/\s*100\Z", re.I)
FRACTION = re.compile(r"([0-9]{1,2}|xx|no|zero)\s*/\s*100")
SPELLED_CENTS = re.compile(rf"^(.*){JB}and\s+([0-9]{{1,2}}|[a-z][a-z -]*?)\s+cents?{JB}(.*)\Z", re.S)


def _trim(s):
    return s.strip().strip(_JS_SPACE).strip()


def _tokenize(s):
    return [t for t in re.split(r"[^a-z0-9]+", s) if t]


def _js_number(s):
    """Number(s) for the strings these functions pass it: digits, or text that gives NaN (None)."""
    return int(s) if s is not None and re.fullmatch(r"[0-9]+", s) else None


def numeric_cents(value):
    if not isinstance(value, str):
        return None
    t = re.sub(r"^[$*\s]+|[*\s]+\Z", "", _trim(value))
    t = re.sub(r"\.?[-–—]+\Z", "", t, count=1)
    whole = lambda s: int(s.replace(",", ""))  # noqa: E731
    over = OVER_100.match(t)
    if over:
        return whole(over[1]) * 100 + (_js_number(over[2]) or 0)
    m = DECIMAL.match(t)
    if not m or (m[1] is None and m[2] is None):
        return None
    return whole(m[1] if m[1] is not None else "0") * 100 + int(m[2] if m[2] is not None else 0)


def _words_to_number(tokens):
    """Accepts only well-formed number phrases, so a misread never turns into a plausible amount."""
    if len(tokens) == 1 and tokens[0] == "zero":
        return 0
    total = group = 0
    hundred = False
    ceiling = float("inf")
    last = "start"
    for w in tokens:
        open_ = last in ("start", "hundred", "scale", "and")
        if w == "and":
            if last not in ("hundred", "scale"):
                return None
            last = "and"
        elif w in ONES:
            if not open_ and last != "tens":
                return None
            group += ONES[w]
            last = "ones"
        elif w in TEENS or w in TENS:
            if not open_:
                return None
            group += TEENS.get(w, TENS.get(w))
            last = "tens" if w in TENS else "teen"
        elif w == "hundred":
            if hundred or last == "and" or group < 1 or group > 99:
                return None
            group *= 100
            hundred = True
            last = "hundred"
        elif w in SCALES:
            scale = SCALES[w]
            if last == "and" or group < 1 or scale >= ceiling:
                return None
            total += group * scale
            group = 0
            hundred = False
            ceiling = scale
            last = "scale"
        else:
            return None
    return None if last in ("start", "and") else total + group


def written_cents(value):
    if not isinstance(value, str):
        return None
    t = re.sub(rf"([0-9]),(?=[0-9]{{3}}{JB})", r"\1", value.lower())
    head, tail, cents = t, "", None
    fraction = FRACTION.search(t)
    spelled = None if fraction else SPELLED_CENTS.match(t)
    if fraction:
        head = t[: fraction.start()]
        tail = t[fraction.end():]
        cents = _js_number(fraction[1]) or 0
    elif spelled:
        head, tail = spelled[1], spelled[3]
        cents = int(spelled[2]) if re.match(r"[0-9]", spelled[2]) else _words_to_number(_tokenize(spelled[2]))
        if cents is None or cents > 99:
            return None
    if "/" in head or not all(w in FILLER for w in _tokenize(tail)):
        return None

    tokens = _tokenize(head)
    while tokens and (tokens[-1] in FILLER or tokens[-1] == "and"):
        tokens.pop()
    if not tokens:
        dollars = None if cents is None else 0
    elif len(tokens) == 1 and re.fullmatch(r"[0-9]+", tokens[0]):
        dollars = int(tokens[0])
    else:
        dollars = _words_to_number(tokens)
    return None if dollars is None else dollars * 100 + (cents or 0)


def iso_date(value, today=None):
    if not isinstance(value, str):
        return None
    today = today or _dt.datetime.now(_dt.timezone.utc).date()
    t = _trim(value).lower()
    if x := re.match(r"^([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})\Z", t):
        y, m, d = x[1], x[2], x[3]
    elif x := re.match(r"^([0-9]{1,2})[/.-]([0-9]{1,2})[/.-]([0-9]{2}|[0-9]{4})\Z", t):
        m, d, y = x[1], x[2], x[3]
    elif x := re.match(r"^([a-z]+)\.?\s+([0-9]{1,2})(?:st|nd|rd|th)?,?\s+([0-9]{2}|[0-9]{4})\Z", t):
        m, d, y = MONTHS.get(x[1]), x[2], x[3]
    elif x := re.match(r"^([0-9]{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?,?\s+([0-9]{2}|[0-9]{4})\Z", t):
        d, m, y = x[1], MONTHS.get(x[2]), x[3]
    else:
        return None

    latest = today.year + 1
    year = int(y)
    if len(y) == 2:
        year += 1900 if 2000 + year > latest else 2000
    m, d = (int(m) if m is not None else None), int(d)
    if not m or year < 1900 or year > latest:
        return None
    try:
        return _dt.date(year, m, d).isoformat()
    except ValueError:
        return None


def routing_valid(routing):
    """Port of routingValid: nine digits, an assigned Federal Reserve prefix, and the ABA check digit."""
    if not isinstance(routing, str) or not re.fullmatch(r"[0-9]{9}", routing) or routing == "000000000":
        return False
    prefix = int(routing[:2])
    assigned = prefix <= 12 or 21 <= prefix <= 32 or 61 <= prefix <= 72 or prefix == 80
    d = [int(c) for c in routing]
    return assigned and (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + d[2] + d[5] + d[8]) % 10 == 0


# Brief 10, decision 9 (the owner's rule): a check is rejected outright, with no person, when its
# routing or account number as served cannot be a real one. Port of routingProblem, accountProblem
# and rejectReasons in node/rules.js; both are tested on node/test/fixtures/reject.json.

def routing_problem(routing):
    """Why a routing number cannot be real, or None when it can be."""
    if not isinstance(routing, str) or _trim(routing) == "":
        return "routing number missing"
    if not re.fullmatch(r"[0-9]{9}", routing):
        return "routing number not nine digits"
    if routing == "000000000":
        return "routing number all zeros"
    prefix = int(routing[:2])
    if not (prefix <= 12 or 21 <= prefix <= 32 or 61 <= prefix <= 72 or prefix == 80):
        return "routing number prefix not assigned"
    if not routing_valid(routing):
        return "routing number check digit"
    return None


def account_problem(account, routing, account_lengths=None):
    """Why an account number cannot be real, or None: 5 to 17 digits once spaces and dashes between
    digits are dropped, and a length the bank uses when account_lengths lists the routing number."""
    if not isinstance(account, str) or _trim(account) == "":
        return "account number missing"
    t = _trim(account)
    if not re.fullmatch(r"[0-9]+(?:[ -]+[0-9]+)*", t):
        return "account number not digits"
    n = len(re.sub(r"[ -]", "", t))
    if n < 5:
        return "account number too short"
    if n > 17:
        return "account number too long"
    lengths = (account_lengths or {}).get(routing) if isinstance(routing, str) else None
    if lengths and n not in lengths:
        return "account number length not used by this bank"
    return None


def reject_reasons(fields, account_lengths=None):
    get = (lambda k: None) if fields is None else fields.get
    found = (routing_problem(get("routing_number")),
             account_problem(get("account_number"), get("routing_number"), account_lengths))
    return [w for w in found if w]


def outcome(reject, review):
    """pass, review or reject, from the reject reasons and accept's reasons."""
    return "reject" if reject else "review" if review else "pass"
