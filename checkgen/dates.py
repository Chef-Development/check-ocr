"""Check dates and the ways people write them.

Every format parses under isoDate in node/rules.js, month first. The years
2026 and 2027 are kept for evaluation; training never draws them.
"""

import datetime as dt

from checkgen.seeding import weighted

YEARS = {
    "training": tuple(range(2016, 2026)),
    "evaluation": (2026, 2027),
}
MONTHS = ("January February March April May June July August September October "
          "November December").split()

# Format name -> weight. Numeric formats need only digits and drawn punctuation.
FORMATS = {
    "m/d/yyyy": 0.26, "mm/dd/yyyy": 0.14, "m/d/yy": 0.16, "mm/dd/yy": 0.06,
    "m-d-yyyy": 0.05, "m.d.yy": 0.03, "yyyy-mm-dd": 0.02,
    "month d, yyyy": 0.12, "mon d, yyyy": 0.06, "mon. d, yyyy": 0.03,
    "month dth, yyyy": 0.03, "d month yyyy": 0.04,
}


def _ordinal(d: int) -> str:
    if 10 <= d % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")


def _abbrev(month: int) -> str:
    return "Sept" if month == 9 else MONTHS[month - 1][:3]


def format_date(d: dt.date, fmt: str) -> str:
    m, day, y = d.month, d.day, d.year
    if fmt == "m/d/yyyy":
        return f"{m}/{day}/{y}"
    if fmt == "mm/dd/yyyy":
        return f"{m:02d}/{day:02d}/{y}"
    if fmt == "m/d/yy":
        return f"{m}/{day}/{y % 100:02d}"
    if fmt == "mm/dd/yy":
        return f"{m:02d}/{day:02d}/{y % 100:02d}"
    if fmt == "m-d-yyyy":
        return f"{m}-{day}-{y}"
    if fmt == "m.d.yy":
        return f"{m}.{day}.{y % 100:02d}"
    if fmt == "yyyy-mm-dd":
        return f"{y}-{m:02d}-{day:02d}"
    if fmt == "month d, yyyy":
        return f"{MONTHS[m - 1]} {day}, {y}"
    if fmt == "mon d, yyyy":
        return f"{_abbrev(m)} {day}, {y}"
    if fmt == "mon. d, yyyy":
        return f"{_abbrev(m)}. {day}, {y}"
    if fmt == "month dth, yyyy":
        return f"{MONTHS[m - 1]} {day}{_ordinal(day)}, {y}"
    if fmt == "d month yyyy":
        return f"{day} {MONTHS[m - 1]} {y}"
    raise ValueError(f"unknown date format {fmt!r}")


def sample_date(r, half: str) -> dt.date:
    years = YEARS[half]
    y = years[int(r.integers(len(years)))]
    start = dt.date(y, 1, 1)
    return start + dt.timedelta(days=int(r.integers((dt.date(y, 12, 31) - start).days + 1)))


def sample_format(r) -> str:
    return weighted(r, FORMATS)
