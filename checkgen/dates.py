"""Check dates and the ways people write them.

Every format parses under isoDate in node/rules.js, month first. The years
2026 and 2027 are the evaluation years. Training draws every year from 1990
to 2040 (brief 08; brief 06 left out 2026 and 2027, which taught the model that
"202" is never followed by 6 or 7), so the last digits of a year carry
information and cannot be guessed from a short range. Two formats
(EVALUATION_ONLY_FORMATS) are never used in training; evaluation sets write
them on a share of their checks, which are marked unseen_format.

Usage (the fixture for node/test/dates.test.js):
    python -m checkgen.dates --fixture node/test/fixtures/dates.json
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from checkgen.seeding import rng, weighted

FIXTURE_SEED = "date-fixture-public"   # the sealed seed is never used for committed output
FIXTURE_PER_FORMAT = 40

YEARS = {
    "training": tuple(range(1990, 2041)),
    "evaluation": (2026, 2027),
}
# The committed fixture keeps the years it was made with, so isoDate (which accepts years up
# to next year) still reads every sample and the file does not change.
FIXTURE_YEARS = {"training": tuple(range(2016, 2026)), "evaluation": YEARS["evaluation"]}
MONTHS = ("January February March April May June July August September October "
          "November December").split()

# Format name -> weight. Numeric formats need only digits and drawn punctuation.
FORMATS = {
    "m/d/yyyy": 0.26, "mm/dd/yyyy": 0.14, "m/d/yy": 0.16, "mm/dd/yy": 0.06,
    "m-d-yyyy": 0.05, "m.d.yy": 0.03, "yyyy-mm-dd": 0.02,
    "month d, yyyy": 0.12, "mon d, yyyy": 0.06, "mon. d, yyyy": 0.03,
    "month dth, yyyy": 0.03, "d month yyyy": 0.04,
}
EVALUATION_ONLY_FORMATS = {"dth month yyyy": 0.5, "mm.dd.yyyy": 0.5}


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
    if fmt == "dth month yyyy":
        return f"{day}{_ordinal(day)} {MONTHS[m - 1]} {y}"
    if fmt == "mm.dd.yyyy":
        return f"{m:02d}.{day:02d}.{y}"
    raise ValueError(f"unknown date format {fmt!r}")


def sample_date(r, half: str, years=None) -> dt.date:
    years = YEARS[half] if years is None else years[half]
    y = years[int(r.integers(len(years)))]
    start = dt.date(y, 1, 1)
    return start + dt.timedelta(days=int(r.integers((dt.date(y, 12, 31) - start).days + 1)))


def sample_format(r, unseen=False) -> str:
    return weighted(r, EVALUATION_ONLY_FORMATS if unseen else FORMATS)


def fixture(per_format: int = FIXTURE_PER_FORMAT, seed=FIXTURE_SEED):
    """Dates in every format, training and evaluation-only, in every case style."""
    from checkgen.casing import STYLES, apply
    out = []
    for fmt in list(FORMATS) + list(EVALUATION_ONLY_FORMATS):
        for i in range(per_format):
            r = rng(seed, fmt, i)
            d = sample_date(r, "training" if i % 2 else "evaluation", FIXTURE_YEARS)
            out.append({"text": apply(format_date(d, fmt), STYLES[i % len(STYLES)]), "iso": d.isoformat(),
                        "format": fmt, "unseen_format": fmt in EVALUATION_ONLY_FORMATS})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the date fixture for node/test/dates.test.js")
    ap.add_argument("--fixture", type=Path, required=True)
    args = ap.parse_args(argv)
    samples = fixture()
    args.fixture.parent.mkdir(parents=True, exist_ok=True)
    args.fixture.write_text("[\n" + ",\n".join(json.dumps(x) for x in samples) + "\n]\n")
    print(f"wrote {len(samples)} samples to {args.fixture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
