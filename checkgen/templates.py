"""Template families: seeded sets of choices that give a check form its look.

A family fixes where each field sits within its usual zone, the fonts, label
wording, line and border style, colours and background pattern. Families are
derived from the sealed seed, the set that owns them and the family number,
so no family's parameters appear in the repo. Training has 40 families from
the training half of the fonts and backgrounds; development (5), test (10)
and calibration (5) each have their own, from the evaluation half. Every
fourth family is a business check. Holdout families are not built yet.
"""

import functools
from dataclasses import dataclass, field

from checkgen import backgrounds, fonts
from checkgen.seeding import choice, rng

FAMILY_COUNTS = {"training": 40, "development": 5, "test": 10, "calibration": 5}
SIZES_IN = {"personal": (6.0, 2.75), "business": (8.5, 3.5)}

PRINT_COLORS = [(20, 20, 26), (26, 40, 92), (22, 62, 44), (92, 26, 32), (52, 52, 62), (40, 28, 70)]
TINTS = [(190, 212, 238), (200, 232, 206), (236, 220, 188), (242, 208, 214), (220, 220, 228),
         (220, 210, 240), (242, 236, 192), (196, 232, 232)]
PAPER = [(250, 249, 244), (248, 246, 238), (252, 252, 250), (246, 244, 236)]

PAY_LABELS = ["PAY TO THE ORDER OF", "Pay to the order of", "PAY TO THE\nORDER OF", "Pay to the\nOrder of",
              "PAY TO THE ORDER OF:", "Pay To The Order Of"]
DOLLAR_LABELS = ["DOLLARS", "Dollars", "DOLLARS", "U.S. DOLLARS"]
MEMO_LABELS = ["MEMO", "Memo", "FOR", "For", "RE:"]
DATE_LABELS = ["DATE", "Date", "Date:"]
SIGN_LABELS = ["", "", "SIGNATURE", "AUTHORIZED SIGNATURE"]


@dataclass(frozen=True)
class Family:
    owner: str                   # the set whose family this is
    half: str                    # training | evaluation: the fonts and backgrounds it draws from
    index: int
    size: str
    label_font: str
    label_bold: bool
    name_font: str
    bank_font: str
    number_font: str
    label_pt: float
    name_pt: float
    bank_pt: float
    number_pt: float
    print_color: tuple
    line_color: tuple
    line_px: int
    line_style: str              # solid | dashed | dotted
    border: str                  # none | single | double | rounded
    background: str
    tint: tuple
    paper: tuple
    pay_label: str
    dollar_label: str
    memo_label: str
    date_label: str
    sign_label: str
    bank_at_top: bool
    fraction_routing: bool
    logo: str                    # none | circle | diamond | bars
    amount_box: str              # box | line
    payee_first: bool            # business: payee row above the words row
    micr_lift_in: float
    offsets: dict = field(default_factory=dict)   # field -> (dx, dy) in inches

    @property
    def size_in(self):
        return SIZES_IN[self.size]

    @property
    def name(self) -> str:
        return f"{self.owner}-{self.index:02d}"


def _font(r, half, categories):
    options = [f.name for f in fonts.pool(half) if f.category in categories]
    return choice(r, options)


@functools.lru_cache(maxsize=None)
def family(seed: str, owner: str, index: int) -> Family:
    if index >= FAMILY_COUNTS.get(owner, 0):
        raise ValueError(f"no family {index} for the {owner} set")
    half = "training" if owner == "training" else "evaluation"
    r = rng(seed, "family", owner, index)
    business = index % 4 == 3
    u = lambda lo, hi: float(r.uniform(lo, hi))  # noqa: E731
    offsets = {k: (u(-0.12, 0.12), u(-0.05, 0.05)) for k in
               ("payer", "number", "date", "payee", "box", "words", "bank", "memo", "signature")}
    print_color = choice(r, PRINT_COLORS)
    return Family(
        owner=owner,
        half=half,
        index=index,
        size="business" if business else "personal",
        label_font=_font(r, half, ("sans", "serif")),
        label_bold=r.random() < 0.35,
        name_font=_font(r, half, ("sans", "serif")),
        bank_font=_font(r, half, ("sans", "serif")),
        number_font=_font(r, half, ("sans", "serif", "mono")),
        label_pt=u(6.2, 8.0),
        name_pt=u(8.5, 11.5),
        bank_pt=u(9.0, 13.0),
        number_pt=u(9.5, 12.5),
        print_color=print_color,
        line_color=print_color if r.random() < 0.7 else choice(r, PRINT_COLORS),
        line_px=int(r.integers(2, 5)),
        line_style=choice(r, ["solid", "solid", "solid", "dashed", "dotted"]),
        border=choice(r, ["none", "single", "double", "rounded"]),
        background=choice(r, sorted(backgrounds.PATTERNS[half])),
        tint=choice(r, TINTS),
        paper=choice(r, PAPER),
        pay_label=choice(r, PAY_LABELS),
        dollar_label=choice(r, DOLLAR_LABELS),
        memo_label=choice(r, MEMO_LABELS),
        date_label=choice(r, DATE_LABELS),
        sign_label="AUTHORIZED SIGNATURE" if business and r.random() < 0.7 else choice(r, SIGN_LABELS),
        bank_at_top=business or r.random() < 0.35,
        fraction_routing=r.random() < 0.7,
        logo=choice(r, ["none", "none", "circle", "diamond", "bars"]),
        amount_box=choice(r, ["box", "box", "line"]),
        payee_first=not business or r.random() < 0.5,
        micr_lift_in=u(0.20, 0.30),
        offsets=offsets,
    )
