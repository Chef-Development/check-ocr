"""Routing numbers and the E-13B MICR line.

Layout (positions count from the right edge, 8 characters per inch):
    1-12   blank: the amount field, encoded later by the bank of first deposit
    13-32  on-us field: account number and on-us symbol (personal checks add the check number)
    33-43  transit field: transit symbol, nine digits, transit symbol
    45-    auxiliary on-us field, business checks only: the check number between on-us symbols
Position 1 ends 5/16 inch from the right edge. Characters sit between 3/16 and
7/16 inch above the bottom edge; the bottom 5/8 inch holds nothing else.

GnuMICR maps the symbols to letters: A transit, B amount, C on-us, D dash.
"""

from dataclasses import dataclass

from PIL import ImageDraw

from checkgen.fonts import load_micr
from checkgen.seeding import choice

TRANSIT, ON_US = "A", "C"
PITCH_IN = 1 / 8
RIGHT_MARGIN_IN = 5 / 16
BAND_IN = (3 / 16, 7 / 16)
CLEAR_BAND_IN = 5 / 8
CHAR_HEIGHT_IN = 0.117
# GnuMICR: advance 751 and glyph height 702 font units per 1000.
_ADVANCE, _HEIGHT = 0.751, 0.702

PREFIXES = tuple(range(1, 13)) + tuple(range(21, 33))
ON_US_FIELD = (13, 32)
TRANSIT_FIELD = (33, 43)
AUX_ON_US_START = 45


def routing_check_digit(first8: str) -> int:
    d = [int(c) for c in first8]
    s = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
    return (-s) % 10


def routing_valid(routing: str) -> bool:
    if len(routing) != 9 or not routing.isdigit():
        return False
    d = [int(c) for c in routing]
    ok = (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])) % 10 == 0
    return ok and int(routing[:2]) in PREFIXES


def sample_routing(r) -> str:
    first8 = f"{choice(r, PREFIXES):02d}" + "".join(str(int(x)) for x in r.integers(0, 10, 6))
    return first8 + str(routing_check_digit(first8))


def sample_account(r) -> str:
    n = int(r.integers(7, 13))
    return str(int(r.integers(1, 10))) + "".join(str(int(x)) for x in r.integers(0, 10, n - 1))


def sample_check_number(r, business: bool) -> str:
    if business:
        n = int(r.integers(1000, 999999))
        return f"{n:06d}" if r.random() < 0.5 else str(n)
    return str(int(r.integers(101, 9999)))


@dataclass
class MicrLine:
    chars: dict             # position -> character (font letters for symbols)
    fields: dict            # name -> (first position, last position) of its digits


def layout(routing: str, account: str, check_number: str, business: bool, gap: int = 1) -> MicrLine:
    """Place every character by position. gap is the blank run between account and check number."""
    if not routing_valid(routing):
        raise ValueError("invalid routing number")
    chars, fields = {}, {}

    def put(text: str, rightmost: int):
        for i, ch in enumerate(reversed(text)):
            if ch != " ":
                chars[rightmost + i] = ch
        return rightmost + len(text) - 1

    put(TRANSIT + routing + TRANSIT, TRANSIT_FIELD[0])
    fields["routing_number"] = (TRANSIT_FIELD[0] + 1, TRANSIT_FIELD[1] - 1)
    if business:
        on_us = account + ON_US
        fields["account_number"] = (ON_US_FIELD[0] + 1, ON_US_FIELD[0] + len(account))
        aux = ON_US + check_number + ON_US
        put(aux, AUX_ON_US_START)
        fields["check_number"] = (AUX_ON_US_START + 1, AUX_ON_US_START + len(check_number))
    else:
        on_us = account + ON_US + " " * gap + check_number
        fields["check_number"] = (ON_US_FIELD[0], ON_US_FIELD[0] + len(check_number) - 1)
        first_acct = ON_US_FIELD[0] + len(check_number) + gap + 1
        fields["account_number"] = (first_acct, first_acct + len(account) - 1)
    last = put(on_us, ON_US_FIELD[0])
    if last > ON_US_FIELD[1]:
        raise ValueError("the on-us field is longer than positions 13 to 32")
    return MicrLine(chars, fields)


def position_x(position: int, width_px: int, dpi: int):
    """Left and right x of a character position."""
    right = width_px - (RIGHT_MARGIN_IN + (position - 1) * PITCH_IN) * dpi
    return right - PITCH_IN * dpi, right


def font_size(dpi: int) -> int:
    return round(PITCH_IN * dpi / _ADVANCE)


def draw(img, line: MicrLine, dpi: int, lift_in: float, color=(18, 18, 20)):
    """Draw the line; lift_in is the height of the characters' bottom above the bottom edge.

    Returns {field: (x0, y0, x1, y1)} for the routing, account and check number digits,
    and "micr_line" for the whole line.
    """
    w, h = img.size
    if not BAND_IN[0] <= lift_in <= BAND_IN[1] - CHAR_HEIGHT_IN:
        raise ValueError("MICR characters must sit 3/16 to 7/16 inch above the bottom edge")
    font = load_micr(font_size(dpi))
    d = ImageDraw.Draw(img)
    bottom = h - lift_in * dpi
    for pos, ch in line.chars.items():
        x0, _ = position_x(pos, w, dpi)
        d.text((x0, bottom), ch, font=font, fill=color, anchor="ls")
    top = bottom - _HEIGHT * font.size

    def box(first, last):
        return (position_x(last, w, dpi)[0], top, position_x(first, w, dpi)[1], bottom)

    boxes = {name: box(*span) for name, span in line.fields.items()}
    boxes["micr_line"] = box(min(line.chars), max(line.chars))
    return boxes
