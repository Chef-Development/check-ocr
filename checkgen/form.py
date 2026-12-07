"""Draw the printed check form, and say where each handwritten field goes.

Coordinates are pixels at 300 dpi, origin at the top left. The bottom 5/8 inch
holds only the MICR line (and the background tint). A plain-paper check has no
printed form: blank or ruled paper, no MICR line.
"""

import functools
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from checkgen import backgrounds, fonts, micr
from checkgen.seeding import rng

DPI = 300


def px(inches: float) -> float:
    return inches * DPI


def pt(points: float) -> int:
    return max(6, round(points * DPI / 72))


@dataclass
class Zone:
    """Where a handwritten field may go: x range, baseline, and room above and below it."""
    x0: float
    x1: float
    baseline: float
    max_ascent: float
    max_descent: float


@dataclass
class Form:
    image: np.ndarray                              # float32 RGB in [0, 1]
    zones: dict = field(default_factory=dict)      # field -> Zone
    boxes: dict = field(default_factory=dict)      # printed field -> (x0, y0, x1, y1)
    printed: dict = field(default_factory=dict)    # printed field -> text as drawn


@functools.lru_cache(maxsize=64)
def _background(seed: str, owner: str, half: str, index: int, name: str, w: int, h: int,
                paper: tuple, tint: tuple) -> np.ndarray:
    pattern = backgrounds.draw(name, half, rng(seed, "background", owner, index), w, h)[..., None]
    p, t = np.asarray(paper, np.float32) / 255, np.asarray(tint, np.float32) / 255
    return p * pattern + t * (1 - pattern)


def _font(name, bold, size_pt, text=None, max_w=None):
    size = pt(size_pt)
    f = fonts.load(name, bold, size)
    while text and max_w and f.getlength(text) > max_w and size > 14:
        size -= 2
        f = fonts.load(name, bold, size)
    return f


def _union(boxes):
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return (min(xs0), min(ys0), max(xs1), max(ys1))


class _Painter:
    def __init__(self, img, fam):
        self.d = ImageDraw.Draw(img)
        self.fam = fam
        self.color = fam.print_color

    def text(self, xy, s, font, anchor="ls", fill=None):
        self.d.text(xy, s, font=font, fill=fill or self.color, anchor=anchor)
        return self.d.textbbox(xy, s, font=font, anchor=anchor)

    def hline(self, x0, x1, y):
        f = self.fam
        if f.line_style == "solid":
            self.d.line([(x0, y), (x1, y)], fill=f.line_color, width=f.line_px)
            return
        dash, gap = (14, 8) if f.line_style == "dashed" else (3, 6)
        x = x0
        while x < x1:
            self.d.line([(x, y), (min(x + dash, x1), y)], fill=f.line_color, width=f.line_px)
            x += dash + gap

    def label(self, xy, s, size_pt=None, anchor="ls"):
        f = self.fam
        font = fonts.load(f.label_font, f.label_bold, pt(size_pt or f.label_pt))
        lines = s.split("\n")
        x, y = xy
        step = font.size * 1.1
        boxes = [self.text((x, y - step * (len(lines) - 1 - i)), ln, font, anchor) for i, ln in enumerate(lines)]
        return _union(boxes)

    def border(self, w, h):
        f = self.fam
        inset = px(0.07)
        if f.border == "single":
            self.d.rectangle([inset, inset, w - inset, h - inset], outline=f.line_color, width=3)
        elif f.border == "double":
            self.d.rectangle([inset, inset, w - inset, h - inset], outline=f.line_color, width=4)
            self.d.rectangle([inset + 9, inset + 9, w - inset - 9, h - inset - 9], outline=f.line_color, width=1)
        elif f.border == "rounded":
            self.d.rounded_rectangle([inset, inset, w - inset, h - inset], radius=px(0.12),
                                     outline=f.line_color, width=3)

    def logo(self, x, y_base, size):
        kind, c = self.fam.logo, self.fam.line_color
        if kind == "circle":
            self.d.ellipse([x, y_base - size, x + size, y_base], outline=c, width=4)
            self.d.ellipse([x + size * 0.3, y_base - size * 0.7, x + size * 0.7, y_base - size * 0.3], fill=c)
        elif kind == "diamond":
            m = size / 2
            self.d.polygon([(x + m, y_base - size), (x + size, y_base - m), (x + m, y_base), (x, y_base - m)],
                           outline=c, width=4)
        elif kind == "bars":
            for i in range(3):
                bh = size * (0.5 + 0.25 * i)
                self.d.rectangle([x + i * size * 0.36, y_base - bh, x + i * size * 0.36 + size * 0.22, y_base], fill=c)
        return size + px(0.06) if kind != "none" else 0


def draw_form(fam, content, seed: str) -> Form:
    w_in, h_in = fam.size_in
    w, h = round(px(w_in)), round(px(h_in))
    bg = _background(seed, fam.owner, fam.half, fam.index, fam.background, w, h, fam.paper, fam.tint)
    img = Image.fromarray((bg * 255).astype(np.uint8))
    p = _Painter(img, fam)
    p.border(w, h)
    off = {k: (px(dx), px(dy)) for k, (dx, dy) in fam.offsets.items()}
    business = fam.size == "business"
    m = px(0.3 if business else 0.25)
    out = Form(image=None)
    bottom = h - px(micr.CLEAR_BAND_IN)

    # payer block, top left
    x, y = m + px(0.02) + max(0.0, off["payer"][0]), px(0.36 if business else 0.32) + off["payer"][1]
    room = px(2.6 if business else (1.9 if fam.bank_at_top else 2.4))
    name_font = _font(fam.name_font, True, fam.name_pt, content.payer_name, room)
    out.boxes["payer_name"] = p.text((x, y), content.payer_name, name_font)
    addr_font = _font(fam.name_font, False, fam.name_pt * 0.72)
    boxes = []
    for i, ln in enumerate(content.payer_address):
        boxes.append(p.text((x, y + addr_font.size * 1.25 * (i + 1)), ln, addr_font))
    out.boxes["payer_address"] = _union(boxes)
    out.printed.update(payer_name=content.payer_name, payer_address="\n".join(content.payer_address))

    # check number and fractional routing number, top right
    nx, ny = w - m - max(0.0, off["number"][0]), px(0.34 if business else 0.3) + off["number"][1]
    num_font = fonts.load(fam.number_font, True, pt(fam.number_pt))
    out.boxes["check_number"] = p.text((nx, ny), content.check_number, num_font, anchor="rs")
    out.printed["check_number"] = content.check_number
    if fam.fraction_routing:
        p.text((nx, ny + px(0.16)), content.fraction, fonts.load(fam.label_font, False, pt(6)), anchor="rs")

    # bank block: top centre, or bottom left above the memo line
    bank_font = _font(fam.bank_font, True, fam.bank_pt, content.bank_name, px(2.3 if business else 1.7))
    city_font = fonts.load(fam.bank_font, False, pt(6.5))
    if fam.bank_at_top:
        bx, by = w * (0.47 if business else 0.55) + off["bank"][0], px(0.32) + off["bank"][1]
        p.logo(bx - bank_font.getlength(content.bank_name) / 2 - px(0.36), by, px(0.28))
        bank_box = p.text((bx, by), content.bank_name, bank_font, anchor="ms")
        p.text((bx, by + px(0.13)), content.bank_city, city_font, anchor="ms")

    # date row
    dy = px(0.95 if business else 0.72) + off["date"][1]
    dx = px(5.75 if business else 3.85) + off["date"][0]
    lab = p.label((dx, dy), fam.date_label)
    line_x0, line_x1 = lab[2] + px(0.06), w - m - px(0.05)
    p.hline(line_x0, line_x1, dy)
    out.zones["date"] = Zone(line_x0 + px(0.05), line_x1, dy - px(0.03), px(0.26), px(0.1))

    # payee row and words row; business checks may put the words row first
    first, second = (px(1.45), px(1.9)) if business else (px(1.08), px(1.47))
    pay_y, words_y = (first, second) if fam.payee_first else (second, first)
    pay_y += off["payee"][1]
    words_y += off["words"][1]
    box_row = min(pay_y, words_y)
    box_w = px(1.25 if business else 1.15)
    bx0 = w - m - box_w + off["box"][0] * 0.5
    dollar_font = fonts.load(fam.label_font, True, pt(fam.label_pt * 1.7))
    p.text((bx0 - px(0.05), box_row), "$", dollar_font, anchor="rs")
    if fam.amount_box == "box":
        p.d.rectangle([bx0, box_row - px(0.25), w - m, box_row + px(0.05)], outline=fam.line_color,
                      width=max(2, fam.line_px - 1))
    else:
        p.hline(bx0, w - m, box_row)
    out.zones["amount_numeric"] = Zone(bx0 + px(0.07), w - m - px(0.05), box_row - px(0.03),
                                       px(0.27), px(0.07))

    if business and not fam.payee_first:
        lab = p.label((m, words_y), "PAY" if fam.pay_label.isupper() else "Pay")
        pay_lab = p.label((m, pay_y), "TO THE\nORDER OF" if fam.pay_label.isupper() else "To the\norder of")
    else:
        pay_lab = p.label((m, pay_y), fam.pay_label)
        lab = (m, 0, m, 0)
    pay_x0 = pay_lab[2] + px(0.08)
    pay_x1 = (bx0 - px(0.3)) if pay_y == box_row else w - m - px(0.4)
    p.hline(pay_x0, pay_x1, pay_y)
    out.zones["payee"] = Zone(pay_x0 + px(0.08) + max(0.0, off["payee"][0]), pay_x1,
                              pay_y - px(0.03), px(0.3), px(0.11))

    dollars_font = fonts.load(fam.label_font, fam.label_bold, pt(fam.label_pt))
    dl_w = dollars_font.getlength(fam.dollar_label)
    words_x0 = lab[2] + px(0.08) if lab[2] > m else m
    words_x1 = (bx0 - px(0.35) if words_y == box_row else w - m) - dl_w - px(0.1)
    p.hline(words_x0, words_x1, words_y)
    p.text((words_x1 + px(0.05), words_y), fam.dollar_label, dollars_font)
    out.zones["amount_written"] = Zone(words_x0 + px(0.04) + max(0.0, off["words"][0]), words_x1,
                                       words_y - px(0.03), px(0.32), px(0.12))

    # memo and signature row; a bank block at the bottom sits between the words and memo lines
    sig_y = (px(2.62) if business else px(1.98)) + min(0.0, off["signature"][1])
    memo_room = px(0.25)
    if not fam.bank_at_top:
        by = max(pay_y, words_y) + px(0.22)
        bx = m + max(0.0, off["bank"][0])
        bx += p.logo(bx, by, px(0.22))
        bank_font = _font(fam.bank_font, True, min(fam.bank_pt, 10.5), content.bank_name, px(1.7))
        bank_box = p.text((bx, by), content.bank_name, bank_font)
        p.text((bank_box[2] + px(0.12), by), content.bank_city, city_font)
        memo_room = sig_y - bank_box[3] - px(0.03)
    out.boxes["bank_name"] = bank_box
    out.printed["bank_name"] = content.bank_name

    memo_lab = p.label((m, sig_y), fam.memo_label)
    memo_x1 = w * (0.45 if business else 0.48) + off["memo"][0]
    p.hline(memo_lab[2] + px(0.06), memo_x1, sig_y)
    out.zones["memo"] = Zone(memo_lab[2] + px(0.1), memo_x1, sig_y - px(0.03), memo_room,
                             bottom - sig_y - px(0.02))
    sig_x0 = w * (0.58 if business else 0.58) + off["signature"][0]
    p.hline(sig_x0, w - m, sig_y)
    if fam.sign_label:
        p.text(((sig_x0 + w - m) / 2, sig_y + px(0.09)), fam.sign_label,
               fonts.load(fam.label_font, False, pt(5.5)), anchor="ms")
    out.zones["signature"] = Zone(sig_x0 + px(0.1), w - m - px(0.1), sig_y - px(0.03), px(0.42),
                                  bottom - sig_y - px(0.02))

    # MICR line
    line = micr.layout(content.routing, content.account, content.check_number, business,
                       gap=1 + int(content.check_number[-1]) % 2)
    for name, box in micr.draw(img, line, DPI, fam.micr_lift_in).items():
        out.boxes["micr:" + name] = box
    out.printed["micr_check_number"] = "".join(
        line.chars[q] for q in range(line.fields["check_number"][1], line.fields["check_number"][0] - 1, -1))
    out.image = np.asarray(img, np.float32) / 255
    return out


def draw_plain(r, size: str) -> Form:
    """Blank or ruled paper with no printed form; every field goes in by hand."""
    from checkgen.templates import SIZES_IN
    w_in, h_in = SIZES_IN[size]
    w, h = round(px(w_in)), round(px(h_in))
    paper = np.asarray([r.uniform(0.93, 1.0), r.uniform(0.93, 1.0), r.uniform(0.88, 0.98)], np.float32)
    img = np.ones((h, w, 3), np.float32) * paper
    img *= 1 - 0.03 * r.random((h, w, 1)).astype(np.float32)
    bottom = h - px(micr.CLEAR_BAND_IN)
    if r.random() < 0.5:  # ruled notebook paper with a margin line
        pitch = px(r.uniform(0.28, 0.34))
        y = px(r.uniform(0.15, 0.3))
        while y < h:
            img[int(y):int(y) + 2] *= np.asarray([0.75, 0.85, 0.97], np.float32)
            y += pitch
        mx = int(px(r.uniform(0.5, 0.9)))
        img[:, mx:mx + 2] *= np.asarray([0.97, 0.7, 0.7], np.float32)
    u = lambda a, b: px(float(r.uniform(a, b)))  # noqa: E731
    row = h_in / 2.75
    out = Form(image=img)
    out.zones["date"] = Zone(w - u(2.0, 2.3), w - px(0.2), u(0.45, 0.6) * row, px(0.3), px(0.1))
    pay_y = u(1.0, 1.1) * row
    out.zones["payee"] = Zone(u(0.25, 0.5), w - u(1.9, 2.2), pay_y, px(0.32), px(0.11))
    out.zones["amount_numeric"] = Zone(w - u(1.6, 1.8), w - px(0.2), pay_y + u(-0.05, 0.05), px(0.32), px(0.1))
    out.zones["amount_written"] = Zone(u(0.25, 0.5), w - u(0.3, 0.6), pay_y + u(0.4, 0.48) * row,
                                       px(0.3), px(0.12))
    sig_y = min(bottom - px(0.14), u(1.95, 2.05) * row)
    out.zones["memo"] = Zone(u(0.25, 0.5), w * 0.45, sig_y, px(0.25), bottom - sig_y - px(0.02))
    out.zones["signature"] = Zone(w * 0.55, w - px(0.3), sig_y, px(0.42), bottom - sig_y - px(0.02))
    return out
