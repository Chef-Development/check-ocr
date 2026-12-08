"""Make one check: a pure function of the seed, set, unit position and check index.

Given the unit's handwriting (from its position in the manifest) and the
set's donors, the same inputs give the same image bytes and the same label.
Each purpose draws from its own generator, so changing one choice does not
shift the others.

Letters the writer lacks in the case being written are drawn by one of the
set's donors (several only if no single donor has them all); the label
counts them in style.borrowed_letters. The pen is tied to the writing: a
thick pen makes the writer write a little larger, and the pen is then thinned
to stay under an eighth of the smallest capital height and to keep loops open.
Solid parts (Line.solids, their centre regions) are inked by the pen like
strokes; dots (Line.fills) are inked at their own size; neither fits the pen
(brief 08).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from checkgen import camera, content as content_mod, form as form_mod, hands, handwriting as hw, pen as pen_mod
from checkgen import sets, signature, templates
from checkgen.seeding import rng

TEXT_FIELDS = ["routing_number", "account_number", "check_number", "amount_numeric", "amount_written",
               "date", "payee", "payer_name", "payer_address", "bank_name", "memo"]
FIELDS = TEXT_FIELDS + ["signature_present"]
HANDWRITTEN = ["amount_numeric", "amount_written", "date", "payee", "memo"]
LARGER_FOR_PEN = 1.25   # most a writer enlarges their writing for a thick pen
# Letter height per field, relative to the writer's usual height.
FIELD_SIZE = {"amount_numeric": (1.0, 1.15), "amount_written": (0.85, 1.0), "date": (0.8, 0.95),
              "payee": (0.9, 1.05), "memo": (0.75, 0.9)}
BUSINESS_SHARE_PLAIN = 0.2
FILL_LINE_SHARE = 0.3
JITTER_PX = 4  # most a line's baseline moves from its zone's baseline


@dataclass
class Check:
    image: np.ndarray        # uint8 RGB
    label: dict
    drawn: dict              # field -> text actually drawn, for tests
    encoded: bytes
    extension: str


def _r(seed, set_name, unit, index, purpose):
    return rng(seed, "check", set_name, unit, index, purpose)


def _box_of(segs, pad, fills=()):
    pts = np.concatenate([segs.reshape(-1, 2)] + [np.asarray(q).reshape(-1, 2) for q in fills])
    xs, ys = pts[:, 0], pts[:, 1]
    return (float(xs.min() - pad), float(ys.min() - pad), float(xs.max() + pad), float(ys.max() + pad))


def _fit(line, zone, pad):
    return hw.fit(line, zone.x1 - zone.x0, zone.max_ascent, zone.max_descent - pad - JITTER_PX)


def _write(line, zone, r, pad):
    """Fit and place a line; pad is the pen's reach beyond the stroke centre. (segments, solids, fills)"""
    jitter = float(np.clip(r.normal(0, 2), -JITTER_PX, JITTER_PX))
    xs, ys = _fit(line, zone, pad)
    slack = max(0.0, (zone.x1 - zone.x0) - line.width * xs)
    x = zone.x0 + slack * float(r.uniform(0, 0.25))
    y = zone.baseline + jitter
    return (hw.placed(line, x, y, xs, ys), hw.placed_fills(line, x, y, xs, ys, "solids"),
            hw.placed_fills(line, x, y, xs, ys))


def _fill_line(segs, zone, r):
    """A stroke from the end of the written amount to the end of the line, as people draw."""
    x0 = float(segs[..., 0].max()) + 12
    if zone.x1 - x0 < 60:
        return np.zeros((0, 2, 2), np.float32)
    y = zone.baseline - float(r.uniform(5, 16))
    t = np.linspace(x0, zone.x1 - 4, 16)
    pts = np.c_[t, y + r.normal(0, 1.2, len(t)) + np.linspace(0, float(r.uniform(-6, 6)), len(t))]
    return np.stack([pts[:-1], pts[1:]], axis=1).astype(np.float32)


def _printed(c) -> dict:
    """Hand-printed fields: drawn from the NIST writer's single characters."""
    texts = {"amount_numeric": c.amount_numeric, "amount_written": c.amount_written, "date": c.date_text,
             "payee": c.payee, "memo": c.memo if c.memo_source == "nist" else None}
    return {k: v for k, v in texts.items() if v is not None}


def plain_paper(seed: str, set_name: str, unit: int, index: int, variant: str) -> bool:
    """Marked writers always write on plain paper; in training any check may, at the set's share."""
    share = sets.spec(set_name).plain_share
    return variant == "plain_paper" or _r(seed, set_name, unit, index, "variant").random() < share


def make_check(seed: str, set_name: str, unit: int, index: int, hand, variant: str = "standard",
               clean: bool = False, donors=None) -> Check:
    spec = sets.spec(set_name)
    half = spec.half
    plain = plain_paper(seed, set_name, unit, index, variant)
    r_layout = _r(seed, set_name, unit, index, "layout")
    if plain:
        fam = None
        size = "business" if r_layout.random() < BUSINESS_SHARE_PLAIN else "personal"
    else:
        fam = templates.family(seed, spec.families,
                               int(r_layout.integers(templates.FAMILY_COUNTS[spec.families])))
        size = fam.size
    ordinal = (unit - spec.first - 1) * spec.per_unit + index
    rules = content_mod.Rules(min(spec.mismatch, 1.0), sets.forced_mismatch(set_name, ordinal),
                              _r(seed, set_name, unit, index, "format").random() < spec.unseen_share,
                              mismatch_weights=spec.mismatch_weights, figure_layouts=spec.figure_layouts,
                              coined_payee_share=spec.coined_payee_share)
    c = content_mod.sample(_r(seed, set_name, unit, index, "content"), half, hand, size == "business", plain,
                           rules)
    form = form_mod.draw_plain(r_layout, size) if plain else form_mod.draw_form(fam, c, seed)

    needed = {ch for text in _printed(c).values() for ch in text if ch.isalpha() and ch not in hand.letters}
    if needed:
        if donors is None:
            raise ValueError("the writer lacks letters and no donors were given")
        hand = hands.Lending(hand, donors.lend(needed, _r(seed, set_name, unit, index, "donor")))
    borrowed = sum(ch in needed for text in _printed(c).values() for ch in text)

    style = hw.sample_style(rng(seed, "writer", set_name, unit))
    pen = pen_mod.sample_pen(_r(seed, set_name, unit, index, "pen"))
    style = dataclasses.replace(style, cap_px=min(max(style.cap_px, pen.width_px / pen_mod.STROKE_PER_CAP),
                                                  style.cap_px * LARGER_FOR_PEN))
    r_hand = _r(seed, set_name, unit, index, "hand")

    texts = {"amount_numeric": c.amount_numeric, "amount_written": c.amount_written, "date": c.date_text,
             "payee": c.payee, "memo": c.memo}
    lines = {}
    for name in HANDWRITTEN:
        text = texts[name]
        if text is None:
            continue
        lo, hi = FIELD_SIZE[name]
        s = dataclasses.replace(style, cap_px=style.cap_px * float(r_hand.uniform(lo, hi)))
        if name == "memo" and c.memo_source == "cvl":
            lines[name] = hw.compose_words(text, hand, s, r_hand, pen.width_px, marks=spec.word_marks)
        elif name == "memo" and c.memo_source == "cvl_digits":
            lines[name] = hw.compose_digit_string(text, hand, s, r_hand)
        else:
            lines[name] = hw.compose_print(text, hand, s, r_hand)
    # Thin the pen for the smallest writing and loops as they will be placed.
    pad = pen.width_px / 2 + 1
    cap_px = loop_px = float("inf")
    for name, line in lines.items():
        ys = _fit(line, form.zones[name], pad)[1]
        cap_px, loop_px = min(cap_px, line.cap * ys), min(loop_px, line.loop_min * ys)
    pen = pen_mod.fitted(pen, cap_px, loop_px, hw.LOOP_OPEN)

    drawn, boxes, strokes, solids, fills = dict(form.printed), {}, [], [], []
    pad = pen.width_px / 2 + 1
    for name, line in lines.items():
        segs, sol, fil = _write(line, form.zones[name], r_hand, pad)
        strokes.append(segs)
        solids += sol
        fills += fil
        boxes[name] = _box_of(segs, pad, sol + fil)
        drawn[name] = line.text
        if name == "amount_written" and r_hand.random() < FILL_LINE_SHARE:
            strokes.append(_fill_line(segs, form.zones[name], r_hand))
    if c.signed:
        z = form.zones["signature"]
        width = (z.x1 - z.x0) * float(r_hand.uniform(0.5, 0.9))
        height = min(z.max_ascent, style.cap_px * float(r_hand.uniform(1.4, 2.4)))
        segs = signature.scribble(r_hand, width, height)
        segs[..., 1] *= min(1.0, (z.max_descent - pad) / max(1.0, float(segs[..., 1].max())))
        segs[..., 0] += z.x0 + float(r_hand.uniform(0, 0.3)) * (z.x1 - z.x0 - width)
        segs[..., 1] += z.baseline
        strokes.append(segs)
        boxes["signature_present"] = _box_of(segs, pad)

    img = form.image
    h, w = img.shape[:2]
    canvas = np.full((h * pen_mod.SS, w * pen_mod.SS), 255, np.uint8)
    for segs in strokes:
        pen_mod.draw_segments(canvas, segs)
    pen_mod.draw_fills(canvas, solids)   # the pen inks a solid part's centre region like a stroke
    filled = None
    if fills:
        filled = np.full_like(canvas, 255)
        pen_mod.draw_fills(filled, fills)
    pen_mod.apply_ink(img, pen_mod.ink_alpha(canvas, pen, _r(seed, set_name, unit, index, "ink"), filled), pen)

    if not plain:
        boxes.update({k: form.boxes[k] for k in ("payer_name", "payer_address", "bank_name", "check_number")})
        boxes["routing_number"] = form.boxes["micr:routing_number"]
        boxes["account_number"] = form.boxes["micr:account_number"]
        boxes["micr_line"] = form.boxes["micr:micr_line"]
        drawn["routing_number"], drawn["account_number"] = c.routing, c.account
    flat = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    corners = [(0, 0), (w, 0), (w, h), (0, h)]

    if clean:
        image, info, encoded, ext = flat, None, camera.png(flat), "png"
        to_image = lambda pts: np.asarray(pts, np.float64)  # noqa: E731
    else:
        image, homography, info = camera.photograph(img, _r(seed, set_name, unit, index, "camera"),
                                                    spec.upside_down_share)
        encoded, ext = camera.jpeg(image, info["jpeg_quality"]), "jpg"
        to_image = lambda pts: camera.map_points(pts, homography)  # noqa: E731

    def quad(box):
        x0, y0, x1, y1 = (min(max(v, 0), lim) for v, lim in zip(box, (w, h, w, h)))
        return [[round(float(x), 1), round(float(y), 1)] for x, y in to_image([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])]

    label = {
        "routing_number": c.routing,
        "account_number": c.account,
        "check_number": c.check_number,
        "amount_numeric": c.amount_numeric,
        "amount_written": c.amount_written,
        "date": c.date_text,
        "payee": c.payee,
        "payer_name": c.payer_name,
        "payer_address": "\n".join(c.payer_address) if c.payer_address else None,
        "bank_name": c.bank_name,
        "memo": c.memo,
        "signature_present": c.signed,
        "amount_cents": c.amount.cents,
        "date_iso": content_mod.iso(c.date),
        "mismatch": c.amount.mismatch,
        "unseen_format": c.unseen_format,
        "geometry": {
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in to_image(corners)],
            "boxes": {k: (quad(boxes[k]) if k in boxes else None) for k in FIELDS + ["micr_line"]},
        },
        "style": {
            "family": "plain_paper" if plain else fam.name,
            "check_size": size,
            "pen": pen.describe(),
            "case": {k: c.cases.get(k) for k in ["amount_numeric", "amount_written", "date", "payee", "memo"]},
            "memo_source": c.memo_source,
            "borrowed_letters": borrowed,
        },
        "camera": info,
        "unit": {"set": set_name, "position": unit, "check": index},
    }
    return Check(image, label, drawn, encoded, ext)
