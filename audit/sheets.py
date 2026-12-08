"""Error sheets for brief 07 (part 2.3): one row per development check the fixed reading got wrong.

    python -m audit.sheets [--errors E --generate G --out O]   (default: brief 07's run)

For every check in runs/07/eval/errors-D.jsonl and every field it got wrong among the figures, the
written amount, the routing number and the account number, a row shows the crop the model read
(cut again exactly as mode D cut it, from the turned photo when the photo was turned), the label
and the output. Rows of the figures, and of written amounts that hold digits, also show each
digit's NIST image beside the digit as drawn on the flat check, found by re-rendering the check
(audit.trace). Rows go ten to a sheet, grouped by field, as JPEGs under runs/07/errors/.
"""

import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit import trace as tr
from checkgen import hands
from training import crops, evaluate as ev, images, sets
from training.sets import REPO

OUT = REPO / "runs" / "07" / "errors"
ERRORS = REPO / "runs" / "07" / "eval" / "errors-D.jsonl"
GEN07 = REPO / "runs" / "07" / "generate" / "qwen3-vl-2b" / "development.jsonl"
FONT = REPO / "data" / "fonts" / "DejaVuSansMono" / "DejaVuSansMono.ttf"
FIELDS = {"amount_numeric": ("figures", "amount_numeric_crop"), "amount_written": ("words", "amount_written_crop"),
          "routing_number": ("routing", "micr_crop"), "account_number": ("account", "micr_crop")}
WIDTH = 2400
CROP_H = 230
DIGIT_H = 150
ROWS_PER_SHEET = 10


def font(size):
    return ImageFont.truetype(str(FONT), size)


def fit(img, max_w, max_h):
    s = min(max_w / img.width, max_h / img.height)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def drawn_char(flat, segs, pen_px, pad=6):
    """The character as drawn on the flat check: its box on the inked form, with a little room."""
    h, w = flat.shape[:2]
    x0 = int(max(0, np.floor(segs[..., 0].min() - pen_px - pad)))
    x1 = int(min(w, np.ceil(segs[..., 0].max() + pen_px + pad)))
    y0 = int(max(0, np.floor(segs[..., 1].min() - pen_px - pad)))
    y1 = int(min(h, np.ceil(segs[..., 1].max() + pen_px + pad)))
    return Image.fromarray(np.clip(flat[y0:y1, x0:x1] * 255 + 0.5, 0, 255).astype(np.uint8))


def digit_pairs(chars, flat, pen_px):
    """One strip: for each digit, the NIST image (left, grey frame) and the digit as drawn (right)."""
    tiles = []
    for c in chars:
        if not c["ch"].isdigit() or c["source"] is None:
            continue
        nist = Image.fromarray(hands._gray(*c["source"])).convert("RGB")
        ys, xs = np.nonzero(np.asarray(nist.convert("L")) < 128)
        if len(ys):
            nist = nist.crop((max(0, xs.min() - 6), max(0, ys.min() - 6), xs.max() + 7, ys.max() + 7))
        a, b = fit(nist, DIGIT_H, DIGIT_H), fit(drawn_char(flat, c["segments"], pen_px), DIGIT_H, DIGIT_H)
        tile = Image.new("RGB", (a.width + b.width + 18, DIGIT_H + 34), "white")
        d = ImageDraw.Draw(tile)
        tile.paste(a, (2, 30))
        d.rectangle((1, 29, a.width + 2, 30 + a.height), outline=(150, 150, 150))
        tile.paste(b, (a.width + 12, 30))
        d.text((4, 2), f"{c['ch']}", fill=(0, 0, 0), font=font(22))
        tiles.append(tile)
    if not tiles:
        return None
    strip = Image.new("RGB", (WIDTH - 40, DIGIT_H + 40), "white")
    x = 0
    for t in tiles:
        if x + t.width > strip.width:
            break
        strip.paste(t, (x, 0))
        x += t.width + 26
    return strip


def row(e, field, photo, steps, traced):
    """One row image for one wrong field of one check."""
    name, task = FIELDS[field]
    rec = steps[f"D:{task}"]
    crop = crops.cut(photo, rec["rect"]) if rec["rect"] is not None else None
    lines = [f"{e['id']}   {name}{'   (photo turned upright)' if e['turned'] else ''}",
             f"label:  {e['label'][field]}",
             f"read:   {e['output'][field]}"]
    if field in ("routing_number", "account_number"):
        b = e["bank"][field]
        lines.append(f"whole photo read: {b['whole']}   (readings {'agree' if b['agree'] else 'differ'})")
    cam = e["camera"]
    blur = [f"defocus {cam['defocus_px']}" if cam.get("defocus_px") else "",
            f"motion {cam['motion_px']}" if cam.get("motion_px") else ""]
    lines.append(f"pen {e['style']['pen']['kind']} {e['style']['pen']['width_mm']} mm  "
                 f"{' '.join(b for b in blur if b)}  jpeg {cam['jpeg_quality']}"
                 f"{'  shrink x' + str(rec.get('shrink')) if task != 'micr_crop' else ''}")
    text_w = 760
    parts = []
    top = Image.new("RGB", (WIDTH - 40, CROP_H + 10), "white")
    d = ImageDraw.Draw(top)
    for i, t in enumerate(lines):
        d.text((0, 6 + i * 40), t, fill=(0, 0, 0) if i else (20, 60, 160), font=font(26 if i < 3 else 20))
    if crop is not None:
        c = fit(crop, WIDTH - 40 - text_w, CROP_H)
        top.paste(c, (text_w, 5))
        d.rectangle((text_w - 1, 4, text_w + c.width, 5 + c.height), outline=(200, 0, 0))
    parts.append(top)
    if traced is not None and field in ("amount_numeric", "amount_written"):
        t, label = traced
        chars = t.field(label[field])
        strip = digit_pairs(chars, t.flat, t.pen.width_px) if chars else None
        if strip is not None:
            parts.append(strip)
    h = sum(p.height for p in parts) + 30
    out = Image.new("RGB", (WIDTH, h), "white")
    y = 10
    for p in parts:
        out.paste(p, (20, y))
        y += p.height
    ImageDraw.Draw(out).line((0, h - 2, WIDTH, h - 2), fill=(120, 120, 120), width=2)
    return out


def sheets(rows, name, out=OUT):
    paths = []
    for k in range(0, len(rows), ROWS_PER_SHEET):
        chunk = rows[k:k + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (WIDTH, sum(r.height for r in chunk) + 60), "white")
        ImageDraw.Draw(sheet).text((20, 12), f"{name}: rows {k + 1} to {k + len(chunk)} of {len(rows)}   "
                                   "(digits: NIST image in grey frame, then as drawn on the check)",
                                   fill=(0, 0, 0), font=font(28))
        y = 60
        for r in chunk:
            sheet.paste(r, (0, y))
            y += r.height
        path = out / f"{name}-{k // ROWS_PER_SHEET + 1}.jpg"
        sheet.save(path, quality=90)
        paths.append(path)
    return paths


def main(argv=None):
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", type=Path, default=ERRORS)
    ap.add_argument("--generate", type=Path, default=GEN07)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    out = args.out
    errors = [json.loads(line) for line in open(args.errors)]
    dev = {r["id"]: r for r in sets.load("development")}
    steps = ev.steps_by_check(args.generate)
    need = sorted({dev[e["id"]]["unit"]["position"] for e in errors
                   if {"amount_numeric", "amount_written"} & set(e["wrong"])})
    seed, hand_of, donors, variants = tr.load_development(need)
    out.mkdir(parents=True, exist_ok=True)
    rows = {f: [] for f in FIELDS}
    sources = {}
    for e in errors:
        lab = dev[e["id"]]
        photo = images.load(lab["image"])
        if e["turned"]:
            photo = photo.transpose(Image.Transpose.ROTATE_180)
        traced = None
        if {"amount_numeric", "amount_written"} & set(e["wrong"]):
            u = lab["unit"]
            traced = tr.trace_check(seed, hand_of, donors, variants, u["position"], u["check"], lab["image"])
            sources[e["id"]] = {f: [(c["ch"], c["source"][1] if c["source"] else None)
                                    for c in (traced[0].field(lab[f]) or [])]
                                for f in ("amount_numeric", "amount_written") if lab[f] is not None}
        for f in FIELDS:
            if f in e["wrong"]:
                rows[f].append(row(e, f, photo, steps[e["id"]], traced))
    written = []
    for f, rs in rows.items():
        if rs:
            written += sheets(rs, FIELDS[f][0], out)
    (out / "sources.json").write_text(json.dumps(sources, indent=1))
    print("\n".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
