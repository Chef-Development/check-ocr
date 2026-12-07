"""Review a rendered sample: a contact sheet, full-size copies with labels, and statistics.

Usage:
    python -m checkgen.review --src data/sets/sample --out runs/samples [--sheet 24] [--full 12]

The full-size copies get a second image with every label box drawn on it, to
check that the geometry follows the camera warp.
"""

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from checkgen.amounts import BAND_NAMES, band_of


def read_labels(src: Path):
    return [json.loads(line) for line in (src / "labels.jsonl").read_text().splitlines() if line.strip()]


def name_of(label) -> str:
    u = label["unit"]
    return f"{u['set']}-{u['position']:04d}-{u['check']:02d}"


def image_of(src: Path, label) -> Path:
    return next(src.glob(name_of(label) + ".*g"))


def spread(n_total, k):
    return sorted({int(round(x)) for x in np.linspace(0, n_total - 1, k)})


def contact_sheet(src, labels, path, cols=4, thumb=640):
    font = ImageFont.load_default(size=18)
    cells = []
    for lab in labels:
        im = Image.open(image_of(src, lab)).convert("RGB")
        im.thumbnail((thumb, thumb))
        cell = Image.new("RGB", (thumb, thumb * 3 // 4 + 26), "white")
        cell.paste(im, ((thumb - im.width) // 2, 0))
        caption = f"{name_of(lab)}  {lab['style']['family']}  mismatch={lab['mismatch']}"
        ImageDraw.Draw(cell).text((4, cell.height - 22), caption, fill="black", font=font)
        cells.append(cell)
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * cells[0].height), "gray")
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * thumb, (i // cols) * cell.height))
    sheet.save(path, quality=88)


def overlay(src, lab, path):
    im = Image.open(image_of(src, lab)).convert("RGB")
    d = ImageDraw.Draw(im)
    d.polygon([tuple(p) for p in lab["geometry"]["corners"]], outline=(255, 0, 255), width=3)
    font = ImageFont.load_default(size=16)
    for name, quad in lab["geometry"]["boxes"].items():
        if quad:
            d.polygon([tuple(p) for p in quad], outline=(255, 40, 0), width=2)
            d.text(tuple(quad[0]), name, fill=(255, 40, 0), font=font)
    im.save(path, quality=90)


def _quantiles(values):
    if not values:
        return None
    q = np.percentile(values, [0, 50, 90, 100])
    return {"min": round(float(q[0]), 3), "median": round(float(q[1]), 3), "p90": round(float(q[2]), 3),
            "max": round(float(q[3]), 3), "mean": round(float(np.mean(values)), 3)}


def stats(labels):
    n = len(labels)
    share = lambda c: {k: round(v / n, 4) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}  # noqa: E731
    bands = collections.Counter(band_of(lab["amount_cents"]) for lab in labels)
    both = [lab for lab in labels if lab["amount_written"] is not None]
    cases = collections.defaultdict(collections.Counter)
    for lab in labels:
        for field, style in lab["style"]["case"].items():
            if style:
                cases[field][style] += 1
    borrowed = [lab["style"]["borrowed_letters"] for lab in labels]
    photos = [lab["camera"] for lab in labels if lab["camera"]]
    widths = collections.defaultdict(list)
    for lab in labels:
        widths[lab["style"]["pen"]["kind"]].append(lab["style"]["pen"]["width_mm"])
    out = {
        "checks": n,
        "amount_bands": {b: round(bands[b] / n, 4) for b in BAND_NAMES},
        "mismatch_share_of_checks_with_both_amounts": round(
            sum(lab["mismatch"] is not None for lab in both) / max(1, len(both)), 4),
        "mismatch_kinds": dict(collections.Counter(lab["mismatch"] for lab in labels if lab["mismatch"])),
        "plain_paper_share": round(sum(lab["style"]["family"] == "plain_paper" for lab in labels) / n, 4),
        "families": sorted({lab["style"]["family"] for lab in labels}),
        "borrowed_letters": {"mean_per_check": round(float(np.mean(borrowed)), 3),
                             "share_of_checks_with_any": round(sum(b > 0 for b in borrowed) / n, 4),
                             "max": max(borrowed)},
        "unseen_format": dict(collections.Counter(lab["unseen_format"] for lab in labels if lab["unseen_format"])),
        "unseen_format_share": round(sum(bool(lab["unseen_format"]) for lab in labels) / n, 4),
        "case_styles": {f: dict(c) for f, c in sorted(cases.items())},
        "memo_sources": share(collections.Counter(lab["style"]["memo_source"] for lab in labels)),
        "absent": {f: sum(lab[f] is None for lab in labels)
                   for f in ("date", "payee", "amount_written", "memo")},
        "unsigned": sum(not lab["signature_present"] for lab in labels),
        "check_sizes": dict(collections.Counter(lab["style"]["check_size"] for lab in labels)),
        "inks": dict(collections.Counter(lab["style"]["pen"]["ink"] for lab in labels)),
        "pen_width_mm": {k: _quantiles(v) for k, v in sorted(widths.items())},
        "years": dict(sorted(collections.Counter(lab["date_iso"][:4] for lab in labels if lab["date_iso"]).items())),
    }
    if photos:
        m = len(photos)
        out["camera"] = {
            "surfaces": {k: round(v / m, 4) for k, v in sorted(collections.Counter(p["surface"] for p in photos).items())},
            "check_fill": _quantiles([p["check_fill"] for p in photos]),
            "jpeg_quality": _quantiles([p["jpeg_quality"] for p in photos]),
            "defocus_share": round(sum(p["defocus_px"] is not None for p in photos) / m, 4),
            "motion_share": round(sum(p["motion_px"] is not None for p in photos) / m, 4),
            "upside_down": sum(p["upside_down"] for p in photos),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=int, default=24)
    ap.add_argument("--full", type=int, default=12)
    args = ap.parse_args(argv)
    labels = read_labels(args.src)
    args.out.mkdir(parents=True, exist_ok=True)
    contact_sheet(args.src, [labels[i] for i in spread(len(labels), args.sheet)], args.out / "contact_sheet.jpg")
    full = args.out / "full"
    full.mkdir(exist_ok=True)
    for i in spread(len(labels), args.full):
        lab = labels[(i + 1) % len(labels)]  # offset, so the full-size set differs from the sheet
        img = image_of(args.src, lab)
        shutil.copy(img, full / img.name)
        (full / f"{name_of(lab)}.json").write_text(json.dumps(lab, indent=1, ensure_ascii=False) + "\n")
        overlay(args.src, lab, full / f"{name_of(lab)}.boxes.jpg")
    s = stats(labels)
    (args.out / "stats.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
