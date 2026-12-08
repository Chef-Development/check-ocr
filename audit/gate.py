"""Brief 08's gate: the development checks of report 07's error sheets, drawn by the old generator and
the new one, beside the NIST source of every digit.

    python -m audit.gate trace --out runs/08/gate/new.pkl [--verify]
    python -m audit.gate sheets --old runs/08/gate/old.pkl --new runs/08/gate/new.pkl

`trace` re-renders the checks of runs/07/eval/errors-D.jsonl with whatever generator is on the path
(audit.trace records each character's NIST source and strokes) and keeps, for the figures and the
written amount, every character as drawn on the flat check, and the photo. With --verify the photo
must be byte-identical to the one in data/sets/development: that is how the old generator's trace
(run from a checkout of the old code) is proved to be the set's own.

`sheets` lays out one row per wrong field of report 07, as in brief 07's sheets: the crop the model
read (report 07's rectangle) from the old photo and from the new one, then each digit as a triplet:
NIST source (grey frame), old drawing, new drawing. JPEGs go to runs/08/gate/.
"""

import argparse
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit import sheets as S, trace as tr
from checkgen.check import make_check
from training import crops, evaluate as ev, sets
from training.sets import REPO

OUT = REPO / "runs" / "08" / "gate"
ERRORS = REPO / "runs" / "07" / "eval" / "errors-D.jsonl"
GEN07 = REPO / "runs" / "07" / "generate" / "qwen3-vl-2b" / "development.jsonl"
FIELDS = ("amount_numeric", "amount_written")
# Report 07's 15 fields put down to the generator, and the two characters of development-0023-02.
GENERATOR_FIELDS = [("development-0005-02", "amount_numeric"), ("development-0019-00", "amount_numeric"),
                    ("development-0027-00", "amount_numeric"), ("development-0027-01", "amount_numeric"),
                    ("development-0052-01", "amount_numeric"), ("development-0052-02", "amount_numeric"),
                    ("development-0034-02", "amount_numeric"), ("development-0029-02", "amount_numeric"),
                    ("development-0035-02", "amount_numeric"), ("development-0005-01", "amount_numeric"),
                    ("development-0015-01", "amount_numeric"), ("development-0026-02", "amount_numeric"),
                    ("development-0019-00", "amount_written"), ("development-0052-01", "amount_written"),
                    ("development-0048-00", "amount_written")]
EXTRA = [("development-0023-02", "amount_numeric")]


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def trace(ids, verify):
    labels = {r["id"]: r for r in sets.load("development")}
    units = {i: (labels[i]["unit"]["position"], labels[i]["unit"]["check"]) for i in ids}
    seed, hand_of, donors, variants = tr.load_development({p for p, _ in units.values()})
    out = {}
    for cid, (pos, k) in sorted(units.items()):
        t = tr.Trace()
        with tr.tracing(t):
            c = make_check(seed, "development", pos, k, hand_of[pos], variants[pos], False, donors)
        if verify and c.encoded != Path(labels[cid]["image"]).read_bytes():
            raise AssertionError(f"{cid}: the re-render differs from the set's photo")
        rec = {"photo": c.encoded, "label": {f: c.label[f] for f in FIELDS}, "fields": {}}
        for f in FIELDS:
            chars = t.field(c.label[f]) if c.label[f] else None
            rec["fields"][f] = [{"ch": ch["ch"], "source": ch["source"],
                                 "drawn": png(S.drawn_char(t.flat, ch["segments"], t.pen.width_px, pad=10))}
                                for ch in (chars or [])]
        out[cid] = rec
        print(cid, flush=True)
    return out


def triplets(old_chars, new_chars):
    """One strip: for each digit, NIST source (grey frame), old drawing, new drawing."""
    from checkgen import hands
    tiles = []
    for i, (a, b) in enumerate(zip(old_chars, new_chars)):
        if not a["ch"].isdigit() or a["source"] is None:
            continue
        assert a["ch"] == b["ch"] and a["source"] == b["source"], "old and new drew different sources"
        nist = Image.fromarray(hands._gray(*a["source"])).convert("RGB")
        ys, xs = np.nonzero(np.asarray(nist.convert("L")) < 128)
        if len(ys):
            nist = nist.crop((max(0, xs.min() - 6), max(0, ys.min() - 6), xs.max() + 7, ys.max() + 7))
        imgs = [S.fit(nist, S.DIGIT_H, S.DIGIT_H)] + [S.fit(Image.open(io.BytesIO(c["drawn"])), S.DIGIT_H, S.DIGIT_H)
                                                     for c in (a, b)]
        w = sum(im.width for im in imgs) + 30
        tile = Image.new("RGB", (w, S.DIGIT_H + 34), "white")
        d = ImageDraw.Draw(tile)
        x = 2
        for j, im in enumerate(imgs):
            tile.paste(im, (x, 30))
            if j == 0:
                d.rectangle((x - 1, 29, x + im.width, 30 + im.height), outline=(150, 150, 150))
            x += im.width + 12
        d.text((4, 2), f"{a['ch']}  #{i + 1}", fill=(0, 0, 0), font=S.font(20))
        tiles.append(tile)
    rows, x, row = [], 0, []
    for t in tiles:
        if x + t.width > S.WIDTH - 40 and row:
            rows.append(row)
            row, x = [], 0
        row.append(t)
        x += t.width + 26
    if row:
        rows.append(row)
    strips = []
    for row in rows:
        strip = Image.new("RGB", (S.WIDTH - 40, S.DIGIT_H + 40), "white")
        x = 0
        for t in row:
            strip.paste(t, (x, 0))
            x += t.width + 26
        strips.append(strip)
    return strips


def row(cid, field, old, new, rect, tag):
    """One row: the field's crop from the old and the new photo, and the digit triplets."""
    name = {"amount_numeric": "figures", "amount_written": "words"}[field]
    o, n = old[cid], new[cid]
    lines = [f"{cid}   {name}   [{tag}]", f"label:  {o['label'][field]}"]
    crops_ = [crops.cut(Image.open(io.BytesIO(p["photo"])).convert("RGB"), rect) for p in (o, n)]
    top = Image.new("RGB", (S.WIDTH - 40, S.CROP_H + 70), "white")
    d = ImageDraw.Draw(top)
    for i, t in enumerate(lines):
        d.text((0, 6 + i * 40), t, fill=(20, 60, 160) if i == 0 else (0, 0, 0), font=S.font(26))
    d.text((0, 100), "left: old render (read by report 07)", fill=(0, 0, 0), font=S.font(20))
    d.text((0, 130), "right: new render", fill=(0, 0, 0), font=S.font(20))
    half = (S.WIDTH - 40 - 560) // 2
    x = 560
    for c in crops_:
        c = S.fit(c, half - 20, S.CROP_H + 60)
        top.paste(c, (x, 5))
        d.rectangle((x - 1, 4, x + c.width, 5 + c.height), outline=(200, 0, 0))
        x += half
    parts = [top] + triplets(o["fields"][field], n["fields"][field])
    h = sum(p.height for p in parts) + 30
    out = Image.new("RGB", (S.WIDTH, h), "white")
    y = 10
    for p in parts:
        out.paste(p, (20, y))
        y += p.height
    ImageDraw.Draw(out).line((0, h - 2, S.WIDTH, h - 2), fill=(120, 120, 120), width=2)
    return out


def sheets(old, new):
    errors = [json.loads(line) for line in open(ERRORS)]
    steps = ev.steps_by_check(GEN07)
    tags = {k: "generator (report 07)" for k in GENERATOR_FIELDS}
    tags.update({k: "7 and last 2 (brief 08)" for k in EXTRA})
    rows = {f: [] for f in FIELDS}
    for e in errors:
        for f in FIELDS:
            if f in e["wrong"] or (e["id"], f) in tags:
                task = {"amount_numeric": "amount_numeric_crop", "amount_written": "amount_written_crop"}[f]
                rect = steps[e["id"]][f"D:{task}"]["rect"]
                rows[f].append(row(e["id"], f, old, new, rect, tags.get((e["id"], f), "other cause (report 07)")))
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for f, rs in rows.items():
        name = {"amount_numeric": "figures", "amount_written": "words"}[f]
        for k in range(0, len(rs), 6):
            chunk = rs[k:k + 6]
            sheet = Image.new("RGB", (S.WIDTH, sum(r.height for r in chunk) + 60), "white")
            ImageDraw.Draw(sheet).text(
                (20, 12), f"{name}: rows {k + 1} to {k + len(chunk)} of {len(rs)}   "
                "(each digit: NIST source in grey frame, old drawing, new drawing)", fill=(0, 0, 0), font=S.font(28))
            y = 60
            for r in chunk:
                sheet.paste(r, (0, y))
                y += r.height
            path = OUT / f"{name}-{k // 6 + 1}.jpg"
            sheet.save(path, quality=90)
            paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("trace", "sheets"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--old", type=Path, default=OUT / "old.pkl")
    ap.add_argument("--new", type=Path, default=OUT / "new.pkl")
    args = ap.parse_args(argv)
    if args.command == "trace":
        ids = sorted({json.loads(line)["id"] for line in open(ERRORS)})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(pickle.dumps(trace(ids, args.verify)))
    else:
        old, new = (pickle.loads(p.read_bytes()) for p in (args.old, args.new))
        print("\n".join(map(str, sheets(old, new))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
