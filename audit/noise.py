"""Label noise in NIST (brief 07, part 2.4): the classifier's confident mistakes on original images.

    python -m audit.noise [--threshold 0.99]

For each alphabet, the test writers' original images that the classifiers trained on original
images (mean of their seeds) read as another class with at least `threshold` confidence. They
are laid out on sheets under runs/07/legibility/noise/, with the NIST label and the classifier's
reading, so each can be judged by eye: wrong label, unreadable, or the classifier's mistake.
"""

import argparse
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit import legibility as L
from checkgen import hands

FONT = L.REPO / "data" / "fonts" / "DejaVuSansMono" / "DejaVuSansMono.ttf"
COLS = 10
TILE = 150


def confident_mistakes(alphabet, threshold):
    res, cls, y, te, meta = L.results(alphabet)
    p = res["original"]["mean_probs"]
    pred, conf = p.argmax(1), p.max(1)
    wrong = np.nonzero((pred != y) & (conf >= threshold))[0]
    wrong = wrong[np.argsort(-conf[wrong])]
    members = np.asarray(meta["members"])[te]
    rows = [{"member": str(members[i]), "label": cls[y[i]], "read": cls[pred[i]], "confidence": float(conf[i])}
            for i in wrong]
    errors = int((pred != y).sum())
    return rows, len(y), errors


def sheet(rows, path, archive):
    font = ImageFont.truetype(str(FONT), 22)
    n = len(rows)
    img = Image.new("RGB", (COLS * TILE, max(1, -(-n // COLS)) * (TILE + 30)), "white")
    d = ImageDraw.Draw(img)
    for k, r in enumerate(rows):
        g = Image.fromarray(hands._gray(archive, r["member"])).convert("RGB")
        arr = np.asarray(g.convert("L"))
        ys, xs = np.nonzero(arr < 128)
        if len(ys):
            g = g.crop((max(0, xs.min() - 8), max(0, ys.min() - 8), xs.max() + 9, ys.max() + 9))
        s = min((TILE - 10) / g.width, (TILE - 10) / g.height)
        g = g.resize((max(1, int(g.width * s)), max(1, int(g.height * s))))
        x, y = (k % COLS) * TILE, (k // COLS) * (TILE + 30)
        img.paste(g, (x + 5, y + 30))
        d.text((x + 5, y + 2), f"{k + 1}: {r['label']}>{r['read']}", fill=(160, 0, 0), font=font)
        d.rectangle((x, y, x + TILE - 1, y + TILE + 29), outline=(200, 200, 200))
    img.save(path, quality=90)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.99)
    ap.add_argument("--max-per-sheet", type=int, default=100)
    args = ap.parse_args(argv)
    out = L.OUT / "noise"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    archive = "data/raw/nist-sd19/by_write.zip"
    for alphabet in L.ALPHABETS:
        rows, n, errors = confident_mistakes(alphabet, args.threshold)
        summary[alphabet] = {"test_samples": n, "errors": errors, "confident_mistakes": len(rows), "rows": rows}
        for k in range(0, min(len(rows), 3 * args.max_per_sheet), args.max_per_sheet):
            sheet(rows[k:k + args.max_per_sheet], out / f"{alphabet}-{k // args.max_per_sheet + 1}.jpg", archive)
        print(alphabet, n, errors, len(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
