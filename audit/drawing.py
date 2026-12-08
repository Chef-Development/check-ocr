"""Brief 08, part 1: how legible the generator's characters are once solid parts are drawn solid.

Every NIST character of the training writers (the samples, writer split, geometry and classifier
of brief 07's audit, audit.legibility) is drawn in these versions:

- original: the NIST image (reference);
- gen-<k>: drawn through the generator's own functions (strokes.from_image with its solid parts
  and marks, handwriting.draw_glyph, pen.fitted, pen.draw_segments / draw_fills / ink_alpha, as
  check.make_check calls them) with
  the warp at k times brief 07's WARP sizes, k in WARP_SIZES, and a plain pen of the training
  set's median width, fitted as a check fits it;
- ceiling-<k>: the cleaned ink mask itself, not thinned and without the pinhole rule, placed,
  slanted and warped exactly as gen-<k> (the same draws, the same centre and scale) and filled.
  What a generator that drew the writer's own ink would reach.
- wgen-<k> (kept from the first pass of this brief): as gen-<k>, but each solid part drawn as its
  whole outline at the writer's weight, the way brief 07's remedy did, instead of its centre
  region inked by the pen. Its sheets showed a heavy writer's blots dwarfing a thin pen's strokes.

    python -m audit.drawing build [--versions ...]
    python -m audit.drawing train [--seeds 4] [--versions ...]
    python -m audit.drawing tables
    python -m audit.drawing counts       # how often solid parts and marks are drawn
"""

import argparse
import json
import math
import sys

import cv2
import numpy as np

from audit import legibility as L
from checkgen import handwriting as hw, pen as pen_mod, strokes
from checkgen.index import REPO

OUT = REPO / "runs" / "08" / "legibility"
WARP_SIZES = (1.0, 0.5, 0.25, 0.0)
SEEDS = 4


def name_of(kind, k):
    return f"{kind}-{k:g}"


def glyph(ctx, k):
    """(segments, solids, fills, fitted pen) of one character drawn by the generator with warp size k."""
    s = ctx.setdefault("gen_strokes", None) or strokes.from_image(ctx["gray"])
    ctx["gen_strokes"] = s
    g = ctx["geometry"]
    size = g.cap * (1 + g.jitter_size)
    segs, solids, fills, _, loop = hw.draw_glyph(s, ctx["label"], size, g.x_ratio, g.width, math.tan(g.slant),
                                                 0.0, 0.0, np.random.default_rng(g.warp_seed), warp_scale=k)
    pen = pen_mod.fitted(L.plain_pen(), size, loop, hw.LOOP_OPEN)
    return segs, solids, fills, pen


def ink(segs, fills, pen, r, solids=()):
    """The pen's opacity along segs and over the solids, plus the marks as they are, on a canvas just
    large enough: what check.make_check draws."""
    pad = pen.width_px + 3
    pts = np.concatenate([segs.reshape(-1, 2)] + [q.reshape(-1, 2) for q in list(fills) + list(solids)])
    d = pts.min(0) - pad
    segs = segs - d
    fills = [q - d for q in fills]
    w, h = (int(math.ceil(v)) for v in pts.max(0) - d + pad)
    canvas = np.full((h * pen_mod.SS, w * pen_mod.SS), 255, np.uint8)
    pen_mod.draw_segments(canvas, segs)
    pen_mod.draw_fills(canvas, [q - d for q in solids])
    filled = None
    if fills:
        filled = np.full_like(canvas, 255)
        pen_mod.draw_fills(filled, fills)
    return pen_mod.ink_alpha(canvas, pen, r, filled)


def v_gen(ctx, k):
    segs, solids, fills, pen = glyph(ctx, k)
    return L.normalize(ink(segs, fills, pen, L.rng_for(ctx["member"], "ink"), solids))


def mask_outlines(mask, up=4):
    """Every outline of a mask, outer and hole, on the pixel edges (pixel centres at integers)."""
    big = cv2.resize(mask.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return [((c[:, 0, :].astype(np.float32) + 0.5) / up - 0.5) for c in contours if len(c) >= 3]


def v_ceiling(ctx, k):
    """The cleaned ink mask, warped and placed as gen-k places the strokes, filled."""
    s = ctx.get("gen_strokes") or strokes.from_image(ctx["gray"])
    ctx["gen_strokes"] = s
    mask = strokes.clean(strokes.binarize(ctx["gray"]))
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if mask.shape != (int(s.height), int(s.width)):
        raise ValueError("the mask and the strokes disagree on the ink box")
    g = ctx["geometry"]
    ch = ctx["label"]
    size = g.cap * (1 + g.jitter_size)
    # The same transform draw_glyph applies: the segments fix the warp's centre; the outlines ride along.
    fake = strokes.Strokes(s.segments, s.width, s.height, s.core, s.loops, tuple(mask_outlines(mask)))
    _, _, polys, _, _ = hw.draw_glyph(fake, ch, size, g.x_ratio, g.width, math.tan(g.slant), 0.0, 0.0,
                                      np.random.default_rng(g.warp_seed), warp_scale=k)
    pts = np.concatenate(polys)
    d = pts.min(0) - 3
    w, h = (int(math.ceil(v)) for v in pts.max(0) - d + 3)
    canvas = np.zeros((h * pen_mod.SS, w * pen_mod.SS), np.uint8)
    cv2.fillPoly(canvas, [np.round((q - d) * pen_mod.SS).astype(np.int32) for q in polys], 255)
    alpha = cv2.resize(canvas.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    return L.normalize(alpha)


VERSIONS = {"original": L.v_original}
for _k in WARP_SIZES:
    VERSIONS[name_of("wgen", _k)] = None   # first pass, results kept; no longer drawable
for _k in WARP_SIZES:
    VERSIONS[name_of("gen", _k)] = lambda c, k=_k: v_gen(c, k)
    VERSIONS[name_of("ceiling", _k)] = lambda c, k=_k: v_ceiling(c, k)
L.VERSIONS.update({k: v for k, v in VERSIONS.items() if k != "original" and v is not None})


# ------------------------------------------------------------------ tables

def accuracies(out=OUT):
    """{alphabet: {version: [accuracy per seed]}}"""
    acc = {}
    for alphabet in L.ALPHABETS:
        if not (out / alphabet / "test_index.npy").exists():
            continue
        res, cls, y, te, meta = L.results(alphabet, out)
        acc[alphabet] = {n: r["acc"] for n, r in res.items()}
    return acc


def chosen_warp(acc, digits_tol=0.10, letters_tol=0.30):
    """The largest warp size within the tolerances of size 0 on every alphabet (points of accuracy)."""
    zero = name_of("gen", 0.0)
    for k in WARP_SIZES:
        ok = True
        for alphabet, tol in (("digits", digits_tol), ("capitals", letters_tol), ("lowercase", letters_tol)):
            a = acc[alphabet]
            if 100 * (np.mean(a[zero]) - np.mean(a[name_of("gen", k)])) > tol:
                ok = False
        if ok:
            return k
    return 0.0


def tables(out=OUT):
    acc = accuracies(out)
    lines = ["| Version | " + " | ".join(acc) + " |", "|---|" + "---|" * len(acc)]
    names = [n for n in VERSIONS if any(n in acc[a] for a in acc)]
    for n in names:
        cells = []
        for a in acc:
            v = acc[a].get(n)
            cells.append("" if not v else f"{100 * np.mean(v):.2f}% (" + ", ".join(f"{100 * x:.2f}" for x in v) + ")")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    summary = {"accuracy": acc}
    if all(name_of("gen", k) in acc.get(a, {}) for k in WARP_SIZES for a in L.ALPHABETS):
        summary["chosen_warp"] = chosen_warp(acc)
        lines.append(f"\nChosen warp size: {summary['chosen_warp']:g}")
    conf = {}
    for alphabet in acc:
        res, cls, y, te, meta = L.results(alphabet, out)
        if "original" in res:
            conf[alphabet] = {n: rows for n, rows in L.confusion_growth(res, cls, y).items()}
    summary["confusions"] = conf
    for alphabet, by in conf.items():
        lines.append(f"\n{alphabet}, confusions that grow most (count in version / in original):")
        for n, rows in by.items():
            lines.append(f"- {n}: " + ", ".join(f"{t}→{p} {c}/{b}" for t, p, c, b in rows))
    text = "\n".join(lines)
    (out / "tables.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(text)


EXPECTED_LOOPS = {"0": 1, "6": 1, "8": 2, "9": 1}


def _count_chunk(samples):
    cv2.setNumThreads(1)
    from checkgen import hands
    out = []
    for alphabet, label, writer, archive, member in samples:
        s = strokes.from_image(hands._gray(archive, member))
        out.append((alphabet, label, len(s.solids) > 0, len(s.fills) > 0, len(s.loops)))
    return out


def counts(workers=7, out=OUT):
    """How often the generator draws solid parts and marks, per alphabet and digit; and how many 0, 6,
    8 and 9 have fewer recorded loops than their class needs (drawn with a solid part, or not)."""
    import collections
    import multiprocessing as mp
    samples = L.sample_list()
    chunks = [samples[i:i + 2000] for i in range(0, len(samples), 2000)]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.map(_count_chunk, chunks) for r in part]
    c = collections.Counter()
    for alphabet, label, solid, mark, loops in rows:
        c[(alphabet, "samples")] += 1
        c[(alphabet, "with a solid part")] += solid
        c[(alphabet, "with a mark")] += mark
        if alphabet == "digits":
            c[(label, "samples")] += 1
            c[(label, "with a solid part")] += solid
            if label in EXPECTED_LOOPS and loops < EXPECTED_LOOPS[label]:
                c[(label, "lacks a loop")] += 1
                c[(label, "lacks a loop, drawn with a solid part")] += solid
    res = {f"{k[0]}: {k[1]}": v for k, v in sorted(c.items())}
    (out / "counts.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("build", "train", "tables", "counts"))
    ap.add_argument("--versions", nargs="*", default=["original"] + [name_of("gen", k) for k in WARP_SIZES])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--alphabets", nargs="*", default=list(L.ALPHABETS))
    args = ap.parse_args(argv)
    if args.command == "build":
        L.build(args.versions, args.workers, out=OUT)
    elif args.command == "train":
        L.train(args.versions, args.seeds, args.epochs, out=OUT, alphabets=tuple(args.alphabets))
    elif args.command == "counts":
        counts(args.workers)
    else:
        tables()
    return 0


if __name__ == "__main__":
    sys.exit(main())
