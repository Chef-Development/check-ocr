"""Can the generator's drawn characters still be read? (brief 07, part 2)

Every NIST character of the training writers is drawn in several versions:

- original: the NIST image itself;
- strokes: reduced to strokes (checkgen.strokes) and re-inked with a plain pen, no warp;
- warp: the same, drawn as compose_print draws one character: the per-sample warp, the writer's
  slant and width, the size jitter; a plain pen;
- ballpoint, gel, felt: the warp version with a pen of that kind drawn as sample_pen draws it
  (width, density, grain, felt blur), fitted as the generator fits it;
- thinnest, thickest: the warp version with the thinnest and thickest pen the training set uses
  (its 1st and 99th width percentiles), fitted.

Remedies and diagnostic versions (part 2.2) are further entries of VERSIONS.

"Plain pen": an even stroke of the training set's median width, full density, no grain, fitted to
the character (under an eighth of its cap height; thin enough to keep its smallest loop open), the
rules checkgen.pen.fitted applies to a whole check.

Every version is normalised the same way: the ink is cropped to its box, scaled to fit SIZE_FIT
pixels on its long side (area averaging) and centred on a SIZE x SIZE canvas, about the size of a
figure on the photo the model reads.

Writers are split by a hash of their ID into the ones a classifier is trained on (FIT_SHARE) and
the ones it is tested on, so the test measures reading unseen hands. Every version uses the same
samples, and the geometry of a sample (warp, slant, size) is drawn once and shared by every
version that warps, so versions differ only in what they are named for.

    python -m audit.legibility build [--workers 7] [--versions ...]
    python -m audit.legibility train [--seeds 2] [--versions ...]
    python -m audit.legibility tables
"""

import argparse
import collections
import csv
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from checkgen import handwriting as hw
from checkgen import hands, pen as pen_mod, strokes
from checkgen.index import COLUMNS, REPO

OUT = REPO / "runs" / "07" / "legibility"
SIZE, SIZE_FIT = 32, 28
FIT_SHARE = 0.75
ALPHABETS = {"digits": "digit", "capitals": "upper", "lowercase": "lower"}
DPI = 300
MM = DPI / 25.4
# Training pens (labels of the training set): median, 1st and 99th percentile widths, in mm.
PLAIN_MM, THINNEST_MM, THICKEST_MM = 0.38, 0.25, 0.59
# The capital height a hand-printed field is written at, in check pixels: style.cap_px times the
# field's size range (figures 1.0-1.15, written amount and payee 0.85-1.05).
CAP_RANGE = {"digit": (36 * 1.0, 56 * 1.15), "upper": (36 * 0.85, 56 * 1.05), "lower": (36 * 0.85, 56 * 1.05)}


# ------------------------------------------------------------------ samples

def fit_writer(writer: str) -> bool:
    """Whether a writer's samples train the classifier (else they test it)."""
    digest = hashlib.sha256(f"legibility:{writer}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < FIT_SHARE


def training_writers(manifest=REPO / "data" / "manifests" / "training.csv"):
    return {r["writer_id"] for r in hands.read_manifest(manifest) if r["dataset"] == "nist_sd19"}


def sample_list(index=REPO / "data" / "index" / "handwriting.csv", writers=None):
    """[(alphabet, label, writer, archive, member)] of the training writers' digit and alphabet boxes."""
    writers = training_writers() if writers is None else writers
    fields = {v: k for k, v in ALPHABETS.items()}
    col = {c: i for i, c in enumerate(COLUMNS)}
    out = []
    with open(index, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[col["dataset"]] != "nist_sd19" or row[col["writer_id"]] not in writers:
                continue
            field = row[col["field"]]
            if field in fields:
                out.append((fields[field], row[col["label"]], row[col["writer_id"]], row[col["archive"]],
                            row[col["member"]]))
    out.sort(key=lambda s: (s[0], s[2], s[4]))
    return out


def rng_for(member, purpose):
    digest = hashlib.sha256(f"legibility:{member}:{purpose}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


# ------------------------------------------------------------------ drawing

def normalize(ink: np.ndarray, size=SIZE, fit=SIZE_FIT, level=0.15) -> np.ndarray:
    """uint8 size x size: the ink (0 to 1) cropped to its box, scaled to fit, centred."""
    out = np.zeros((size, size), np.uint8)
    if ink.max() <= 0:
        return out
    ys, xs = np.nonzero(ink >= level * ink.max())
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    s = fit / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.clip(small * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def ink_of(gray: np.ndarray) -> np.ndarray:
    return 1.0 - gray.astype(np.float32) / 255.0


@dataclasses.dataclass(frozen=True)
class Geometry:
    """How compose_print draws one character: size, slant, width, x-height, and the warp's draws."""
    cap: float
    slant: float
    width: float
    x_ratio: float
    jitter_size: float
    warp_seed: int


def geometry_for(member, field) -> Geometry:
    r = rng_for(member, "geometry")
    style = hw.sample_style(r)
    lo, hi = CAP_RANGE[field]
    return Geometry(cap=float(r.uniform(lo, hi)), slant=float(style.slant + r.normal(0, style.jitter_slant)),
                    width=style.width, x_ratio=style.x_ratio, jitter_size=float(r.normal(0, style.jitter_size)),
                    warp_seed=int(r.integers(2 ** 31)))


def place(s: strokes.Strokes, ch: str, g: Geometry, warp=True, slant=True):
    """(segments in check pixels, y down, cap size, smallest loop in check pixels) for one character."""
    size = g.cap * (1 + g.jitter_size) if warp else g.cap
    top, bottom = hw._metrics(ch, g.x_ratio)
    scale = (top - bottom) * size / max(s.height, 1.0)
    if warp:
        local = hw.warp(s.segments, max(s.width, s.height), np.random.default_rng(g.warp_seed))
    else:
        local = s.segments.astype(np.float32).copy()
    local[..., 1] = s.height - local[..., 1]
    sx = scale * (g.width if warp else 1.0)
    shear = math.tan(g.slant) if (warp and slant) else 0.0
    segs = hw._place(local, sx, scale, 0.0, 0.0, shear)
    loop = s.loops[0] * scale * (min(1.0, g.width) if warp else 1.0) if s.loops else math.inf
    return segs, size, loop


def plain_pen(width_mm=PLAIN_MM, kind="ballpoint") -> pen_mod.Pen:
    return pen_mod.Pen("black", (0.0, 0.0, 0.0), kind, width_mm * MM, 1.0, 0.0)


def kind_pen(kind, r) -> pen_mod.Pen:
    """A pen of one kind, drawn as sample_pen draws it."""
    lo, hi = pen_mod.WIDTH_MM[kind]
    width = float(r.uniform(lo, hi)) * MM
    density = float(r.uniform(0.78, 0.95) if kind == "ballpoint" else r.uniform(0.88, 1.0))
    grain = float(r.uniform(0.15, 0.45) if kind == "ballpoint" else r.uniform(0.0, 0.12))
    return pen_mod.Pen("black", (0.0, 0.0, 0.0), kind, width, density, grain)


def fit_pen(pen, cap, loop, loop_open=hw.LOOP_OPEN, per_cap=pen_mod.STROKE_PER_CAP):
    finest = pen_mod.FINEST_MM * MM
    return dataclasses.replace(pen, width_px=float(min(pen.width_px, cap * per_cap, max(finest, loop / loop_open))))


def ink(segs: np.ndarray, pen: pen_mod.Pen, r=None) -> np.ndarray:
    """The opacity of the pen drawn along the segments, on a canvas just large enough."""
    pad = pen.width_px + 3
    segs = segs.copy()
    segs[..., 0] -= segs[..., 0].min() - pad
    segs[..., 1] -= segs[..., 1].min() - pad
    w = int(math.ceil(segs[..., 0].max() + pad))
    h = int(math.ceil(segs[..., 1].max() + pad))
    canvas = np.full((h * pen_mod.SS, w * pen_mod.SS), 255, np.uint8)
    pen_mod.draw_segments(canvas, segs)
    return pen_mod.ink_alpha(canvas, pen, r if r is not None else np.random.default_rng(0))


# ------------------------------------------------------------------ versions

def _strokes(ctx, **kw):
    key = ("strokes", tuple(sorted(kw.items())))
    if key not in ctx:
        ctx[key] = from_image(ctx["gray"], **kw)
    return ctx[key]


def from_image(gray, fill=True, min_share=0.02):
    """strokes.from_image for one character, with the steps the remedies may switch off."""
    raw = strokes.binarize(gray)
    mask = strokes.clean(raw, min_share=min_share)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError("no ink in the sample")
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    skel = strokes.thin(mask)
    if fill:
        filled = strokes.fill_pinholes(mask, mask.sum() / max(1, skel.sum()))
        if filled.sum() != mask.sum():
            skel_filled = strokes.thin(filled)
            if skel_filled.any():
                mask, skel = filled, skel_filled
    h, w = mask.shape
    return strokes.Strokes(strokes.skeleton_segments(skel), float(w), float(h), (0, h), strokes.loop_sizes(skel))


def v_original(ctx):
    return normalize(ink_of(ctx["gray"]))


def _drawn(ctx, pen_fn, warp=True, fit=True, stroke_kw=None, loop_open=hw.LOOP_OPEN, per_cap=pen_mod.STROKE_PER_CAP):
    s = _strokes(ctx, **(stroke_kw or {}))
    segs, cap, loop = place(s, ctx["label"], ctx["geometry"], warp=warp)
    pen = pen_fn(ctx)
    if fit:
        pen = fit_pen(pen, cap, loop, loop_open, per_cap)
    return normalize(ink(segs, pen, rng_for(ctx["member"], "ink")))


VERSIONS = {
    "original": v_original,
    "strokes": lambda c: _drawn(c, lambda _: plain_pen(), warp=False),
    "warp": lambda c: _drawn(c, lambda _: plain_pen()),
    "ballpoint": lambda c: _drawn(c, lambda c: kind_pen("ballpoint", rng_for(c["member"], "pen"))),
    "gel": lambda c: _drawn(c, lambda c: kind_pen("gel", rng_for(c["member"], "pen"))),
    "felt": lambda c: _drawn(c, lambda c: kind_pen("felt", rng_for(c["member"], "pen"))),
    "thinnest": lambda c: _drawn(c, lambda _: plain_pen(THINNEST_MM)),
    "thickest": lambda c: _drawn(c, lambda _: plain_pen(THICKEST_MM)),
}
MAIN_VERSIONS = tuple(VERSIONS)


def v_mask(ctx):
    """Diagnostic: the binarised, cleaned ink mask, before any thinning."""
    return normalize(strokes.clean(strokes.binarize(ctx["gray"])).astype(np.float32))


def v_source_width(ctx):
    """Diagnostic: the generator's strokes, unwarped, re-inked at the source's own scale and stroke width."""
    s = _strokes(ctx)
    mask = strokes.clean(strokes.binarize(ctx["gray"]))
    width = mask.sum() / max(1, strokes.thin(mask).sum())
    segs = s.segments.astype(np.float32).copy()
    return normalize(ink(segs, plain_pen(width / MM)))


DIAGNOSTIC_VERSIONS = {
    "mask": v_mask,
    "source_width": v_source_width,
    "no_fill": lambda c: _drawn(c, lambda _: plain_pen(), warp=False, stroke_kw={"fill": False}),
}
VERSIONS.update(DIAGNOSTIC_VERSIONS)


def render(sample, names):
    """{version: uint8 image} for one sample (None for a version that fails)."""
    alphabet, label, writer, archive, member = sample
    ctx = {"gray": hands._gray(archive, member), "label": label, "member": member,
           "geometry": geometry_for(member, ALPHABETS[alphabet])}
    out = {}
    for name in names:
        try:
            out[name] = VERSIONS[name](ctx)
        except ValueError:
            out[name] = None
    return out


# ------------------------------------------------------------------ building the image sets

def _render_chunk(job):
    samples, names = job
    cv2.setNumThreads(1)
    imgs = {n: np.zeros((len(samples), SIZE, SIZE), np.uint8) for n in names}
    ok = np.ones(len(samples), bool)
    for i, s in enumerate(samples):
        got = render(s, names)
        for n in names:
            if got[n] is None:
                ok[i] = False
            else:
                imgs[n][i] = got[n]
    return imgs, ok


def build(names, workers, out=OUT):
    """Render the named versions of every sample to out/<alphabet>/<version>.npy, with meta.json."""
    samples = sample_list()
    t0 = time.time()
    for alphabet in ALPHABETS:
        chosen = [s for s in samples if s[0] == alphabet]
        folder = out / alphabet
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            meta = {"labels": [s[1] for s in chosen], "writers": [s[2] for s in chosen],
                    "members": [s[4] for s in chosen], "fit": [fit_writer(s[2]) for s in chosen]}
            meta_path.write_text(json.dumps(meta))
        todo = [n for n in names if not (folder / f"{n}.npy").exists()]
        if not todo:
            continue
        chunks = [(chosen[i:i + 500], todo) for i in range(0, len(chosen), 500)]
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_render_chunk, chunks, chunksize=1)
        ok = np.concatenate([p[1] for p in parts])
        for n in todo:
            np.save(folder / f"{n}.npy", np.concatenate([p[0][n] for p in parts]))
        okp = folder / "ok.npy"
        np.save(okp, ok & np.load(okp) if okp.exists() else ok)
        print(f"{alphabet}: {len(chosen)} samples, versions {todo}, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ the classifier

def classes(alphabet, labels):
    return sorted(set(labels))


def net(n_classes):
    import torch.nn as nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    return nn.Sequential(*block(1, 32), *block(32, 32), nn.MaxPool2d(2),
                         *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
                         *block(64, 128), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n_classes))


def fit_and_test(x_fit, y_fit, x_test, n_classes, seed, epochs=10, batch=256, device="cuda"):
    """Train a small CNN on x_fit and return the softmax over x_test (float32 numpy)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = net(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(len(x_fit) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    xf = torch.from_numpy(x_fit).to(device)
    yf = torch.from_numpy(y_fit).long().to(device)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(xf), generator=g).to(device)
        for i in range(0, len(xf), batch):
            idx = order[i:i + batch]
            xb = xf[idx].float().unsqueeze(1) / 255.0
            # Shift by up to two pixels, the slack of the normalisation.
            dx, dy = (int(v) for v in torch.randint(-2, 3, (2,), generator=g))
            xb = torch.roll(xb, (dy, dx), (2, 3))
            loss = F.cross_entropy(model(xb), yf[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    xt = torch.from_numpy(x_test).to(device)
    probs = []
    with torch.no_grad():
        for i in range(0, len(xt), 2048):
            probs.append(F.softmax(model(xt[i:i + 2048].float().unsqueeze(1) / 255.0), 1).cpu().numpy())
    return np.concatenate(probs)


def load_alphabet(alphabet, out=OUT):
    folder = out / alphabet
    meta = json.loads((folder / "meta.json").read_text())
    ok = np.load(folder / "ok.npy")
    labels = np.asarray(meta["labels"])
    cls = classes(alphabet, meta["labels"])
    y = np.searchsorted(np.asarray(cls), labels)
    fit = np.asarray(meta["fit"])
    return meta, ok, cls, y, fit


def train(names, seeds, epochs, out=OUT, alphabets=tuple(ALPHABETS)):
    """Fit one classifier per alphabet, version and seed; save the test softmax per run."""
    for alphabet in alphabets:
        meta, ok, cls, y, fit = load_alphabet(alphabet, out)
        tr, te = np.nonzero(ok & fit)[0], np.nonzero(ok & ~fit)[0]
        np.save(out / alphabet / "test_index.npy", te)
        for name in names:
            x = np.load(out / alphabet / f"{name}.npy")
            for seed in range(seeds):
                path = out / alphabet / f"probs-{name}-{seed}.npy"
                if path.exists():
                    continue
                t0 = time.time()
                p = fit_and_test(x[tr], y[tr], x[te], len(cls), seed, epochs)
                np.save(path, p.astype(np.float16))
                acc = float((p.argmax(1) == y[te]).mean())
                print(f"{alphabet} {name} seed {seed}: {acc:.4f} ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ tables

def results(alphabet, out=OUT):
    """{version: {"acc": [per seed], "pred": majority prediction of seed 0, "conf": confidence}}."""
    meta, ok, cls, y, fit = load_alphabet(alphabet, out)
    te = np.load(out / alphabet / "test_index.npy")
    res = {}
    for path in sorted((out / alphabet).glob("probs-*-*.npy")):
        name, seed = path.stem[len("probs-"):].rsplit("-", 1)
        p = np.load(path).astype(np.float32)
        r = res.setdefault(name, {"acc": [], "probs": []})
        r["acc"].append(float((p.argmax(1) == y[te]).mean()))
        r["probs"].append(p)
    for r in res.values():
        r["mean_probs"] = np.mean(r["probs"], 0)
        r["pred"] = r["mean_probs"].argmax(1)
    return res, cls, y[te], te, meta


def confusion_growth(res, cls, y, base="original", top=6):
    """{version: [(true, read as, count in version, count in base)]}: the pairs whose count grew most."""
    out = {}
    def counts(pred):
        c = collections.Counter()
        for t, p in zip(y, pred):
            if t != p:
                c[(cls[t], cls[p])] += 1
        return c
    b = counts(res[base]["pred"])
    for name, r in res.items():
        if name == base:
            continue
        c = counts(r["pred"])
        grown = sorted(c, key=lambda k: c[k] - b.get(k, 0), reverse=True)[:top]
        out[name] = [(t, p, c[(t, p)], b.get((t, p), 0)) for t, p in grown]
    return out


def tables(out=OUT):
    lines, summary = [], {}
    for alphabet in ALPHABETS:
        res, cls, y, te, meta = results(alphabet, out)
        if not res:
            continue
        n = len(y)
        lines.append(f"### {alphabet} ({n} test samples, {len(set(np.asarray(meta['writers'])[te]))} unseen writers)\n")
        lines.append("| Version | Accuracy (mean of seeds) | Seeds | Error | Error vs original |")
        lines.append("|---|---|---|---|---|")
        base = 1 - np.mean(res["original"]["acc"]) if "original" in res else None
        for name in list(VERSIONS):
            if name not in res:
                continue
            acc = float(np.mean(res[name]["acc"]))
            err = 1 - acc
            rel = f"{err / base:.2f}x" if base else ""
            seeds = ", ".join(f"{a:.4f}" for a in res[name]["acc"])
            lines.append(f"| {name} | {100 * acc:.2f}% | {seeds} | {100 * err:.2f}% | {rel} |")
            summary.setdefault(alphabet, {})[name] = {"acc": acc, "seeds": res[name]["acc"]}
        lines.append("")
        if "original" in res:
            lines.append("Confusions that grow most (true → read as: count in version / in original):\n")
            for name, rows in confusion_growth(res, cls, y).items():
                lines.append(f"- **{name}:** " + ", ".join(f"{t}→{p} {c}/{b}" for t, p, c, b in rows))
            lines.append("")
    if (out / "digits").exists():
        sl = string_legibility(out)
        lines.append("Expected share of the 165 standard development figure strings with every digit read right:\n")
        lines += [f"- {n}: {100 * v:.1f}%" for n, v in sl.items()]
        lines.append("")
        summary["figure_strings"] = sl
        if (out / "loops.json").exists():
            ra = reject_analysis(out)
            summary["reject"] = ra
            lines.append("Digit error when samples that lack a loop are skipped (test writers):\n")
            lines.append("| Version | " + " | ".join(ra) + " |")
            lines.append("|---|" + "---|" * len(ra))
            for n in ra["none"]["error"]:
                lines.append(f"| {n} | " + " | ".join(f"{100 * ra[k]['error'][n]:.2f}%" for k in ra) + " |")
            lines.append("")
            lines.append("Skipped: " + ", ".join(f"{k} {v['skipped']} ({100 * v['share_of_0689']:.1f}% of 0, 6, 8, 9)"
                                                for k, v in ra.items()))
    text = "\n".join(lines)
    (out / "tables.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("build", "train", "tables"))
    ap.add_argument("--versions", nargs="*", default=list(VERSIONS))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--alphabets", nargs="*", default=list(ALPHABETS))
    args = ap.parse_args(argv)
    if args.command == "build":
        build(args.versions, args.workers)
    elif args.command == "train":
        train(args.versions, args.seeds, args.epochs, alphabets=tuple(args.alphabets))
    else:
        tables()
    return 0



# ------------------------------------------------------------------ where loops are lost (part 2.2)

EXPECTED_LOOPS = {"0": 1, "6": 1, "8": 2, "9": 1}


def holes(mask, min_area=1):
    """Number of background regions the ink encloses (4-connected), of at least min_area pixels."""
    labels, n = strokes._holes(mask)
    if n <= 2:
        return 0
    areas = np.bincount(labels.ravel(), minlength=n)[2:]
    return int((areas >= min_area).sum())


def loop_steps(sample):
    """How many loops a digit has at each step of the generator, and in its normalised images.

    source: holes in the binarised, cleaned NIST image; filled: after the pinhole rule;
    skeleton: loops the generator records; drawn: holes in the warped, plain-pen drawing at the
    check's resolution (at least a pen width square); seen_*: holes in the 32-pixel images of the
    original and of the drawing (ink above half).
    """
    alphabet, label, writer, archive, member = sample
    gray = hands._gray(archive, member)
    mask = strokes.clean(strokes.binarize(gray))
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    skel = strokes.thin(mask)
    width = mask.sum() / max(1, skel.sum())
    filled = strokes.fill_pinholes(mask, width)
    s = from_image(gray)
    g = geometry_for(member, "digit")
    segs, cap, loop = place(s, label, g)
    pen = fit_pen(plain_pen(), cap, loop)
    alpha = ink(segs, pen)
    return {"source": holes(mask), "filled": holes(filled), "skeleton": len(s.loops),
            "drawn": holes(alpha > 0.5, max(1.0, 0.5 * pen.width_px ** 2)),
            "seen_original": holes(normalize(ink_of(gray)) >= 128),
            "seen_drawn": holes(normalize(alpha) >= 128),
            "stroke_px": float(width), "pen_px": float(pen.width_px), "cap_px": float(cap)}


def _loop_chunk(samples):
    cv2.setNumThreads(1)
    return [loop_steps(s) for s in samples]


def loop_table(workers=6, out=OUT):
    """Loop counts at each step for the test writers' 0, 6, 8 and 9; written to out/loops.json."""
    samples = [s for s in sample_list() if s[0] == "digits" and s[1] in EXPECTED_LOOPS and not fit_writer(s[2])]
    chunks = [samples[i:i + 400] for i in range(0, len(samples), 400)]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.map(_loop_chunk, chunks) for r in part]
    for s, r in zip(samples, rows):
        r["label"], r["member"] = s[1], s[4]
    (out / "loops.json").write_text(json.dumps(rows))
    return rows


# ------------------------------------------------------------------ remedies (part 2.2), inside the audit only

def solid_parts(gray, fill=True, depth=0.75, min_area=2.0):
    """Polygons (source pixels, the strokes' frame) of the parts of the ink much thicker than a stroke.

    Thinning turns a loop filled with ink, or a blot, into a line. These parts are where the ink
    reaches deeper than `depth` stroke widths from its edge, grown back to the ink's edge; a part
    smaller than min_area stroke widths squared is ignored.
    """
    mask = strokes.clean(strokes.binarize(gray))
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    width = mask.sum() / max(1, strokes.thin(mask).sum())
    if fill:
        mask = strokes.fill_pinholes(mask, width)
    m8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(np.pad(m8, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    core = (dist > depth * width).astype(np.uint8)
    if not core.any():
        return [], width
    r = max(1, int(round(depth * width)))
    grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & m8
    contours, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = [c[:, 0, :].astype(np.float32) for c in contours if cv2.contourArea(c) >= min_area * width ** 2]
    return polys, width


def warp_with(segs, extra_points, size, r):
    """hw.warp of segs, applying the same transform to extra points (its centre comes from segs alone)."""
    out = segs.astype(np.float64).reshape(-1, 2)
    centre = (out.min(0) + out.max(0)) / 2
    pts = [out] + [np.asarray(p, np.float64) for p in extra_points]
    sizes = [len(p) for p in pts]
    p = np.concatenate(pts) - centre
    a = math.radians(float(r.normal(0, hw.WARP["rotation_deg"])))
    sx = 1 + float(r.normal(0, hw.WARP["stretch"]))
    sh = float(r.normal(0, hw.WARP["shear"]))
    m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[sx, sh], [0, 1]])
    p = p @ m.T
    u = p / max(size, 1.0)
    for _ in range(hw.WARP["waves"]):
        f = r.uniform(0.5, 1.5, 2) * 2 * math.pi
        phase = r.uniform(0, 2 * math.pi, 2)
        amp = r.normal(0, hw.WARP["wave"] / math.sqrt(hw.WARP["waves"]), 2) * size
        p[:, 0] += amp[0] * np.sin(u[:, 0] * f[0] + u[:, 1] * f[1] + phase[0])
        p[:, 1] += amp[1] * np.sin(u[:, 1] * f[0] - u[:, 0] * f[1] + phase[1])
    p += centre
    parts = np.split(p, np.cumsum(sizes)[:-1])
    return parts[0].reshape(segs.shape).astype(np.float32), [q.astype(np.float32) for q in parts[1:]]


def ink_with_polys(segs, polys, pen, r):
    """ink(), with polygons filled as ink too (each is drawn, like a line, as the pen's reach around it)."""
    pad = pen.width_px + 3
    allx = np.concatenate([segs[..., 0].ravel()] + [p[:, 0] for p in polys])
    ally = np.concatenate([segs[..., 1].ravel()] + [p[:, 1] for p in polys])
    dx, dy = allx.min() - pad, ally.min() - pad
    segs = segs.copy()
    segs[..., 0] -= dx
    segs[..., 1] -= dy
    w, h = int(math.ceil(allx.max() - dx + pad)), int(math.ceil(ally.max() - dy + pad))
    canvas = np.full((h * pen_mod.SS, w * pen_mod.SS), 255, np.uint8)
    pen_mod.draw_segments(canvas, segs)
    if polys:
        pts = [np.round((p - [dx, dy]) * pen_mod.SS).astype(np.int32) for p in polys]
        cv2.fillPoly(canvas, pts, 0)
    return pen_mod.ink_alpha(canvas, pen, r)


def v_solid(ctx, fill=True):
    """Remedy: the warp version, with the solid parts of the source drawn solid."""
    s = _strokes(ctx, **({} if fill else {"fill": False}))
    polys, width = solid_parts(ctx["gray"], fill=fill)
    g, ch = ctx["geometry"], ctx["label"]
    size = g.cap * (1 + g.jitter_size)
    top, bottom = hw._metrics(ch, g.x_ratio)
    scale = (top - bottom) * size / max(s.height, 1.0)
    pen = fit_pen(plain_pen(), size, s.loops[0] * scale * min(1.0, g.width) if s.loops else math.inf)
    # Shrink each solid part by the pen's reach, measured in source pixels, so the drawn part keeps its size.
    reach = pen.width_px / 2 / max(scale, 1e-6)
    shrunk = []
    for p in polys:
        c = p.mean(0)
        d = np.linalg.norm(p - c, axis=1, keepdims=True)
        shrunk.append(c + (p - c) * np.clip((d - reach) / np.maximum(d, 1e-6), 0.2, 1.0))
    local, local_polys = warp_with(s.segments, shrunk, max(s.width, s.height), np.random.default_rng(g.warp_seed))
    local[..., 1] = s.height - local[..., 1]
    shear = math.tan(g.slant)
    segs = hw._place(local, scale * g.width, scale, 0.0, 0.0, shear)
    placed_polys = []
    for p in local_polys:
        q = p.copy()
        q[:, 1] = s.height - q[:, 1]
        placed_polys.append(hw._place(q[None], scale * g.width, scale, 0.0, 0.0, shear)[0])
    return normalize(ink_with_polys(segs, placed_polys, pen, rng_for(ctx["member"], "ink")))


REMEDY_VERSIONS = {
    # The pinhole rule off: small holes stay loops.
    "r_no_fill": lambda c: _drawn(c, lambda _: plain_pen(), stroke_kw={"fill": False}),
    # Solid parts of the source drawn solid (filled loops and blots keep their shape).
    "r_solid": v_solid,
    # Both.
    "r_solid_no_fill": lambda c: v_solid(c, fill=False),
    # A pen fitted harder: loops at least three pen widths across, the stroke under a tenth of the cap.
    "r_thin_pen": lambda c: _drawn(c, lambda _: plain_pen(), loop_open=3.0, per_cap=0.1),
    # No warp at all, but slant and width kept (the warp's share of the loss).
    "r_no_warp": lambda c: _drawn_nowarp_slant(c),
}


def _drawn_nowarp_slant(ctx):
    s = _strokes(ctx)
    g = dataclasses.replace(ctx["geometry"])
    size = g.cap * (1 + g.jitter_size)
    top, bottom = hw._metrics(ctx["label"], g.x_ratio)
    scale = (top - bottom) * size / max(s.height, 1.0)
    local = s.segments.astype(np.float32).copy()
    local[..., 1] = s.height - local[..., 1]
    segs = hw._place(local, scale * g.width, scale, 0.0, 0.0, math.tan(g.slant))
    loop = s.loops[0] * scale * min(1.0, g.width) if s.loops else math.inf
    pen = fit_pen(plain_pen(), size, loop)
    return normalize(ink(segs, pen, rng_for(ctx["member"], "ink")))


VERSIONS.update(REMEDY_VERSIONS)


# ------------------------------------------------------------------ what the digit errors mean for a figures string

def figure_strings():
    """The digits of every standard development check's figures (labels only)."""
    from training import sets as tsets
    return [[c for c in r["amount_numeric"] if c.isdigit()] for r in tsets.load("development")
            if not tsets.is_plain_paper(r) and r["amount_numeric"]]


def string_legibility(out=OUT):
    """{version: expected share of development figure strings whose every digit is read right}."""
    res, cls, y, te, meta = results("digits", out)
    strings = figure_strings()
    out_ = {}
    for name, r in res.items():
        acc = {cls[k]: float((r["pred"][y == k] == k).mean()) for k in range(len(cls))}
        out_[name] = float(np.mean([np.prod([acc[d] for d in digits]) for digits in strings]))
    return out_


def reject_analysis(out=OUT):
    """Digit error with and without the samples a loop rule would skip (test writers).

    Rules: "generator": skip a 0, 6, 8 or 9 whose generator strokes (pinhole rule on) have fewer loops
    than the class needs; "source": skip one whose own image (no pinhole rule) has fewer.
    """
    res, cls, y, te, meta = results("digits", out)
    loops = {r["member"]: r for r in json.loads((out / "loops.json").read_text())}
    members = np.asarray(meta["members"])[te]
    labels = np.asarray(cls)[y]
    def skip(rule):
        key = {"generator": "skeleton", "source": "source"}[rule]
        return np.array([lab in EXPECTED_LOOPS and loops[m][key] < EXPECTED_LOOPS[lab]
                         for m, lab in zip(members, labels)])
    table = {}
    for rule in ("none", "generator", "source"):
        drop = np.zeros(len(y), bool) if rule == "none" else skip(rule)
        keep = ~drop
        table[rule] = {"skipped": int(drop.sum()), "share_of_0689": float(drop.sum() / np.isin(labels, list(EXPECTED_LOOPS)).sum()),
                       "error": {n: float((r["pred"][keep] != y[keep]).mean()) for n, r in res.items()}}
    return table


if __name__ == "__main__":
    sys.exit(main())
