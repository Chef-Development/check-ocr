"""A generated signature: a cursive-like scribble, returned as segments for the check's pen.

Each word is a smooth curve (Catmull-Rom spline) through key points of random
letter-like shapes: humps, cups, tall and low loops, descenders. A capital
stroke opens each word; an underline flourish is sometimes added.
"""

import math

import numpy as np

SHAPES = {"hump": 0.25, "cup": 0.2, "loop": 0.2, "tall": 0.15, "descender": 0.1, "flat": 0.1}


def _shape(kind, x, w, xh, asc, desc):
    if kind == "hump":
        return [(x + 0.3 * w, -xh), (x + 0.65 * w, 0)]
    if kind == "cup":
        return [(x + 0.25 * w, 0), (x + 0.6 * w, -xh)]
    if kind == "loop":
        return [(x + 0.5 * w, -xh), (x + 0.15 * w, -0.55 * xh), (x + 0.6 * w, 0)]
    if kind == "tall":
        return [(x + 0.45 * w, -asc), (x + 0.2 * w, -0.8 * asc), (x + 0.5 * w, 0)]
    if kind == "descender":
        return [(x + 0.35 * w, -xh), (x + 0.4 * w, desc), (x + 0.1 * w, 0.6 * desc), (x + 0.6 * w, 0)]
    return [(x + 0.9 * w, -0.15 * xh)]


def _spline(points, per=10):
    p = np.asarray(points, np.float64)
    p = np.r_[p[:1], p, p[-1:]]
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2:-1])
    return np.concatenate(out)


def _word(r, x0, length, height):
    xh = height * r.uniform(0.25, 0.4)
    asc, desc = height * r.uniform(0.75, 1.0), height * r.uniform(0.15, 0.35)
    cap = height * r.uniform(0.85, 1.0)
    pts = [(x0, -0.2 * xh), (x0 + 0.08 * height, -cap), (x0 + 0.02 * height, -0.5 * cap),
           (x0 + 0.18 * height, 0)]
    x = x0 + 0.2 * height
    keys = list(SHAPES)
    probs = np.array([SHAPES[k] for k in keys]) / sum(SHAPES.values())
    while x < x0 + length:
        w = height * r.uniform(0.18, 0.38)
        kind = keys[int(r.choice(len(keys), p=probs))]
        pts += [(px + r.normal(0, 0.04 * height), py + r.normal(0, 0.05 * height))
                for px, py in _shape(kind, x, w, xh, asc, desc)]
        x += w
    return _spline(pts)


def scribble(r, width: float, height: float) -> np.ndarray:
    """Segments of a signature about width x height pixels; baseline y = 0, y grows down."""
    words = 1 if r.random() < 0.3 else 2
    gap = width * 0.07
    lengths = r.dirichlet(np.ones(words) * 3) * (width * 0.9 - gap * (words - 1))
    strokes, x = [], 0.0
    for length in lengths:
        strokes.append(_word(r, x, float(length), height))
        x += float(length) + gap
    if r.random() < 0.35:
        t = np.linspace(0, 1, 40)
        strokes.append(np.c_[width * (0.02 + 0.95 * t), height * (0.1 + 0.08 * np.sin(math.pi * t))])
    slant = math.tan(math.radians(r.uniform(0, 25)))
    segs = []
    for pts in strokes:
        pts = pts.copy()
        pts[:, 0] -= pts[:, 1] * slant
        segs.append(np.stack([pts[:-1], pts[1:]], axis=1))
    out = np.concatenate(segs).astype(np.float32)
    out[..., 0] -= out[..., 0].min()
    return out
