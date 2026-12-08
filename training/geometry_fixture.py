"""Write the geometry fixture the Node.js layer is held to (brief 10). No GPU, no sets.

    python -m training.geometry_fixture            # writes node/test/fixtures/geometry.json

Random image sizes and model boxes, with everything Python computes from them in the fixed
reading (training/reading.py, training/crops.py): the parsed boxes, whether the photo is upside
down and by which rule, the crop rectangle and shrink factor of each box, the whole-pixel
rectangle that is cut, the scale and the scaled crop size, and each box turned by 180 degrees.
node/test/geometry.test.js reproduces every number exactly.
"""

import json
import sys

import numpy as np

from training import crops, reading
from training.sets import REPO

OUT = REPO / "node" / "test" / "fixtures" / "geometry.json"
SEED = 10
CASES = 400


def _box(r, near=None):
    """A random box in thousandths; near: put it just beside that box, so the shrink rule is exercised."""
    if near is not None:
        x0, y0, x1, y1 = near
        w = int(r.integers(30, 400))
        h = int(r.integers(10, 90))
        gap = int(r.integers(-10, 40))
        if r.random() < 0.5:   # below
            nx0 = int(np.clip(x0 + r.integers(-200, 200), 0, 1000 - w))
            ny0 = int(np.clip(y1 + gap, 0, 1000 - h))
        else:                  # to the right
            nx0 = int(np.clip(x1 + gap, 0, 1000 - w))
            ny0 = int(np.clip(y0 + r.integers(-50, 50), 0, 1000 - h))
        return [nx0, ny0, nx0 + w, ny0 + h]
    w = int(r.integers(5, 700))
    h = int(r.integers(3, 200))
    x0 = int(r.integers(0, 1000 - w))
    y0 = int(r.integers(0, 1000 - h))
    return [x0, y0, x0 + w, y0 + h]


def _raw(r, box):
    """What a model might answer for a box: usually the box, sometimes floats or something invalid."""
    u = r.random()
    if box is None or u < 0.05:
        return None
    if u < 0.12:
        return [v + float(r.choice([0.5, 0.25, -0.5, 0.49999])) for v in box]
    if u < 0.16:
        return box[:3]
    if u < 0.19:
        return [box[2], box[1], box[0], box[3]]   # x1 > x2
    if u < 0.21:
        return [True, 1, 2, 3]
    if u < 0.23:
        return [str(v) for v in box]
    if u < 0.25:
        return [box[0], box[1], 1001, box[3]]
    return box


def case(r):
    size = [int(r.integers(64, 4200)), int(r.integers(48, 3200))]
    micr, fig = _box(r), _box(r)
    words = _box(r, near=fig) if r.random() < 0.6 else _box(r)
    raw = {"micr_line": _raw(r, micr), "amount_numeric": _raw(r, fig), "amount_written": _raw(r, words)}
    return compute(size, raw)


def build():
    r = np.random.default_rng(SEED)
    cases = [case(r) for _ in range(CASES)]
    # Hand-made cases: half-pixel edges, where Python's round() goes to the even number.
    for size, box in (((1000, 1000), [100, 100, 300, 200]), ((1001, 999), [333, 667, 501, 701]),
                      ((2, 2), [0, 0, 1000, 1000]), ((4000, 3000), [0, 999, 1000, 1000])):
        cases.append(compute(list(size), {"micr_line": box, "amount_numeric": None, "amount_written": None}))
    # And cases whose crop rectangles have half-pixel edges, found by search on round image sizes.
    half = []
    while len(half) < 40:
        c = case(r)
        c["size"] = [int(r.choice([1000, 2000, 1600, 1200, 800, 3000])), int(r.choice([500, 1000, 1200, 600, 2000]))]
        c = compute(c["size"], c["raw"])
        if any(v is not None and any(float(x) % 1 == 0.5 for x in v["rect"]) for v in c["crops"].values()):
            half.append(c)
    return {"seed": SEED, "reading": crops.READING, "cases": cases + half}


def compute(size, raw):
    """One fixture case: everything the reading computes from an image size and a locate answer."""
    boxes = {k: crops.parse_box(v) for k, v in raw.items()}
    flag, rule = reading.upside_down(boxes)
    c = {"size": size, "raw": raw, "boxes": boxes, "upside_down": flag, "rule": rule, "crops": {}}
    size = tuple(size)
    rects = reading.reading_rects(boxes, size)
    for k in crops.LOCATE_KEYS:
        if boxes[k] is None:
            c["crops"][k] = None
            continue
        px = crops.from_thousandths(boxes[k], size)
        rect, factor = rects[k]
        cut = [int(round(v)) for v in rect]
        cw, ch = cut[2] - cut[0], cut[3] - cut[1]
        small = cw < crops.MIN_SIDE_PX or ch < crops.MIN_SIDE_PX
        scale = None if small else crops.scale_for(cw, ch)
        c["crops"][k] = {"pixels": list(px), "rect": list(rect), "shrink": factor, "cut": None if small else cut,
                         "scale": scale, "scaled": None if small else [max(1, round(cw * scale)), max(1, round(ch * scale))],
                         "turned": list(crops.turned(px, size))}
    return c


def text():
    return json.dumps(build(), indent=None, separators=(",", ":")) + "\n"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text())
    data = json.loads(OUT.read_text())
    n = sum(1 for c in data["cases"] for v in c["crops"].values() if v is not None)
    shrunk = sum(1 for c in data["cases"] for v in c["crops"].values() if v is not None and v["shrink"] != 1.0)
    print(f"{len(data['cases'])} cases, {n} crops ({shrunk} shrunk), "
          f"{sum(c['upside_down'] for c in data['cases'])} upside down -> {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
