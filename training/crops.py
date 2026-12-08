"""Boxes and crops for the locate and crop-reading tasks (brief 06). No GPU.

- A box is the upright rectangle around a label's four-point box, in photo pixels.
- The locate target gives it in thousandths of the image width and height, [x1, y1, x2, y2].
- A crop is cut from the original photo, not the downsized whole-photo view, with a margin
  around the box, then scaled so it has about CROP_TOKENS visual tokens. Training draws the
  margin at random per side, so the model copes with imperfect boxes; reading uses the middle
  of those ranges. The same scaling rule applies to both.
- An amount crop never shows the other amount: when a jittered crop would reach the other
  amount's box, its margins shrink. When even the bare box reaches it, the check gives no
  example of that crop task.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from training import images

# The three things the locate task finds, in the order of its answer.
LOCATE_KEYS = ("micr_line", "amount_numeric", "amount_written")
# Crop task -> the label box it is cut from, and the fields its answer holds (pipeline order).
CROP_TASKS = {
    "micr_crop": ("micr_line", ("routing_number", "account_number", "check_number")),
    "amount_numeric_crop": ("amount_numeric", ("amount_numeric",)),
    "amount_written_crop": ("amount_written", ("amount_written",)),
}
# The amount a crop must not show.
OTHER_AMOUNT = {"amount_numeric": "amount_written", "amount_written": "amount_numeric"}

# The numbers the Node.js layer needs too live in node/reading.json (brief 10), read by both.
READING_PATH = Path(__file__).resolve().parent.parent / "node" / "reading.json"
READING = json.loads(READING_PATH.read_text())

# Margins in box heights. Training draws each side from its range; reading uses the middle.
MARGIN_X = tuple(READING["crop_margin_x"])
MARGIN_Y = tuple(READING["crop_margin_y"])
READING_MARGIN = (sum(MARGIN_X) / 2, sum(MARGIN_Y) / 2)
SHRINK_STEPS = tuple(READING["shrink_steps"])

# A crop is scaled to about this many visual tokens (32 x 32 pixels each), and never enlarged
# more than MAX_UPSCALE times.
CROP_TOKENS = READING["crop_tokens"]
assert READING["token_side_px"] == images.TOKEN_SIDE, READING_PATH
CROP_PIXELS = CROP_TOKENS * images.TOKEN_SIDE * images.TOKEN_SIDE
MAX_UPSCALE = READING["max_upscale"]
MIN_SIDE_PX = READING["min_side_px"]   # a crop narrower or lower than this is no crop


# ------------------------------------------------------------------ boxes

def upright(quad):
    """(x0, y0, x1, y1): the upright rectangle around a four-point box, or None."""
    if quad is None:
        return None
    pts = np.asarray(quad, float)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))


def to_thousandths(box, size):
    """A pixel box as [x1, y1, x2, y2] in thousandths of the image, widened outward to whole units."""
    if box is None:
        return None
    w, h = size
    x0, y0, x1, y1 = box
    clamp = lambda v: int(min(1000, max(0, v)))  # noqa: E731
    return [clamp(math.floor(x0 / w * 1000)), clamp(math.floor(y0 / h * 1000)),
            clamp(math.ceil(x1 / w * 1000)), clamp(math.ceil(y1 / h * 1000))]


def from_thousandths(box, size):
    w, h = size
    return (box[0] / 1000 * w, box[1] / 1000 * h, box[2] / 1000 * w, box[3] / 1000 * h)


def parse_box(value):
    """A model's box as four ints in [0, 1000] with x1 < x2 and y1 < y2, else None."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return None
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        return None
    return [int(round(v)) for v in value]


def label_box(label, key):
    """The label's upright pixel box for a locate key, or None when the check has none."""
    return upright(label["geometry"]["boxes"].get(key))


def locate_target(label):
    """{micr_line, amount_numeric, amount_written}: boxes in thousandths, or None if absent."""
    size = label["geometry"]["image_size"]
    return {k: to_thousandths(label_box(label, k), size) for k in LOCATE_KEYS}


def iou(a, b):
    """Overlap of two boxes over their union (any units, the same for both)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def contains(outer, inner, slack=0.5):
    return (outer[0] <= inner[0] + slack and outer[1] <= inner[1] + slack
            and outer[2] >= inner[2] - slack and outer[3] >= inner[3] - slack)


def _axes(poly):
    edges = np.roll(poly, -1, axis=0) - poly
    return np.stack([-edges[:, 1], edges[:, 0]], axis=1)


def overlaps(rect, quad):
    """Whether an upright rectangle and a convex four-point box share any area (separating axes)."""
    if quad is None:
        return False
    x0, y0, x1, y1 = rect
    a = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    b = np.asarray(quad, float)
    for axis in np.concatenate([_axes(a), _axes(b)]):
        if not axis.any():
            continue
        pa, pb = a @ axis, b @ axis
        if pa.max() <= pb.min() or pb.max() <= pa.min():
            return False
    return True


# ------------------------------------------------------------------ crop rectangles

def _expand(box, margins, size):
    """box widened by (left, top, right, bottom) margins in box heights, clamped to the image."""
    x0, y0, x1, y1 = box
    h = max(1.0, y1 - y0)
    left, top, right, bottom = margins
    w_img, h_img = size
    return (max(0.0, x0 - left * h), max(0.0, y0 - top * h), min(float(w_img), x1 + right * h),
            min(float(h_img), y1 + bottom * h))


def reading_rect(box, size):
    """The crop for reading: the box with the middle margins on every side."""
    mx, my = READING_MARGIN
    return _expand(box, (mx, my, mx, my), size)


def jitter_rng(seed, check_id, pass_index, task):
    digest = hashlib.sha256(f"{seed}:crop:{check_id}:{pass_index}:{task}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def training_rect(label, task, r):
    """A jittered crop of the task's field that never reaches the other amount, or None if none can."""
    key = CROP_TASKS[task][0]
    box = label_box(label, key)
    if box is None:
        return None
    size = label["geometry"]["image_size"]
    other = label["geometry"]["boxes"].get(OTHER_AMOUNT.get(key, ""), None)
    margins = (float(r.uniform(*MARGIN_X)), float(r.uniform(*MARGIN_Y)),
               float(r.uniform(*MARGIN_X)), float(r.uniform(*MARGIN_Y)))
    for f in SHRINK_STEPS:
        rect = _expand(box, tuple(m * f for m in margins), size)
        if not overlaps(rect, other):
            return rect
    return None


def available(label, task):
    """Whether the check can give an example of this task (a crop task needs its field, clear of the other amount)."""
    if task not in CROP_TASKS:
        return True
    key = CROP_TASKS[task][0]
    box = label_box(label, key)
    if box is None or any(label[f] is None for f in CROP_TASKS[task][1]):
        return False
    other = label["geometry"]["boxes"].get(OTHER_AMOUNT.get(key, ""), None)
    return not overlaps(_expand(box, (0, 0, 0, 0), label["geometry"]["image_size"]), other)


# ------------------------------------------------------------------ cutting and scaling

def scale_for(width, height):
    """How much a crop of this size is scaled: to about CROP_PIXELS, at most MAX_UPSCALE times."""
    return min(MAX_UPSCALE, math.sqrt(CROP_PIXELS / max(1.0, width * height)))


def cut(image, rect):
    """The crop of a PIL image, scaled by scale_for; None if the rectangle is too small."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    if x1 - x0 < MIN_SIDE_PX or y1 - y0 < MIN_SIDE_PX:
        return None
    crop = image.crop((x0, y0, x1, y1))
    s = scale_for(*crop.size)
    size = (max(1, round(crop.size[0] * s)), max(1, round(crop.size[1] * s)))
    return crop.resize(size, Image.BICUBIC) if size != crop.size else crop


def crop_tokens(rect):
    """Visual tokens of the crop cut from this rectangle, after scaling and the processor's rounding."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    s = scale_for(w, h)
    return images.visual_tokens(max(1, round(w * s)), max(1, round(h * s)))


def clear_reading_rect(box, other, size):
    """The reading crop kept clear of the other amount, by training's shrink rule (brief 07).

    box and other are upright pixel boxes (the model's own, at reading time); other may be None.
    The reading margins shrink in SHRINK_STEPS until the crop no longer reaches the other box.
    Returns (rect, factor): factor is the share of the reading margin kept, or None when even the
    bare box reaches the other amount; the bare box is then returned, as the best that can be read.
    """
    mx, my = READING_MARGIN
    quad = None if other is None else [[other[0], other[1]], [other[2], other[1]], [other[2], other[3]],
                                       [other[0], other[3]]]
    for f in SHRINK_STEPS:
        rect = _expand(box, (mx * f, my * f, mx * f, my * f), size)
        if not overlaps(rect, quad):
            return rect, f
    return rect, None


def turned(box, size):
    """An upright pixel box after the photo is turned by 180 degrees."""
    w, h = size
    x0, y0, x1, y1 = box
    return (w - x1, h - y1, w - x0, h - y0)
