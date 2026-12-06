"""Reduce a handwriting sample to its strokes.

Every sample (a NIST character, a CVL word, a CVL digit string) is binarised,
cleaned of specks, and thinned to a one-pixel skeleton. The skeleton is kept as
line segments between neighbouring pixels, so it can be scaled, slanted and
re-inked by one pen model. Nothing of the source's ink colour, stroke width or
paper survives.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Strokes:
    segments: np.ndarray   # (n, 2, 2) float32: [[x0, y0], [x1, y1]], origin at the ink box's top left
    width: float           # ink box size in source pixels
    height: float
    core: tuple            # (top, bottom) of the main body of the writing, for words; else (0, height)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink mask of an 8-bit image with dark ink on light paper (Otsu's threshold)."""
    if gray.min() == gray.max():
        return np.zeros(gray.shape, bool)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask > 0


def clean(mask: np.ndarray, min_share=0.02, min_px=6) -> np.ndarray:
    """Drop connected specks smaller than min_share of the ink, or min_px pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(min_px, min_share * areas.sum())
    return keep[labels]


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to a one-pixel skeleton."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:],
                 img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]]  # P2..P9
            centre = img[1:-1, 1:-1]
            b = sum(x.astype(np.int16) for x in p)
            a = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                c = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            kill = (centre == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            if kill.any():
                centre[kill] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def skeleton_segments(skel: np.ndarray) -> np.ndarray:
    """Segments joining each skeleton pixel to its right, lower and diagonal neighbours.

    Isolated pixels (a dot) become zero-length segments so the pen still draws them.
    """
    ys, xs = np.nonzero(skel)
    on = set(zip(ys.tolist(), xs.tolist()))
    segs = []
    for y, x in on:
        linked = False
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if (y + dy, x + dx) in on:
                segs.append(((x, y), (x + dx, y + dy)))
                linked = True
        if not linked and not any((y + dy, x + dx) in on for dy, dx in ((0, -1), (-1, 0), (-1, -1), (-1, 1))):
            segs.append(((x, y), (x, y)))
    segs.sort()
    return np.asarray(segs, np.float32).reshape(-1, 2, 2)


def core_band(mask: np.ndarray):
    """Rows holding the body of a word (x-height zone): where row ink reaches 35% of its peak."""
    rows = mask.sum(1).astype(float)
    if rows.max() == 0:
        return 0, mask.shape[0]
    smooth = np.convolve(rows, np.ones(3) / 3, mode="same")
    dense = np.nonzero(smooth >= 0.35 * smooth.max())[0]
    return int(dense[0]), int(dense[-1]) + 1


def from_mask(mask: np.ndarray, word=False) -> Strokes:
    mask = clean(mask)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError("no ink in the sample")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mask = mask[y0:y1, x0:x1]
    segs = skeleton_segments(thin(mask))
    h, w = mask.shape
    core = core_band(mask) if word else (0, h)
    return Strokes(segs, float(w), float(h), core)


def from_image(gray: np.ndarray, word=False) -> Strokes:
    return from_mask(binarize(gray), word=word)
