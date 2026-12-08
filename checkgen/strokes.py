"""Reduce a handwriting sample to its strokes.

Every sample (a NIST character, a CVL word, a CVL digit string) is binarised,
cleaned of specks, and thinned to a one-pixel skeleton. The skeleton is kept as
line segments between neighbouring pixels, so it can be scaled, slanted and
re-inked by one pen model. Nothing of the source's ink colour, stroke width or
paper survives.

Pinholes (gaps inside a stroke smaller than a stroke width square) are filled
before thinning. Every loop the skeleton still encloses is recorded with its
size, so the pen and the scale can be chosen to keep it open.

Thinning turns ink that is much thicker than a stroke into a line: a loop
filled with ink (or closed by the pinhole rule), or a blot. Brief 08 keeps
both kinds of shape thinning loses, as outlines warped and placed with the
strokes:
- a solid part is kept as its centre region (Strokes.solids): the part of it
  deeper than half a stroke width, where a pen as wide as the writer's could
  run. Like the skeleton, it is inked by the check's pen, which fills it and
  reaches half a pen width beyond it: the part keeps its shape at the pen's
  weight, and a heavy writer's blot does not dwarf a thin pen's strokes;
- a small separate mark (the dot of an i or j) is kept as its own outline
  (Strokes.fills) and inked as it is, as large as the writer made it.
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
    loops: tuple = ()      # inscribed diameter of each enclosed loop, centre line to centre line, source pixels
    fills: tuple = ()      # marks: outlines inked as they are, (k, 2) float32 polygons, same frame as the segments
    solids: tuple = ()     # centre regions of solid parts, inked by the pen like the segments; same form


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


def with_marks(raw: np.ndarray, kept: np.ndarray, min_px=6, area=0.5, reach=0.25) -> np.ndarray:
    """Give a cleaned word back the small separate marks clean() dropped: i and j dots, t bars.

    clean() drops every part under 2% of the ink, which suits a single character but removes the
    dot of an i from about half of all CVL words. A dropped part comes back when it is at least
    `area` stroke widths squared, lies over the word's letters, and sits above the top quarter
    of the body (x-height) band; punctuation after the word and specks below the line stay out.
    """
    n, labels, stats, centres = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    if n <= 1 or not kept.any():
        return kept
    stroke = kept.sum() / max(1, thin(kept).sum())
    rows = np.nonzero(kept.any(1))[0]
    top, bottom = core_band(kept[rows[0]:rows[-1] + 1])
    top, bottom = top + rows[0], bottom + rows[0]
    body = [i for i in range(1, n) if kept[labels == i].any()
            and stats[i, cv2.CC_STAT_TOP] < bottom and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] > top]
    if not body:
        return kept
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in body)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in body)
    out = kept.copy()
    for i in range(1, n):
        cx, cy = centres[i]
        if (stats[i, cv2.CC_STAT_AREA] >= max(min_px, area * stroke ** 2) and x0 <= cx <= x1
                and cy < top + reach * (bottom - top) and not kept[labels == i].any()):
            out |= labels == i
    return out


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


def _holes(mask: np.ndarray):
    """Labels of the background regions the ink encloses (4-connected), and their count."""
    bg = (~mask).astype(np.uint8)
    n, labels = cv2.connectedComponents(np.pad(bg, 1, constant_values=1), connectivity=4)
    return labels[1:-1, 1:-1], n  # label of the outside (touching the padding) is 1


def fill_pinholes(mask: np.ndarray, stroke_px: float) -> np.ndarray:
    """Fill enclosed gaps smaller than a stroke-width square: scanning noise, not loops."""
    labels, n = _holes(mask)
    if n <= 2:
        return mask
    areas = np.bincount(labels.ravel(), minlength=n)
    small = np.zeros(n, bool)
    small[2:] = areas[2:] < max(4.0, stroke_px ** 2)
    return mask | small[labels]


def loop_sizes(skel: np.ndarray) -> tuple:
    """Inscribed diameter of every region the skeleton encloses, measured to the centre line."""
    labels, n = _holes(skel)
    if n <= 2:
        return ()
    dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, labels.ravel(), dist.ravel())
    return tuple(sorted(float(2 * d) for d in peak[2:]))


SOLID_DEPTH = 0.75     # ink deeper than this many stroke widths from its edge is a solid part
SOLID_MIN_AREA = 2.0   # ... when the part is at least this many stroke widths squared
MARK_SPAN = 2.5        # a separate part no longer than this many stroke widths is a mark (a dot)


def _outlines(part: np.ndarray, min_area=0.0) -> list:
    """Outer outlines of a mask's parts as polygons on the pixel edges (pixel centres at integers)."""
    contours, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if len(c) and (min_area <= 0 or cv2.contourArea(c) >= min_area):
            p = c[:, 0, :].astype(np.float32)
            centre = p.mean(0)
            d = np.linalg.norm(p - centre, axis=1, keepdims=True)
            # A contour runs through the edge pixels' centres: move it out by half a pixel.
            out.append((centre + (p - centre) * (d + 0.5) / np.maximum(d, 1e-6)).astype(np.float32))
    return out


def solid_parts(mask: np.ndarray, stroke_px: float, depth=SOLID_DEPTH, min_area=SOLID_MIN_AREA,
                centre=False) -> list:
    """Outlines of the parts of the ink much thicker than a stroke (brief 07's remedy, brief 08).

    A solid part is the ink deeper than `depth` stroke widths from its edge, grown back to the
    ink's edge; parts under min_area stroke widths squared are ignored. A plain stroke is never
    deeper than half its width, so only filled loops and blots qualify. With centre, the outlines
    are of each part's centre region instead: the part deeper than half a stroke width.
    """
    m8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(np.pad(m8, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    core = (dist > depth * stroke_px).astype(np.uint8)
    if not core.any():
        return []
    r = max(1, int(round(depth * stroke_px)))
    grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & m8
    if not centre:
        return _outlines(grown, min_area * stroke_px ** 2)
    out = []
    n, labels = cv2.connectedComponents(grown, connectivity=8)
    for i in range(1, n):
        part = labels == i
        if part.sum() >= min_area * stroke_px ** 2:
            out += _outlines(part & (dist > stroke_px / 2))
    return out


def mark_parts(mask: np.ndarray, stroke_px: float, span=MARK_SPAN) -> list:
    """Outlines of the small separate marks: every part but the largest that spans at most `span`
    stroke widths. Thinned, a dot becomes one point, drawn one pen width across; kept as an
    outline, it is drawn as large as the writer made it."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return []
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = []
    for i in range(1, n):
        if i != largest and max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) <= span * stroke_px:
            out += _outlines(labels == i)
    return out


def core_band(mask: np.ndarray):
    """Rows holding the body of a word (x-height zone): where row ink reaches 35% of its peak."""
    rows = mask.sum(1).astype(float)
    if rows.max() == 0:
        return 0, mask.shape[0]
    smooth = np.convolve(rows, np.ones(3) / 3, mode="same")
    dense = np.nonzero(smooth >= 0.35 * smooth.max())[0]
    return int(dense[0]), int(dense[-1]) + 1


def from_mask(mask: np.ndarray, word=False, marks=False) -> Strokes:
    """marks (words only): keep the small separate marks clean() would drop (see with_marks)."""
    raw, mask = mask, clean(mask)
    if word and marks:
        mask = with_marks(raw, mask)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError("no ink in the sample")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mask = mask[y0:y1, x0:x1]
    skel = thin(mask)
    stroke_px = mask.sum() / max(1, skel.sum())
    marks_ = mark_parts(mask, stroke_px)
    filled = fill_pinholes(mask, stroke_px)
    if filled.sum() != mask.sum():
        skel_filled = thin(filled)
        if skel_filled.any():  # filling can leave a ring with nothing to thin to; keep the ring then
            mask, skel = filled, skel_filled
    h, w = mask.shape
    core = core_band(mask) if word else (0, h)
    solids = tuple(solid_parts(mask, stroke_px, centre=True))
    return Strokes(skeleton_segments(skel), float(w), float(h), core, loop_sizes(skel), tuple(marks_), solids)


def from_image(gray: np.ndarray, word=False, marks=False) -> Strokes:
    return from_mask(binarize(gray), word=word, marks=marks)
