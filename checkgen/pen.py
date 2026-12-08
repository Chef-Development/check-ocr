"""One pen per check: colour, width and ink behaviour, applied to stroke segments.

Strokes from any source are drawn as one-pixel lines on a canvas at twice the
check's resolution; the pen's ink is everything within its radius of a line
(a distance transform), averaged back down, so edges are anti-aliased and every
source gets the same stroke profile. Ink is then multiplied onto the form, so
printed lines and patterns show through it.

The pen is tied to the writing: fitted() thins it to stay under an eighth of
the smallest capital height on the check, and, down to the finest pen, to keep
the smallest loop open.

Brief 08: a solid part's centre region is filled on the line canvas, so the
pen inks it like a stroke (filled, and half a pen width beyond). A dot's
outline goes on a separate canvas and is inked as it is, at its own size: the
pen neither grows nor thins it. Neither plays a part in fitting the pen.
"""

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from checkgen.seeding import weighted

SS = 2  # supersampling factor for the stroke canvas

# Colours as RGB in [0, 1].
INKS = {
    "blue": ((0.10, 0.16, 0.55), 0.46),
    "black": ((0.08, 0.08, 0.10), 0.34),
    "blue-black": ((0.10, 0.12, 0.28), 0.14),
    "dark green": ((0.08, 0.30, 0.18), 0.02),
    "red": ((0.62, 0.10, 0.12), 0.02),
    "purple": ((0.30, 0.12, 0.45), 0.02),
}
KINDS = {"ballpoint": 0.6, "gel": 0.25, "felt": 0.15}
WIDTH_MM = {"ballpoint": (0.30, 0.55), "gel": (0.40, 0.75), "felt": (0.60, 1.00)}
STROKE_PER_CAP = 1 / 8     # the stroke stays under this share of the capital height
FINEST_MM = 0.25           # loops never make the pen thinner than this


@dataclass(frozen=True)
class Pen:
    ink: str
    color: tuple
    kind: str
    width_px: float     # stroke width at the check's resolution
    density: float      # peak opacity
    grain: float        # strength of the ballpoint's uneven ink

    def describe(self) -> dict:
        return {"ink": self.ink, "kind": self.kind, "width_mm": round(self.width_px * 25.4 / 300, 2)}


def sample_pen(r, dpi=300) -> Pen:
    ink = weighted(r, {k: w for k, (_, w) in INKS.items()})
    kind = weighted(r, KINDS)
    lo, hi = WIDTH_MM[kind]
    width = float(r.uniform(lo, hi)) / 25.4 * dpi
    density = float(r.uniform(0.78, 0.95) if kind == "ballpoint" else r.uniform(0.88, 1.0))
    grain = float(r.uniform(0.15, 0.45) if kind == "ballpoint" else r.uniform(0.0, 0.12))
    color = tuple(float(np.clip(c + r.normal(0, 0.03), 0, 1)) for c in INKS[ink][0])
    return Pen(ink, color, kind, width, density, grain)


def fitted(pen: Pen, cap_px: float, loop_px: float, loop_open: float, dpi=300) -> Pen:
    """The pen, thinned if needed: under cap_px / 8, and loops loop_px across stay open."""
    finest = FINEST_MM / 25.4 * dpi
    width = min(pen.width_px, cap_px * STROKE_PER_CAP, max(finest, loop_px / loop_open))
    return dataclasses.replace(pen, width_px=float(width))


def draw_segments(canvas: np.ndarray, segments: np.ndarray):
    """Draw segments (check pixels) as one-pixel lines on a supersampled canvas (0 = line)."""
    if not len(segments):
        return
    pts = np.round(segments * SS).astype(np.int32)
    cv2.polylines(canvas, list(pts), isClosed=False, color=0, thickness=1, lineType=cv2.LINE_8)


def draw_fills(canvas: np.ndarray, polys):
    """Fill outlines (check pixels) on a supersampled canvas (0 = ink), with draw_segments' rounding."""
    pts = [np.round(np.asarray(q) * SS).astype(np.int32) for q in polys if len(q)]
    if pts:
        cv2.fillPoly(canvas, pts, color=0, lineType=cv2.LINE_8)


def ink_alpha(canvas: np.ndarray, pen: Pen, r, fills: np.ndarray = None) -> np.ndarray:
    """Opacity of the ink at the check's resolution, from a supersampled line canvas.

    fills: an optional supersampled canvas of filled outlines (0 = ink), inked as they are.
    """
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = pen.width_px * SS / 2
    alpha = np.clip(radius + 0.5 - dist, 0, 1).astype(np.float32)
    if fills is not None:
        alpha = np.maximum(alpha, (fills == 0).astype(np.float32))
    h, w = canvas.shape[0] // SS, canvas.shape[1] // SS
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    if pen.kind == "felt":
        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    if pen.grain:
        noise = r.random((h // 4 + 2, w // 4 + 2)).astype(np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha *= 1 - pen.grain * noise ** 2
    return np.clip(alpha * pen.density, 0, 1)


def apply_ink(form: np.ndarray, alpha: np.ndarray, pen: Pen):
    """Multiply ink onto a float RGB form in [0, 1], in place."""
    color = np.asarray(pen.color, np.float32)
    form *= 1 - alpha[..., None] * (1 - color)
