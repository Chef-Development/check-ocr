"""Compose handwritten lines from a writer's samples.

A line is built in its own coordinates (baseline at y = 0, y grows downward,
x from 0) at the writer's letter height, then placed in a field. Each
character is a random sample of that writer's; letters keep a steady height
per writer, with tall letters reaching cap height and descenders dropping
below the baseline; spacing, baseline, size and slant jitter a little.
Every drawn sample also gets its own small smooth warp, so a letter repeated
from one sample never looks the same twice. Dollar signs, points, commas,
slashes and dashes are drawn in code and inked by the same pen.

A line records the capital height it was written at and the size of its
smallest loop, so the check's pen can be kept thin enough for both.
"""

import math
from dataclasses import dataclass

import numpy as np

CODE_MARKS = set("$.,/-")
ASCENDERS = set("bdfhkl")
DESCENDERS = set("gpqy")
DESCENT = 0.38  # descender depth, in cap heights
WARP = {"rotation_deg": 2.5, "stretch": 0.04, "shear": 0.04, "wave": 0.025, "waves": 2}
LOOP_OPEN = 1.6          # a loop stays open when it is this many pen widths across, centre line to centre line
WORD_GROWTH = 1.5        # most a CVL word may grow beyond the writer's x-height to keep its loops open


@dataclass(frozen=True)
class Style:
    """A writer's habits, held steady across the check."""
    cap_px: float        # height of capitals and digits at 300 dpi
    x_ratio: float       # x-height / cap height
    slant: float         # radians; positive leans right
    gap: float           # letter gap, in cap heights
    word_gap: float      # space between words, in cap heights
    width: float         # horizontal stretch of every glyph
    jitter_baseline: float
    jitter_size: float
    jitter_slant: float
    jitter_gap: float


def sample_style(r) -> Style:
    return Style(
        cap_px=float(r.uniform(36, 56)),
        x_ratio=float(r.uniform(0.55, 0.72)),
        slant=math.radians(float(r.normal(4, 6))),
        gap=float(r.uniform(0.08, 0.28)),
        word_gap=float(r.uniform(0.45, 0.8)),
        width=float(r.uniform(0.85, 1.15)),
        jitter_baseline=float(r.uniform(0.01, 0.05)),
        jitter_size=float(r.uniform(0.02, 0.07)),
        jitter_slant=math.radians(float(r.uniform(1, 4))),
        jitter_gap=float(r.uniform(0.03, 0.10)),
    )


@dataclass
class Line:
    segments: np.ndarray   # (n, 2, 2), line coordinates in pixels
    text: str              # exactly what was drawn, character by character
    width: float
    ascent: float          # highest ink above the baseline (positive)
    descent: float         # lowest ink below the baseline (positive)
    cap: float = 0.0       # capital height the line was written at
    loop_min: float = math.inf   # smallest loop across, centre line to centre line, in line pixels


def _metrics(ch: str, x: float):
    """(top, bottom) of a character in cap heights above the baseline."""
    if ch.isdigit() or ch.isupper():
        return 1.0, 0.0
    if ch in ASCENDERS:
        return 1.0, 0.0
    if ch == "t":
        return 0.85, 0.0
    if ch == "i":
        return min(1.0, x + 0.3), 0.0
    if ch == "j":
        return min(1.0, x + 0.3), -DESCENT
    if ch in DESCENDERS:
        return x, -DESCENT
    return x, 0.0


def _curve(points):
    pts = np.asarray(points, np.float32)
    return np.stack([pts[:-1], pts[1:]], axis=1)


def _mark(ch: str, r):
    """A code-drawn mark as segments in cap units (y up), and its advance."""
    j = lambda s=0.03: float(r.normal(0, s))  # noqa: E731
    if ch == ".":
        cx, cy, rad = 0.06 + j(0.01), 0.04 + j(0.01), 0.03
        t = np.linspace(0, 2 * math.pi, 9)
        return _curve(np.c_[cx + rad * np.cos(t), cy + rad * np.sin(t)]), 0.2
    if ch == ",":
        return _curve([(0.08, 0.06), (0.07 + j(), -0.06), (0.02 + j(), -0.2)]), 0.22
    if ch == "-":
        y = 0.42 + j()
        return _curve([(0.02, y), (0.38 + j(), y + j(0.02))]), 0.46
    if ch == "/":
        return _curve([(0.02 + j(), -0.06), (0.46 + j(), 1.02 + j())]), 0.52
    if ch == "$":
        # An S from two arcs: the upper one turns left from the upper right, the lower one
        # turns right and ends at the lower left; then a vertical bar through both.
        rad, cx = 0.19 + j(0.01), 0.27
        a = np.radians(np.linspace(25, 270, 14))
        b = np.radians(np.linspace(90, -155, 14))
        upper = np.c_[cx + rad * np.cos(a), 0.5 + rad + rad * np.sin(a)]
        lower = np.c_[cx + rad * np.cos(b), 0.5 - rad + rad * np.sin(b)]
        bar = _curve([(cx + j(0.02), 1.1), (cx + j(0.02), -0.1)])
        return np.concatenate([_curve(np.r_[upper, lower]), bar]), 0.62
    raise ValueError(f"no drawn mark for {ch!r}")


def warp(segs: np.ndarray, size: float, r) -> np.ndarray:
    """A small random rotation, stretch and shear about the sample's centre, plus a smooth wave.

    The largest shift is a few percent of the sample's size, so strokes and loops keep their shape.
    """
    if not len(segs):
        return segs.astype(np.float32)
    out = segs.astype(np.float64).reshape(-1, 2)
    centre = (out.min(0) + out.max(0)) / 2
    p = out - centre
    a = math.radians(float(r.normal(0, WARP["rotation_deg"])))
    sx = 1 + float(r.normal(0, WARP["stretch"]))
    sh = float(r.normal(0, WARP["shear"]))
    m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[sx, sh], [0, 1]])
    p = p @ m.T
    u = p / max(size, 1.0)
    for _ in range(WARP["waves"]):
        f = r.uniform(0.5, 1.5, 2) * 2 * math.pi
        phase = r.uniform(0, 2 * math.pi, 2)
        amp = r.normal(0, WARP["wave"] / math.sqrt(WARP["waves"]), 2) * size
        p[:, 0] += amp[0] * np.sin(u[:, 0] * f[0] + u[:, 1] * f[1] + phase[0])
        p[:, 1] += amp[1] * np.sin(u[:, 1] * f[0] - u[:, 0] * f[1] + phase[1])
    return (p + centre).reshape(segs.shape).astype(np.float32)


def _place(segs, scale_x, scale_y, dx, dy, shear):
    """Map segments: scale, shear about the baseline (y up), shift; returns y-down pixels."""
    out = segs.copy()
    x, y = out[..., 0] * scale_x, out[..., 1] * scale_y
    out[..., 0] = dx + x + y * shear
    out[..., 1] = dy - y
    return out


def compose_print(text: str, hand, style: Style, r) -> Line:
    """Hand-printed text from single NIST characters and drawn marks."""
    cap = style.cap_px
    x, parts, drawn, loop_min = 0.0, [], [], math.inf
    for ch in text:
        if ch == " ":
            x += style.word_gap * cap * (1 + r.normal(0, style.jitter_gap))
            drawn.append(ch)
            continue
        shear = math.tan(style.slant + r.normal(0, style.jitter_slant))
        lift = r.normal(0, style.jitter_baseline) * cap
        size = cap * (1 + r.normal(0, style.jitter_size))
        if ch in CODE_MARKS:
            segs, adv = _mark(ch, r)
            parts.append(_place(segs, size, size, x, -lift, shear))
            x += adv * size
        else:
            s = hand.glyph(ch, r)
            top, bottom = _metrics(ch, style.x_ratio)
            scale = (top - bottom) * size / max(s.height, 1.0)
            # y up from the glyph's lowest ink, which sits at `bottom`
            local = warp(s.segments, max(s.width, s.height), r)
            local[..., 1] = s.height - local[..., 1]
            parts.append(_place(local, scale * style.width, scale, x, -lift - bottom * size, shear))
            x += s.width * scale * style.width
            if s.loops:
                loop_min = min(loop_min, s.loops[0] * scale * min(1.0, style.width))
        x += style.gap * cap * (1 + r.normal(0, style.jitter_gap))
        drawn.append(ch)
    return _finish(parts, "".join(drawn), x - style.gap * cap, cap, loop_min)


def compose_words(text: str, hand, style: Style, r, pen_px: float = 0.0, marks: bool = False) -> Line:
    """Cursive words from CVL samples, each scaled so its body matches the writer's x-height.

    A word whose smallest loop would close under a pen pen_px wide is drawn
    larger, up to WORD_GROWTH times, so the loop stays open. With marks, the
    words keep their i dots and t bars (strokes.with_marks; training only).
    """
    target = style.x_ratio * style.cap_px
    x, parts, loop_min, smallest = 0.0, [], math.inf, math.inf
    for i, word in enumerate(text.split(" ")):
        if i:
            x += style.word_gap * style.cap_px * (1 + r.normal(0, style.jitter_gap))
        s = hand.word(word, r, marks) if marks else hand.word(word, r)
        core_top, core_bottom = s.core
        scale = target / max(core_bottom - core_top, 1.0) * (1 + r.normal(0, style.jitter_size))
        if s.loops and pen_px:
            scale = max(scale, min(LOOP_OPEN * pen_px / s.loops[0], WORD_GROWTH * scale))
        scale = min(scale, 2.4 * style.cap_px / s.height)
        local = warp(s.segments, s.height, r)
        local[..., 1] = core_bottom - local[..., 1]
        parts.append(_place(local, scale, scale, x, r.normal(0, style.jitter_baseline) * style.cap_px, 0.0))
        x += s.width * scale
        if s.loops:
            loop_min = min(loop_min, s.loops[0] * scale)
        smallest = min(smallest, scale * (core_bottom - core_top) / style.x_ratio)
    return _finish(parts, text, x, smallest, loop_min)


def compose_digit_string(digits: str, hand, style: Style, r) -> Line:
    """A CVL digit string, scaled to the writer's digit height."""
    s = hand.digit_string(digits, r)
    scale = style.cap_px / max(s.height, 1.0)
    local = warp(s.segments, s.height, r)
    local[..., 1] = s.height - local[..., 1]
    loop_min = s.loops[0] * scale if s.loops else math.inf
    return _finish([_place(local, scale, scale, 0.0, 0.0, 0.0)], digits, s.width * scale, style.cap_px, loop_min)


def _finish(parts, text, width, cap=0.0, loop_min=math.inf) -> Line:
    segs = np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, 2, 2), np.float32)
    if len(segs):
        ys = segs[..., 1]
        ascent, descent = float(max(0.0, -ys.min())), float(max(0.0, ys.max()))
        xs = segs[..., 0]
        width = float(max(width, xs.max()))
        if xs.min() < 0:
            segs[..., 0] -= xs.min()
            width -= float(xs.min())
    else:
        ascent = descent = 0.0
    return Line(segs, text, float(width), ascent, descent, float(cap), float(loop_min))


def fit(line: Line, max_width: float, max_ascent: float, max_descent: float,
        min_xscale=0.72) -> tuple:
    """(x scale, y scale) that make the line fit; narrower first, then smaller."""
    xs = ys = 1.0
    if line.width > max_width:
        xs = max(min_xscale, max_width / line.width)
        ys = min(1.0, max_width / (line.width * xs))
        xs *= ys
    if line.ascent * ys > max_ascent:
        f = max_ascent / (line.ascent * ys)
        xs, ys = xs * f, ys * f
    if line.descent * ys > max_descent:
        f = max_descent / (line.descent * ys)
        xs, ys = xs * f, ys * f
    return xs, ys


def placed(line: Line, x: float, baseline: float, xs: float, ys: float) -> np.ndarray:
    out = line.segments.copy()
    out[..., 0] = x + out[..., 0] * xs
    out[..., 1] = baseline + out[..., 1] * ys
    return out
