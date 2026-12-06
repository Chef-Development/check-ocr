"""Security-paper background patterns, drawn in code, in two halves that never mix.

Each pattern returns a float32 image in [0, 1], 1 = paper, 0 = full pattern
colour; form.py tints it. Training families use the training half only; the
evaluation half is kept for the evaluation families.
"""

import math

import cv2
import numpy as np


def _grid(w, h):
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def _soft_noise(r, w, h, cell):
    n = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------- training half

def waves(r, w, h):
    x, y = _grid(w, h)
    period = r.uniform(18, 40)
    amp, wl = r.uniform(4, 16), r.uniform(120, 420)
    phase = y + amp * np.sin(2 * math.pi * x / wl + r.uniform(0, 6.3))
    lines = 0.5 + 0.5 * np.cos(2 * math.pi * phase / period)
    return 1 - r.uniform(0.25, 0.6) * lines ** 6


def hatch(r, w, h):
    x, y = _grid(w, h)
    angle = math.radians(r.choice([30, 45, 60, 120, 135, 150]))
    period = r.uniform(10, 26)
    t = x * math.cos(angle) + y * math.sin(angle)
    lines = 0.5 + 0.5 * np.cos(2 * math.pi * t / period)
    return 1 - r.uniform(0.2, 0.5) * lines ** 8


def dots(r, w, h):
    x, y = _grid(w, h)
    pitch = r.uniform(12, 26)
    fade = 0.55 + 0.45 * _soft_noise(r, w, h, 160)
    d = np.hypot((x % pitch) - pitch / 2, (y % pitch) - pitch / 2)
    rad = pitch * r.uniform(0.12, 0.3) * fade
    return 1 - r.uniform(0.25, 0.55) * np.clip(rad - d + 0.5, 0, 1)


def gradient(r, w, h):
    x, y = _grid(w, h)
    angle = r.uniform(0, 2 * math.pi)
    t = (x * math.cos(angle) + y * math.sin(angle)) / max(w, h)
    t = (t - t.min()) / max(float(np.ptp(t)), 1e-6)
    grain = _soft_noise(r, w, h, 6) - 0.5
    return 1 - r.uniform(0.15, 0.4) * np.clip(t + 0.15 * grain, 0, 1)


def marble(r, w, h):
    n = _soft_noise(r, w, h, 90) + 0.5 * _soft_noise(r, w, h, 30)
    veins = np.abs(np.sin(n * r.uniform(6, 12)))
    return 1 - r.uniform(0.15, 0.4) * (1 - veins) ** 3


# ---------------------------------------------------------------- evaluation half

def guilloche(r, w, h):
    img = np.ones((h, w), np.float32)
    cx, cy = r.uniform(0.3, 0.7) * w, r.uniform(0.3, 0.7) * h
    big, small = r.uniform(0.3, 0.6) * h, r.uniform(0.05, 0.15) * h
    k = int(r.integers(5, 13))
    t = np.linspace(0, 2 * math.pi, 4000)
    strength = r.uniform(0.3, 0.6)
    for i in range(int(r.integers(14, 30))):
        s = 1 + i * r.uniform(0.04, 0.08)
        px = cx + s * (big * np.cos(t) + small * np.cos(k * t + i * 0.2))
        py = cy + s * (big * np.sin(t) + small * np.sin(k * t + i * 0.2))
        cv2.polylines(img, [np.c_[px, py].astype(np.int32)], True, 1 - strength, 1, cv2.LINE_AA)
    return img


def ripples(r, w, h):
    x, y = _grid(w, h)
    cx, cy = r.uniform(0, w), r.uniform(0, h)
    d = np.hypot(x - cx, y - cy)
    rings = 0.5 + 0.5 * np.cos(2 * math.pi * d / r.uniform(14, 30))
    return 1 - r.uniform(0.2, 0.5) * rings ** 6


def crosshatch(r, w, h):
    a, b = hatch(r, w, h), hatch(r, w, h)
    return np.minimum(a, b)


def zigzag(r, w, h):
    x, y = _grid(w, h)
    wl, amp, period = r.uniform(30, 90), r.uniform(6, 20), r.uniform(16, 32)
    tri = amp * (2 * np.abs(2 * (x / wl - np.floor(x / wl + 0.5))) - 1)
    lines = 0.5 + 0.5 * np.cos(2 * math.pi * (y + tri) / period)
    return 1 - r.uniform(0.2, 0.5) * lines ** 8


def plaid(r, w, h):
    x, y = _grid(w, h)
    p1, p2 = r.uniform(30, 80), r.uniform(30, 80)
    bands = (0.5 + 0.5 * np.cos(2 * math.pi * x / p1)) ** 4 + (0.5 + 0.5 * np.cos(2 * math.pi * y / p2)) ** 4
    return 1 - r.uniform(0.12, 0.3) * np.clip(bands, 0, 1)


PATTERNS = {
    "training": {"waves": waves, "hatch": hatch, "dots": dots, "gradient": gradient, "marble": marble},
    "evaluation": {"guilloche": guilloche, "ripples": ripples, "crosshatch": crosshatch,
                   "zigzag": zigzag, "plaid": plaid},
}


def draw(name: str, half: str, r, w: int, h: int) -> np.ndarray:
    return PATTERNS[half][name](r, w, h).astype(np.float32)
