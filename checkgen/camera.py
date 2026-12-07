"""Simulate a phone photo of a flat check.

The check is laid on a surface drawn in code (half of them plain neutral
ones) and seen in perspective, filling up to 95% of the frame but always
wholly in it, with a small rotation (a few upside down), a lighting gradient,
sometimes a soft shadow or glare, mild blur, sometimes defocus or motion blur,
sensor noise and JPEG compression. Every range is in CAMERA. The returned homography maps check pixels to photo pixels, so label
geometry follows the warp.
"""

import io
import math

import cv2
import numpy as np
from PIL import Image

from checkgen.seeding import weighted

CAMERA = {
    "long_side_px": (1280, 1920),
    "aspect": {4 / 3: 0.75, 16 / 9: 0.25},          # width / height of the photo
    "check_fill": (0.6, 0.95),                      # check width / photo width, before rotation
    "rotation_deg": (-7.0, 7.0),
    "upside_down_share": 0.03,
    "perspective": (0.0, 0.06),                     # corner shift / check width
    "centre_offset": (-0.05, 0.05),                 # fraction of the photo size
    "margin": 0.004,                                # the whole check stays this far inside the frame
    "drop_shadow": (0.15, 0.4),
    "light_gradient": ((0.62, 0.9), (0.98, 1.1)),  # (darkest corner, brightest corner) multipliers
    "shadow_share": 0.4,
    "shadow_strength": (0.12, 0.38),
    "glare_share": 0.18,
    "glare_strength": (0.2, 0.55),
    "blur_sigma": (0.0, 1.1),
    "defocus_share": 0.3,
    "defocus_radius_px": (0.8, 2.2),                # disk kernel
    "motion_share": 0.2,
    "motion_length_px": (1.5, 6.0),                 # line kernel, any direction
    "noise_sigma": (1.0, 5.0),                      # on the 0-255 scale
    "jpeg_quality": (40, 92),
}
# Half are plain neutral surfaces: white, grey, black and light wood.
SURFACES = {"wood": 0.15, "desk": 0.12, "granite": 0.08, "fabric": 0.08, "dark": 0.07,
            "white": 0.14, "grey": 0.14, "black": 0.1, "light wood": 0.12}


def _u(r, key):
    lo, hi = CAMERA[key]
    return float(r.uniform(lo, hi))


def surface(r, w, h):
    """(float RGB image, kind) of a surface drawn in code."""
    kind = weighted(r, SURFACES)
    noise = lambda cell: cv2.resize(r.random((h // cell + 2, w // cell + 2)).astype(np.float32), (w, h),  # noqa: E731
                                    interpolation=cv2.INTER_CUBIC)
    if kind in ("white", "grey", "black"):
        level = {"white": (0.86, 0.98), "grey": (0.4, 0.7), "black": (0.03, 0.12)}[kind]
        base = np.float32(r.uniform(*level)) * (1 + r.normal(0, 0.015, 3)).astype(np.float32)
        img = base * (0.97 + 0.03 * noise(8)[..., None] + 0.02 * noise(200)[..., None])
    elif kind in ("wood", "light wood"):
        if kind == "wood":
            base = np.asarray([r.uniform(0.45, 0.7), r.uniform(0.3, 0.45), r.uniform(0.15, 0.28)], np.float32)
        else:
            base = np.asarray([r.uniform(0.8, 0.9), r.uniform(0.66, 0.76), r.uniform(0.48, 0.6)], np.float32)
        y = np.arange(h, dtype=np.float32)[:, None]
        warp = 25 * noise(120) + 6 * cv2.resize(r.random((h // 2 + 2, 12)).astype(np.float32), (w, h))
        grain = np.sin((y + warp) * r.uniform(0.35, 0.8)) * 0.5 + 0.5
        streaks = cv2.resize(r.random((h, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        img = base * (0.82 + 0.12 * grain[..., None] + 0.12 * streaks[..., None])
    elif kind == "desk":
        base = np.asarray(r.uniform(0.5, 0.9, 3), np.float32)
        img = base * (0.95 + 0.05 * noise(3)[..., None])
    elif kind == "granite":
        base = np.asarray(r.uniform(0.35, 0.7, 3), np.float32).mean() * np.ones(3, np.float32)
        speck = (r.random((h, w)) < 0.08).astype(np.float32)
        img = base * (0.85 + 0.25 * noise(4)[..., None]) - 0.25 * cv2.GaussianBlur(speck, (0, 0), 1)[..., None]
    elif kind == "fabric":
        base = np.asarray(r.uniform(0.2, 0.7, 3), np.float32)
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        weave = ((x // 3 + y // 3) % 2).astype(np.float32)
        img = base * (0.88 + 0.12 * weave[..., None]) * (0.92 + 0.1 * noise(60)[..., None])
    else:
        base = np.asarray(r.uniform(0.05, 0.2, 3), np.float32)
        img = base * (0.9 + 0.2 * noise(5)[..., None])
    return np.clip(img, 0, 1).astype(np.float32), kind


def _disk(radius):
    n = int(np.ceil(radius))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return k / k.sum()


def _line(length, angle):
    n = int(np.ceil(length / 2)) + 1
    k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    dx, dy = math.cos(angle) * length / 2, math.sin(angle) * length / 2
    cv2.line(k, (round((n - dx) * 8), round((n - dy) * 8)), (round((n + dx) * 8), round((n + dy) * 8)),
             1.0, 1, cv2.LINE_AA, shift=3)
    return k / k.sum()


def _place(r, cw, ch, W, H, upside_down_share=None):
    """Destination corners (TL, TR, BR, BL of the check) inside the frame."""
    fill = _u(r, "check_fill")
    angle = math.radians(_u(r, "rotation_deg"))
    share = CAMERA["upside_down_share"] if upside_down_share is None else upside_down_share
    if r.random() < share:
        angle += math.pi
    persp = _u(r, "perspective")
    jitter = r.uniform(-1, 1, (4, 2))
    cx = W / 2 + _u(r, "centre_offset") * W
    cy = H / 2 + _u(r, "centre_offset") * H
    margin = CAMERA["margin"] * min(W, H)
    scale = fill * W / cw
    for _ in range(60):
        hw, hh = cw * scale / 2, ch * scale / 2
        rect = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        quad = rect @ rot.T + [cx, cy] + jitter * persp * cw * scale
        if (quad[:, 0].min() >= margin and quad[:, 0].max() <= W - margin
                and quad[:, 1].min() >= margin and quad[:, 1].max() <= H - margin):
            return quad.astype(np.float32), math.degrees(angle)
        scale *= 0.95
        cx += (W / 2 - cx) * 0.2
        cy += (H / 2 - cy) * 0.2
    raise ValueError("could not fit the check in the frame")


def photograph(check: np.ndarray, r, upside_down_share=None):
    """check: float32 RGB in [0, 1]. Returns (uint8 photo, homography check->photo, info).

    upside_down_share replaces CAMERA's share (training uses more); the draws are the same either way.
    """
    ch, cw = check.shape[:2]
    long_side = int(r.integers(CAMERA["long_side_px"][0], CAMERA["long_side_px"][1] + 1))
    aspect = weighted(r, CAMERA["aspect"])
    W, H = long_side, int(round(long_side / aspect))
    quad, angle = _place(r, cw, ch, W, H, upside_down_share)

    # shrink the check close to its final size first, so the warp does not alias
    edge = float(np.linalg.norm(quad[1] - quad[0]))
    pre = min(1.0, edge / cw * 1.15)
    small = cv2.resize(check, (max(1, round(cw * pre)), max(1, round(ch * pre))), interpolation=cv2.INTER_AREA)
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    homography = cv2.getPerspectiveTransform(src, quad)
    to_small = np.diag([pre, pre, 1.0])
    warp = homography @ np.linalg.inv(to_small)
    paper = cv2.warpPerspective(small, warp, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.ones(small.shape[:2], np.float32), warp, (W, H), flags=cv2.INTER_LINEAR)

    photo, kind = surface(r, W, H)
    shift = np.float32([[1, 0, r.uniform(-12, 12)], [0, 1, r.uniform(4, 18)]])
    drop = cv2.GaussianBlur(cv2.warpAffine(mask, shift, (W, H)), (0, 0), r.uniform(6, 16))
    photo *= 1 - _u(r, "drop_shadow") * drop[..., None]
    photo = photo * (1 - mask[..., None]) + paper * mask[..., None]

    x, y = np.meshgrid(np.linspace(-1, 1, W, dtype=np.float32), np.linspace(-1, 1, H, dtype=np.float32))
    a = r.uniform(0, 2 * math.pi)
    t = (x * math.cos(a) + y * math.sin(a) + 1.42) / 2.84
    (lo_a, lo_b), (hi_a, hi_b) = CAMERA["light_gradient"]
    lo, hi = r.uniform(lo_a, lo_b), r.uniform(hi_a, hi_b)
    photo *= (lo + (hi - lo) * t)[..., None]

    info = {"surface": kind, "check_fill": round(edge / W, 3), "rotation_deg": round(angle, 1),
            "upside_down": abs(angle) > 90, "shadow": False, "glare": False, "defocus_px": None, "motion_px": None}
    if r.random() < CAMERA["shadow_share"]:
        blob = np.zeros((H, W), np.float32)
        pts = np.c_[r.uniform(-0.3, 1.3, 6) * W, r.uniform(-0.3, 1.3, 6) * H].astype(np.int32)
        cv2.fillPoly(blob, [cv2.convexHull(pts)], 1.0)
        blob = cv2.GaussianBlur(blob, (0, 0), r.uniform(0.03, 0.1) * W)
        photo *= 1 - _u(r, "shadow_strength") * blob[..., None]
        info["shadow"] = True
    if r.random() < CAMERA["glare_share"]:
        glare = np.zeros((H, W), np.float32)
        centre = (int(r.uniform(0.15, 0.85) * W), int(r.uniform(0.15, 0.85) * H))
        axes = (int(r.uniform(0.04, 0.14) * W), int(r.uniform(0.02, 0.08) * W))
        cv2.ellipse(glare, centre, axes, r.uniform(0, 180), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), axes[1] * 0.6 + 1)
        photo += _u(r, "glare_strength") * glare[..., None] * (1 - photo)
        info["glare"] = True

    sigma = _u(r, "blur_sigma")
    if sigma > 0.2:
        photo = cv2.GaussianBlur(photo, (0, 0), sigma)
    if r.random() < CAMERA["defocus_share"]:
        radius = _u(r, "defocus_radius_px")
        photo = cv2.filter2D(photo, -1, _disk(radius), borderType=cv2.BORDER_REFLECT)
        info["defocus_px"] = round(radius, 2)
    if r.random() < CAMERA["motion_share"]:
        length = _u(r, "motion_length_px")
        photo = cv2.filter2D(photo, -1, _line(length, r.uniform(0, math.pi)), borderType=cv2.BORDER_REFLECT)
        info["motion_px"] = round(length, 2)
    noise = r.normal(0, _u(r, "noise_sigma") / 255, (H, W, 1)) + r.normal(0, 0.004, (H, W, 3))
    photo = np.clip((photo + noise) * 255 + 0.5, 0, 255).astype(np.uint8)
    info["jpeg_quality"] = int(r.integers(CAMERA["jpeg_quality"][0], CAMERA["jpeg_quality"][1] + 1))
    return photo, homography, info


def jpeg(img: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def png(img: np.ndarray, dpi=300) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", dpi=(dpi, dpi))
    return buf.getvalue()


def map_points(points, homography) -> np.ndarray:
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
