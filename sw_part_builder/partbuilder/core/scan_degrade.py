"""Scanner / copier degradation for synthetic drawings, with label transforms.

Photometric effects only change how pixels look; geometric effects (rotation, perspective,
resolution round trip is size-neutral) are described by a 3x3 homography ``H`` that maps original
pixel coordinates to output pixel coordinates.  ``transform_labels`` applies ``H`` to boxes, points,
circles and arcs so the labels stay glued to the pixels.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class DegradeParams:
    level: str = "mild"
    rotation_deg: float = 0.0
    persp: float = 0.0                 # fraction of image size used to shift corners
    shift_px: tuple[float, float] = (0.0, 0.0)
    resample_factor: float = 1.0       # <1 simulates a low-dpi scan (down then up)
    ink: int = 0                       # -1 erode (thin/broken lines), +1 dilate (ink bleed)
    blur_sigma: float = 0.0
    illumination: float = 0.0          # 0..1 strength of lighting gradient
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)   # BGR multiplier (paper colour)
    paper_noise: float = 0.0           # grain sigma (0..255)
    speckle: float = 0.0               # fraction of pixels turned to salt/pepper dust
    contrast: float = 1.0
    binarize: str = "none"             # none | otsu | adaptive
    jpeg_quality: int = 100
    seed: int = 0


LEVELS = ("clean", "mild", "medium", "heavy")


def sample_params(rng: np.random.Generator, level: str = "medium", seed: int = 0) -> DegradeParams:
    level = level if level in LEVELS else "medium"
    if level == "clean":
        return DegradeParams(level="clean", seed=seed)
    k = {"mild": 0.4, "medium": 0.8, "heavy": 1.2}[level]
    p = DegradeParams(level=level, seed=seed)
    p.rotation_deg = float(rng.uniform(-1.5, 1.5) * k)
    p.persp = float(rng.uniform(0.0, 0.006) * k)
    p.shift_px = (float(rng.uniform(-12, 12) * k), float(rng.uniform(-12, 12) * k))
    p.resample_factor = float(np.clip(1.0 - rng.uniform(0.0, 0.55) * k, 0.3, 1.0))
    p.ink = int(rng.choice([-1, 0, 0, 1], p=[0.25, 0.4, 0.15, 0.2])) if level != "mild" else int(rng.choice([0, 0, 1]))
    p.blur_sigma = float(rng.uniform(0.0, 1.2) * k)
    p.illumination = float(rng.uniform(0.0, 0.35) * k)
    tint = 1.0 - rng.uniform(0.0, 0.08, size=3) * k
    p.tint = (float(tint[0]), float(tint[1]), float(tint[2]))
    p.paper_noise = float(rng.uniform(0.0, 7.0) * k)
    p.speckle = float(rng.uniform(0.0, 0.0006) * k)
    p.contrast = float(1.0 - rng.uniform(0.0, 0.25) * k)
    p.binarize = str(rng.choice(["none", "otsu", "adaptive"], p=[0.4, 0.3, 0.3]))
    p.jpeg_quality = int(rng.integers(35, 96)) if level != "mild" else int(rng.integers(70, 96))
    return p


def _homography(shape: tuple[int, int], p: DegradeParams, rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    cx, cy = w / 2.0, h / 2.0
    c, s = math.cos(math.radians(p.rotation_deg)), math.sin(math.radians(p.rotation_deg))
    rot = np.array([[c, -s, cx - c * cx + s * cy + p.shift_px[0]],
                    [s, c, cy - s * cx - c * cy + p.shift_px[1]],
                    [0, 0, 1]], dtype=np.float64)
    if p.persp <= 0:
        return rot
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    jitter = rng.uniform(-p.persp, p.persp, size=(4, 2)) * np.array([w, h])
    dst = (src + jitter).astype(np.float32)
    return rot @ cv2.getPerspectiveTransform(src, dst)


def degrade(gray: np.ndarray, p: DegradeParams) -> tuple[np.ndarray, np.ndarray]:
    """Return (degraded BGR uint8 image, homography original->output)."""
    rng = np.random.default_rng(p.seed)
    h, w = gray.shape
    img = gray.copy()

    if p.ink:  # operate on dark strokes: erode(white) == thicken ink, so invert the sense
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        img = cv2.erode(img, k) if p.ink > 0 else cv2.dilate(img, k)

    if p.resample_factor < 0.999:
        sw, sh = max(8, int(w * p.resample_factor)), max(8, int(h * p.resample_factor))
        img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)

    H = _homography((h, w), p, rng)
    if not np.allclose(H, np.eye(3)):
        img = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    if p.blur_sigma > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), p.blur_sigma)

    f = img.astype(np.float32)
    if p.contrast < 0.999:
        f = 255.0 - (255.0 - f) * p.contrast
    if p.illumination > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = rng.uniform(0, 2 * math.pi)
        grad = (xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)
        f = f * (1.0 - p.illumination * (grad + 0.5) * 0.6)
    if p.paper_noise > 0:
        f = f + rng.normal(0.0, p.paper_noise, size=f.shape).astype(np.float32)
    f = np.clip(f, 0, 255)

    if p.binarize != "none":
        g8 = f.astype(np.uint8)
        if p.binarize == "otsu":
            _, g8 = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            g8 = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
        f = g8.astype(np.float32)

    if p.speckle > 0:
        n = int(p.speckle * h * w)
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        f[ys, xs] = rng.choice([0.0, 255.0], size=n)

    bgr = np.dstack([f * p.tint[0], f * p.tint[1], f * p.tint[2]])
    bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    if p.jpeg_quality < 100:
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(p.jpeg_quality)])
        if ok:
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return bgr, H


# ------------------------------------------------------------------- label transform

def _tp(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    v = H @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def _local_scale_and_rot(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Mean scale and rotation (deg) of H around (x, y)."""
    o = _tp(H, x, y)
    ex = _tp(H, x + 1.0, y)
    ey = _tp(H, x, y + 1.0)
    vx, vy = (ex[0] - o[0], ex[1] - o[1]), (ey[0] - o[0], ey[1] - o[1])
    return (math.hypot(*vx) + math.hypot(*vy)) / 2.0, math.degrees(math.atan2(vx[1], vx[0]))


def transform_box(H: np.ndarray, box: list[float]) -> list[float]:
    x0, y0, x1, y1 = box
    pts = [_tp(H, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return [round(min(p[0] for p in pts), 1), round(min(p[1] for p in pts), 1),
            round(max(p[0] for p in pts), 1), round(max(p[1] for p in pts), 1)]


def transform_labels(H: np.ndarray, views: list[dict[str, Any]], geometry: list[dict[str, Any]],
                     dimensions: list[dict[str, Any]]) -> tuple[list, list, list]:
    """Apply H to deep copies of the labels."""
    views_o, geo_o, dims_o = copy.deepcopy(views), copy.deepcopy(geometry), copy.deepcopy(dimensions)
    for v in views_o:
        v["bbox_2d"] = transform_box(H, v["bbox_2d"])
    for d in dims_o:
        if d.get("bbox"):
            d["bbox"] = transform_box(H, list(d["bbox"]))
    for g in geo_o:
        c, prm, t = g["coordinates"], g.get("parameters") or {}, g["primitive_type"]
        if t == "line":
            c["start"] = [round(v, 1) for v in _tp(H, *c["start"])]
            c["end"] = [round(v, 1) for v in _tp(H, *c["end"])]
        elif t in {"circle", "arc"}:
            cx, cy = c["center"]
            scale, rot = _local_scale_and_rot(H, cx, cy)
            c["center"] = [round(v, 1) for v in _tp(H, cx, cy)]
            prm["radius"] = round(float(prm["radius"]) * scale, 1)
            if t == "arc":
                prm["start_angle_deg"] = round((float(prm["start_angle_deg"]) + rot) % 360.0, 1)
                prm["end_angle_deg"] = round((float(prm["end_angle_deg"]) + rot) % 360.0, 1)
        elif t == "ellipse":
            cx, cy = c["center"]
            o = _tp(H, cx, cy)
            ex = _tp(H, cx + 1.0, cy)
            ey = _tp(H, cx, cy + 1.0)
            sx = math.hypot(ex[0] - o[0], ex[1] - o[1])
            sy = math.hypot(ey[0] - o[0], ey[1] - o[1])
            rot = math.degrees(math.atan2(ex[1] - o[1], ex[0] - o[0]))
            c["center"] = [round(o[0], 1), round(o[1], 1)]
            if "rx" in prm:
                prm["rx"] = round(float(prm["rx"]) * sx, 1)
            if "ry" in prm:
                prm["ry"] = round(float(prm["ry"]) * sy, 1)
            if "rotation_deg" in prm or abs(rot) > 0.05:
                prm["rotation_deg"] = round((float(prm.get("rotation_deg", 0.0)) + rot) % 360.0, 1)
        elif t == "rectangle":
            p1, p2 = c["p1"], c["p2"]
            rect_box = transform_box(H, [float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])])
            c["p1"] = [rect_box[0], rect_box[1]]
            c["p2"] = [rect_box[2], rect_box[3]]
        elif t == "polyline":
            c["points"] = [[round(v, 1) for v in _tp(H, float(pt[0]), float(pt[1]))]
                           for pt in (c.get("points") or []) if len(pt) >= 2]
    return views_o, geo_o, dims_o


def params_to_dict(p: DegradeParams) -> dict[str, Any]:
    return asdict(p)
