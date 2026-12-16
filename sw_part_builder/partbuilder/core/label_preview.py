"""Draw Schema v2.0 labels (views, geometry, dimensions) on a drawing image for visual checking.

Previews are only for humans.  Training images stay clean; labels are stored as JSON numbers.
Coordinates are page pixels; arc angles follow the studio convention (image-space, sweep start -> end).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# BGR colours
COLORS = {
    "view": (200, 80, 0),
    "dim": (0, 0, 220),
    "fillet": (0, 160, 0),
    "chamfer": (0, 140, 255),
    "circular_feature": (0, 190, 190),
    "arc": (40, 110, 150),
    "centre_line": (200, 0, 200),
    "hidden_edge": (150, 150, 0),
    "edge": (90, 90, 90),
    "other": (60, 60, 60),
}
LEGEND = [("view", "view box"), ("dim", "dimension text"), ("fillet", "fillet"), ("chamfer", "chamfer"),
          ("circular_feature", "circle / hole"), ("arc", "other arc"), ("centre_line", "centre line"),
          ("hidden_edge", "hidden edge")]


def _color(g: dict[str, Any]) -> tuple[int, int, int]:
    return COLORS.get(str(g.get("semantic_class") or ""), COLORS["other"])


def _i(v: float) -> int:
    return int(round(v))


def draw_label_overlay(image: np.ndarray, views: list[dict[str, Any]], geometry: list[dict[str, Any]],
                       dimensions: list[dict[str, Any]], *, legend: bool = True) -> np.ndarray:
    """Return a BGR copy of ``image`` with labels drawn on it."""
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    t = max(2, int(round(max(h, w) / 800)))
    fs = max(0.5, max(h, w) / 2200)

    for v in views:
        x0, y0, x1, y1 = (_i(c) for c in v["bbox_2d"])
        cv2.rectangle(out, (x0, y0), (x1, y1), COLORS["view"], t)
        cv2.putText(out, f"{v['view_id']} {v.get('view_role', '')}", (x0 + 4, max(14, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, COLORS["view"], t, cv2.LINE_AA)

    centres: dict[str, tuple[int, int]] = {}
    for g in geometry:
        c, p, kind, col = g["coordinates"], g.get("parameters") or {}, g["primitive_type"], _color(g)
        if kind == "circle":
            ctr = (_i(c["center"][0]), _i(c["center"][1]))
            cv2.circle(out, ctr, _i(p["radius"]) + t * 2, col, t, cv2.LINE_AA)
            centres[g["entity_id"]] = ctr
        elif kind == "arc":
            cx, cy = c["center"]
            r = float(p["radius"]) + t * 2
            a0, a1 = float(p["start_angle_deg"]), float(p["end_angle_deg"])
            if a1 < a0:
                a1 += 360.0
            n = max(8, int((a1 - a0) / 4))
            pts = np.array([[cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
                             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))] for k in range(n + 1)])
            cv2.polylines(out, [np.round(pts).astype(np.int32)], False, col, t + 1, cv2.LINE_AA)
            mid = pts[len(pts) // 2]
            centres[g["entity_id"]] = (_i(mid[0]), _i(mid[1]))
        elif kind == "line":
            a, b = c["start"], c["end"]
            cv2.line(out, (_i(a[0]), _i(a[1])), (_i(b[0]), _i(b[1])), col, t, cv2.LINE_AA)
            centres[g["entity_id"]] = (_i((a[0] + b[0]) / 2), _i((a[1] + b[1]) / 2))
        elif kind == "rectangle":
            a, b = c["p1"], c["p2"]
            cv2.rectangle(out, (_i(a[0]), _i(a[1])), (_i(b[0]), _i(b[1])), col, t)
        elif kind == "polyline":
            pts = np.round(np.array(c["points"])).astype(np.int32)
            cv2.polylines(out, [pts], bool(p.get("closed")), col, t, cv2.LINE_AA)

    for d in dimensions:
        if not d.get("bbox"):
            continue
        x0, y0, x1, y1 = (_i(c) for c in (d["bbox"] if isinstance(d["bbox"], (list, tuple))
                                         else (d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"])))
        cv2.rectangle(out, (x0, y0), (x1, y1), COLORS["dim"], t)
        label = str(d.get("raw_text", ""))
        # OpenCV fonts lack Ø/°/±: swap them so the label stays readable
        label = label.replace("Ø", "dia ").replace("°", " deg").replace("±", "+-")
        cv2.putText(out, label, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, COLORS["dim"], t, cv2.LINE_AA)
        tg = d.get("target_geometry_id")
        for tid in ([tg] if isinstance(tg, str) else (tg or [])):
            if tid in centres:   # thin line: this dimension -> the geometry it measures
                cv2.line(out, ((x0 + x1) // 2, (y0 + y1) // 2), centres[tid], COLORS["dim"], max(1, t // 2), cv2.LINE_AA)

    if legend:
        # Legend goes in its own strip below the drawing so it never hides any labels.
        row = int(max(26.0, 30.0 * fs))
        cols = 4
        rows = math.ceil(len(LEGEND) / cols)
        strip = np.full((rows * row + 20, w, 3), 255, np.uint8)
        col_w = w // cols
        for k, (key, name) in enumerate(LEGEND):
            x = 14 + (k % cols) * col_w
            y = 14 + (k // cols) * row + row // 2
            cv2.line(strip, (x, y), (x + 40, y), COLORS[key], t + 1, cv2.LINE_AA)
            cv2.putText(strip, name, (x + 52, y + 7), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, fs * 0.9), (40, 40, 40), 1, cv2.LINE_AA)
        out = np.vstack([out, strip])
    return out
