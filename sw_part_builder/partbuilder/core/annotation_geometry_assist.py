"""UI-neutral CAD precision helpers: snapping, handle editing, and assisted view-geometry extraction."""
from __future__ import annotations

import math
from typing import Any

from .annotation_schema_v2 import (
    crop_to_page_point,
    geometry_to_crop_space,
    make_geometry_entity,
)


def collect_snap_targets(
    geometry_entities: list[dict[str, Any]] | None,
    coord_ctx: dict[str, Any] | None,
    *,
    exclude_entity_id: str | None = None,
) -> list[dict[str, Any]]:
    """Collect endpoint, corner, center, and midpoint snap targets in crop pixel coords."""
    targets: list[dict[str, Any]] = []
    for ent in geometry_entities or []:
        if not isinstance(ent, dict):
            continue
        eid = str(ent.get("entity_id") or "")
        if exclude_entity_id and eid == exclude_entity_id:
            continue
        crop_ent = geometry_to_crop_space(ent, coord_ctx)
        coords = crop_ent.get("coordinates") or {}
        params = crop_ent.get("parameters") or {}
        ptype = str(crop_ent.get("primitive_type") or "")

        try:
            if ptype == "line":
                sx, sy = float(coords["start"][0]), float(coords["start"][1])
                ex, ey = float(coords["end"][0]), float(coords["end"][1])
                targets.append({"x": sx, "y": sy, "kind": "vertex", "label": f"{eid} endpoint"})
                targets.append({"x": ex, "y": ey, "kind": "vertex", "label": f"{eid} endpoint"})
                targets.append({"x": (sx + ex) / 2.0, "y": (sy + ey) / 2.0, "kind": "midpoint", "label": f"{eid} midpoint"})
            elif ptype == "circle":
                cx, cy = float(coords["center"][0]), float(coords["center"][1])
                r = float(params.get("radius", 0.0))
                targets.append({"x": cx, "y": cy, "kind": "center", "label": f"{eid} center"})
                if r > 0:
                    for qx, qy in ((cx + r, cy), (cx - r, cy), (cx, cy + r), (cx, cy - r)):
                        targets.append({"x": qx, "y": qy, "kind": "quadrant", "label": f"{eid} quadrant"})
            elif ptype == "arc":
                cx, cy = float(coords["center"][0]), float(coords["center"][1])
                r = float(params.get("radius", 0.0))
                targets.append({"x": cx, "y": cy, "kind": "center", "label": f"{eid} center"})
                if r > 0:
                    for ang_key in ("start_angle_deg", "end_angle_deg"):
                        rad = math.radians(float(params.get(ang_key, 0.0)))
                        targets.append({
                            "x": cx + r * math.cos(rad),
                            "y": cy + r * math.sin(rad),
                            "kind": "vertex",
                            "label": f"{eid} arc end",
                        })
            elif ptype == "polyline":
                pts = [p for p in (coords.get("points") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
                for p in pts:
                    targets.append({"x": float(p[0]), "y": float(p[1]), "kind": "vertex", "label": f"{eid} vertex"})
            elif ptype == "rectangle":
                x1, y1 = float(coords["p1"][0]), float(coords["p1"][1])
                x2, y2 = float(coords["p2"][0]), float(coords["p2"][1])
                for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                    targets.append({"x": px, "y": py, "kind": "vertex", "label": f"{eid} corner"})
                targets.append({"x": (x1 + x2) / 2.0, "y": (y1 + y2) / 2.0, "kind": "center", "label": f"{eid} center"})
            elif ptype == "ellipse":
                cx, cy = float(coords["center"][0]), float(coords["center"][1])
                targets.append({"x": cx, "y": cy, "kind": "center", "label": f"{eid} center"})
        except (KeyError, TypeError, ValueError):
            continue
    return targets


def apply_ortho_constraint(
    anchor_pt: tuple[float, float],
    target_pt: tuple[float, float],
    *,
    allow_45: bool = True,
) -> tuple[list[float], str]:
    """Snap target_pt to 0/90 (or 45) degree angle relative to anchor_pt."""
    ax, ay = float(anchor_pt[0]), float(anchor_pt[1])
    tx, ty = float(target_pt[0]), float(target_pt[1])
    dx, dy = tx - ax, ty - ay
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return [round(ax, 2), round(ay, 2)], "Ortho"

    step = 45.0 if allow_45 else 90.0
    ang = math.degrees(math.atan2(dy, dx))
    snapped_deg = round(ang / step) * step
    rad = math.radians(snapped_deg)
    # Preserve projection length along snapped unit direction
    proj = dx * math.cos(rad) + dy * math.sin(rad)
    nx = ax + proj * math.cos(rad)
    ny = ay + proj * math.sin(rad)
    # Force exact integer equality on orthogonal axes to eliminate float drift
    mod180 = abs(snapped_deg % 180.0)
    if mod180 < 1e-3 or abs(mod180 - 180.0) < 1e-3:
        ny = ay
        lbl = "Ortho 0°"
    elif abs((snapped_deg - 90.0) % 180.0) < 1e-3:
        nx = ax
        lbl = "Ortho 90°"
    else:
        lbl = "Ortho 45°"
    return [round(nx, 2), round(ny, 2)], lbl


def find_nearest_ink_point(
    pil_image: Any,
    x: float,
    y: float,
    *,
    radius_px: int = 5,
    dark_threshold: int = 175,
) -> tuple[float, float] | None:
    """Nudge a point onto the darkest nearby CAD line pixel inside a small crop patch."""
    if pil_image is None:
        return None
    try:
        w, h = pil_image.size
    except Exception:
        return None
    if w <= 1 or h <= 1:
        return None

    cx = int(round(x))
    cy = int(round(y))
    x0 = max(0, cx - radius_px)
    y0 = max(0, cy - radius_px)
    x1 = min(w - 1, cx + radius_px)
    y1 = min(h - 1, cy + radius_px)

    best_score = float("inf")
    best_pt: tuple[float, float] | None = None
    for py in range(y0, y1 + 1):
        for px in range(x0, x1 + 1):
            try:
                pix = pil_image.getpixel((px, py))
            except Exception:
                continue
            if isinstance(pix, (tuple, list)):
                lum = 0.299 * pix[0] + 0.587 * pix[1] + 0.114 * pix[2] if len(pix) >= 3 else float(pix[0])
            else:
                lum = float(pix)
            if lum > dark_threshold:
                continue
            dist = math.hypot(px - x, py - y)
            # Prefer dark pixels and close proximity equally
            score = lum + dist * 16.0
            if score < best_score:
                best_score = score
                best_pt = (float(px), float(py))
    return best_pt


def resolve_snapped_crop_point(
    raw_x: float,
    raw_y: float,
    *,
    geometry_entities: list[dict[str, Any]] | None,
    coord_ctx: dict[str, Any] | None,
    pil_image: Any = None,
    anchor_pt: tuple[float, float] | None = None,
    snap_enabled: bool = True,
    ortho_enabled: bool = False,
    allow_ortho_45: bool = True,
    snap_radius_crop: float = 10.0,
    exclude_entity_id: str | None = None,
) -> dict[str, Any]:
    """Resolve precision CAD snap target in priority: Vertex/Center -> Ortho -> Ink Edge."""
    rx, ry = float(raw_x), float(raw_y)
    if snap_enabled:
        targets = collect_snap_targets(
            geometry_entities, coord_ctx, exclude_entity_id=exclude_entity_id
        )
        best_t: dict[str, Any] | None = None
        best_d = float(snap_radius_crop)
        for tgt in targets:
            d = math.hypot(tgt["x"] - rx, tgt["y"] - ry)
            if d <= best_d:
                best_d = d
                best_t = tgt
        if best_t is not None:
            return {
                "point": [round(best_t["x"], 2), round(best_t["y"], 2)],
                "snap_kind": best_t["kind"],
                "label": best_t["label"],
            }

    if ortho_enabled and anchor_pt is not None:
        pt, lbl = apply_ortho_constraint(anchor_pt, (rx, ry), allow_45=allow_ortho_45)
        return {
            "point": pt,
            "snap_kind": "ortho",
            "label": lbl,
        }

    if snap_enabled and pil_image is not None:
        ink = find_nearest_ink_point(pil_image, rx, ry)
        if ink is not None:
            return {
                "point": [round(ink[0], 2), round(ink[1], 2)],
                "snap_kind": "ink",
                "label": "Ink Edge Snap",
            }

    return {
        "point": [round(rx, 2), round(ry, 2)],
        "snap_kind": "none",
        "label": "",
    }


def get_geometry_handles(
    entity: dict[str, Any],
    coord_ctx: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return draggable vertex/radius handles for an entity in crop pixel coords."""
    crop_ent = geometry_to_crop_space(entity, coord_ctx)
    coords = crop_ent.get("coordinates") or {}
    params = crop_ent.get("parameters") or {}
    ptype = str(crop_ent.get("primitive_type") or "")
    handles: list[dict[str, Any]] = []

    try:
        if ptype == "line":
            handles.append({"id": "start", "x": float(coords["start"][0]), "y": float(coords["start"][1]), "kind": "endpoint"})
            handles.append({"id": "end", "x": float(coords["end"][0]), "y": float(coords["end"][1]), "kind": "endpoint"})
        elif ptype == "circle":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            r = float(params.get("radius", 10.0))
            handles.append({"id": "center", "x": cx, "y": cy, "kind": "center"})
            handles.append({"id": "radius", "x": cx + r, "y": cy, "kind": "radius"})
        elif ptype == "arc":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            r = float(params.get("radius", 10.0))
            a0 = math.radians(float(params.get("start_angle_deg", 0.0)))
            a1 = math.radians(float(params.get("end_angle_deg", 90.0)))
            handles.append({"id": "center", "x": cx, "y": cy, "kind": "center"})
            handles.append({"id": "arc_start", "x": cx + r * math.cos(a0), "y": cy + r * math.sin(a0), "kind": "endpoint"})
            handles.append({"id": "arc_end", "x": cx + r * math.cos(a1), "y": cy + r * math.sin(a1), "kind": "endpoint"})
        elif ptype == "polyline":
            for idx, p in enumerate(coords.get("points") or []):
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    handles.append({"id": f"v_{idx}", "x": float(p[0]), "y": float(p[1]), "kind": "vertex"})
        elif ptype == "rectangle":
            x1, y1 = float(coords["p1"][0]), float(coords["p1"][1])
            x2, y2 = float(coords["p2"][0]), float(coords["p2"][1])
            handles.extend([
                {"id": "nw", "x": x1, "y": y1, "kind": "corner"},
                {"id": "ne", "x": x2, "y": y1, "kind": "corner"},
                {"id": "se", "x": x2, "y": y2, "kind": "corner"},
                {"id": "sw", "x": x1, "y": y2, "kind": "corner"},
            ])
        elif ptype == "ellipse":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            rx = float(params.get("rx", 10.0))
            ry = float(params.get("ry", 10.0))
            handles.extend([
                {"id": "center", "x": cx, "y": cy, "kind": "center"},
                {"id": "rx", "x": cx + rx, "y": cy, "kind": "radius"},
                {"id": "ry", "x": cx, "y": cy + ry, "kind": "radius"},
            ])
    except (KeyError, TypeError, ValueError):
        return []
    return handles


def hit_test_geometry_handle(
    crop_x: float,
    crop_y: float,
    entity: dict[str, Any],
    coord_ctx: dict[str, Any] | None,
    *,
    tol_px: float = 9.0,
) -> dict[str, Any] | None:
    """Return matching handle dict if crop_x, crop_y lands near any edit handle."""
    best: dict[str, Any] | None = None
    best_d = float(tol_px)
    for h in get_geometry_handles(entity, coord_ctx):
        d = math.hypot(h["x"] - crop_x, h["y"] - crop_y)
        if d <= best_d:
            best_d = d
            best = h
    return best


def get_handle_ortho_anchor(
    entity: dict[str, Any],
    handle_id: str,
    coord_ctx: dict[str, Any] | None,
) -> tuple[float, float] | None:
    """Return an anchor point in crop space when ortho-constraining a dragged handle."""
    crop_ent = geometry_to_crop_space(entity, coord_ctx)
    coords = crop_ent.get("coordinates") or {}
    ptype = str(crop_ent.get("primitive_type") or "")
    try:
        if ptype == "line":
            other = "end" if handle_id == "start" else "start"
            p = coords[other]
            return float(p[0]), float(p[1])
        if ptype == "polyline" and handle_id.startswith("v_"):
            idx = int(handle_id.split("_", 1)[1])
            pts = coords.get("points") or []
            if len(pts) >= 2:
                prev_idx = idx - 1 if idx > 0 else 1
                p = pts[prev_idx]
                return float(p[0]), float(p[1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return None


def apply_geometry_handle_move(
    entity: dict[str, Any],
    handle_id: str,
    new_crop_x: float,
    new_crop_y: float,
    coord_ctx: dict[str, Any] | None,
) -> bool:
    """Update entity canonical page coordinates/parameters from a dragged crop handle."""
    ptype = str(entity.get("primitive_type") or "")
    coords = entity.setdefault("coordinates", {})
    params = entity.setdefault("parameters", {})
    crop_ent = geometry_to_crop_space(entity, coord_ctx)
    crop_coords = crop_ent.get("coordinates") or {}
    page_pt = crop_to_page_point(new_crop_x, new_crop_y, coord_ctx)

    try:
        if ptype == "line" and handle_id in {"start", "end"}:
            coords[handle_id] = page_pt
            return True
        if ptype == "circle":
            if handle_id == "center":
                coords["center"] = page_pt
                return True
            if handle_id == "radius":
                cx, cy = float(crop_coords["center"][0]), float(crop_coords["center"][1])
                params["radius"] = round(max(2.0, math.hypot(new_crop_x - cx, new_crop_y - cy)), 2)
                return True
        if ptype == "arc":
            cx, cy = float(crop_coords["center"][0]), float(crop_coords["center"][1])
            if handle_id == "center":
                coords["center"] = page_pt
                return True
            if handle_id == "arc_start":
                params["radius"] = round(max(2.0, math.hypot(new_crop_x - cx, new_crop_y - cy)), 2)
                params["start_angle_deg"] = round(math.degrees(math.atan2(new_crop_y - cy, new_crop_x - cx)) % 360.0, 1)
                return True
            if handle_id == "arc_end":
                params["end_angle_deg"] = round(math.degrees(math.atan2(new_crop_y - cy, new_crop_x - cx)) % 360.0, 1)
                return True
        if ptype == "polyline" and handle_id.startswith("v_"):
            idx = int(handle_id.split("_", 1)[1])
            pts = coords.get("points") or []
            if 0 <= idx < len(pts):
                pts[idx] = page_pt
                return True
        if ptype == "rectangle" and handle_id in {"nw", "ne", "se", "sw"}:
            x1, y1 = float(crop_coords["p1"][0]), float(crop_coords["p1"][1])
            x2, y2 = float(crop_coords["p2"][0]), float(crop_coords["p2"][1])
            if "w" in handle_id:
                x1 = new_crop_x
            if "e" in handle_id:
                x2 = new_crop_x
            if "n" in handle_id:
                y1 = new_crop_y
            if "s" in handle_id:
                y2 = new_crop_y
            coords["p1"] = crop_to_page_point(min(x1, x2), min(y1, y2), coord_ctx)
            coords["p2"] = crop_to_page_point(max(x1, x2), max(y1, y2), coord_ctx)
            return True
        if ptype == "ellipse":
            cx, cy = float(crop_coords["center"][0]), float(crop_coords["center"][1])
            if handle_id == "center":
                coords["center"] = page_pt
                return True
            if handle_id == "rx":
                params["rx"] = round(max(2.0, abs(new_crop_x - cx)), 2)
                return True
            if handle_id == "ry":
                params["ry"] = round(max(2.0, abs(new_crop_y - cy)), 2)
                return True
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return False


def _merge_collinear_segments(
    segments: list[tuple[float, float, float, float]],
    *,
    angle_tol_deg: float = 3.0,
    gap_tol_px: float = 8.0,
    perp_tol_px: float = 4.0,
) -> list[tuple[float, float, float, float]]:
    """Merge fragmented collinear line detections into clean continuous CAD lines."""
    # Snap near-orthogonal lines cleanly to exact H/V first
    normalized: list[tuple[float, float, float, float, str]] = []
    for x1, y1, x2, y2 in segments:
        dx, dy = x2 - x1, y2 - y1
        if math.hypot(dx, dy) < 12.0:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
        if ang <= angle_tol_deg or abs(ang - 180.0) <= angle_tol_deg:
            my = round((y1 + y2) / 2.0, 1)
            normalized.append((min(x1, x2), my, max(x1, x2), my, "h"))
        elif abs(ang - 90.0) <= angle_tol_deg:
            mx = round((x1 + x2) / 2.0, 1)
            normalized.append((mx, min(y1, y2), mx, max(y1, y2), "v"))
        else:
            if (x2, y2) < (x1, y1):
                x1, y1, x2, y2 = x2, y2, x1, y1
            normalized.append((x1, y1, x2, y2, "d"))

    merged: list[tuple[float, float, float, float]] = []
    h_segs = sorted([s for s in normalized if s[4] == "h"], key=lambda s: (s[1], s[0]))
    v_segs = sorted([s for s in normalized if s[4] == "v"], key=lambda s: (s[0], s[1]))
    d_segs = [s[:4] for s in normalized if s[4] == "d"]

    # Merge horizontal segments
    used_h = [False] * len(h_segs)
    for i, s in enumerate(h_segs):
        if used_h[i]:
            continue
        x1, y, x2, _, _ = s
        used_h[i] = True
        changed = True
        while changed:
            changed = False
            for j, cand in enumerate(h_segs):
                if used_h[j]:
                    continue
                if abs(cand[1] - y) <= perp_tol_px and cand[0] <= x2 + gap_tol_px and cand[2] >= x1 - gap_tol_px:
                    x1 = min(x1, cand[0])
                    x2 = max(x2, cand[2])
                    y = round((y + cand[1]) / 2.0, 1)
                    used_h[j] = True
                    changed = True
        merged.append((round(x1, 1), round(y, 1), round(x2, 1), round(y, 1)))

    # Merge vertical segments
    used_v = [False] * len(v_segs)
    for i, s in enumerate(v_segs):
        if used_v[i]:
            continue
        x, y1, _, y2, _ = s
        used_v[i] = True
        changed = True
        while changed:
            changed = False
            for j, cand in enumerate(v_segs):
                if used_v[j]:
                    continue
                if abs(cand[0] - x) <= perp_tol_px and cand[1] <= y2 + gap_tol_px and cand[3] >= y1 - gap_tol_px:
                    y1 = min(y1, cand[1])
                    y2 = max(y2, cand[3])
                    x = round((x + cand[0]) / 2.0, 1)
                    used_v[j] = True
                    changed = True
        merged.append((round(x, 1), round(y1, 1), round(x, 1), round(y2, 1)))

    # Deduplicate diagonal segments by close endpoint overlap
    for dx1, dy1, dx2, dy2 in d_segs:
        dup = False
        for mx1, my1, mx2, my2 in merged:
            if (
                math.hypot(dx1 - mx1, dy1 - my1) <= gap_tol_px
                and math.hypot(dx2 - mx2, dy2 - my2) <= gap_tol_px
            ):
                dup = True
                break
        if not dup:
            merged.append((round(dx1, 1), round(dy1, 1), round(dx2, 1), round(dy2, 1)))

    return merged


def detect_view_geometry_candidates(
    pil_image: Any,
    view_bbox_crop: list[float] | tuple[float, float, float, float],
    *,
    view_id: str | None,
    coord_ctx: dict[str, Any] | None,
    ocr_tokens: list[dict[str, Any]] | None = None,
    existing_geometry: list[dict[str, Any]] | None = None,
    max_entities: int = 40,
) -> dict[str, Any]:
    """Detect candidate CAD lines & circles inside one orthographic view box (reviewable 'suggested' entities).

    Recognized dimension text boxes are masked before detection so callout text does not
    masquerade as part geometry. Every produced primitive carries verification_status='suggested'.
    """
    if pil_image is None:
        return {"status": "no_image", "entities": [], "message": "No drawing image loaded."}
    try:
        import cv2
        import numpy as np
    except ImportError:
        return {
            "status": "unavailable",
            "entities": [],
            "message": "OpenCV (cv2) and NumPy are required for assisted view geometry detection.",
        }

    img_w, img_h = pil_image.size
    vx1 = max(0, int(math.floor(view_bbox_crop[0])))
    vy1 = max(0, int(math.floor(view_bbox_crop[1])))
    vx2 = min(img_w, int(math.ceil(view_bbox_crop[2])))
    vy2 = min(img_h, int(math.ceil(view_bbox_crop[3])))
    vw, vh = vx2 - vx1, vy2 - vy1
    if vw < 24 or vh < 24:
        return {"status": "too_small", "entities": [], "message": "Active view box is too small to detect geometry."}

    gray_full = np.asarray(pil_image.convert("L"))
    roi = gray_full[vy1:vy2, vx1:vx2].copy()

    # Mask recognized dimension text boxes in white so OCR glyphs do not trigger line/circle hits
    for tok in ocr_tokens or []:
        tb = tok.get("bbox_2d")
        if isinstance(tb, (list, tuple)) and len(tb) == 4:
            tx1 = max(0, int(math.floor(tb[0])) - vx1 - 3)
            ty1 = max(0, int(math.floor(tb[1])) - vy1 - 3)
            tx2 = min(vw, int(math.ceil(tb[2])) - vx1 + 3)
            ty2 = min(vh, int(math.ceil(tb[3])) - vy1 + 3)
            if tx2 > tx1 and ty2 > ty1:
                roi[ty1:ty2, tx1:tx2] = 255

    # Binary dark ink mask + Canny edge map
    _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    edges = cv2.Canny(roi, 50, 150, apertureSize=3)
    edge_map = cv2.bitwise_or(edges, binary)

    min_len = max(16, int(round(min(vw, vh) * 0.07)))
    lines_p = cv2.HoughLinesP(
        edge_map,
        rho=1.0,
        theta=math.pi / 180.0,
        threshold=max(24, min_len // 2),
        minLineLength=min_len,
        maxLineGap=6,
    )
    raw_segments: list[tuple[float, float, float, float]] = []
    if lines_p is not None:
        for row in lines_p.reshape(-1, 4):
            lx1, ly1, lx2, ly2 = [float(v) for v in row]
            raw_segments.append((vx1 + lx1, vy1 + ly1, vx1 + lx2, vy1 + ly2))

    merged_segments = _merge_collinear_segments(raw_segments)
    # Sort longest-first so top edges take budget priority
    merged_segments.sort(key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)

    # Detect candidate circles inside the masked ROI
    blurred = cv2.GaussianBlur(roi, (5, 5), 1.0)
    min_r = max(6, int(round(min(vw, vh) * 0.03)))
    max_r = max(min_r + 4, int(round(min(vw, vh) * 0.45)))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(16, min_r * 2),
        param1=120,
        param2=32,
        minRadius=min_r,
        maxRadius=max_r,
    )
    detected_circles: list[tuple[float, float, float]] = []
    if circles is not None:
        for c in circles[0]:
            cx, cy, r = float(c[0]) + vx1, float(c[1]) + vy1, float(c[2])
            if vx1 + r * 0.5 <= cx <= vx2 - r * 0.5 and vy1 + r * 0.5 <= cy <= vy2 - r * 0.5:
                detected_circles.append((round(cx, 1), round(cy, 1), round(r, 1)))

    existing_ids = {
        str(g.get("entity_id") or "")
        for g in (existing_geometry or [])
        if isinstance(g, dict) and g.get("entity_id")
    }
    idx = len(existing_ids) + 1

    def next_id() -> str:
        nonlocal idx
        while f"GEO_{idx:03d}" in existing_ids:
            idx += 1
        gid = f"GEO_{idx:03d}"
        existing_ids.add(gid)
        return gid

    out_entities: list[dict[str, Any]] = []
    # Circles first (high CAD value) then strongest lines up to max_entities
    for cx, cy, r in detected_circles[: max_entities // 3]:
        out_entities.append(
            make_geometry_entity(
                next_id(),
                "circle",
                {"center": [cx, cy]},
                parameters={"radius": r},
                source_view_id=view_id,
                line_role="visible",
                semantic_class="circular_feature",
                verification_status="suggested",
                in_page_coords=False,
                coord_ctx=coord_ctx,
                notes="Auto-detected circle candidate (review & snap before verifying).",
            )
        )

    for x1, y1, x2, y2 in merged_segments:
        if len(out_entities) >= max_entities:
            break
        out_entities.append(
            make_geometry_entity(
                next_id(),
                "line",
                {"start": [x1, y1], "end": [x2, y2]},
                source_view_id=view_id,
                line_role="visible",
                semantic_class="contour_segment",
                verification_status="suggested",
                in_page_coords=False,
                coord_ctx=coord_ctx,
                notes="Auto-detected edge segment (review endpoints before verifying).",
            )
        )

    return {
        "status": "ok",
        "entities": out_entities,
        "message": (
            f"Detected {len(out_entities)} suggested primitive(s) in {view_id or 'view'} "
            "(review endpoints or clear suggestions)."
        ),
    }
