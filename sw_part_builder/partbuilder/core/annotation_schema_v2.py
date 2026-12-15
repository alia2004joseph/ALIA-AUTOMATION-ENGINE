"""Schema v2.0 data model, canonical coordinate math, geometric primitives, structured dimensions, and v1 compatibility."""
from __future__ import annotations

import copy
import math
import re
from typing import Any


SCHEMA_VERSION_V1 = 1
SCHEMA_VERSION_V2 = "2.0"

VALID_PROJECTION_STATES = frozenset({"first_angle", "third_angle", "unknown"})
LEGACY_PROJECTION_STATES = frozenset({"first_angle", "third_angle", "single_view", "unknown"})

VALID_LINE_ROLES = frozenset({"visible", "hidden", "centre", "construction", "unknown"})
VALID_PRIMITIVE_TYPES = frozenset({"line", "circle", "arc", "polyline", "rectangle", "ellipse"})
VALID_VERIFICATION_STATUSES = frozenset({
    "detected",
    "suggested",
    "reviewed",
    "verified",
    "unresolved",
    "rejected",
    "unverified",
})
VALID_ASSOCIATION_STATUSES = frozenset({"verified", "ambiguous", "unresolved"})
VALID_DIMENSION_TYPES = frozenset({
    "linear",
    "horizontal",
    "vertical",
    "diameter",
    "radius",
    "angular",
    "chamfer",
    "tolerance",
    "gdt",
    "thread",
    "depth",
    "counterbore",
    "countersink",
    "unknown",
})
VALID_RELATIONSHIP_TYPES = frozenset({
    "orthographic_correspondence",
    "section_parent",
    "detail_parent",
    "shared_feature",
    "projection_pair",
})

_EXPLICIT_PROJECTION_RE = re.compile(
    r"\b(?P<std>FIRST|THIRD)\s*[- ]?\s*ANGLE(?:\s+PROJECTION)?\b"
    r"|\bISO\s*[- ]?(?P<iso>[EA])\b",
    re.IGNORECASE,
)
_DIA_PREFIX_RE = re.compile(r"^(?:\d+\s*[x×]\s*)?(?:Ø|⌀|%%c)\s*(?P<val>\d+(?:[.,]\d+)?)", re.IGNORECASE)
_RAD_PREFIX_RE = re.compile(r"^(?:\d+\s*[x×]\s*)?(?<![A-Z])R\s*(?P<val>\d+(?:[.,]\d+)?)", re.IGNORECASE)
_THREAD_VAL_RE = re.compile(r"\bM\s*(?P<val>\d+(?:[.,]\d+)?)(?:\s*[x×]\s*\d+(?:[.,]\d+)?)?\b|\b\d+(?:/\d+)?-\d+\s*(?:UNC|UNF|UNEF|NPT)\b", re.IGNORECASE)
_CHAMFER_DIM_RE = re.compile(
    r"(?:\bC\s*(?P<cval>\d+(?:[.,]\d+)?)\b|(?P<leg>\d+(?:[.,]\d+)?)\s*[x×]\s*(?P<ang>\d+(?:[.,]\d+)?)\s*°)",
    re.IGNORECASE,
)
_ANGULAR_DIM_RE = re.compile(r"(?P<val>\d+(?:[.,]\d+)?)\s*(?:°|DEG)\b", re.IGNORECASE)
_DEPTH_DIM_RE = re.compile(r"(?:↧|DEPTH\s*:?\s*)(?P<val>\d+(?:[.,]\d+)?)", re.IGNORECASE)
_CBORE_DIM_RE = re.compile(r"\b(?:CBORE|COUNTERBORE|SPOTFACE|SF)\b|⌴", re.IGNORECASE)
_CSK_DIM_RE = re.compile(r"\b(?:CSK|COUNTERSINK)\b|⌵", re.IGNORECASE)
_GDT_DIM_RE = re.compile(r"[⌖⊥∥∠◎○⌯⌒⏥⌿⟃]|\[[A-Z]\|[0-9.]+\]")
_TOL_RE = re.compile(
    r"(?P<tol>(?:±|\+/-)\s*\d+(?:[.,]\d+)?|\+\d+(?:[.,]\d+)?\s*/\s*-\d+(?:[.,]\d+)?)"
)
_UNIT_RE = re.compile(r"\b(?P<unit>MM|INCHES|INCH|IN|DEG)\b", re.IGNORECASE)
_FIRST_NUMBER_RE = re.compile(r"[+-]?\d+(?:[.,]\d+)?")


def is_legacy_v1_record(record: dict[str, Any]) -> bool:
    """Return True if record uses legacy schema v1 (no 'schema_version': '2.0')."""
    sv = str(record.get("schema_version") or "1").strip()
    return sv != SCHEMA_VERSION_V2


def bbox_to_list(bbox: Any) -> list[float] | None:
    """Normalize [x1, y1, x2, y2] or {x1,y1,x2,y2}/{x,y,width,height}/{x0,top,x1,bottom} to [x1,y1,x2,y2]."""
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        except (TypeError, ValueError):
            return None
    if isinstance(bbox, dict):
        if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            try:
                x1, y1, x2, y2 = float(bbox["x1"]), float(bbox["y1"]), float(bbox["x2"]), float(bbox["y2"])
                return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            except (TypeError, ValueError):
                return None
        if all(k in bbox for k in ("x0", "top", "x1", "bottom")):
            try:
                x1, y1, x2, y2 = float(bbox["x0"]), float(bbox["top"]), float(bbox["x1"]), float(bbox["bottom"])
                return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            except (TypeError, ValueError):
                return None
        if all(k in bbox for k in ("x", "y", "width", "height")):
            try:
                x = float(bbox["x"])
                y = float(bbox["y"])
                w = float(bbox["width"])
                h = float(bbox["height"])
                return [x, y, x + w, y + h]
            except (TypeError, ValueError):
                return None
    return None


def bbox_to_dict(bbox: Any) -> dict[str, int] | None:
    vals = bbox_to_list(bbox)
    if vals is None:
        return None
    return {
        "x1": int(round(vals[0])),
        "y1": int(round(vals[1])),
        "x2": int(round(vals[2])),
        "y2": int(round(vals[3])),
    }


def extract_coordinate_context(
    record: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return canonical original-page dimensions + crop offset mapping for a record."""
    existing = record.get("coordinate_context")
    if isinstance(existing, dict) and int(existing.get("crop_width", 0) or 0) > 0:
        return {
            "canonical_space": "original_page_px",
            "page_width_px": int(existing.get("page_width_px") or existing.get("crop_width")),
            "page_height_px": int(existing.get("page_height_px") or existing.get("crop_height")),
            "crop_x": float(existing.get("crop_x", 0.0)),
            "crop_y": float(existing.get("crop_y", 0.0)),
            "crop_width": int(existing["crop_width"]),
            "crop_height": int(existing["crop_height"]),
        }

    size_px = record.get("image_size_px") or {}
    crop_w = int(size_px.get("width") or 0)
    crop_h = int(size_px.get("height") or 0)
    meta = metadata or {}
    if crop_w <= 0 or crop_h <= 0:
        cd = meta.get("crop_dimensions") or {}
        crop_w = max(1, int(cd.get("width") or 1))
        crop_h = max(1, int(cd.get("height") or 1))

    cc = meta.get("crop_coordinates") or {}
    crop_x = float(cc.get("x", 0.0))
    crop_y = float(cc.get("y", 0.0))
    orig = meta.get("original_image_dimensions") or {}
    page_w = int(orig.get("width") or (crop_x + crop_w))
    page_h = int(orig.get("height") or (crop_y + crop_h))
    return {
        "canonical_space": "original_page_px",
        "page_width_px": max(crop_w, page_w),
        "page_height_px": max(crop_h, page_h),
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_width": crop_w,
        "crop_height": crop_h,
    }


def crop_to_page_point(x: float, y: float, ctx: dict[str, Any] | None) -> list[float]:
    cx = float((ctx or {}).get("crop_x", 0.0))
    cy = float((ctx or {}).get("crop_y", 0.0))
    return [round(float(x) + cx, 2), round(float(y) + cy, 2)]


def page_to_crop_point(px: float, py: float, ctx: dict[str, Any] | None) -> list[float]:
    cx = float((ctx or {}).get("crop_x", 0.0))
    cy = float((ctx or {}).get("crop_y", 0.0))
    return [round(float(px) - cx, 2), round(float(py) - cy, 2)]


def crop_to_page_bbox(bbox: Any, ctx: dict[str, Any] | None) -> list[int] | None:
    vals = bbox_to_list(bbox)
    if vals is None:
        return None
    cx = float((ctx or {}).get("crop_x", 0.0))
    cy = float((ctx or {}).get("crop_y", 0.0))
    return [
        int(round(vals[0] + cx)),
        int(round(vals[1] + cy)),
        int(round(vals[2] + cx)),
        int(round(vals[3] + cy)),
    ]


def page_to_crop_bbox(bbox: Any, ctx: dict[str, Any] | None) -> list[int] | None:
    vals = bbox_to_list(bbox)
    if vals is None:
        return None
    cx = float((ctx or {}).get("crop_x", 0.0))
    cy = float((ctx or {}).get("crop_y", 0.0))
    return [
        int(round(vals[0] - cx)),
        int(round(vals[1] - cy)),
        int(round(vals[2] - cx)),
        int(round(vals[3] - cy)),
    ]


def _transform_geometry_coords(
    entity: dict[str, Any],
    ctx: dict[str, Any] | None,
    *,
    to_page: bool,
) -> dict[str, Any]:
    cloned = copy.deepcopy(entity)
    coords = cloned.setdefault("coordinates", {})
    fn = crop_to_page_point if to_page else page_to_crop_point
    ptype = str(cloned.get("primitive_type") or "")

    if ptype == "line":
        if "start" in coords:
            coords["start"] = fn(coords["start"][0], coords["start"][1], ctx)
        if "end" in coords:
            coords["end"] = fn(coords["end"][0], coords["end"][1], ctx)
    elif ptype in {"circle", "arc", "ellipse"}:
        if "center" in coords:
            coords["center"] = fn(coords["center"][0], coords["center"][1], ctx)
    elif ptype == "polyline":
        pts = coords.get("points") or []
        coords["points"] = [fn(pt[0], pt[1], ctx) for pt in pts if len(pt) >= 2]
    elif ptype == "rectangle":
        if "p1" in coords:
            coords["p1"] = fn(coords["p1"][0], coords["p1"][1], ctx)
        if "p2" in coords:
            coords["p2"] = fn(coords["p2"][0], coords["p2"][1], ctx)
    return cloned


def geometry_to_page_space(entity: dict[str, Any], ctx: dict[str, Any] | None) -> dict[str, Any]:
    return _transform_geometry_coords(entity, ctx, to_page=True)


def geometry_to_crop_space(entity: dict[str, Any], ctx: dict[str, Any] | None) -> dict[str, Any]:
    return _transform_geometry_coords(entity, ctx, to_page=False)


def move_geometry_entity(entity: dict[str, Any], dx: float, dy: float) -> dict[str, Any]:
    """Translate a geometry entity's coordinates by (dx, dy) cleanly."""
    coords = entity.setdefault("coordinates", {})
    for key in ("start", "end", "center", "p1", "p2"):
        if isinstance(coords.get(key), (list, tuple)) and len(coords[key]) >= 2:
            coords[key] = [round(float(coords[key][0]) + dx, 2), round(float(coords[key][1]) + dy, 2)]
    if isinstance(coords.get("points"), list):
        coords["points"] = [
            [round(float(pt[0]) + dx, 2), round(float(pt[1]) + dy, 2)]
            for pt in coords["points"]
            if len(pt) >= 2
        ]
    return entity


def make_geometry_entity(
    entity_id: str,
    primitive_type: str,
    coordinates: dict[str, Any],
    *,
    parameters: dict[str, Any] | None = None,
    source_view_id: str | None = None,
    line_role: str = "visible",
    semantic_class: str = "unspecified",
    verification_status: str = "reviewed",
    notes: str = "",
    in_page_coords: bool = True,
    coord_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ptype = str(primitive_type or "").strip().lower()
    if ptype not in VALID_PRIMITIVE_TYPES:
        raise ValueError(f"Unsupported primitive_type '{primitive_type}'.")
    role = str(line_role or "unknown").strip().lower()
    if role not in VALID_LINE_ROLES:
        role = "unknown"
    v_status = str(verification_status or "reviewed").strip().lower()
    if v_status not in VALID_VERIFICATION_STATUSES:
        v_status = "reviewed"

    entity = {
        "entity_id": str(entity_id).strip(),
        "source_view_id": source_view_id,
        "primitive_type": ptype,
        "coordinates": copy.deepcopy(coordinates),
        "parameters": copy.deepcopy(parameters or {}),
        "line_role": role,
        "semantic_class": str(semantic_class or "unspecified").strip(),
        "verification_status": v_status,
        "notes": str(notes or "").strip(),
    }
    if not in_page_coords and coord_ctx is not None:
        entity = geometry_to_page_space(entity, coord_ctx)
    return entity


def validate_geometry_entity(
    entity: dict[str, Any],
    *,
    bounds_wh: tuple[int, int] | None = None,
    valid_view_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    eid = str(entity.get("entity_id") or "").strip()
    if not eid:
        errors.append("Geometry entity missing entity_id.")

    ptype = str(entity.get("primitive_type") or "")
    if ptype not in VALID_PRIMITIVE_TYPES:
        errors.append(f"{eid or '<geo>'}: invalid primitive_type '{ptype}'.")
        return errors

    role = str(entity.get("line_role") or "")
    if role not in VALID_LINE_ROLES:
        errors.append(f"{eid}: invalid line_role '{role}'.")

    v_status = str(entity.get("verification_status") or "")
    if v_status not in VALID_VERIFICATION_STATUSES:
        errors.append(f"{eid}: invalid verification_status '{v_status}'.")

    svid = entity.get("source_view_id")
    if valid_view_ids is not None and svid and svid not in valid_view_ids:
        errors.append(f"{eid}: source_view_id '{svid}' does not reference a valid view.")

    coords = entity.get("coordinates")
    params = entity.get("parameters") or {}
    if not isinstance(coords, dict):
        errors.append(f"{eid}: coordinates must be an object.")
        return errors

    pts_to_check: list[tuple[float, float]] = []
    try:
        if ptype == "line":
            s, e = coords["start"], coords["end"]
            sx, sy = float(s[0]), float(s[1])
            ex, ey = float(e[0]), float(e[1])
            pts_to_check.extend([(sx, sy), (ex, ey)])
            if math.hypot(ex - sx, ey - sy) < 1.0:
                errors.append(f"{eid}: line length must be >= 1 px.")
        elif ptype == "circle":
            c = coords["center"]
            cx, cy = float(c[0]), float(c[1])
            r = float(params.get("radius", coords.get("radius", 0.0)))
            pts_to_check.append((cx, cy))
            if r < 1.0:
                errors.append(f"{eid}: circle radius must be >= 1 px (got {r}).")
        elif ptype == "arc":
            c = coords["center"]
            cx, cy = float(c[0]), float(c[1])
            r = float(params.get("radius", coords.get("radius", 0.0)))
            a0 = float(params.get("start_angle_deg", 0.0))
            a1 = float(params.get("end_angle_deg", 0.0))
            pts_to_check.append((cx, cy))
            if r < 1.0:
                errors.append(f"{eid}: arc radius must be >= 1 px (got {r}).")
            if abs(a1 - a0) < 1e-3:
                errors.append(f"{eid}: arc must have non-zero angular extent.")
        elif ptype == "polyline":
            pts = coords["points"]
            if not isinstance(pts, list) or len(pts) < 2:
                errors.append(f"{eid}: polyline must have >= 2 vertices.")
            else:
                if params.get("closed") and len(pts) < 3:
                    errors.append(f"{eid}: closed polyline must have >= 3 vertices.")
                for pt in pts:
                    pts_to_check.append((float(pt[0]), float(pt[1])))
        elif ptype == "rectangle":
            p1, p2 = coords["p1"], coords["p2"]
            x1, y1 = float(p1[0]), float(p1[1])
            x2, y2 = float(p2[0]), float(p2[1])
            pts_to_check.extend([(x1, y1), (x2, y2)])
            if abs(x2 - x1) < 1.0 or abs(y2 - y1) < 1.0:
                errors.append(f"{eid}: rectangle must have width and height >= 1 px.")
        elif ptype == "ellipse":
            c = coords["center"]
            cx, cy = float(c[0]), float(c[1])
            rx = float(params.get("rx", 0.0))
            ry = float(params.get("ry", 0.0))
            pts_to_check.append((cx, cy))
            if rx < 1.0 or ry < 1.0:
                errors.append(f"{eid}: ellipse rx and ry must be >= 1 px.")
    except (KeyError, IndexError, TypeError, ValueError):
        errors.append(f"{eid}: incomplete or non-numeric {ptype} coordinates/parameters.")
        return errors

    if bounds_wh is not None:
        bw, bh = bounds_wh
        for px, py in pts_to_check:
            if px < -2.0 or py < -2.0 or px > bw + 2.0 or py > bh + 2.0:
                errors.append(f"{eid}: coordinate ({px:.1f}, {py:.1f}) outside bounds {bw}x{bh}.")
                break
    return errors


def geometry_anchor_crop_point(entity: dict[str, Any], ctx: dict[str, Any] | None) -> tuple[float, float] | None:
    """Return a representative anchor point (x, y) in crop pixels for rendering link leaders."""
    crop_ent = geometry_to_crop_space(entity, ctx)
    coords = crop_ent.get("coordinates") or {}
    ptype = str(crop_ent.get("primitive_type") or "")
    try:
        if ptype == "line":
            s, e = coords["start"], coords["end"]
            return (float(s[0]) + float(e[0])) / 2.0, (float(s[1]) + float(e[1])) / 2.0
        if ptype in {"circle", "arc", "ellipse"}:
            c = coords["center"]
            return float(c[0]), float(c[1])
        if ptype == "rectangle":
            p1, p2 = coords["p1"], coords["p2"]
            return (float(p1[0]) + float(p2[0])) / 2.0, (float(p1[1]) + float(p2[1])) / 2.0
        if ptype == "polyline":
            pts = coords["points"]
            return (
                sum(float(p[0]) for p in pts) / len(pts),
                sum(float(p[1]) for p in pts) / len(pts),
            )
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None
    return None


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def hit_test_geometry_entity(
    crop_x: float,
    crop_y: float,
    entity: dict[str, Any],
    ctx: dict[str, Any] | None,
    *,
    tol_px: float = 8.0,
) -> bool:
    """Return True if crop coordinate (crop_x, crop_y) hits entity within tol_px."""
    ent = geometry_to_crop_space(entity, ctx)
    coords = ent.get("coordinates") or {}
    params = ent.get("parameters") or {}
    ptype = str(ent.get("primitive_type") or "")
    try:
        if ptype == "line":
            s, e = coords["start"], coords["end"]
            return _point_to_segment_dist(crop_x, crop_y, float(s[0]), float(s[1]), float(e[0]), float(e[1])) <= tol_px
        if ptype == "circle":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            r = float(params.get("radius", 0.0))
            d = math.hypot(crop_x - cx, crop_y - cy)
            return abs(d - r) <= tol_px or d <= min(tol_px, r)
        if ptype == "arc":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            r = float(params.get("radius", 0.0))
            d = math.hypot(crop_x - cx, crop_y - cy)
            return abs(d - r) <= tol_px
        if ptype == "rectangle":
            x1, y1 = float(coords["p1"][0]), float(coords["p1"][1])
            x2, y2 = float(coords["p2"][0]), float(coords["p2"][1])
            lx1, lx2 = min(x1, x2), max(x1, x2)
            ly1, ly2 = min(y1, y2), max(y1, y2)
            edges = (
                (lx1, ly1, lx2, ly1),
                (lx2, ly1, lx2, ly2),
                (lx2, ly2, lx1, ly2),
                (lx1, ly2, lx1, ly1),
            )
            return any(_point_to_segment_dist(crop_x, crop_y, *ed) <= tol_px for ed in edges)
        if ptype == "polyline":
            pts = coords["points"]
            pairs = list(zip(pts, pts[1:]))
            if params.get("closed") and len(pts) >= 3:
                pairs.append((pts[-1], pts[0]))
            return any(
                _point_to_segment_dist(crop_x, crop_y, float(a[0]), float(a[1]), float(b[0]), float(b[1])) <= tol_px
                for a, b in pairs
            )
        if ptype == "ellipse":
            cx, cy = float(coords["center"][0]), float(coords["center"][1])
            rx = max(1.0, float(params.get("rx", 1.0)))
            ry = max(1.0, float(params.get("ry", 1.0)))
            norm = ((crop_x - cx) / rx) ** 2 + ((crop_y - cy) / ry) ** 2
            return abs(math.sqrt(norm) - 1.0) * min(rx, ry) <= tol_px or math.hypot(crop_x - cx, crop_y - cy) <= tol_px
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return False


def infer_dimension_type(raw_text: str, hint_kind: str | None = None) -> str:
    """Classify a CAD dimension string into a structured dimension_type."""
    text = " ".join(str(raw_text or "").strip().split())
    if not text:
        return "unknown"
    hint = str(hint_kind or "").strip().lower()
    if hint in VALID_DIMENSION_TYPES and hint not in {"linear", "unknown"}:
        return hint

    if _GDT_DIM_RE.search(text):
        return "gdt"
    if _CBORE_DIM_RE.search(text):
        return "counterbore"
    if _CSK_DIM_RE.search(text):
        return "countersink"
    if _CHAMFER_DIM_RE.search(text):
        return "chamfer"
    if _THREAD_VAL_RE.search(text):
        return "thread"
    if _DIA_PREFIX_RE.search(text):
        return "diameter"
    if _RAD_PREFIX_RE.search(text):
        return "radius"
    if _DEPTH_DIM_RE.search(text):
        return "depth"
    if _ANGULAR_DIM_RE.search(text):
        return "angular"
    if hint in {"horizontal", "vertical"}:
        return hint
    if _FIRST_NUMBER_RE.search(text):
        if text.startswith(("±", "+/-")):
            return "tolerance"
        return "linear"
    return "unknown"


def parse_structured_dimension(
    raw_text: str,
    *,
    dimension_id: str | None = None,
    dimension_type: str | None = None,
    bbox: Any = None,
    bbox_is_page_coords: bool = True,
    coord_ctx: dict[str, Any] | None = None,
    source_view_id: str | None = None,
    target_geometry_id: str | list[str] | None = None,
    association_status: str | None = None,
    evidence: str | None = None,
    verification_status: str = "detected",
    unit: str | None = None,
) -> dict[str, Any]:
    """Build a spatially grounded structured dimension object."""
    clean_text = " ".join(str(raw_text or "").strip().split())
    dtype = str(dimension_type or "").strip().lower()
    if dtype not in VALID_DIMENSION_TYPES:
        dtype = infer_dimension_type(clean_text, hint_kind=dimension_type)

    parsed_value: float | None = None
    if dtype == "chamfer":
        cm = _CHAMFER_DIM_RE.search(clean_text)
        if cm:
            num_str = cm.group("cval") or cm.group("leg")
            if num_str:
                parsed_value = float(num_str.replace(",", "."))
    if parsed_value is None:
        m = _DIA_PREFIX_RE.search(clean_text) or _RAD_PREFIX_RE.search(clean_text) or _DEPTH_DIM_RE.search(clean_text)
        if m and m.group("val"):
            parsed_value = float(m.group("val").replace(",", "."))
        else:
            nm = _FIRST_NUMBER_RE.search(clean_text)
            if nm:
                try:
                    parsed_value = float(nm.group(0).replace(",", "."))
                except ValueError:
                    parsed_value = None

    tol_m = _TOL_RE.search(clean_text)
    tolerance = tol_m.group("tol").replace("+/-", "±") if tol_m else None

    det_unit = unit
    if det_unit is None:
        um = _UNIT_RE.search(clean_text)
        if um:
            u = um.group("unit").lower()
            det_unit = "in" if u.startswith("in") else ("deg" if u == "deg" else "mm")
        elif dtype == "angular":
            det_unit = "deg"

    page_bbox = bbox_to_list(bbox)
    if page_bbox is not None and not bbox_is_page_coords and coord_ctx is not None:
        page_bbox = crop_to_page_bbox(page_bbox, coord_ctx)

    assoc = str(association_status or "").strip().lower()
    if assoc not in VALID_ASSOCIATION_STATUSES:
        assoc = "unresolved"

    vstat = str(verification_status or "detected").strip().lower()
    if vstat not in VALID_VERIFICATION_STATUSES:
        vstat = "detected"

    return {
        "dimension_id": str(dimension_id or "").strip(),
        "raw_text": clean_text,
        "dimension_type": dtype,
        "parsed_value": parsed_value,
        "unit": det_unit,
        "tolerance": tolerance,
        "bbox": page_bbox,
        "source_view_id": source_view_id,
        "target_geometry_id": target_geometry_id,
        "association_status": assoc,
        "evidence": str(evidence or "").strip(),
        "verification_status": vstat,
    }


def validate_structured_dimension(
    dim: dict[str, Any],
    *,
    valid_view_ids: set[str] | None = None,
    valid_geometry_ids: set[str] | None = None,
    bounds_wh: tuple[int, int] | None = None,
) -> list[str]:
    errors: list[str] = []
    did = str(dim.get("dimension_id") or "").strip()
    if not did:
        errors.append("Structured dimension missing dimension_id.")
    raw = str(dim.get("raw_text") or "").strip()
    if not raw:
        errors.append(f"{did or '<dim>'}: raw_text must be non-empty.")
    dtype = str(dim.get("dimension_type") or "")
    if dtype not in VALID_DIMENSION_TYPES:
        errors.append(f"{did}: invalid dimension_type '{dtype}'.")
    assoc = str(dim.get("association_status") or "")
    if assoc not in VALID_ASSOCIATION_STATUSES:
        errors.append(f"{did}: invalid association_status '{assoc}'.")
    vstat = str(dim.get("verification_status") or "")
    if vstat not in VALID_VERIFICATION_STATUSES:
        errors.append(f"{did}: invalid verification_status '{vstat}'.")

    svid = dim.get("source_view_id")
    if valid_view_ids is not None and svid and svid not in valid_view_ids:
        errors.append(f"{did}: source_view_id '{svid}' not found in views.")

    tgid = dim.get("target_geometry_id")
    if valid_geometry_ids is not None and tgid:
        targets = [tgid] if isinstance(tgid, str) else (list(tgid) if isinstance(tgid, list) else [])
        for tid in targets:
            if tid not in valid_geometry_ids:
                errors.append(f"{did}: broken target_geometry_id '{tid}'.")

    bbox = dim.get("bbox")
    if bbox is not None:
        vals = bbox_to_list(bbox)
        if vals is None or vals[2] <= vals[0] or vals[3] <= vals[1]:
            errors.append(f"{did}: invalid dimension bbox {bbox}.")
        elif bounds_wh is not None:
            bw, bh = bounds_wh
            if vals[0] < -2.0 or vals[1] < -2.0 or vals[2] > bw + 2.0 or vals[3] > bh + 2.0:
                errors.append(f"{did}: dimension bbox {vals} outside bounds {bw}x{bh}.")
    return errors


def detect_projection_evidence(
    words_or_lines: list[dict[str, Any]] | None = None,
    *,
    metadata: dict[str, Any] | None = None,
    gray_image: Any = None,
) -> dict[str, Any]:
    """Detect explicit projection evidence (text, notes, metadata, or ISO projection symbol).

    Never guesses third_angle/first_angle from view positions alone; returns 'unknown' when absent or conflicting.
    """
    evidence: list[dict[str, Any]] = []
    found_stds: set[str] = set()

    def _scan_text(text: str, source_tag: str) -> None:
        if not text:
            return
        for match in _EXPLICIT_PROJECTION_RE.finditer(text):
            if match.group("std"):
                std = "first_angle" if match.group("std").lower() == "first" else "third_angle"
            elif match.group("iso"):
                std = "first_angle" if match.group("iso").upper() == "E" else "third_angle"
            else:
                continue
            found_stds.add(std)
            evidence.append({
                "source": source_tag,
                "raw_text": match.group(0),
                "projection_standard": std,
            })

    if isinstance(metadata, dict):
        for key in ("projection_standard", "projection_note", "title_block_text", "notes"):
            val = metadata.get(key)
            if isinstance(val, str):
                if val in {"first_angle", "third_angle"}:
                    found_stds.add(val)
                    evidence.append({"source": f"metadata.{key}", "raw_text": val, "projection_standard": val})
                else:
                    _scan_text(val, f"metadata.{key}")

    for item in words_or_lines or []:
        txt = str(item.get("text") or "")
        _scan_text(txt, str(item.get("recognition_method") or "drawing_text"))

    # Pair adjacent single words like ["THIRD", "ANGLE"] or ["FIRST", "ANGLE"]
    words_seq = [str(item.get("text") or "").strip() for item in (words_or_lines or []) if str(item.get("text") or "").strip()]
    if words_seq:
        _scan_text(" ".join(words_seq), "combined_text_sequence")

    if len(found_stds) == 1:
        return {
            "projection_standard": found_stds.pop(),
            "status": "explicit",
            "evidence": evidence,
        }
    if len(found_stds) > 1:
        return {
            "projection_standard": "unknown",
            "status": "conflicting",
            "evidence": evidence,
        }
    return {
        "projection_standard": "unknown",
        "status": "unknown",
        "evidence": [],
    }


def classify_safe_feature_candidates(
    dimensions: list[Any],
    *,
    raw_words: list[dict[str, Any]] | None = None,
    geometry_entities: list[dict[str, Any]] | None = None,
    geom_evidence: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Produce conservative suggested_features + feature_evidence without unsafe over-claims.

    Rules (Section 5):
    - 'Ø20' alone -> 'circular_feature' (NOT 'through_hole')
    - 'Ø20 THRU' -> 'through_hole' candidate
    - 'Ø20' + verified internal circular geometry -> 'circular_feature' with internal-geometry evidence
    - 'R10' alone -> 'radius_dimension' (NOT 'fillet')
    - Radius dimension + verified corner arc geometry -> 'fillet' candidate
    """
    suggested: list[str] = []
    evidence: dict[str, str] = {}

    def _add(tag: str, why: str) -> None:
        if tag not in suggested:
            suggested.append(tag)
        if tag in evidence and why not in evidence[tag]:
            evidence[tag] = f"{evidence[tag]} + {why}"
        elif tag not in evidence:
            evidence[tag] = why

    dim_texts: list[str] = []
    for d in dimensions or []:
        if isinstance(d, dict):
            txt = str(d.get("raw_text") or "").strip()
        else:
            txt = str(d or "").strip()
        if txt:
            dim_texts.append(txt)
    for w in raw_words or []:
        t = str(w.get("text") or "").strip()
        if t:
            dim_texts.append(t)

    joined_up = " | ".join(dim_texts).upper()
    verified_geoms = [
        g for g in (geometry_entities or [])
        if str(g.get("verification_status") or "") == "verified"
    ]
    has_verified_internal_circle = any(
        str(g.get("primitive_type") or "") == "circle"
        and (
            str(g.get("line_role") or "") == "hidden"
            or "hole" in str(g.get("semantic_class") or "").lower()
            or "bore" in str(g.get("semantic_class") or "").lower()
            or "internal" in str(g.get("semantic_class") or "").lower()
        )
        for g in verified_geoms
    )
    has_verified_corner_arc = any(
        str(g.get("primitive_type") or "") == "arc"
        for g in verified_geoms
    )
    contour_has_fillet = bool(geom_evidence and geom_evidence.get("fillet") and "curved corner" in geom_evidence["fillet"])
    contour_has_chamfer = bool(geom_evidence and geom_evidence.get("chamfer") and "bevel" in geom_evidence["chamfer"])

    for txt in dim_texts:
        up = txt.upper()
        if _CBORE_DIM_RE.search(txt):
            _add("counterbore", f"callout '{txt}'")
        if _CSK_DIM_RE.search(txt):
            _add("countersink", f"callout '{txt}'")
        if _CHAMFER_DIM_RE.search(txt) or "CHAMFER" in up:
            if contour_has_chamfer:
                _add("chamfer", f"callout '{txt}' + {geom_evidence['chamfer']}")
            else:
                _add("chamfer", f"chamfer callout '{txt}'")
        if _THREAD_VAL_RE.search(txt) or "THREAD" in up:
            _add("thread", f"thread callout '{txt}'")
        if "KEYWAY" in up or "KEYSEAT" in up:
            _add("keyway", f"callout '{txt}'")
        if "SLOT" in up:
            _add("slot", f"callout '{txt}'")
        if _DEPTH_DIM_RE.search(txt) and not _CBORE_DIM_RE.search(txt):
            _add("blind_hole", f"depth callout '{txt}'")

        if _DIA_PREFIX_RE.search(txt) or "DIA" in up:
            if "THRU" in up or "THROUGH" in up or "THRU" in joined_up or "THROUGH" in joined_up:
                _add("through_hole", f"diameter '{txt}' + THRU note")
            elif _DEPTH_DIM_RE.search(txt):
                _add("blind_hole", f"diameter '{txt}' + depth")
            elif has_verified_internal_circle:
                _add("circular_feature", f"diameter '{txt}' with verified internal circular geometry")
            else:
                _add("circular_feature", f"diameter '{txt}' alone (hole vs boss unestablished)")

        if _RAD_PREFIX_RE.search(txt) or "FILLET" in up or "ROUND" in up:
            if has_verified_corner_arc or contour_has_fillet:
                ev_str = "verified corner arc" if has_verified_corner_arc else geom_evidence["fillet"]
                _add("fillet", f"radius '{txt}' + {ev_str}")
            else:
                _add("radius_dimension", f"radius '{txt}' alone (fillet vs curved edge unverified)")

    # Add purely contour-backed evidence where geometry clearly exists without overclaiming holes
    if geom_evidence:
        if contour_has_fillet and "fillet" not in suggested:
            _add("fillet", geom_evidence["fillet"])
        if contour_has_chamfer and "chamfer" not in suggested:
            _add("chamfer", geom_evidence["chamfer"])
        for neutral_key in ("outer_profile", "slot", "keyway", "pocket"):
            if geom_evidence.get(neutral_key):
                _add(neutral_key, geom_evidence[neutral_key])
        if geom_evidence.get("through_hole") and "through_hole" not in suggested and "blind_hole" not in suggested:
            # Downgrade bare contour circles from 'through_hole' to neutral 'circular_feature'
            _add("circular_feature", geom_evidence["through_hole"])
        if geom_evidence.get("counterbore") and "counterbore" not in suggested:
            _add("counterbore", geom_evidence["counterbore"])

    return {"suggested_features": suggested, "feature_evidence": evidence}


def make_relationship(
    relationship_id: str,
    relationship_type: str,
    source_id: str,
    target_id: str,
    *,
    description: str = "",
    verification_status: str = "suggested",
    evidence: str = "",
) -> dict[str, Any]:
    rtype = str(relationship_type or "").strip().lower()
    if rtype not in VALID_RELATIONSHIP_TYPES:
        raise ValueError(f"Unsupported relationship_type '{relationship_type}'.")
    vstat = str(verification_status or "suggested").strip().lower()
    if vstat not in VALID_VERIFICATION_STATUSES:
        vstat = "suggested"
    return {
        "relationship_id": str(relationship_id).strip(),
        "relationship_type": rtype,
        "source_id": str(source_id).strip(),
        "target_id": str(target_id).strip(),
        "description": str(description or "").strip(),
        "verification_status": vstat,
        "evidence": str(evidence or "").strip(),
    }


def validate_relationship(
    rel: dict[str, Any],
    *,
    valid_view_ids: set[str] | None = None,
    valid_geometry_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    rid = str(rel.get("relationship_id") or "").strip()
    if not rid:
        errors.append("Relationship missing relationship_id.")
    rtype = str(rel.get("relationship_type") or "")
    if rtype not in VALID_RELATIONSHIP_TYPES:
        errors.append(f"{rid or '<rel>'}: invalid relationship_type '{rtype}'.")
    vstat = str(rel.get("verification_status") or "")
    if vstat not in VALID_VERIFICATION_STATUSES:
        errors.append(f"{rid}: invalid verification_status '{vstat}'.")
    src = str(rel.get("source_id") or "").strip()
    dst = str(rel.get("target_id") or "").strip()
    if not src or not dst:
        errors.append(f"{rid}: source_id and target_id are required.")
        return errors

    valid_ids = set(valid_view_ids or set()) | set(valid_geometry_ids or set())
    if valid_ids:
        if rtype == "shared_feature":
            if src not in valid_ids or dst not in valid_ids:
                errors.append(f"{rid}: broken shared_feature endpoint ('{src}' -> '{dst}').")
        elif valid_view_ids is not None and (src not in valid_view_ids or dst not in valid_view_ids):
            errors.append(f"{rid}: broken view relationship endpoint ('{src}' -> '{dst}').")
    return errors


def build_v2_envelope_from_record(
    record: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    mark_legacy_flag: bool = True,
) -> dict[str, Any]:
    """Convert any v1 or partial v2 record non-destructively into canonical Schema v2.0 form."""
    out = copy.deepcopy(record)
    was_legacy = is_legacy_v1_record(out)
    coord_ctx = extract_coordinate_context(out, metadata=metadata)
    target = out.setdefault("target", {})
    task = str(out.get("task") or target.get("view_type") or "orthographic_sheet")
    image_id = str(out.get("image_id") or "")

    # Canonical source block
    page_num = int((metadata or {}).get("page_number") or (out.get("source") or {}).get("page_number") or 1)
    source_block = {
        "source_drawing_id": str(out.get("source_drawing_id") or image_id),
        "source_file": str(out.get("source_filename") or ""),
        "page_number": page_num,
        "image_id": image_id,
        "image_rel_path": str(out.get("image_rel_path") or ""),
    }

    # Projection standard: preserve unknown unless explicitly known
    raw_proj = str(
        (out.get("drawing") or {}).get("projection_standard")
        or target.get("projection_standard")
        or "unknown"
    ).strip().lower()
    if raw_proj == "single_view":
        raw_proj = "unknown"
    if raw_proj not in VALID_PROJECTION_STATES:
        raw_proj = "unknown"

    drawing_block = copy.deepcopy(out.get("drawing") or {})
    drawing_block.setdefault("projection_standard", raw_proj)
    drawing_block["projection_standard"] = raw_proj
    drawing_block.setdefault("projection_status", "verified" if (out.get("review_status") == "verified" and raw_proj != "unknown") else ("unresolved" if raw_proj == "unknown" else "suggested"))
    drawing_block.setdefault("projection_evidence", [])
    drawing_block.setdefault("units", "mm")

    # Views in canonical original-page coordinates
    v2_views: list[dict[str, Any]] = []
    if isinstance(out.get("views"), list) and out["views"] and not was_legacy:
        v2_views = copy.deepcopy(out["views"])
        if task == "orthographic_sheet":
            tviews_by_id = {
                str(tv.get("view_id") or f"view-{i:02d}"): tv
                for i, tv in enumerate(target.get("views") or [], start=1)
                if isinstance(tv, dict)
            }
            rec_verified = str(out.get("review_status") or "") == "verified"
            for v2v in v2_views:
                if not isinstance(v2v, dict):
                    continue
                vid = str(v2v.get("view_id") or "")
                tv = tviews_by_id.get(vid)
                if tv is None:
                    continue
                t_role = str(tv.get("role") or "unknown")
                if t_role != "unknown" and str(v2v.get("view_role") or "unknown") in {"", "unknown"}:
                    v2v["view_role"] = t_role
                    v2v["role_status"] = "verified" if rec_verified else "suggested"
                elif t_role != str(v2v.get("view_role") or "unknown") and str(v2v.get("role_status") or "") != "verified":
                    v2v["view_role"] = t_role
                    v2v["role_status"] = "suggested" if t_role != "unknown" else "unresolved"
                t_box = tv.get("bbox_2d")
                if isinstance(t_box, list) and len(t_box) == 4 and not v2v.get("bbox_crop_2d"):
                    v2v["bbox_crop_2d"] = list(t_box)
                    pbox = crop_to_page_bbox(t_box, coord_ctx)
                    if pbox:
                        v2v["bbox"] = bbox_to_dict(pbox) or {}
    elif task == "orthographic_sheet":
        for idx, v in enumerate(target.get("views") or [], start=1):
            vid = str(v.get("view_id") or f"view-{idx:02d}")
            crop_box = v.get("bbox_2d")
            page_box = crop_to_page_bbox(crop_box, coord_ctx) if crop_box else None
            role = str(v.get("role") or "unknown")
            rec_verified = str(out.get("review_status") or "") == "verified"
            v2_views.append({
                "view_id": vid,
                "view_type": "orthographic",
                "view_role": role,
                "suggested_role": v.get("suggested_role") or (role if role != "unknown" else None),
                "role_status": "verified" if (rec_verified and role != "unknown") else ("suggested" if role != "unknown" else "unresolved"),
                "bbox": bbox_to_dict(page_box) or {},
                "bbox_crop_2d": list(crop_box) if crop_box else None,
                "verification_status": "verified" if rec_verified else "unverified",
            })
    else:
        full_crop = [0, 0, coord_ctx["crop_width"], coord_ctx["crop_height"]]
        page_box = crop_to_page_bbox(full_crop, coord_ctx)
        v2_views.append({
            "view_id": "view-01",
            "view_type": task,
            "view_role": task,
            "suggested_role": task,
            "role_status": "verified" if out.get("review_status") == "verified" else "suggested",
            "bbox": bbox_to_dict(page_box) or {},
            "bbox_crop_2d": full_crop,
            "verification_status": "verified" if out.get("review_status") == "verified" else "unverified",
        })

    # Structured dimensions (preserve existing v2 dicts AND reconcile any new target strings)
    v2_dims: list[dict[str, Any]] = []
    if isinstance(out.get("dimensions"), list) and len(out["dimensions"]) > 0 and all(isinstance(d, dict) for d in out["dimensions"]):
        v2_dims = copy.deepcopy(out["dimensions"])
    existing_dim_keys = {
        (str(d.get("source_view_id") or "view-01"), str(d.get("raw_text") or "").strip())
        for d in v2_dims
        if isinstance(d, dict)
    }
    dim_idx = len(v2_dims) + 1
    rec_verified = str(out.get("review_status") or "") == "verified"
    if task == "orthographic_sheet":
        for v in target.get("views") or []:
            vid = str(v.get("view_id") or "view-01")
            for d_item in v.get("dimensions") or []:
                raw_txt = (d_item.get("raw_text", "") if isinstance(d_item, dict) else str(d_item)).strip()
                if not raw_txt or (vid, raw_txt) in existing_dim_keys:
                    continue
                v2_dims.append(
                    parse_structured_dimension(
                        raw_txt,
                        dimension_id=f"DIM_{dim_idx:03d}",
                        source_view_id=vid,
                        association_status="unresolved",
                        verification_status="verified" if rec_verified else "suggested",
                    )
                )
                existing_dim_keys.add((vid, raw_txt))
                dim_idx += 1
    elif task in {"section", "detail"}:
        vid = v2_views[0]["view_id"] if v2_views else "view-01"
        for d_item in target.get("dimensions") or []:
            raw_txt = (d_item.get("raw_text", "") if isinstance(d_item, dict) else str(d_item)).strip()
            if not raw_txt or (vid, raw_txt) in existing_dim_keys:
                continue
            v2_dims.append(
                parse_structured_dimension(
                    raw_txt,
                    dimension_id=f"DIM_{dim_idx:03d}",
                    source_view_id=vid,
                    association_status="unresolved",
                    verification_status="verified" if rec_verified else "suggested",
                )
            )
            existing_dim_keys.add((vid, raw_txt))
            dim_idx += 1

    # Features separation: legacy draft tags stay in suggested_features until verified
    suggested_features = list(out.get("suggested_features") or [])
    verified_features = list(out.get("verified_features") or [])
    rejected_features = list(out.get("rejected_features") or [])
    feature_evidence = copy.deepcopy(out.get("feature_evidence") or {})

    if not suggested_features and not verified_features:
        legacy_tags: list[str] = []
        if task == "orthographic_sheet":
            for v in target.get("views") or []:
                for tag in v.get("sketch_entities") or []:
                    if str(tag) not in legacy_tags:
                        legacy_tags.append(str(tag))
        elif task == "section":
            legacy_tags = [str(t) for t in (target.get("internal_features") or [])]
        elif task == "detail":
            legacy_tags = [str(t) for t in (target.get("local_features") or [])]
        if out.get("review_status") == "verified":
            verified_features = legacy_tags
        else:
            suggested_features = legacy_tags

    out["source"] = source_block
    out["coordinate_context"] = coord_ctx
    out["drawing"] = drawing_block
    out["views"] = v2_views
    out["geometry"] = copy.deepcopy(out.get("geometry") or [])
    out["dimensions"] = v2_dims
    out["relationships"] = copy.deepcopy(out.get("relationships") or [])
    out["suggested_features"] = suggested_features
    out["feature_evidence"] = feature_evidence
    out["verified_features"] = verified_features
    out["rejected_features"] = rejected_features
    if mark_legacy_flag:
        out["_is_legacy_v1"] = was_legacy
        if was_legacy:
            out.setdefault("_legacy_schema_version", out.get("schema_version", 1))
    return out


def sync_legacy_target_from_v2(record: dict[str, Any]) -> dict[str, Any]:
    """Synchronize record['target'] from canonical Schema v2.0 fields while saving."""
    coord_ctx = extract_coordinate_context(record)
    target = record.setdefault("target", {})
    task = str(record.get("task") or target.get("view_type") or "orthographic_sheet")
    dims_by_view: dict[str, list[str]] = {}
    for d in record.get("dimensions") or []:
        if not isinstance(d, dict):
            continue
        vid = str(d.get("source_view_id") or "")
        raw = str(d.get("raw_text") or "").strip()
        if raw:
            dims_by_view.setdefault(vid, []).append(raw)

    if task == "orthographic_sheet":
        proj = str((record.get("drawing") or {}).get("projection_standard") or "unknown")
        target["projection_standard"] = proj if proj in LEGACY_PROJECTION_STATES else "unknown"
        synced_views = []
        v2_views = record.get("views") or []
        old_views_by_id = {str(v.get("view_id") or ""): v for v in (target.get("views") or [])}
        for idx, v in enumerate(v2_views, start=1):
            vid = str(v.get("view_id") or f"view-{idx:02d}")
            crop_box = v.get("bbox_crop_2d")
            if not crop_box and v.get("bbox"):
                crop_box = page_to_crop_bbox(v["bbox"], coord_ctx)
            old_v = old_views_by_id.get(vid, {})
            # Preserve per-view verified semantic features if populated, else verified_features
            feats = list(old_v.get("sketch_entities") or [])
            if not feats and record.get("verified_features"):
                feats = list(record["verified_features"])
            synced_views.append({
                "view_id": vid,
                "role": str(v.get("view_role") or "unknown"),
                "bbox_2d": list(crop_box) if crop_box else list(old_v.get("bbox_2d") or [0, 0, 10, 10]),
                "dimensions": dims_by_view.get(vid, []),
                "sketch_entities": feats,
            })
        target["views"] = synced_views
    elif task in {"section", "detail"}:
        all_dims = [str(d.get("raw_text") or "").strip() for d in (record.get("dimensions") or []) if isinstance(d, dict) and str(d.get("raw_text") or "").strip()]
        target["dimensions"] = all_dims
        feat_key = "internal_features" if task == "section" else "local_features"
        if record.get("verified_features"):
            target[feat_key] = list(record["verified_features"])

    return record
