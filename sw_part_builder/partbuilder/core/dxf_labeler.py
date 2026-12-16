"""DXF -> rendered engineering drawing + exact Schema v2.0 labels.

The drawing is rendered by this module (not by a third-party backend) so every label is
computed from the same world->pixel transform that produced the pixels.  Output coordinates
are page pixels with the origin at the top-left; arc angles follow the studio convention
(atan2 in pixel coordinates, sweep runs start -> end with increasing angle).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .annotation_schema_v2 import infer_dimension_type, make_geometry_entity

try:  # ezdxf is a declared dependency; keep import errors readable.
    import ezdxf
except ImportError as exc:  # pragma: no cover
    raise ImportError("ezdxf is required: pip install ezdxf") from exc

FONT_CANDIDATES = ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf")
CAP_HEIGHT_RATIO = 0.73  # CAD text height is the cap height; PIL font size is larger.


# ----------------------------------------------------------------------------- data

@dataclass
class Prim:
    kind: str                    # line | circle | arc
    role: str                    # visible | hidden | centre
    pts: tuple[float, ...]       # line: x1,y1,x2,y2 | circle: cx,cy,r | arc: cx,cy,r,a0,a1 (world, CCW deg)
    layer: str = ""
    from_dim: bool = False
    filled: tuple[tuple[float, float], ...] = ()   # solid arrow heads: polygon vertices


@dataclass
class TextItem:
    text: str
    x: float
    y: float
    height: float
    rotation: float
    anchor: str                  # two letters: h in l|c|r, v in t|m|b
    dim_index: int | None = None


@dataclass
class DimItem:
    index: int
    dimtype: int
    measurement: float | None
    defpoints: list[tuple[float, float]]
    texts: list[TextItem] = field(default_factory=list)


@dataclass
class ParsedDrawing:
    prims: list[Prim]
    texts: list[TextItem]
    dims: list[DimItem]
    source: str = ""


# ------------------------------------------------------------------------- parsing

def _clean_text(s: str) -> str:
    s = re.sub(r"\\U\+([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), s or "")
    for a, b in (("%%c", "Ø"), ("%%C", "Ø"), ("%%d", "°"), ("%%D", "°"), ("%%p", "±"), ("%%P", "±"),
                 ("\u2205", "Ø"), ("\u2300", "Ø")):
        s = s.replace(a, b)
    return " ".join(s.replace("\\P", " ").replace("\n", " ").split())


def _role_of(e: Any, doc: Any) -> str:
    layer = str(e.dxf.get("layer", "0") or "0")
    lt = str(e.dxf.get("linetype", "BYLAYER") or "BYLAYER").upper()
    if lt in {"BYLAYER", "BYBLOCK", ""}:
        try:
            lt = str(doc.layers.get(layer).dxf.linetype).upper()
        except Exception:  # noqa: BLE001
            lt = "CONTINUOUS"
    name = f"{lt} {layer}".upper()
    if any(k in name for k in ("HIDDEN", "HID", "DASHED")):
        return "hidden"
    if any(k in name for k in ("CENTER", "CENTRE", "AXIS", "DASHDOT", "CHAIN")):
        return "centre"
    return "visible"


def _text_item(e: Any, dim_index: int | None) -> TextItem | None:
    t = e.dxftype()
    try:
        if t == "MTEXT":
            raw = e.plain_text(split=False)
            ins = e.dxf.insert
            height = float(e.dxf.get("char_height", 2.5) or 2.5)
            if e.dxf.hasattr("text_direction"):
                d = e.dxf.text_direction
                rot = math.degrees(math.atan2(d.y, d.x))
            else:
                rot = float(e.dxf.get("rotation", 0.0) or 0.0)
            ap = int(e.dxf.get("attachment_point", 1) or 1)
            anchor = {1: "lt", 2: "ct", 3: "rt", 4: "lm", 5: "cm", 6: "rm", 7: "lb", 8: "cb", 9: "rb"}.get(ap, "lt")
        else:  # TEXT
            raw = e.dxf.text
            ha = int(e.dxf.get("halign", 0) or 0)
            va = int(e.dxf.get("valign", 0) or 0)
            ins = e.dxf.align_point if (ha or va) and e.dxf.hasattr("align_point") else e.dxf.insert
            height = float(e.dxf.get("height", 2.5) or 2.5)
            rot = float(e.dxf.get("rotation", 0.0) or 0.0)
            hch = {0: "l", 1: "c", 2: "r", 4: "c"}.get(ha, "l")
            vch = {0: "b", 1: "b", 2: "m", 3: "t"}.get(va, "b")
            if ha == 4:
                vch = "m"
            anchor = hch + vch
        text = _clean_text(raw)
    except Exception:  # noqa: BLE001
        return None
    if not text:
        return None
    return TextItem(text, float(ins.x), float(ins.y), height, rot, anchor, dim_index)


def parse_dxf(path: str | Path) -> ParsedDrawing:
    doc = ezdxf.readfile(str(path))
    out = ParsedDrawing([], [], [], source=Path(path).name)

    def add_text(e: Any, dim: DimItem | None) -> None:
        item = _text_item(e, dim.index if dim else None)
        if item:
            (dim.texts if dim else out.texts).append(item)

    def walk(e: Any, dim: DimItem | None, depth: int = 0) -> None:
        if depth > 8:
            return
        t = e.dxftype()
        if t == "INSERT":
            for v in e.virtual_entities():
                walk(v, dim, depth + 1)
        elif t == "DIMENSION":
            try:
                meas = e.get_measurement()
                meas = float(meas) if not hasattr(meas, "x") else None
            except Exception:  # noqa: BLE001
                meas = None
            dps = []
            for attr in ("defpoint", "defpoint2", "defpoint3", "defpoint4", "defpoint5"):
                if e.dxf.hasattr(attr):
                    p = e.dxf.get(attr)
                    dps.append((float(p.x), float(p.y)))
            item = DimItem(len(out.dims), int(e.dxf.get("dimtype", 0) or 0) & 7, meas, dps)
            out.dims.append(item)
            try:
                children = list(e.virtual_entities())
            except Exception:  # noqa: BLE001
                children = []
            for v in children:
                walk(v, item, depth + 1)
        elif t == "LINE":
            s, en = e.dxf.start, e.dxf.end
            out.prims.append(Prim("line", _role_of(e, doc), (s.x, s.y, en.x, en.y), str(e.dxf.layer), dim is not None))
        elif t == "CIRCLE":
            c = e.dxf.center
            out.prims.append(Prim("circle", _role_of(e, doc), (c.x, c.y, float(e.dxf.radius)), str(e.dxf.layer), dim is not None))
        elif t == "ARC":
            c = e.dxf.center
            out.prims.append(Prim("arc", _role_of(e, doc), (c.x, c.y, float(e.dxf.radius),
                                                          float(e.dxf.start_angle), float(e.dxf.end_angle)),
                                  str(e.dxf.layer), dim is not None))
        elif t in {"LWPOLYLINE", "POLYLINE"}:
            for v in e.virtual_entities():
                walk(v, dim, depth + 1)
        elif t in {"SPLINE", "ELLIPSE"}:
            pts = [(p.x, p.y) for p in e.flattening(0.05)]
            role = _role_of(e, doc)
            for a, b in zip(pts, pts[1:]):
                out.prims.append(Prim("line", role, (a[0], a[1], b[0], b[1]), str(e.dxf.layer), dim is not None))
        elif t in {"SOLID", "TRACE"}:
            verts = [(float(v.x), float(v.y)) for v in e.wcs_vertices(close=False)]
            uniq = list(dict.fromkeys(verts))
            if len(uniq) >= 3:
                out.prims.append(Prim("line", "visible", (0, 0, 0, 0), str(e.dxf.layer), True, filled=tuple(uniq)))
        elif t in {"TEXT", "MTEXT"}:
            add_text(e, dim)

    for e in doc.modelspace():
        walk(e, None)
    return out


# --------------------------------------------------------------------------- frame

@dataclass
class Frame:
    minx: float
    maxy: float
    scale: float
    margin: float
    width: int
    height: int

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return self.margin + (x - self.minx) * self.scale, self.margin + (self.maxy - y) * self.scale


def _prim_bbox(p: Prim) -> tuple[float, float, float, float]:
    if p.filled:
        xs, ys = [v[0] for v in p.filled], [v[1] for v in p.filled]
        return min(xs), min(ys), max(xs), max(ys)
    if p.kind == "line":
        x1, y1, x2, y2 = p.pts
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    cx, cy, r = p.pts[:3]
    if p.kind == "circle":
        return cx - r, cy - r, cx + r, cy + r
    a0, a1 = p.pts[3], p.pts[4]
    if a1 < a0:
        a1 += 360.0
    angs = [a0, a1] + [a for a in (0, 90, 180, 270, 360, 450) if a0 < a < a1]
    xs = [cx + r * math.cos(math.radians(a)) for a in angs]
    ys = [cy + r * math.sin(math.radians(a)) for a in angs]
    return min(xs), min(ys), max(xs), max(ys)


FONT_PATHS = (
    *FONT_CANDIDATES,
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
)


def _get_font(px: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(6, int(round(px)))
    for name in FONT_PATHS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_mask(text: str, height_px: float) -> tuple[np.ndarray, int, int]:
    font = _get_font(height_px / CAP_HEIGHT_RATIO)
    l, t, r, b = font.getbbox(text)
    w, h = max(1, r - l), max(1, b - t)
    img = Image.new("L", (w + 4, h + 4), 0)
    ImageDraw.Draw(img).text((2 - l, 2 - t), text, fill=255, font=font)
    return np.asarray(img), w, h


def _place_text(canvas: np.ndarray, item: TextItem, frame: Frame) -> list[float] | None:
    """Draw text onto the canvas; return its tight pixel bbox [x1,y1,x2,y2]."""
    height_px = max(5.0, item.height * frame.scale)
    mask, w, h = _text_mask(item.text, height_px)
    ax = 2 + {"l": 0.0, "c": w / 2.0, "r": float(w)}[item.anchor[0]]
    ay = 2 + {"t": 0.0, "m": h / 2.0, "b": float(h)}[item.anchor[1]]
    px, py = frame.pt(item.x, item.y)
    rot = cv2.getRotationMatrix2D((ax, ay), item.rotation, 1.0)
    rot[0, 2] += px - ax
    rot[1, 2] += py - ay
    hm, wm = mask.shape
    corners = np.array([[0, 0, 1], [wm, 0, 1], [0, hm, 1], [wm, hm, 1]], dtype=np.float64) @ rot.T
    x0, y0 = int(math.floor(corners[:, 0].min())) - 1, int(math.floor(corners[:, 1].min())) - 1
    x1, y1 = int(math.ceil(corners[:, 0].max())) + 1, int(math.ceil(corners[:, 1].max())) + 1
    rot[0, 2] -= x0
    rot[1, 2] -= y0
    warped = cv2.warpAffine(mask, rot, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
    ys, xs = np.nonzero(warped > 60)
    if xs.size == 0:
        return None
    H, W = canvas.shape
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sub = warped[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    canvas[cy0:cy1, cx0:cx1] = np.minimum(canvas[cy0:cy1, cx0:cx1], 255 - sub)
    return [float(xs.min() + x0), float(ys.min() + y0), float(xs.max() + x0 + 1), float(ys.max() + y0 + 1)]


# -------------------------------------------------------------------------- drawing

_SHIFT = 4
_ONE = 1 << _SHIFT


def _p16(x: float, y: float) -> tuple[int, int]:
    return int(round(x * _ONE)), int(round(y * _ONE))


def _dashed(canvas: np.ndarray, pts: list[tuple[float, float]], pattern: list[float], thick: int) -> None:
    """Draw a polyline with a repeating dash pattern (lengths in pixels; even index = ink)."""
    idx, remain, ink = 0, pattern[0], True
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        seg = math.hypot(x2 - x1, y2 - y1)
        if seg < 1e-9:
            continue
        ux, uy = (x2 - x1) / seg, (y2 - y1) / seg
        pos = 0.0
        while pos < seg - 1e-9:
            step = min(remain, seg - pos)
            if ink:
                a = (x1 + ux * pos, y1 + uy * pos)
                b = (x1 + ux * (pos + step), y1 + uy * (pos + step))
                cv2.line(canvas, _p16(*a), _p16(*b), 0, thick, cv2.LINE_AA, _SHIFT)
            pos += step
            remain -= step
            if remain <= 1e-9:
                idx = (idx + 1) % len(pattern)
                remain, ink = pattern[idx], (idx % 2 == 0)


def _arc_points(cx: float, cy: float, r: float, a0: float, a1: float, frame: Frame) -> list[tuple[float, float]]:
    if a1 < a0:
        a1 += 360.0
    n = max(8, int(abs(a1 - a0) / 3.0))
    return [frame.pt(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                     cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _compute_frame(parsed: ParsedDrawing, page_px: int, margin_frac: float) -> tuple[Frame, float]:
    xs: list[float] = []
    ys: list[float] = []
    for p in parsed.prims:
        x0, y0, x1, y1 = _prim_bbox(p)
        xs += [x0, x1]
        ys += [y0, y1]
    for t in parsed.texts + [t for d in parsed.dims for t in d.texts]:
        w = max(1.0, len(t.text)) * t.height * 0.7
        xs += [t.x - w, t.x + w]
        ys += [t.y - w, t.y + w]
    if not xs:
        raise ValueError("DXF contains no drawable entities.")
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    span = max(maxx - minx, maxy - miny, 1e-6)
    margin = page_px * margin_frac
    scale = (page_px - 2 * margin) / span
    width = int(round((maxx - minx) * scale + 2 * margin))
    height = int(round((maxy - miny) * scale + 2 * margin))
    return Frame(minx, maxy, scale, margin, width, height), span


@dataclass
class RenderedDrawing:
    image: np.ndarray                 # uint8 grayscale, white background
    width: int
    height: int
    views: list[dict[str, Any]]
    geometry: list[dict[str, Any]]
    dimensions: list[dict[str, Any]]
    warnings: list[str]


def render_and_label(
    parsed: ParsedDrawing,
    *,
    page_px: int = 2400,
    margin_frac: float = 0.05,
    view_gap_frac: float = 0.04,
    projection_standard: str = "unknown",
    include_plain_lines: bool = False,
    ignore_layers: str | None = None,
) -> RenderedDrawing:
    frame, span = _compute_frame(parsed, page_px, margin_frac)
    canvas = np.full((frame.height, frame.width), 255, np.uint8)
    unit = span / 160.0                              # pattern lengths look like a 160 mm sheet
    visible_t = max(2, int(round(page_px / 900)))
    thin_t = max(1, int(round(visible_t / 2)))
    warnings: list[str] = []
    ignore = re.compile(ignore_layers, re.I) if ignore_layers else None

    # --- draw primitives
    for p in parsed.prims:
        if ignore and ignore.search(p.layer):
            continue
        if p.filled:
            poly = np.array([_p16(*frame.pt(*v)) for v in p.filled], np.int32)
            cv2.fillPoly(canvas, [poly], 0, cv2.LINE_AA, _SHIFT)
            continue
        thick = visible_t if (p.role == "visible" and not p.from_dim) else thin_t
        if p.kind == "line":
            a, b = frame.pt(p.pts[0], p.pts[1]), frame.pt(p.pts[2], p.pts[3])
            if p.role == "visible":
                cv2.line(canvas, _p16(*a), _p16(*b), 0, thick, cv2.LINE_AA, _SHIFT)
            else:
                _dashed(canvas, [a, b], _pattern(p.role, unit, frame.scale), thick)
        elif p.kind == "circle":
            cx, cy = frame.pt(p.pts[0], p.pts[1])
            r = p.pts[2] * frame.scale
            if p.role == "visible":
                cv2.circle(canvas, _p16(cx, cy), int(round(r * _ONE)), 0, thick, cv2.LINE_AA, _SHIFT)
            else:
                _dashed(canvas, _arc_points(p.pts[0], p.pts[1], p.pts[2], 0, 360, frame),
                        _pattern(p.role, unit, frame.scale), thick)
        else:
            cx, cy, r, a0, a1 = p.pts
            if p.role == "visible":
                aa1 = a1 + 360.0 if a1 < a0 else a1
                c = frame.pt(cx, cy)
                cv2.ellipse(canvas, _p16(*c), (int(round(r * frame.scale * _ONE)),) * 2, 0,
                            -aa1, -a0, 0, thick, cv2.LINE_AA, _SHIFT)
            else:
                _dashed(canvas, _arc_points(cx, cy, r, a0, a1, frame), _pattern(p.role, unit, frame.scale), thick)

    # --- draw text (free notes + dimension texts) and keep dimension boxes
    for t in parsed.texts:
        _place_text(canvas, t, frame)
    dim_boxes: dict[int, list[float]] = {}
    dim_text: dict[int, str] = {}
    for d in parsed.dims:
        boxes, texts = [], []
        for t in d.texts:
            b = _place_text(canvas, t, frame)
            if b:
                boxes.append(b)
                texts.append(t.text)
        if boxes:
            dim_boxes[d.index] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                  max(b[2] for b in boxes), max(b[3] for b in boxes)]
            dim_text[d.index] = " ".join(texts)

    views = _cluster_views(parsed, frame, span, view_gap_frac, projection_standard, ignore, warnings)
    geometry = _build_geometry(parsed, frame, views, include_plain_lines, ignore)
    dims = _build_dimensions(parsed, frame, views, geometry, dim_boxes, dim_text)
    return RenderedDrawing(canvas, frame.width, frame.height, views, geometry, dims, warnings)


def _pattern(role: str, unit: float, scale: float) -> list[float]:
    u = unit * scale
    return [3.0 * u, 1.5 * u] if role == "hidden" else [12.0 * u, 2.0 * u, 2.0 * u, 2.0 * u]


# ---------------------------------------------------------------------------- views

def _cluster_views(parsed, frame, span, gap_frac, projection, ignore, warnings) -> list[dict[str, Any]]:
    items = []
    total_area = (frame.width / frame.scale) * (frame.height / frame.scale)
    for p in parsed.prims:
        if p.from_dim or p.filled or (ignore and ignore.search(p.layer)):
            continue
        b = _prim_bbox(p)
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.6 * total_area:     # sheet border / title frame
            continue
        items.append(b)
    if not items:
        return []
    gap = gap_frac * span
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(items)), key=lambda i: items[i][0])
    for ai, i in enumerate(order):
        for j in order[ai + 1:]:
            a, b = items[i], items[j]
            if b[0] > a[2] + gap:
                break  # sorted by x0: every later item starts even further right
            if b[0] <= a[2] + gap and a[0] <= b[2] + gap and b[1] <= a[3] + gap and a[1] <= b[3] + gap:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    wboxes = []
    for idxs in groups.values():
        wboxes.append([min(items[i][0] for i in idxs), min(items[i][1] for i in idxs),
                       max(items[i][2] for i in idxs), max(items[i][3] for i in idxs)])
    # Features that sit inside another cluster's outline (holes, centre lines) belong to that view.
    slack = 0.01 * span
    merged = True
    while merged and len(wboxes) > 1:
        merged = False
        for i, big in enumerate(wboxes):
            for j, small in enumerate(wboxes):
                if i != j and small[0] >= big[0] - slack and small[1] >= big[1] - slack \
                        and small[2] <= big[2] + slack and small[3] <= big[3] + slack:
                    wboxes[i] = [min(big[0], small[0]), min(big[1], small[1]), max(big[2], small[2]), max(big[3], small[3])]
                    del wboxes[j]
                    merged = True
                    break
            if merged:
                break
    boxes = []
    for x0, y0, x1, y1 in wboxes:
        if max(x1 - x0, y1 - y0) < 0.03 * span:
            continue
        a = frame.pt(x0, y1)
        b = frame.pt(x1, y0)
        pad = 4.0
        boxes.append([a[0] - pad, a[1] - pad, b[0] + pad, b[1] + pad])
    boxes.sort(key=lambda b: (round(b[1] / (0.1 * frame.height)), b[0]))
    views = [{"view_id": f"view-{i + 1:02d}", "bbox_2d": [round(v, 1) for v in b]} for i, b in enumerate(boxes)]
    roles = _roles(views, projection)
    for v, r in zip(views, roles):
        v["view_role"] = r
    if len(views) > 1 and any(r == "unknown" for r in roles):
        warnings.append("multi-view drawing needs projection_standard (first_angle|third_angle) to assign view roles")
    return views


def _roles(views: list[dict[str, Any]], projection: str) -> list[str]:
    from .qwen_dataset import infer_orthographic_view_roles
    return infer_orthographic_view_roles(views, projection_standard=projection)


def _view_of_box(views: list[dict[str, Any]], cx: float, cy: float) -> str | None:
    best, best_d = None, 1e18
    for v in views:
        x0, y0, x1, y1 = v["bbox_2d"]
        dx = max(x0 - cx, 0.0, cx - x1)
        dy = max(y0 - cy, 0.0, cy - y1)
        d = math.hypot(dx, dy)
        if d < best_d:
            best, best_d = v["view_id"], d
    return best


# ------------------------------------------------------------------------- geometry

def _tangent_or_touch(p: tuple[float, float], q: tuple[float, float], tol: float) -> bool:
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= tol


def _arc_end_points(cx: float, cy: float, r: float, a0: float, a1: float):
    return ((cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))),
            (cx + r * math.cos(math.radians(a1)), cy + r * math.sin(math.radians(a1))))


def _classify_corners(prims: list[Prim], tol: float) -> tuple[set[int], set[int]]:
    """Return (indices of fillet arcs, indices of chamfer lines) among visible, non-dimension prims."""
    lines = [(i, p) for i, p in enumerate(prims) if p.kind == "line" and p.role == "visible" and not p.from_dim and not p.filled]
    fillets: set[int] = set()
    chamfers: set[int] = set()
    for i, p in enumerate(prims):
        if p.kind != "arc" or p.role != "visible" or p.from_dim:
            continue
        cx, cy, r, a0, a1 = p.pts
        ends = _arc_end_points(cx, cy, r, a0, a1)
        tangent = 0
        for end in ends:
            for _, ln in lines:
                s, e = (ln.pts[0], ln.pts[1]), (ln.pts[2], ln.pts[3])
                for q, other in ((s, e), (e, s)):
                    if _tangent_or_touch(end, q, tol):
                        dx, dy = other[0] - q[0], other[1] - q[1]
                        n = math.hypot(dx, dy)
                        rx, ry = end[0] - cx, end[1] - cy
                        rn = math.hypot(rx, ry)
                        if n > 0 and rn > 0 and abs((dx * rx + dy * ry) / (n * rn)) < math.sin(math.radians(5)):
                            tangent += 1
        if tangent >= 2:
            fillets.add(i)
    def ang(pr: Prim) -> float:
        return math.degrees(math.atan2(pr.pts[3] - pr.pts[1], pr.pts[2] - pr.pts[0])) % 180.0
    for i, p in lines:
        pe = [(p.pts[0], p.pts[1]), (p.pts[2], p.pts[3])]
        plen = math.hypot(p.pts[2] - p.pts[0], p.pts[3] - p.pts[1])
        joined: list[tuple[int, Prim]] = []
        for end in pe:
            hit = None
            for j, q in lines:
                if j == i:
                    continue
                if _tangent_or_touch(end, (q.pts[0], q.pts[1]), tol) or _tangent_or_touch(end, (q.pts[2], q.pts[3]), tol):
                    hit = (j, q)
                    break
            if hit is None:
                break
            joined.append(hit)
        if len(joined) != 2 or joined[0][0] == joined[1][0]:
            continue
        a, b = joined[0][1], joined[1][1]
        between = abs(ang(a) - ang(b))
        between = min(between, 180.0 - between)
        rel = abs(ang(p) - ang(a))
        rel = min(rel, 180.0 - rel)
        la = math.hypot(a.pts[2] - a.pts[0], a.pts[3] - a.pts[1])
        lb = math.hypot(b.pts[2] - b.pts[0], b.pts[3] - b.pts[1])
        if 85.0 <= between <= 95.0 and 20.0 <= rel <= 70.0 and plen < 0.6 * min(la, lb):
            chamfers.add(i)
    return fillets, chamfers


def _build_geometry(parsed, frame, views, include_plain_lines, ignore) -> list[dict[str, Any]]:
    prims = [p for p in parsed.prims if not (ignore and ignore.search(p.layer))]
    tol = 0.002 * max(frame.width, frame.height) / frame.scale + 1e-6
    fillets, chamfers = _classify_corners(prims, tol)
    out: list[dict[str, Any]] = []
    counter = 0
    for i, p in enumerate(prims):
        if p.from_dim or p.filled:
            continue
        sem, keep = "unspecified", False
        if p.kind == "circle":
            sem, keep = "circular_feature", True
        elif p.kind == "arc":
            sem, keep = ("fillet" if i in fillets else "arc"), True
        elif p.kind == "line":
            if i in chamfers:
                sem, keep = "chamfer", True
            elif p.role == "centre":
                sem, keep = "centre_line", True
            elif p.role == "hidden":
                sem, keep = "hidden_edge", True
            elif include_plain_lines:
                sem, keep = "edge", True
        if not keep:
            continue
        counter += 1
        eid = f"geo-{counter:03d}"
        if p.kind == "line":
            a, b = frame.pt(p.pts[0], p.pts[1]), frame.pt(p.pts[2], p.pts[3])
            ent = make_geometry_entity(eid, "line", {"start": [round(a[0], 1), round(a[1], 1)], "end": [round(b[0], 1), round(b[1], 1)]},
                                       line_role=p.role, semantic_class=sem, verification_status="verified")
            mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        elif p.kind == "circle":
            c = frame.pt(p.pts[0], p.pts[1])
            ent = make_geometry_entity(eid, "circle", {"center": [round(c[0], 1), round(c[1], 1)]},
                                       parameters={"radius": round(p.pts[2] * frame.scale, 1)},
                                       line_role=p.role, semantic_class=sem, verification_status="verified")
            mid = c
        else:
            c = frame.pt(p.pts[0], p.pts[1])
            a0, a1 = p.pts[3], p.pts[4]
            ent = make_geometry_entity(eid, "arc", {"center": [round(c[0], 1), round(c[1], 1)]},
                                       parameters={"radius": round(p.pts[2] * frame.scale, 1),
                                                   "start_angle_deg": round((-a1) % 360.0, 1),
                                                   "end_angle_deg": round((-a0) % 360.0, 1)},
                                       line_role=p.role, semantic_class=sem, verification_status="verified")
            mid = c
        ent["source_view_id"] = _view_of_box(views, mid[0], mid[1])
        ent["_world"] = {"kind": p.kind, "pts": list(p.pts)}      # helper for dimension association (stripped later)
        out.append(ent)
    return out


# ----------------------------------------------------------------------- dimensions

def _build_dimensions(parsed, frame, views, geometry, dim_boxes, dim_text) -> list[dict[str, Any]]:
    from .annotation_schema_v2 import parse_structured_dimension

    out: list[dict[str, Any]] = []
    for d in parsed.dims:
        box = dim_boxes.get(d.index)
        text = dim_text.get(d.index)
        if not box or not text:
            continue
        hint = {3: "diameter", 4: "radius", 2: "angular", 5: "angular"}.get(d.dimtype)
        kind = infer_dimension_type(text, hint)
        view_id = _view_of_box(views, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        dim = parse_structured_dimension(text, dimension_id=f"dim-{len(out) + 1:03d}", bbox=[round(v, 1) for v in box],
                                         source_view_id=view_id, verification_status="verified")
        dim["dimension_type"] = kind
        target, status = _associate(d, kind, geometry)
        if target:
            dim["target_geometry_id"] = target
        dim["association_status"] = status
        out.append(dim)
    for g in geometry:
        g.pop("_world", None)
    return out


def _associate(d: DimItem, kind: str, geometry: list[dict[str, Any]]) -> tuple[Any, str]:
    if kind not in {"diameter", "radius"} or d.measurement is None:
        return None, "unresolved"
    value = d.measurement
    radius = value / 2.0 if kind == "diameter" else value
    tol = 0.01 * radius + 1e-6
    cands = []
    for g in geometry:
        w = g.get("_world")
        if not w or w["kind"] not in {"circle", "arc"} or g.get("line_role") != "visible":
            continue
        cx, cy, r = w["pts"][:3]
        if abs(r - radius) > tol:
            continue
        near = [math.hypot(px - cx, py - cy) for px, py in d.defpoints]
        on_point = any(abs(n - r) <= tol or n <= tol for n in near)
        cands.append((g["entity_id"], on_point))
    pointed = [c for c, ok in cands if ok]
    pool = pointed or [c for c, _ in cands]
    if not pool:
        return None, "unresolved"
    if len(pool) == 1:
        return pool[0], "verified"
    return pool, "ambiguous"
