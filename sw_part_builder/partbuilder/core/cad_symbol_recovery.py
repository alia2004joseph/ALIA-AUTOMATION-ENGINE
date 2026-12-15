"""ASME Y14.5 / ISO 129-1 / SolidWorks CAD symbol recovery and evidence-backed feature analysis."""
from __future__ import annotations

import math
import re
from typing import Any


CAD_QUICK_SYMBOLS: tuple[str, ...] = ("Ø", "R", "M", "°", "±", "CBORE", "CSK", "C", "↧")

_PREFIX_SYMBOLS = ("Ø", "R", "M", "C", "↧")
_CALLOUT_PREFIXES = ("CBORE", "CSK")

_REPEAT_PREFIX_RE = re.compile(r"^(?P<rep>\d+\s*[x×]\s*)(?P<rest>.+)$", re.IGNORECASE)
_BARE_NUMERIC_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?$")
_MISREAD_DIAMETER_PREFIX_RE = re.compile(r"^(?P<bad>[OøQ@])\s*(?P<num>\d+(?:[.,]\d+)?)$")
_DIA_WORD_RE = re.compile(r"^(?:DIA\.?|DIAM\.?|DIAMETER)$", re.IGNORECASE)
_CHAMFER_C_RE = re.compile(
    r"(?:(?P<rep>\d+\s*[x×]\s*))?\bC\s*(?P<size>\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)
_CHAMFER_ANGLE_RE = re.compile(
    r"(?:(?P<rep>\d+\s*[x×]\s*))?(?P<leg>\d+(?:[.,]\d+)?)\s*[x×]\s*(?P<ang>\d+(?:[.,]\d+)?\s*(?:°|DEG))",
    re.IGNORECASE,
)
_DEPTH_RE = re.compile(
    r"(?:↧|DEPTH\s*:?\s*)(?P<val>\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)
_CBORE_CALLOUT_RE = re.compile(
    r"(?:⌴|\bCBORE\b|\bCOUNTERBORE\b|\bSF\b|\bSPOTFACE\b)\s*(?:[Ø⌀]?\s*\d+(?:[.,]\d+)?)?",
    re.IGNORECASE,
)
_CSK_CALLOUT_RE = re.compile(
    r"(?:⌵|\bCSK\b|\bCOUNTERSINK\b)\s*(?:[Ø⌀]?\s*\d+(?:[.,]\d+)?(?:\s*[x×]\s*\d+(?:[.,]\d+)?\s*°)?)?",
    re.IGNORECASE,
)


def normalize_cad_callout_text(raw_text: str) -> str:
    """Normalize common ASCII/Unicode drafting variants into clean CAD notation."""
    text = " ".join(str(raw_text or "").strip().split())
    if not text:
        return ""
    text = text.replace("⌀", "Ø").replace("%%c", "Ø").replace("%%C", "Ø")
    text = text.replace("+/-", "±")
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*DEG\b", r"\1°", text, flags=re.IGNORECASE)
    text = text.replace("⌴", "CBORE ").replace("⌵", "CSK ")
    text = re.sub(r"\bCOUNTERBORE\b", "CBORE", text, flags=re.IGNORECASE)
    text = re.sub(r"\bCOUNTERSINK\b", "CSK", text, flags=re.IGNORECASE)
    text = re.sub(r"Ø\s+(\d)", r"Ø\1", text)
    text = re.sub(r"\bC\s+(\d+(?:[.,]\d+)?)\b", r"C\1", text)
    text = re.sub(r"↧\s+(\d)", r"↧\1", text)
    return " ".join(text.split())


def toggle_symbol_on_dimension_text(raw_text: str, symbol: str) -> str:
    """Toggle or apply a CAD symbol onto an inline dimension text value."""
    text = " ".join(str(raw_text or "").strip().split())
    sym = str(symbol or "").strip()
    if not sym:
        return text
    if not text:
        return f"{sym} " if sym in _CALLOUT_PREFIXES else sym

    if sym == "°":
        if text.endswith("°"):
            return text[:-1].strip()
        return f"{text}°"

    if sym == "±":
        if "±" in text:
            return " ".join(text.replace("±", "").split())
        parts = text.split()
        if len(parts) == 2 and re.match(r"^[ØRM]?\d", parts[0], re.IGNORECASE) and re.match(r"^\d", parts[1]):
            return f"{parts[0]} ±{parts[1]}"
        return f"±{text}"

    if sym in _CALLOUT_PREFIXES:
        up = text.upper()
        for kw in _CALLOUT_PREFIXES:
            if up == kw:
                return "" if kw == sym else sym
            if up.startswith(kw + " "):
                rest = text[len(kw):].strip()
                return rest if kw == sym else f"{sym} {rest}".strip()
        return f"{sym} {text}"

    if sym in _PREFIX_SYMBOLS:
        callout_prefix = ""
        body = text
        for kw in _CALLOUT_PREFIXES:
            if body.upper().startswith(kw + " "):
                callout_prefix = kw + " "
                body = body[len(kw):].strip()
                break

        rep_prefix = ""
        rep_m = _REPEAT_PREFIX_RE.match(body)
        if rep_m:
            rep_prefix = rep_m.group("rep")
            body = rep_m.group("rest").strip()

        for existing in _PREFIX_SYMBOLS:
            if body.startswith(existing) or (
                existing in {"R", "M", "C"} and body.upper().startswith(existing) and len(body) > 1 and body[1].isdigit()
            ):
                trimmed = body[len(existing):].strip()
                if existing.upper() == sym.upper():
                    return f"{callout_prefix}{rep_prefix}{trimmed}".strip()
                return f"{callout_prefix}{rep_prefix}{sym}{trimmed}".strip()

        return f"{callout_prefix}{rep_prefix}{sym}{body}".strip()

    return f"{text} {sym}".strip()


def looks_like_slashed_circle_patch(patch_gray: Any) -> bool:
    """Detect the slashed-circle Ø glyph inside a grayscale left-margin ROI."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    arr = np.asarray(patch_gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if arr.ndim != 2 or arr.size == 0 or min(arr.shape[:2]) < 6:
        return False

    # Reject very low contrast empty patches
    if float(arr.max()) - float(arr.min()) < 28.0:
        return False

    # Upscale small patches so interior D-holes and the diagonal slash resolve cleanly
    h0, w0 = arr.shape[:2]
    scale = 2 if min(h0, w0) < 28 else 1
    work = cv2.resize(arr, (w0 * scale, h0 * scale), interpolation=cv2.INTER_CUBIC) if scale > 1 else arr
    wh, ww = work.shape[:2]

    _, inv = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return False

    tree = hierarchy[0]
    for idx, cnt in enumerate(contours):
        if tree[idx][3] != -1:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < max(7, int(wh * 0.32)) or bw < max(6, int(ww * 0.16)):
            continue
        aspect = bw / float(max(1, bh))
        if not (0.50 <= aspect <= 1.55):
            continue

        # Collect child holes inside this outer contour
        child_centers: list[tuple[float, float]] = []
        child_idx = int(tree[idx][2])
        while child_idx != -1:
            c_cnt = contours[child_idx]
            if cv2.contourArea(c_cnt) >= 4.0:
                m = cv2.moments(c_cnt)
                if m["m00"] > 0:
                    child_centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
            child_idx = int(tree[child_idx][0])

        if not child_centers:
            continue

        roi_ink = inv[y:y + bh, x:x + bw] > 0
        # Evaluate foreground density along main '/' slash vs '\' diagonal
        ys, xs = np.nonzero(roi_ink)
        if ys.size < 8:
            continue
        nx = xs / float(max(1, bw - 1))
        ny = ys / float(max(1, bh - 1))
        slash_pos = float(np.mean(np.abs((1.0 - nx) - ny) <= 0.18))
        slash_neg = float(np.mean(np.abs(nx - ny) <= 0.18))
        center_mask = (np.abs(nx - 0.5) <= 0.18) & (np.abs(ny - 0.5) <= 0.18)
        has_center_stroke = int(np.sum(center_mask)) >= max(2, int(ys.size * 0.04))

        # Signature A: Two D-shaped half-moon holes split across the '/' diagonal
        if len(child_centers) == 2:
            (cx1, cy1), (cx2, cy2) = sorted(child_centers, key=lambda pt: pt[0])
            # Upper-left hole has smaller y than lower-right hole when split by '/'
            if (cx2 - cx1) >= bw * 0.10 and (cy2 - cy1) >= bh * 0.08 and has_center_stroke:
                return True

        # Signature B: At least 1 circular hole + strong '/' center diagonal stroke
        if len(child_centers) >= 1 and has_center_stroke and slash_pos >= 0.24 and slash_pos >= slash_neg * 1.15:
            return True

    return False


def recover_cad_symbols_in_words(
    words: list[dict[str, Any]],
    gray_image: Any = None,
) -> list[dict[str, Any]]:
    """Recover dropped Ø, ±, °, C-chamfer, CBORE, and CSK prefixes on OCR/PDF word tokens."""
    if not words:
        return []

    gray_arr = None
    img_h = 0
    img_w = 0
    if gray_image is not None:
        try:
            import numpy as np

            gray_arr = np.asarray(gray_image)
            if gray_arr.ndim == 3:
                import cv2
                gray_arr = cv2.cvtColor(gray_arr, cv2.COLOR_RGB2GRAY)
            if gray_arr.ndim == 2 and gray_arr.size > 0:
                img_h, img_w = gray_arr.shape[:2]
            else:
                gray_arr = None
        except ImportError:
            gray_arr = None

    normalized: list[dict[str, Any]] = []
    for raw_w in words:
        w = dict(raw_w)
        box = dict(w.get("bbox_px") or w.get("bbox_pt") or {})
        text = normalize_cad_callout_text(str(w.get("text") or ""))
        if not text:
            continue

        # Repair common OCR misreads of Ø right before numbers (O65, ø65, @65, Q65)
        bad_m = _MISREAD_DIAMETER_PREFIX_RE.match(text)
        if bad_m:
            text = f"Ø{bad_m.group('num')}"

        w["text"] = text
        if "bbox_px" in w and box:
            w["bbox_px"] = box
        normalized.append(w)

    # Sort top-to-bottom, left-to-right for reliable neighbor inspection
    def _box(word: dict[str, Any]) -> dict[str, Any]:
        return word.get("bbox_px") or word.get("bbox_pt") or {}

    normalized.sort(key=lambda item: (float(_box(item).get("top", 0.0)), float(_box(item).get("x0", 0.0))))

    for idx, word in enumerate(normalized):
        text = word["text"]
        box = _box(word)
        if not box:
            continue
        x0 = float(box.get("x0", 0.0))
        top = float(box.get("top", 0.0))
        x1 = float(box.get("x1", x0 + 1.0))
        bottom = float(box.get("bottom", top + 1.0))
        wh = max(4.0, bottom - top)
        cy = (top + bottom) / 2.0

        # Check same-line left & right neighbors
        prev_word = normalized[idx - 1] if idx > 0 else None
        next_word = normalized[idx + 1] if idx + 1 < len(normalized) else None

        prev_same_line = False
        prev_text = ""
        if prev_word is not None:
            pb = _box(prev_word)
            p_cy = (float(pb.get("top", 0.0)) + float(pb.get("bottom", 0.0))) / 2.0
            gap = x0 - float(pb.get("x1", 0.0))
            if abs(p_cy - cy) <= max(4.0, wh * 0.65) and -4.0 <= gap <= wh * 2.5:
                prev_same_line = True
                prev_text = str(prev_word.get("text") or "")

        next_same_line = False
        next_text = ""
        if next_word is not None:
            nb = _box(next_word)
            n_cy = (float(nb.get("top", 0.0)) + float(nb.get("bottom", 0.0))) / 2.0
            gap_n = float(nb.get("x0", 0.0)) - x1
            if abs(n_cy - cy) <= max(4.0, wh * 0.65) and -4.0 <= gap_n <= wh * 2.5:
                next_same_line = True
                next_text = str(next_word.get("text") or "")

        if not _BARE_NUMERIC_RE.match(text):
            continue

        # Context 1: Followed immediately by Dia / DIA / Diameter -> Ø<val>
        if next_same_line and _DIA_WORD_RE.match(next_text):
            word["text"] = f"Ø{text}"
            continue

        # Context 2: Preceded by explicit prefix token ("R", "M", "C", "Ø", "±", "x", "×", "CBORE", "CSK")
        if prev_same_line and (
            prev_text.upper() in {"R", "M", "C", "Ø", "±", "X", "×", "SCALE", "PLATE", "PROBLEM", "LEVEL"}
            or prev_text.endswith(("x", "×", "±"))
        ):
            continue

        # Context 3: Slashed-circle pixel glyph immediately to the left of bare numeric text
        if gray_arr is not None and "bbox_px" in word:
            margin_w = max(12, int(round(wh * 1.45)))
            px0 = max(0, int(round(x0)) - margin_w)
            px1 = min(img_w, int(round(x0)) + max(3, int(round(wh * 0.22))))
            py0 = max(0, int(round(top)) - 3)
            py1 = min(img_h, int(round(bottom)) + 3)
            if px1 - px0 >= 6 and py1 - py0 >= 6:
                patch = gray_arr[py0:py1, px0:px1]
                if looks_like_slashed_circle_patch(patch):
                    word["text"] = f"Ø{text}"
                    word["bbox_px"]["x0"] = float(px0)

    return normalized


def extract_extra_cad_annotations(
    lines: list[dict[str, Any]],
    views: list[dict[str, Any]],
    page: dict[str, Any],
    *,
    bbox_for_span_fn: Any,
    candidate_view_link_fn: Any,
) -> list[dict[str, Any]]:
    """Extract chamfer (C2, 2x45°), depth (↧15), and CBORE/CSK callouts not matched by basic regex."""
    extra: list[dict[str, Any]] = []
    for line in lines:
        text = str(line.get("text") or "")
        if not text:
            continue
        for kind, pattern in (
            ("chamfer", _CHAMFER_ANGLE_RE),
            ("chamfer", _CHAMFER_C_RE),
            ("depth", _DEPTH_RE),
            ("counterbore", _CBORE_CALLOUT_RE),
            ("countersink", _CSK_CALLOUT_RE),
        ):
            for match in pattern.finditer(text):
                raw = " ".join(match.group(0).strip().split())
                if not raw:
                    continue
                bbox = bbox_for_span_fn(line, match.start(), match.end())
                link = candidate_view_link_fn(bbox, views, page) if views else {}
                extra.append({
                    "dimension_type": kind,
                    "raw_text": raw,
                    "bbox_px" if "bbox_px" in line else "bbox_pt": bbox,
                    "candidate_view_id": link.get("candidate_view_id"),
                })
    return extra


def extract_callout_feature_evidence(
    dimensions: list[str],
    raw_words: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Infer conservative evidence-backed feature tags from ASME Y14.5 / ISO 129-1 callouts.

    Safety rules:
    - Bare 'Ø<n>' emits 'circular_feature' (never assumes 'through_hole' without 'THRU'/cut evidence).
    - Bare 'R<n>' emits 'radius_dimension' (never assumes 'fillet' without corner arc or 'FILLET' text).
    - Thread callouts emit 'thread' without blindly claiming 'through_hole'.
    """
    evidence: dict[str, str] = {}
    all_texts = [normalize_cad_callout_text(d) for d in dimensions if str(d).strip()]
    for w in raw_words or []:
        t = normalize_cad_callout_text(str(w.get("text") or ""))
        if t:
            all_texts.append(t)

    joined = " | ".join(all_texts)

    for txt in all_texts:
        up = txt.upper()
        if "CBORE" in up or "COUNTERBORE" in up or "SPOTFACE" in up or re.match(r"^SF\b", up):
            evidence.setdefault("counterbore", f"callout '{txt}'")
        if "CSK" in up or "COUNTERSINK" in up:
            evidence.setdefault("countersink", f"callout '{txt}'")
        if _CHAMFER_C_RE.search(txt) or _CHAMFER_ANGLE_RE.search(txt) or "CHAMFER" in up:
            evidence.setdefault("chamfer", f"callout '{txt}'")
        if "FILLET" in up or "ROUND" in up:
            evidence.setdefault("fillet", f"explicit callout '{txt}'")
        elif re.search(r"(?<![A-Z])R\s*\d+(?:[.,]\d+)?\b", up):
            evidence.setdefault("radius_dimension", f"radius callout '{txt}' (verify fillet vs corner)")
        if re.search(r"\bM\s*\d+(?:[.,]\d+)?(?:\s*[xX×]\s*\d+(?:[.,]\d+)?)?\b", up) or "UNC" in up or "UNF" in up or "THREAD" in up:
            evidence.setdefault("thread", f"thread callout '{txt}'")
        if "KEYWAY" in up or "KEYSEAT" in up:
            evidence.setdefault("keyway", f"callout '{txt}'")
        if "SLOT" in up or ("WIDE" in up and "LONG" in up):
            evidence.setdefault("slot", f"callout '{txt}'")
        if "↧" in txt or "DEPTH" in up:
            if "counterbore" not in evidence:
                evidence.setdefault("blind_hole", f"depth callout '{txt}'")
        if "Ø" in txt or "DIA" in up:
            if "THRU" in up or "THROUGH" in up:
                evidence.setdefault("through_hole", f"diameter '{txt}' THRU")
            elif "↧" in txt or "DEPTH" in up:
                evidence.setdefault("blind_hole", f"diameter '{txt}' with depth")
            else:
                evidence.setdefault(
                    "circular_feature",
                    f"diameter '{txt}' (hole vs boss unverified)",
                )

    # Explicit multi-token THRU pairing if 'THRU' appeared in raw words near Ø
    if ("THRU" in joined.upper() or "THROUGH" in joined.upper()) and "blind_hole" not in evidence:
        if any("Ø" in t or "DIA" in t.upper() for t in all_texts):
            evidence.setdefault("through_hole", "diameter + THRU")
            evidence.pop("circular_feature", None)

    return evidence


def _classify_contour_corners(contour: Any) -> tuple[int, int]:
    """Count curved fillet/round corners vs straight angled chamfer bevels on a contour."""
    import cv2
    import numpy as np

    pts = contour[:, 0, :].astype(np.float64)
    n_raw = len(pts)
    if n_raw < 6:
        return 0, 0

    perim = float(cv2.arcLength(contour, True))
    if perim < 32.0:
        return 0, 0

    approx = cv2.approxPolyDP(contour, max(1.2, 0.0045 * perim), True)[:, 0, :].astype(np.float64)
    m = len(approx)
    if m < 4:
        return 0, 0

    # Map each approx vertex back to nearest index on raw closed contour
    raw_idx_for_approx: list[int] = []
    for ap in approx:
        dists = np.sum((pts - ap) ** 2, axis=1)
        raw_idx_for_approx.append(int(np.argmin(dists)))

    fillets = 0
    chamfers = 0

    def _seg_vec(p1: Any, p2: Any) -> tuple[float, float, float]:
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        return dx, dy, math.hypot(dx, dy)

    def _angle_deg(v1: tuple[float, float, float], v2: tuple[float, float, float]) -> float:
        l1, l2 = v1[2], v2[2]
        if l1 < 1e-6 or l2 < 1e-6:
            return 0.0
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        return math.degrees(math.acos(cos_a))

    def _raw_slice(i_start: int, i_end: int) -> Any:
        if i_start <= i_end:
            seg = pts[i_start:i_end + 1]
        else:
            seg = np.vstack([pts[i_start:], pts[:i_end + 1]])
        if len(seg) < 3:
            return None
        # Guard against wraparound picking the long side of the contour
        if len(seg) > max(4, n_raw // 3):
            return None
        return seg

    for i in range(m):
        p0 = approx[(i - 1) % m]
        p1 = approx[i]
        p2 = approx[(i + 1) % m]
        p3 = approx[(i + 2) % m]

        e_prev = _seg_vec(p0, p1)
        e_mid = _seg_vec(p1, p2)
        e_next = _seg_vec(p2, p3)

        if e_prev[2] < 10.0 or e_next[2] < 10.0 or e_mid[2] < 4.5 or e_mid[2] > 65.0:
            continue

        # Check if outer legs e_prev and e_next meet roughly orthogonally (~90°)
        turn_outer = _angle_deg(e_prev, e_next)
        if not (76.0 <= turn_outer <= 104.0):
            continue

        a1 = _angle_deg(e_prev, e_mid)
        a2 = _angle_deg(e_mid, e_next)
        if not (18.0 <= a1 <= 72.0 and 18.0 <= a2 <= 72.0):
            continue

        raw_seg = _raw_slice(raw_idx_for_approx[i], raw_idx_for_approx[(i + 1) % m])
        if raw_seg is None:
            # No extra raw curvature points between vertices -> clean straight bevel chamfer
            chamfers += 1
            continue

        # Perpendicular deviation (sagitta) of raw points from chord p1 -> p2
        ux, uy = (p2[0] - p1[0]) / e_mid[2], (p2[1] - p1[1]) / e_mid[2]
        rel = raw_seg - p1
        perp = np.abs(rel[:, 0] * (-uy) + rel[:, 1] * ux)
        max_sagitta = float(np.max(perp))

        if max_sagitta <= max(1.1, 0.065 * e_mid[2]):
            chamfers += 1
        elif max_sagitta >= max(1.4, 0.08 * e_mid[2]):
            fillets += 1

    # Also detect multi-segment smooth arcs between two long orthogonal segments
    for i in range(m):
        p0 = approx[(i - 1) % m]
        p1 = approx[i]
        p2 = approx[(i + 1) % m]
        p3 = approx[(i + 2) % m]
        p4 = approx[(i + 3) % m]
        e_in = _seg_vec(p0, p1)
        e_a = _seg_vec(p1, p2)
        e_b = _seg_vec(p2, p3)
        e_out = _seg_vec(p3, p4)
        if e_in[2] >= 12.0 and e_out[2] >= 12.0 and 3.0 <= e_a[2] <= 45.0 and 3.0 <= e_b[2] <= 45.0:
            if 75.0 <= _angle_deg(e_in, e_out) <= 105.0:
                chord_len = math.hypot(p3[0] - p1[0], p3[1] - p1[1])
                if chord_len >= 6.0:
                    ux, uy = (p3[0] - p1[0]) / chord_len, (p3[1] - p1[1]) / chord_len
                    mid_dev = abs((p2[0] - p1[0]) * (-uy) + (p2[1] - p1[1]) * ux)
                    if mid_dev >= max(1.4, 0.09 * chord_len):
                        fillets += 1

    return fillets, chamfers


def analyze_view_geometry_features(
    gray_pixels: Any,
    *,
    bbox_2d: list[Any] | None = None,
    suppress_boxes: list[list[Any]] | tuple[list[Any], ...] = (),
    dimensions: list[str] = (),
    raw_words: list[dict[str, Any]] | None = None,
    geometry_entities: list[dict[str, Any]] | None = None,
    task: str = "orthographic_sheet",
) -> dict[str, Any]:
    """Evidence-backed 2D sketch feature analyzer combining callouts and OCR-masked geometry."""
    callout_evidence = extract_callout_feature_evidence(list(dimensions), raw_words=raw_words)
    verified_geoms = [
        g for g in (geometry_entities or [])
        if str(g.get("verification_status") or "") == "verified"
    ]
    has_verified_arc = any(str(g.get("primitive_type") or "") == "arc" for g in verified_geoms)
    if "radius_dimension" in callout_evidence and has_verified_arc:
        callout_evidence["fillet"] = f"{callout_evidence.pop('radius_dimension')} + verified corner arc"

    try:
        import cv2
        import numpy as np
    except ImportError:
        tags = list(callout_evidence.keys())
        if task == "orthographic_sheet" and "outer_profile" not in tags:
            tags.insert(0, "outer_profile")
        elif task == "section" and not tags:
            tags = ["stepped_bore", "wall_thickness"]
        elif task == "detail" and not tags:
            tags = ["stepped_edge"]
        return {"tags": tags, "evidence": callout_evidence}

    arr = np.asarray(gray_pixels)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if arr.ndim != 2 or arr.size == 0:
        return {"tags": list(callout_evidence.keys()), "evidence": callout_evidence}

    h_img, w_img = arr.shape[:2]
    if bbox_2d is not None and len(bbox_2d) == 4:
        vx1 = max(0, min(w_img - 1, int(round(float(bbox_2d[0])))))
        vy1 = max(0, min(h_img - 1, int(round(float(bbox_2d[1])))))
        vx2 = max(vx1 + 1, min(w_img, int(round(float(bbox_2d[2])))))
        vy2 = max(vy1 + 1, min(h_img, int(round(float(bbox_2d[3])))))
    else:
        vx1, vy1, vx2, vy2 = 0, 0, w_img, h_img

    roi = arr[vy1:vy2, vx1:vx2].copy()
    if roi.size == 0 or min(roi.shape[:2]) < 16:
        return {"tags": list(callout_evidence.keys()), "evidence": callout_evidence}

    # Mask detected OCR / dimension boxes inside the view so text never impersonates corners
    rh, rw = roi.shape[:2]
    for sbox in suppress_boxes or ():
        if not isinstance(sbox, (list, tuple)) or len(sbox) != 4:
            continue
        sx1 = max(0, int(math.floor(float(sbox[0]))) - vx1 - 2)
        sy1 = max(0, int(math.floor(float(sbox[1]))) - vy1 - 2)
        sx2 = min(rw, int(math.ceil(float(sbox[2]))) - vx1 + 2)
        sy2 = min(rh, int(math.ceil(float(sbox[3]))) - vy1 + 2)
        if sx2 > sx1 and sy2 > sy1:
            roi[sy1:sy2, sx1:sx2] = 255

    _, inv = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    roi_area = float(rh * rw)
    geom_evidence: dict[str, str] = {}
    circles: list[tuple[float, float, float, bool]] = []  # (cx, cy, r, is_inner)
    fillet_corners = 0
    chamfer_corners = 0
    has_outer = False
    has_slot = False
    has_pocket = False
    has_keyway = False

    if contours and hierarchy is not None:
        tree = hierarchy[0]
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < max(42.0, roi_area * 0.0018):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            perim = float(cv2.arcLength(cnt, True))
            if perim < 16.0:
                continue
            circularity = 4.0 * math.pi * area / (perim * perim)
            aspect = max(w, h) / float(max(1, min(w, h)))
            parent_idx = int(tree[idx][3])
            is_inner = parent_idx != -1
            is_stroke_inner_wall = False
            if is_inner:
                parent_area = float(cv2.contourArea(contours[parent_idx]))
                if parent_area > 0 and (area / parent_area) >= 0.72:
                    is_stroke_inner_wall = True

            if not is_inner and area >= roi_area * 0.03:
                has_outer = True

            if circularity >= 0.80 and area < roi_area * 0.50 and 0.76 <= (w / float(max(1, h))) <= 1.32:
                (cx, cy), rad = cv2.minEnclosingCircle(cnt)
                circle_fill = area / (math.pi * max(1.0, float(rad) * float(rad)))
                if circle_fill >= 0.80:
                    circles.append((float(cx), float(cy), float(rad), is_inner))
                    continue

            # Check obround elongated slot
            if is_inner and not is_stroke_inner_wall and aspect >= 2.05 and circularity >= 0.34:
                hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                solidity = area / float(max(1.0, hull_area))
                if solidity >= 0.86:
                    has_slot = True
                    continue

            # Check circular bore with localized keyway notch (0.48 <= circularity < 0.72)
            if is_inner and not is_stroke_inner_wall and 0.48 <= circularity < 0.72 and aspect <= 1.55 and area >= roi_area * 0.008:
                pts = cnt[:, 0, :].astype(np.float64)
                (cx, cy), rad = cv2.minEnclosingCircle(cnt)
                if rad >= 8.0:
                    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                    inlier_ratio = float(np.mean(np.abs(dists - rad * 0.85) <= rad * 0.25))
                    if inlier_ratio >= 0.55 and float(np.max(dists) - np.median(dists)) >= rad * 0.16:
                        has_keyway = True

            # Check closed non-circular internal pocket
            if is_inner and not is_stroke_inner_wall and area >= roi_area * 0.012 and circularity < 0.72:
                has_pocket = True

            # Classify true corner fillets vs chamfers
            if area >= roi_area * 0.008:
                f_cnt, c_cnt = _classify_contour_corners(cnt)
                fillet_corners += f_cnt
                chamfer_corners += c_cnt

    # Supplement circles with HoughCircles for centerlined/dashed hole geometry
    blurred = cv2.GaussianBlur(roi, (5, 5), 1.0)
    min_r = max(6, min(rh, rw) // 30)
    max_r = max(min_r + 2, min(rh, rw) // 3)
    hough = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(14, min_r * 2),
        param1=100,
        param2=34,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if hough is not None and hough.size > 0:
        for hx, hy, hr in hough[0]:
            if not any(math.hypot(hx - cx, hy - cy) <= max(6.0, 0.3 * hr) and abs(hr - cr) <= 0.3 * hr for cx, cy, cr, _ in circles):
                circles.append((float(hx), float(hy), float(hr), True))

    # Concentric circles detection -> counterbore / stepped boss
    concentric_pairs = 0
    for i in range(len(circles)):
        x1_c, y1_c, r1, in1 = circles[i]
        for j in range(i + 1, len(circles)):
            x2_c, y2_c, r2, in2 = circles[j]
            r_small, r_large = min(r1, r2), max(r1, r2)
            if r_small < 4.0:
                continue
            if math.hypot(x1_c - x2_c, y1_c - y2_c) <= max(5.0, 0.15 * r_large) and 1.22 <= (r_large / r_small) <= 3.2:
                concentric_pairs += 1

    if has_outer:
        geom_evidence["outer_profile"] = "closed outer boundary"
    if circles and "blind_hole" in callout_evidence:
        geom_evidence["blind_hole"] = f"{len(circles)} circle(s) + depth"
    elif circles and "through_hole" in callout_evidence:
        geom_evidence["through_hole"] = f"{len(circles)} circular contour(s) + THRU"
    elif circles:
        geom_evidence["circular_feature"] = f"{len(circles)} circular contour(s) (hole vs boss unverified)"
    if concentric_pairs >= 1:
        if "countersink" not in callout_evidence:
            geom_evidence["counterbore"] = f"{concentric_pairs} concentric circle pair(s)"
    if fillet_corners >= 1:
        geom_evidence["fillet"] = f"{fillet_corners} curved corner arc(s)"
    if chamfer_corners >= 1:
        geom_evidence["chamfer"] = f"{chamfer_corners} straight bevel corner(s)"
    if has_slot:
        geom_evidence["slot"] = "obround inner slot loop"
    if has_keyway:
        geom_evidence["keyway"] = "radial bore notch"
    if has_pocket and not has_slot and not has_keyway:
        geom_evidence["pocket"] = "closed inner pocket loop"

    # Combine callout and geometric evidence safely without overclaiming bare Ø / R
    combined_evidence: dict[str, str] = {}
    for key in set(callout_evidence.keys()) | set(geom_evidence.keys()):
        parts = [p for p in (callout_evidence.get(key), geom_evidence.get(key)) if p]
        combined_evidence[key] = " + ".join(parts)

    # Promote 'radius_dimension' into 'fillet' only when curved corner arcs corroborate it
    if "radius_dimension" in combined_evidence and "fillet" in geom_evidence:
        combined_evidence["fillet"] = (
            f"{callout_evidence['radius_dimension']} + {geom_evidence['fillet']}"
        )
        combined_evidence.pop("radius_dimension", None)
    # Suppress redundant 'circular_feature' once explicit 'through_hole' or 'blind_hole' is evidenced
    if "through_hole" in combined_evidence or "blind_hole" in combined_evidence:
        combined_evidence.pop("circular_feature", None)

    ordered_tags: list[str] = []
    if task == "orthographic_sheet":
        priority = (
            "outer_profile",
            "circular_feature",
            "through_hole",
            "blind_hole",
            "counterbore",
            "countersink",
            "thread",
            "slot",
            "fillet",
            "radius_dimension",
            "chamfer",
            "rib",
            "boss",
            "pocket",
            "keyway",
        )
        for tag in priority:
            if tag in combined_evidence:
                ordered_tags.append(tag)
        if not ordered_tags:
            ordered_tags.append("outer_profile")
            combined_evidence["outer_profile"] = "default primary view outline"
    elif task == "section":
        sec_tags: list[str] = []
        if "counterbore" in combined_evidence or concentric_pairs >= 1:
            sec_tags.append("counterbore")
            combined_evidence.setdefault("counterbore", "stepped bore / concentric callout")
        if circles or "through_hole" in combined_evidence or "blind_hole" in combined_evidence:
            sec_tags.append("through_bore")
            combined_evidence.setdefault("through_bore", "section bore cavity")
        elif "circular_feature" in combined_evidence:
            sec_tags.append("circular_feature")
        if "thread" in combined_evidence:
            sec_tags.append("thread")
        if "keyway" in combined_evidence:
            sec_tags.append("keyway")
        if "chamfer" in combined_evidence:
            sec_tags.append("chamfer")
        if "fillet" in combined_evidence:
            sec_tags.append("fillet")
        elif "radius_dimension" in combined_evidence:
            sec_tags.append("radius_dimension")
        sec_tags.append("wall_thickness")
        combined_evidence.setdefault("wall_thickness", "sectioned solid wall")
        ordered_tags = list(dict.fromkeys(sec_tags))
    elif task == "detail":
        det_tags: list[str] = []
        for tag in ("fillet", "radius_dimension", "chamfer"):
            if tag in combined_evidence:
                det_tags.append(tag)
        if not det_tags:
            det_tags.append("stepped_edge")
            combined_evidence["stepped_edge"] = "magnified local edge detail"
        ordered_tags = det_tags
    else:
        ordered_tags = list(combined_evidence.keys())

    return {
        "tags": ordered_tags,
        "evidence": {k: combined_evidence[k] for k in ordered_tags if k in combined_evidence},
    }


def estimate_geometry_feature_tags(
    gray_pixels: Any,
    *,
    bbox_2d: list[Any] | None = None,
    task: str = "orthographic_sheet",
    suppress_boxes: list[list[Any]] | tuple[list[Any], ...] = (),
    dimensions: list[str] = (),
    raw_words: list[dict[str, Any]] | None = None,
    geometry_entities: list[dict[str, Any]] | None = None,
    return_evidence: bool = False,
) -> Any:
    """Evidence-backed 2D CAD feature tags from callouts and OCR-masked contour geometry."""
    result = analyze_view_geometry_features(
        gray_pixels,
        bbox_2d=bbox_2d,
        suppress_boxes=suppress_boxes,
        dimensions=dimensions,
        raw_words=raw_words,
        geometry_entities=geometry_entities,
        task=task,
    )
    if return_evidence:
        return result
    return list(result.get("tags") or [])
