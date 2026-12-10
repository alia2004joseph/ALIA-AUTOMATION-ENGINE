"""Automatically trace model-detected orthographic views for visual review."""
from __future__ import annotations

import math
from typing import Any

_CALLOUT_TOKENS = frozenset({
    "TYP",
    "TYP.",
    "SECT",
    "SECTION",
    "DETAIL",
    "THRU",
    "DIA",
    "DEG",
})


def redraw_model_views(
    image: Any,
    predictions: list[dict[str, Any]],
    ocr_words: list[dict[str, Any]] | None = None,
    heuristic_view_regions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return clean sketches in a shared coordinate frame for detected 2D views."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Automatic 2D redraw requires OpenCV and NumPy."
        ) from exc

    from .view_detector import non_isometric_view_regions

    pixels = np.asarray(image)
    if pixels.ndim == 2:
        source_rgb = cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
    elif pixels.ndim == 3 and pixels.shape[2] == 3:
        source_rgb = pixels.copy()
    elif pixels.ndim == 3 and pixels.shape[2] == 4:
        source_rgb = cv2.cvtColor(pixels, cv2.COLOR_RGBA2RGB)
    else:
        raise ValueError("The drawing image must be a non-empty grayscale or RGB image.")
    if source_rgb.size == 0:
        raise ValueError("The drawing image must be a non-empty grayscale or RGB image.")

    height, width = source_rgb.shape[:2]
    source_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    regions = non_isometric_view_regions(
        predictions,
        isometric_regions=heuristic_view_regions,
    )
    views = []
    _, raw_ocr_boxes = _extract_ocr_boxes(ocr_words or [], width, height)

    for region_idx, region in enumerate(regions):
        box = region["bbox_px"]
        left = max(0, int(box["x"]))
        top = max(0, int(box["y"]))
        right = min(width, int(box["x"] + box["width"] + 0.999))
        bottom = min(height, int(box["y"] + box["height"] + 0.999))
        if right - left < 8 or bottom - top < 8:
            continue

        other_boxes = [
            regions[idx]["bbox_px"]
            for idx in range(len(regions))
            if idx != region_idx
        ]
        left, top, right, bottom = _expand_clipped_view_bounds(
            source_gray,
            left,
            top,
            right,
            bottom,
            other_boxes,
            np,
        )

        crop = source_rgb[top:bottom, left:right]
        unmasked_gray = source_gray[top:bottom, left:right]

        # Step 1: Mask detected OCR annotation text boxes on grayscale copies first
        ocr_masked_gray = unmasked_gray.copy()
        for box_left, box_top, box_right, box_bottom in raw_ocr_boxes:
            local_left = max(0, box_left - left)
            local_top = max(0, box_top - top)
            local_right = min(crop.shape[1], box_right - left)
            local_bottom = min(crop.shape[0], box_bottom - top)
            if local_right > local_left and local_bottom > local_top:
                ocr_masked_gray[local_top:local_bottom, local_left:local_right] = 255
        segment_gray = ocr_masked_gray.copy()

        # Step 2: Flatten shaded textures via medianBlur(5) and isolate shaded surfaces,
        # then bridge thin internal seams and strip residual external rays via MORPH_OPEN.
        flattened_gray = cv2.medianBlur(ocr_masked_gray, 5)
        shaded_surface = cv2.inRange(unmasked_gray, 22, 232)
        shaded_ratio = cv2.countNonZero(shaded_surface) / shaded_surface.size
        if shaded_ratio >= 0.05:
            shaded_fg = cv2.inRange(flattened_gray, 22, 232)
            binary = cv2.morphologyEx(
                shaded_fg,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            trace_method = "shaded_surface"
        else:
            binary = cv2.threshold(
                ocr_masked_gray,
                0,
                255,
                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
            )[1]
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            )
            trace_method = "otsu"

        # Step 4: Extract two-level structural contours (outer boundary + through-holes)
        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue

        tree = hierarchy[0] if hierarchy is not None else None
        top_level_indices = (
            [idx for idx in range(len(contours)) if tree[idx][3] == -1]
            if tree is not None
            else list(range(len(contours)))
        )
        if not top_level_indices:
            top_level_indices = list(range(len(contours)))
        contour_index = max(top_level_indices, key=lambda idx: cv2.contourArea(contours[idx]))
        contour = contours[contour_index]
        contour_area = float(cv2.contourArea(contour))
        if contour_area < max(20.0, crop.shape[0] * crop.shape[1] * 0.002):
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue

        # Step 5: Smooth curved boundaries tightly (~0.0025 * perimeter) and
        # keep straight rectilinear walls tight enough to preserve orthogonal steps.
        min_dimension = min(crop.shape[:2])
        fine_eps = min(2.4, max(1.3, perimeter * 0.0035))
        fine_approx = cv2.approxPolyDP(contour, fine_eps, True)
        fine_points = [
            [int(point[0]), int(point[1])]
            for point in fine_approx.reshape(-1, 2)
        ]
        is_curved = _has_curved_boundary(fine_points, perimeter)
        if is_curved:
            approximation = fine_approx
        else:
            straight_eps = min(1.8, max(1.0, perimeter * 0.0035))
            approximation = cv2.approxPolyDP(contour, straight_eps, True)

        if len(approximation) < 3 or len(approximation) > 512:
            continue

        local_points = [
            [int(point[0]), int(point[1])]
            for point in approximation.reshape(-1, 2)
        ]
        if trace_method == "shaded_surface":
            local_points = _prune_corner_spikes(
                local_points,
                contour_area,
                min_dimension,
            )
        if not is_curved:
            local_points = _snap_axis_aligned_polygon(local_points)
            local_points = _flatten_tiny_wall_notches(local_points, min_dimension)
            local_points = _snap_axis_aligned_polygon(local_points)
            local_points = _square_tiny_axis_corner_bevels(local_points, min_dimension)
            local_points = _snap_axis_aligned_polygon(local_points)
        if len(local_points) < 3:
            continue

        silhouette_mask = np.zeros(unmasked_gray.shape, dtype=np.uint8)
        cv2.drawContours(silhouette_mask, [contour], -1, 255, thickness=cv2.FILLED)
        interior_mask = cv2.erode(
            silhouette_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        blurred_segment_gray = cv2.GaussianBlur(segment_gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred_segment_gray, 35, 110)
        internal_edges = cv2.bitwise_and(edges, interior_mask)
        circle_source_gray = (
            cv2.medianBlur(unmasked_gray, 5)
            if trace_method == "shaded_surface"
            else unmasked_gray
        )

        circles_px = _detect_internal_circles(
            circle_source_gray,
            segment_gray,
            binary,
            contours,
            hierarchy,
            contour_index,
            trace_method,
            silhouette_mask,
            interior_mask,
            internal_edges,
            raw_ocr_boxes,
            left,
            top,
            cv2,
            np,
        )

        points_px = [
            [int(point[0]) + left, int(point[1]) + top]
            for point in local_points
        ]

        segments_px = _extract_internal_segments(
            unmasked_gray,
            segment_gray,
            trace_method,
            silhouette_mask,
            circles_px,
            points_px,
            raw_ocr_boxes,
            left,
            top,
            cv2,
            np,
        )

        views.append({
            **region,
            "coordinate_unit": "pixels",
            "points_px": points_px,
            "segments_px": segments_px,
            "circles_px": circles_px,
            "contour_area_px2": round(contour_area, 2),
            "trace_method": trace_method,
        })

    sketch_sheet, sheet_origin = _render_sketch_sheet(
        views,
        source_rgb.shape[:2],
        cv2,
        np,
    )
    return {
        "status": "ok" if views else "no_non_isometric_view_contours",
        "coordinate_system": {
            "unit": "pixels",
            "origin": "source image top-left",
        },
        "sketch_sheet_origin_px": sheet_origin,
        "views": views,
        "view_count": len(views),
        "sketch_sheet_rgb": sketch_sheet,
    }


def _longest_shaded_run(row_or_col, np) -> tuple[int, int, int] | None:
    """Return (length, start, end) of the longest contiguous shaded run >= 8 px."""
    shaded = (row_or_col >= 22) & (row_or_col <= 232)
    best_len = 0
    best_span: tuple[int, int] | None = None
    start = None
    for idx, flag in enumerate(shaded):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            run_len = idx - start
            if run_len > best_len:
                best_len = run_len
                best_span = (start, idx)
            start = None
    if start is not None:
        run_len = len(shaded) - start
        if run_len > best_len:
            best_len = run_len
            best_span = (start, len(shaded))
    if best_span is None or best_len < 8:
        return None
    return best_len, best_span[0], best_span[1]


def _expand_clipped_view_bounds(
    gray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    other_boxes: list[dict[str, Any]],
    np,
) -> tuple[int, int, int, int]:
    """Expand crop bounds if a solid shaded body touches the predicted box border."""
    img_h, img_w = gray.shape[:2]
    box_h = bottom - top
    box_w = right - left

    def _border_run(is_row: bool, indices, slice_start: int, slice_end: int):
        for coord in indices:
            line = (
                gray[coord, slice_start:slice_end]
                if is_row
                else gray[slice_start:slice_end, coord]
            )
            run = _longest_shaded_run(line, np)
            if run is not None:
                return run
        return None

    def _scan_outward(
        start_coord: int,
        limit_coord: int,
        step: int,
        is_row: bool,
        span_start: int,
        span_end: int,
    ) -> int:
        best = start_coord
        gap = 0
        consec_after_gap = 0
        saw_gap = False
        for coord in range(start_coord, limit_coord, step):
            line = (
                gray[coord, span_start:span_end]
                if is_row
                else gray[span_start:span_end, coord]
            )
            if _longest_shaded_run(line, np) is not None:
                if not saw_gap:
                    best = coord + (1 if step > 0 else 0)
                else:
                    consec_after_gap += 1
                    if consec_after_gap >= 2:
                        best = coord + (1 if step > 0 else 0)
                        gap = 0
                        saw_gap = False
                        consec_after_gap = 0
                gap = 0
            else:
                gap += 1
                saw_gap = True
                consec_after_gap = 0
                if gap >= 5:
                    break
        return best

    # Expand bottom border if clipped through a vertical post/projection
    if bottom < img_h:
        run = _border_run(True, range(bottom - 1, max(top, bottom - 4) - 1, -1), left, right)
        if run is not None:
            _, s0, s1 = run
            span_l = max(0, left + s0 - 4)
            span_r = min(img_w, left + s1 + 4)
            limit = min(img_h, bottom + max(40, int(box_h * 1.35)))
            for ob in other_boxes:
                ob_l = float(ob["x"])
                ob_r = ob_l + float(ob["width"])
                ob_t = float(ob["y"])
                if ob_r > left and ob_l < right and ob_t >= bottom - 4:
                    limit = min(limit, int(ob_t) - 2)
            new_bottom = _scan_outward(bottom, limit, 1, True, span_l, span_r)
            if new_bottom > bottom:
                bottom = min(img_h, new_bottom + 4)

    # Expand top border if clipped
    if top > 0:
        run = _border_run(True, range(top, min(bottom, top + 4)), left, right)
        if run is not None:
            _, s0, s1 = run
            span_l = max(0, left + s0 - 4)
            span_r = min(img_w, left + s1 + 4)
            limit = max(0, top - max(40, int(box_h * 1.35)))
            for ob in other_boxes:
                ob_l = float(ob["x"])
                ob_r = ob_l + float(ob["width"])
                ob_b = float(ob["y"]) + float(ob["height"])
                if ob_r > left and ob_l < right and ob_b <= top + 4:
                    limit = max(limit, int(ob_b) + 2)
            new_top = _scan_outward(top - 1, limit - 1, -1, True, span_l, span_r)
            if new_top < top:
                top = max(0, new_top - 4)

    # Expand right/left borders if clipped
    if right < img_w:
        run = _border_run(False, range(right - 1, max(left, right - 4) - 1, -1), top, bottom)
        if run is not None:
            _, s0, s1 = run
            span_t = max(0, top + s0 - 4)
            span_b = min(img_h, top + s1 + 4)
            limit = min(img_w, right + max(40, int(box_w * 1.35)))
            for ob in other_boxes:
                ob_t = float(ob["y"])
                ob_b = ob_t + float(ob["height"])
                ob_l = float(ob["x"])
                if ob_b > top and ob_t < bottom and ob_l >= right - 4:
                    limit = min(limit, int(ob_l) - 2)
            new_right = _scan_outward(right, limit, 1, False, span_t, span_b)
            if new_right > right:
                right = min(img_w, new_right + 4)

    if left > 0:
        run = _border_run(False, range(left, min(right, left + 4)), top, bottom)
        if run is not None:
            _, s0, s1 = run
            span_t = max(0, top + s0 - 4)
            span_b = min(img_h, top + s1 + 4)
            limit = max(0, left - max(40, int(box_w * 1.35)))
            for ob in other_boxes:
                ob_t = float(ob["y"])
                ob_b = ob_t + float(ob["height"])
                ob_r = float(ob["x"]) + float(ob["width"])
                if ob_b > top and ob_t < bottom and ob_r <= left + 4:
                    limit = max(limit, int(ob_r) + 2)
            new_left = _scan_outward(left - 1, limit - 1, -1, False, span_t, span_b)
            if new_left < left:
                left = max(0, new_left - 4)

    return left, top, right, bottom


def _extract_ocr_boxes(
    ocr_words: list[dict[str, Any]],
    width: int,
    height: int,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    padded_boxes: list[tuple[int, int, int, int]] = []
    raw_boxes: list[tuple[int, int, int, int]] = []
    for word in ocr_words:
        text = str(word.get("text", "")).strip()
        is_annotation = any(ch.isdigit() for ch in text) or text.upper() in _CALLOUT_TOKENS
        if not is_annotation:
            continue
        box = word.get("bbox_px") or {}
        if all(key in box for key in ("x0", "top", "x1", "bottom")):
            x0, top, x1, bottom = int(box["x0"]), int(box["top"]), int(box["x1"]), int(box["bottom"])
            padded_boxes.append((
                max(0, x0 - 18),
                max(0, top - 18),
                min(width, x1 + 18),
                min(height, bottom + 18),
            ))
            raw_boxes.append((
                max(0, x0 - 4),
                max(0, top - 4),
                min(width, x1 + 4),
                min(height, bottom + 4),
            ))
    return padded_boxes, raw_boxes


def _polygon_area_2(points: list[list[int]]) -> float:
    area = 0.0
    count = len(points)
    for index in range(count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % count]
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def _prune_corner_spikes(
    points: list[list[int]],
    contour_area: float,
    min_dimension: int,
) -> list[list[int]]:
    """Remove tiny protruding corner glyphs (such as SolidWorks origin triads)."""
    if len(points) < 6:
        return points

    max_spike = max(14.0, float(min_dimension) * 0.045)
    max_spike_area = max(196.0, contour_area * 0.004)
    cleaned = [list(point) for point in points]

    changed = True
    while changed and len(cleaned) >= 6:
        changed = False
        count = len(cleaned)
        for index in range(count):
            for span in (1, 2, 3, 4, 5):
                if count - span < 4:
                    continue
                anchor_a = cleaned[index]
                anchor_b = cleaned[(index + span + 1) % count]
                intermediates = [cleaned[(index + offset) % count] for offset in range(1, span + 1)]
                cluster = [anchor_a, *intermediates, anchor_b]
                if not any(
                    _point_line_distance(point, anchor_a, anchor_b) <= max_spike
                    and math.hypot(point[0] - anchor_a[0], point[1] - anchor_a[1]) <= max_spike * 1.5
                    for point in intermediates
                ):
                    continue

                xs = [pt[0] for pt in intermediates]
                ys = [pt[1] for pt in intermediates]
                box_span_x = max([anchor_a[0], *xs]) - min([anchor_a[0], *xs])
                box_span_y = max([anchor_a[1], *ys]) - min([anchor_a[1], *ys])
                box_span_b_x = max([anchor_b[0], *xs]) - min([anchor_b[0], *xs])
                box_span_b_y = max([anchor_b[1], *ys]) - min([anchor_b[1], *ys])
                local_extent = min(
                    max(box_span_x, box_span_y),
                    max(box_span_b_x, box_span_b_y),
                )
                if local_extent > max_spike:
                    continue
                if _polygon_area_2(cluster) > max_spike_area:
                    continue
                chord_len = math.hypot(anchor_b[0] - anchor_a[0], anchor_b[1] - anchor_a[1])
                path_len = sum(
                    math.hypot(
                        cluster[idx + 1][0] - cluster[idx][0],
                        cluster[idx + 1][1] - cluster[idx][1],
                    )
                    for idx in range(len(cluster) - 1)
                )
                if path_len < max(chord_len * 1.35, chord_len + 4.0):
                    continue

                remove_indices = {(index + offset) % count for offset in range(1, span + 1)}
                cleaned = [pt for idx, pt in enumerate(cleaned) if idx not in remove_indices]
                changed = True
                break
            if changed:
                break
    return cleaned


def _snap_axis_aligned_polygon(
    points: list[list[int]],
    max_pixel_drift: float = 5.5,
) -> list[list[int]]:
    """Snap near-horizontal or near-vertical contour edges to clean axes."""
    count = len(points)
    if count < 3:
        return points
    snapped = [[float(point[0]), float(point[1])] for point in points]
    for _pass in range(2):
        for index in range(count):
            next_index = (index + 1) % count
            dx = snapped[next_index][0] - snapped[index][0]
            dy = snapped[next_index][1] - snapped[index][1]
            length = math.hypot(dx, dy)
            if length < 12.0:
                continue
            if abs(dy) <= max_pixel_drift and abs(dy) <= 0.055 * abs(dx):
                avg_y = (snapped[index][1] + snapped[next_index][1]) * 0.5
                snapped[index][1] = avg_y
                snapped[next_index][1] = avg_y
            elif abs(dx) <= max_pixel_drift and abs(dx) <= 0.055 * abs(dy):
                avg_x = (snapped[index][0] + snapped[next_index][0]) * 0.5
                snapped[index][0] = avg_x
                snapped[next_index][0] = avg_x

    rounded = [[round(point[0]), round(point[1])] for point in snapped]
    deduped: list[list[int]] = []
    for pt in rounded:
        if not deduped or pt != deduped[-1]:
            deduped.append(pt)
    if len(deduped) > 1 and deduped[-1] == deduped[0]:
        deduped.pop()

    # Collapse redundant collinear intermediate vertices on axis-aligned runs
    changed = True
    while changed and len(deduped) >= 4:
        changed = False
        n = len(deduped)
        for index in range(n):
            prev_pt = deduped[(index - 1) % n]
            curr_pt = deduped[index]
            next_pt = deduped[(index + 1) % n]
            if (
                (prev_pt[0] == curr_pt[0] == next_pt[0]
                 and min(prev_pt[1], next_pt[1]) <= curr_pt[1] <= max(prev_pt[1], next_pt[1]))
                or (prev_pt[1] == curr_pt[1] == next_pt[1]
                    and min(prev_pt[0], next_pt[0]) <= curr_pt[0] <= max(prev_pt[0], next_pt[0]))
            ):
                deduped.pop(index)
                changed = True
                break
    return deduped


def _flatten_tiny_wall_notches(
    points: list[list[int]],
    min_dimension: int,
) -> list[list[int]]:
    """Remove tiny extension-line or arrow notches interrupting collinear H/V walls."""
    if len(points) < 5:
        return points

    max_depth = min(20.0, max(9.0, float(min_dimension) * 0.06))
    max_span = min(36.0, max(16.0, float(min_dimension) * 0.12))
    min_wall_len = 10.0
    cleaned = [list(pt) for pt in points]

    def _edge_axis(a: list[int], b: list[int]) -> tuple[str, float] | None:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if abs(dy) <= 2 and abs(dx) >= min_wall_len:
            return "H", abs(dx)
        if abs(dx) <= 2 and abs(dy) >= min_wall_len:
            return "V", abs(dy)
        return None

    changed = True
    while changed and len(cleaned) >= 5:
        changed = False
        n = len(cleaned)
        for index in range(n):
            for span in (1, 2, 3, 4):
                if n - span < 4:
                    continue
                p_prev = cleaned[(index - 1) % n]
                p_start = cleaned[index]
                p_end = cleaned[(index + span) % n]
                p_next = cleaned[(index + span + 1) % n]

                res_before = _edge_axis(p_prev, p_start)
                res_after = _edge_axis(p_end, p_next)
                if res_before is None or res_after is None or res_before[0] != res_after[0]:
                    continue
                if max(res_before[1], res_after[1]) < 16.0:
                    continue
                axis_before = res_before[0]

                cluster = [cleaned[(index + offset) % n] for offset in range(span + 1)]
                if axis_before == "H":
                    wall_y = (p_start[1] + p_end[1]) * 0.5
                    if abs(p_end[1] - p_start[1]) > 5.0:
                        continue
                    if abs(p_end[0] - p_start[0]) > max_span:
                        continue
                    if any(abs(pt[1] - wall_y) > max_depth for pt in cluster):
                        continue
                else:
                    wall_x = (p_start[0] + p_end[0]) * 0.5
                    if abs(p_end[0] - p_start[0]) > 5.0:
                        continue
                    if abs(p_end[1] - p_start[1]) > max_span:
                        continue
                    if any(abs(pt[0] - wall_x) > max_depth for pt in cluster):
                        continue

                drop_indices = {(index + offset) % n for offset in range(span + 1)}
                cleaned = [pt for idx, pt in enumerate(cleaned) if idx not in drop_indices]
                changed = True
                break
            if changed:
                break

    return cleaned


def _square_tiny_axis_corner_bevels(
    points: list[list[int]],
    min_dimension: int,
) -> list[list[int]]:
    """Replace tiny corner bevels between long H/V walls with sharp 90-degree corners."""
    if len(points) < 4:
        return points

    max_bevel = min(28.0, max(14.0, float(min_dimension) * 0.085))
    min_wall_len = 16.0
    cleaned = [list(pt) for pt in points]

    def _edge_axis(a: list[int], b: list[int]) -> str | None:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if abs(dy) <= 2 and abs(dx) >= min_wall_len:
            return "H"
        if abs(dx) <= 2 and abs(dy) >= min_wall_len:
            return "V"
        return None

    changed = True
    while changed and len(cleaned) >= 4:
        changed = False
        n = len(cleaned)
        for index in range(n):
            for span in (1, 2, 3, 4):
                if n - span < 3:
                    continue
                p_prev = cleaned[(index - 1) % n]
                p_start = cleaned[index]
                p_end = cleaned[(index + span) % n]
                p_next = cleaned[(index + span + 1) % n]

                axis_before = _edge_axis(p_prev, p_start)
                axis_after = _edge_axis(p_end, p_next)
                if axis_before is None or axis_after is None or axis_before == axis_after:
                    continue

                if axis_before == "H":
                    corner = [p_end[0], p_start[1]]
                else:
                    corner = [p_start[0], p_end[1]]

                cluster_verts = [cleaned[(index + offset) % n] for offset in range(span + 1)]
                if any(
                    abs(pt[0] - corner[0]) > max_bevel or abs(pt[1] - corner[1]) > max_bevel
                    for pt in cluster_verts
                ):
                    continue

                # Replace p_start .. p_end (span + 1 vertices) with the exact 90-degree intersection
                replace_indices = {(index + offset) % n for offset in range(span + 1)}
                rebuilt: list[list[int]] = []
                inserted = False
                for idx, pt in enumerate(cleaned):
                    if idx in replace_indices:
                        if not inserted:
                            rebuilt.append(corner)
                            inserted = True
                    else:
                        rebuilt.append(pt)
                cleaned = rebuilt
                changed = True
                break
            if changed:
                break

    return cleaned


def _has_curved_boundary(points: list[list[int]], perimeter: float) -> bool:
    """Return True when a fine polygon contains smooth arc sequences rather than straight walls."""
    count = len(points)
    if count < 7 or perimeter <= 0:
        return False
    arc_turn_edges = 0
    arc_length = 0.0
    for idx in range(count):
        p_prev = points[(idx - 1) % count]
        p_curr = points[idx]
        p_next = points[(idx + 1) % count]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        len1 = math.hypot(dx1, dy1)
        len2 = math.hypot(dx2, dy2)
        if len1 < 2.0 or len2 < 2.0:
            continue
        dot = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (len1 * len2)))
        turn_deg = math.degrees(math.acos(dot))
        if 5.0 <= turn_deg <= 42.0 and max(len1, len2) <= perimeter * 0.12:
            arc_turn_edges += 1
            arc_length += len2
    return arc_turn_edges >= 4 and arc_length >= perimeter * 0.12


def _extract_internal_segments(
    unmasked_gray,
    gray,
    trace_method,
    silhouette_mask,
    circles_px,
    points_px,
    raw_ocr_boxes,
    offset_x,
    offset_y,
    cv2,
    np,
):
    stroke_interior_mask = cv2.erode(
        silhouette_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    for circle in circles_px:
        local_cx = round(circle["center_px"][0] - offset_x)
        local_cy = round(circle["center_px"][1] - offset_y)
        mask_radius = max(2, round(circle["radius_px"] * 1.22) + 2)
        cv2.circle(stroke_interior_mask, (local_cx, local_cy), mask_radius, 0, thickness=-1)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    local_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_kernel)
    blackhat = cv2.subtract(local_bg, gray)
    unmasked_bg = cv2.morphologyEx(unmasked_gray, cv2.MORPH_CLOSE, close_kernel)
    unmasked_blackhat = cv2.subtract(unmasked_bg, unmasked_gray)
    stroke_mask = np.where(
        (blackhat >= 28) & (stroke_interior_mask > 0),
        255,
        0,
    ).astype(np.uint8)

    if cv2.countNonZero(stroke_mask) == 0:
        return []

    dist = cv2.distanceTransform(stroke_mask, cv2.DIST_L2, 3)
    ridge_h = (
        (dist > 0)
        & (dist >= np.pad(dist[:, :-1], ((0, 0), (1, 0))))
        & (dist > np.pad(dist[:, 1:], ((0, 0), (0, 1))))
    )
    ridge_v = (
        (dist > 0)
        & (dist >= np.pad(dist[:-1, :], ((1, 0), (0, 0))))
        & (dist > np.pad(dist[1:, :], ((0, 1), (0, 0))))
    )
    centerline = np.where(ridge_h | ridge_v, 255, 0).astype(np.uint8)

    min_dimension = min(gray.shape[:2])
    line_segments = cv2.HoughLinesP(
        centerline,
        1,
        np.pi / 180.0,
        threshold=max(10, int(min_dimension * 0.04)),
        minLineLength=max(8, int(min_dimension * 0.06)),
        maxLineGap=max(4, int(min_dimension * 0.025)),
    )
    if line_segments is None:
        return []

    raw_segments = []
    for segment in np.asarray(line_segments).reshape(-1, 4):
        x0, y0, x1, y1 = map(int, segment)
        midpoint_x = min(max((x0 + x1) // 2, 0), gray.shape[1] - 1)
        midpoint_y = min(max((y0 + y1) // 2, 0), gray.shape[0] - 1)
        if stroke_interior_mask[midpoint_y, midpoint_x] == 0:
            continue
        global_segment = [
            [x0 + offset_x, y0 + offset_y],
            [x1 + offset_x, y1 + offset_y],
        ]
        if global_segment[0] == global_segment[1]:
            continue
        raw_segments.append(_snap_segment(global_segment))

    merged_segments = _merge_parallel_segments(raw_segments)
    contour_edges = [
        (points_px[idx], points_px[(idx + 1) % len(points_px)])
        for idx in range(len(points_px))
    ]

    filtered_segments = []
    for segment in merged_segments:
        seg_left = min(segment[0][0], segment[1][0])
        seg_right = max(segment[0][0], segment[1][0])
        seg_top = min(segment[0][1], segment[1][1])
        seg_bottom = max(segment[0][1], segment[1][1])
        touches_dimension_text = any(
            seg_right >= box_left - 8
            and seg_left <= box_right + 8
            and seg_bottom >= box_top - 8
            and seg_top <= box_bottom + 8
            for box_left, box_top, box_right, box_bottom in raw_ocr_boxes
        )
        if touches_dimension_text:
            continue

        if _is_boundary_parallel_ghost(segment, contour_edges):
            continue

        if _is_circle_annotation_line(segment, circles_px):
            continue

        filtered_segments.append([
            [round(segment[0][0]), round(segment[0][1])],
            [round(segment[1][0]), round(segment[1][1])],
        ])

    cleaned_segments = _suppress_arrowhead_clusters(filtered_segments, min_dimension)
    if trace_method == "shaded_surface":
        cleaned_segments = _suppress_mottled_texture_lines(
            cleaned_segments,
            unmasked_gray,
            blackhat,
            silhouette_mask,
            contour_edges,
            circles_px,
            offset_x,
            offset_y,
            np,
        )
    cleaned_segments = _suppress_extension_and_dangling_strokes(
        cleaned_segments,
        unmasked_gray,
        unmasked_blackhat,
        stroke_mask,
        silhouette_mask,
        contour_edges,
        points_px,
        circles_px,
        raw_ocr_boxes,
        offset_x,
        offset_y,
        min_dimension,
        np,
    )
    extended_segments = _extend_segments_to_junctions(
        cleaned_segments,
        points_px,
        min_dimension,
        unmasked_blackhat=unmasked_blackhat,
        offset_x=offset_x,
        offset_y=offset_y,
    )
    return _trim_dangling_t_junction_overshoots(
        extended_segments,
        unmasked_gray,
        silhouette_mask,
        contour_edges,
        circles_px,
        offset_x,
        offset_y,
        np,
    )


def _sample_face_contrast(
    segment_global,
    unmasked_gray,
    silhouette_mask,
    offset_x: int,
    offset_y: int,
    np,
) -> float | None:
    (x0, y0), (x1, y1) = segment_global
    dx = x1 - x0
    dy = y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 4.0:
        return None
    nx, ny = -dy / seg_len, dx / seg_len
    h, w = unmasked_gray.shape[:2]
    left_vals = []
    right_vals = []
    for frac in (0.18, 0.28, 0.38, 0.5, 0.62, 0.72, 0.82):
        cx = x0 + frac * dx - offset_x
        cy = y0 + frac * dy - offset_y
        for dist_px in (4.0, 5.5):
            lx, ly = round(cx + nx * dist_px), round(cy + ny * dist_px)
            if 0 <= lx < w and 0 <= ly < h and silhouette_mask[ly, lx] > 0:
                left_vals.append(int(unmasked_gray[ly, lx]))
            rx, ry = round(cx - nx * dist_px), round(cy - ny * dist_px)
            if 0 <= rx < w and 0 <= ry < h and silhouette_mask[ry, rx] > 0:
                right_vals.append(int(unmasked_gray[ry, rx]))
    if len(left_vals) < 3 or len(right_vals) < 3:
        return None
    left_face = [v for v in left_vals if v >= 25] or left_vals
    right_face = [v for v in right_vals if v >= 25] or right_vals
    return abs(float(np.median(left_face)) - float(np.median(right_face)))


def _sample_stroke_thickness(
    segment_global,
    stroke_mask,
    offset_x: int,
    offset_y: int,
    np,
) -> float:
    (x0, y0), (x1, y1) = segment_global
    dx = x1 - x0
    dy = y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 4.0:
        return 0.0
    nx, ny = -dy / seg_len, dx / seg_len
    h, w = stroke_mask.shape[:2]
    widths = []
    for frac in (0.18, 0.3, 0.42, 0.5, 0.58, 0.7, 0.82):
        cx = x0 + frac * dx - offset_x
        cy = y0 + frac * dy - offset_y
        hits = [False] * 9
        for idx, offset in enumerate(range(-4, 5)):
            px = round(cx + nx * offset)
            py = round(cy + ny * offset)
            if 0 <= px < w and 0 <= py < h and stroke_mask[py, px] > 0:
                hits[idx] = True
        best_run = 0
        # Measure contiguous stroke run anchored near the centerline (offsets -1..+1 -> idx 3..5)
        for center_idx in (4, 3, 5):
            if not hits[center_idx]:
                continue
            lo = center_idx
            while lo > 0 and hits[lo - 1]:
                lo -= 1
            hi = center_idx
            while hi < 8 and hits[hi + 1]:
                hi += 1
            best_run = max(best_run, hi - lo + 1)
        if best_run > 0:
            widths.append(best_run)
    if not widths:
        return 1.0
    return float(np.median(widths))


def _has_external_collinear_continuation(
    segment_global,
    unmasked_gray,
    unmasked_blackhat,
    silhouette_mask,
    offset_x: int,
    offset_y: int,
    min_dimension: int,
) -> bool:
    (x0, y0), (x1, y1) = segment_global
    dx = x1 - x0
    dy = y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 6.0:
        return False
    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux
    h, w = silhouette_mask.shape[:2]
    max_exit_walk = max(20, int(min_dimension * 0.08))
    probe_span = max(26, int(min_dimension * 0.14))

    for end_idx in (0, 1):
        ex = (x0 if end_idx == 0 else x1) - offset_x
        ey = (y0 if end_idx == 0 else y1) - offset_y
        ray_x = -ux if end_idx == 0 else ux
        ray_y = -uy if end_idx == 0 else uy

        exit_dist = None
        reach_hits = 0
        for step in range(0, max_exit_walk + 1):
            px = round(ex + ray_x * step)
            py = round(ey + ray_y * step)
            if px < 0 or py < 0 or px >= w or py >= h:
                break
            if silhouette_mask[py, px] == 0:
                exit_dist = step
                break
            if any(
                0 <= round(ex + ray_x * step + nx * lat) < w
                and 0 <= round(ey + ray_y * step + ny * lat) < h
                and unmasked_blackhat[round(ey + ray_y * step + ny * lat), round(ex + ray_x * step + nx * lat)] >= 18
                for lat in (-2, -1, 0, 1, 2)
            ):
                reach_hits += 1
        if exit_dist is None:
            continue
        if exit_dist > 7 and reach_hits / max(exit_dist, 1) < 0.40:
            continue

        valid_steps = 0
        dark_hits = 0
        for probe in range(exit_dist + 3, exit_dist + 3 + probe_span):
            base_x = ex + ray_x * probe
            base_y = ey + ray_y * probe
            bx = round(base_x)
            by = round(base_y)
            if bx < 0 or by < 0 or bx >= w or by >= h:
                break
            if silhouette_mask[by, bx] > 0:
                break
            valid_steps += 1
            hit = False
            for lat in (-2, -1, 0, 1, 2):
                lx = round(base_x + nx * lat)
                ly = round(base_y + ny * lat)
                if (
                    0 <= lx < w
                    and 0 <= ly < h
                    and silhouette_mask[ly, lx] == 0
                    and unmasked_gray[ly, lx] < 185
                    and unmasked_blackhat[ly, lx] >= 20
                ):
                    hit = True
                    break
            if hit:
                dark_hits += 1
        if valid_steps >= 6 and dark_hits / valid_steps >= 0.35:
            return True
    return False


def _endpoint_anchor_distance(
    point_global,
    contour_edges,
    circles_px,
    other_segments,
) -> float:
    best = float("inf")
    for p0, p1 in contour_edges:
        best = min(best, _point_segment_distance(point_global, (p0, p1)))
    for circle in circles_px:
        cx, cy = circle["center_px"]
        radius = circle["radius_px"]
        best = min(best, abs(math.hypot(point_global[0] - cx, point_global[1] - cy) - radius))
    for seg in other_segments:
        best = min(best, _point_segment_distance(point_global, seg))
    return best


def _sharp_contour_corners(points_px: list[list[int]]) -> list[list[int]]:
    corners: list[list[int]] = []
    n = len(points_px)
    if n < 3:
        return corners
    for idx in range(n):
        p_prev = points_px[(idx - 1) % n]
        p_curr = points_px[idx]
        p_next = points_px[(idx + 1) % n]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(dx1, dy1)
        l2 = math.hypot(dx2, dy2)
        if l1 < 4.0 or l2 < 4.0:
            continue
        dot = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
        if math.degrees(math.acos(dot)) >= 25.0:
            corners.append(p_curr)
    return corners


def _segment_ink_and_texture_stats(
    segment_global,
    unmasked_gray,
    blackhat,
    silhouette_mask,
    offset_x: int,
    offset_y: int,
    np,
) -> tuple[float, float, float, float]:
    """Return (face_std, dark_ink_fraction, continuity_fraction, core_thickness) along a segment."""
    (x0, y0), (x1, y1) = segment_global
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 4.0:
        return 0.0, 0.0, 0.0, 0.0
    nx, ny = -dy / seg_len, dx / seg_len
    h, w = unmasked_gray.shape[:2]

    face_vals = []
    min_grays = []
    max_bhs = []
    core_widths = []
    sample_steps = max(8, min(24, int(seg_len / 3.0)))
    for idx in range(1, sample_steps):
        frac = idx / sample_steps
        cx = x0 + frac * dx - offset_x
        cy = y0 + frac * dy - offset_y
        if idx % max(1, sample_steps // 8) == 0:
            for dist_px in (-6.0, -4.5, 4.5, 6.0):
                fx = round(cx + nx * dist_px)
                fy = round(cy + ny * dist_px)
                if 0 <= fx < w and 0 <= fy < h and silhouette_mask[fy, fx] > 0:
                    val = int(unmasked_gray[fy, fx])
                    if val >= 25:
                        face_vals.append(val)
        local_min = 255
        local_bh = 0
        core_hits = [False] * 7
        for lat_idx, lat in enumerate(range(-3, 4)):
            px = round(cx + nx * lat)
            py = round(cy + ny * lat)
            if 0 <= px < w and 0 <= py < h and silhouette_mask[py, px] > 0:
                g_px = int(unmasked_gray[py, px])
                bh_px = int(blackhat[py, px])
                if abs(lat) <= 2:
                    local_min = min(local_min, g_px)
                    local_bh = max(local_bh, bh_px)
                if g_px <= 45 and bh_px >= 42:
                    core_hits[lat_idx] = True
        best_core = 0
        for c_idx in (3, 2, 4):
            if not core_hits[c_idx]:
                continue
            lo = c_idx
            while lo > 0 and core_hits[lo - 1]:
                lo -= 1
            hi = c_idx
            while hi < 6 and core_hits[hi + 1]:
                hi += 1
            best_core = max(best_core, hi - lo + 1)
        if best_core > 0:
            core_widths.append(best_core)
        if local_min < 255:
            min_grays.append(local_min)
            max_bhs.append(local_bh)

    face_std = float(np.std(face_vals)) if len(face_vals) >= 6 else 0.0
    if not min_grays:
        return face_std, 0.0, 0.0, 0.0
    dark_ink_fraction = sum(
        1 for g_val, bh_val in zip(min_grays, max_bhs) if g_val <= 36 and bh_val >= 48
    ) / len(min_grays)
    continuity_fraction = sum(
        1 for bh_val in max_bhs if bh_val >= 18
    ) / len(max_bhs)
    core_thickness = float(np.median(core_widths)) if len(core_widths) >= 3 else 99.0
    return face_std, dark_ink_fraction, continuity_fraction, core_thickness


def _points_to_ocr_dimension_box(
    segment_global,
    raw_ocr_boxes: list[tuple[int, int, int, int]],
    min_dimension: int,
) -> bool:
    """Return True when a thin line projects collinearly straight into an OCR dimension label."""
    if not raw_ocr_boxes:
        return False
    (x0, y0), (x1, y1) = segment_global
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 6.0:
        return False
    ux, uy = dx / seg_len, dy / seg_len
    ray_limit = max(24.0, float(min_dimension) * 0.14)

    for end_idx in (0, 1):
        ex, ey = segment_global[end_idx]
        rx, ry = (-ux, -uy) if end_idx == 0 else (ux, uy)
        for step in range(4, int(ray_limit) + 1, 3):
            px = ex + rx * step
            py = ey + ry * step
            for box_left, box_top, box_right, box_bottom in raw_ocr_boxes:
                if (
                    box_left - 4 <= px <= box_right + 4
                    and box_top - 4 <= py <= box_bottom + 4
                ):
                    return True
    return False


def _suppress_extension_and_dangling_strokes(
    segments: list[list[list[int]]],
    unmasked_gray,
    unmasked_blackhat,
    stroke_mask,
    silhouette_mask,
    contour_edges,
    points_px: list[list[int]],
    circles_px,
    raw_ocr_boxes: list[tuple[int, int, int, int]],
    offset_x: int,
    offset_y: int,
    min_dimension: int,
    np,
) -> list[list[list[int]]]:
    if not segments:
        return segments

    thin_limit = min(2.2, max(1.6, float(min_dimension) * 0.005))
    ext_thin_limit = min(3.2, max(2.4, float(min_dimension) * 0.009))
    thin_core_limit = min(1.8, max(1.3, float(min_dimension) * 0.004))
    short_stub_limit = max(28.0, float(min_dimension) * 0.14)
    corner_vertices = _sharp_contour_corners(points_px)

    kept: list[list[list[int]]] = []
    for idx, seg in enumerate(segments):
        face_contrast = _sample_face_contrast(
            seg, unmasked_gray, silhouette_mask, offset_x, offset_y, np
        )
        other_segments = [s for jdx, s in enumerate(segments) if jdx != idx]
        d0 = _endpoint_anchor_distance(seg[0], contour_edges, circles_px, other_segments)
        d1 = _endpoint_anchor_distance(seg[1], contour_edges, circles_px, other_segments)
        free0 = d0 > 6.5
        free1 = d1 > 6.5

        thickness = _sample_stroke_thickness(seg, stroke_mask, offset_x, offset_y, np)
        face_std, _dark_ink, continuity, core_thickness = _segment_ink_and_texture_stats(
            seg, unmasked_gray, unmasked_blackhat, silhouette_mask, offset_x, offset_y, np
        )
        at_corner0 = any(
            math.hypot(seg[0][0] - vx, seg[0][1] - vy) <= 8.5
            for vx, vy in corner_vertices
        )
        at_corner1 = any(
            math.hypot(seg[1][0] - vx, seg[1][1] - vy) <= 8.5
            for vx, vy in corner_vertices
        )
        is_thin_annotation = thickness <= thin_limit or core_thickness <= thin_core_limit
        # Real CAD step edges span wall-to-step-corner at solid edge weight;
        # dimension extension lines often project outside the wall end of those corners.
        is_corner_anchored_step = (
            not free0
            and not free1
            and (at_corner0 or at_corner1)
            and not is_thin_annotation
        )
        has_external = (
            not is_corner_anchored_step
            and thickness <= ext_thin_limit
            and _has_external_collinear_continuation(
                seg,
                unmasked_gray,
                unmasked_blackhat,
                silhouette_mask,
                offset_x,
                offset_y,
                min_dimension,
            )
        )
        if has_external and (
            face_contrast is None
            or face_contrast < 12.0
            or is_thin_annotation
            or continuity < 0.78
            or face_std >= 12.0
        ):
            continue

        # Suppress thin lines projecting straight into OCR dimension numbers/callouts.
        if (
            not is_corner_anchored_step
            and is_thin_annotation
            and (face_contrast is None or face_contrast < 12.0 or face_std >= 12.0)
            and _points_to_ocr_dimension_box(seg, raw_ocr_boxes, min_dimension)
        ):
            continue

        # Suppress dashed/chain-dot thin centerlines even inside shaded gradients.
        if (
            not is_corner_anchored_step
            and is_thin_annotation
            and continuity < 0.72
            and (face_contrast is None or face_contrast < 12.0 or face_std >= 12.0)
        ):
            continue

        if face_contrast is None or face_contrast >= 12.0:
            kept.append(seg)
            continue

        seg_len = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
        if is_thin_annotation and (
            (free0 and free1)
            or ((free0 or free1) and seg_len <= short_stub_limit)
        ):
            continue

        kept.append(seg)
    return kept


def _suppress_mottled_texture_lines(
    segments: list[list[list[int]]],
    unmasked_gray,
    blackhat,
    silhouette_mask,
    contour_edges,
    circles_px,
    offset_x: int,
    offset_y: int,
    np,
) -> list[list[list[int]]]:
    """Drop low-ink mottled shading ripples inside textured faces while keeping flat-face edges."""
    if not segments:
        return segments

    h, w = unmasked_gray.shape[:2]
    min_dimension = min(h, w)
    kept: list[list[list[int]]] = []
    for seg in segments:
        (x0, y0), (x1, y1) = seg
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 4.0:
            continue

        face_std, dark_ink_fraction, _continuity, _core = _segment_ink_and_texture_stats(
            seg, unmasked_gray, blackhat, silhouette_mask, offset_x, offset_y, np
        )
        # Flat/smooth CAD faces have very low local texture variance: keep all step edges.
        if face_std < 12.0:
            kept.append(seg)
            continue

        # On mottled metallic faces, mottled blotches themselves differ in shade (>= 12 gray levels),
        # so retain only lines with real black CAD ink that either span the view or anchor to walls/holes.
        if dark_ink_fraction < 0.55:
            continue
        if seg_len >= max(24.0, float(min_dimension) * 0.45):
            kept.append(seg)
            continue

        d0 = _endpoint_anchor_distance(seg[0], contour_edges, circles_px, [])
        d1 = _endpoint_anchor_distance(seg[1], contour_edges, circles_px, [])
        if d0 <= 6.5 and d1 <= 6.5 and dark_ink_fraction >= 0.70:
            kept.append(seg)

    return kept


def _trim_dangling_t_junction_overshoots(
    segments: list[list[list[int]]],
    unmasked_gray,
    silhouette_mask,
    contour_edges,
    circles_px,
    offset_x: int,
    offset_y: int,
    np,
) -> list[list[list[int]]]:
    """Trim uniform-face dangling extensions that overshoot an interior T-junction."""
    if len(segments) < 2:
        return segments

    result = [[list(seg[0]), list(seg[1])] for seg in segments]
    for idx, seg in enumerate(result):
        other_segments = [s for jdx, s in enumerate(result) if jdx != idx]
        p0, p1 = seg
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 12.0:
            continue

        for end_idx in (0, 1):
            end_pt = seg[end_idx]
            anchor_dist = _endpoint_anchor_distance(
                end_pt, contour_edges, circles_px, other_segments
            )
            if anchor_dist <= 6.5:
                continue

            best_t = None
            best_pt = None
            for other in other_segments:
                vx = other[1][0] - other[0][0]
                vy = other[1][1] - other[0][1]
                v_len = math.hypot(vx, vy)
                if v_len < 4.0:
                    continue
                denom = dx * vy - dy * vx
                if abs(denom) / (seg_len * v_len) < 0.35:
                    continue
                ap_x = other[0][0] - p0[0]
                ap_y = other[0][1] - p0[1]
                t_self = (ap_x * vy - ap_y * vx) / denom
                s_other = (ap_x * dy - ap_y * dx) / denom
                s_tol = 3.5 / v_len
                if not (0.08 <= t_self <= 0.92 and -s_tol <= s_other <= 1.0 + s_tol):
                    continue
                # Choose the junction closest to the dangling endpoint so only the overshoot trims.
                if best_t is None or (
                    (end_idx == 1 and t_self > best_t)
                    or (end_idx == 0 and t_self < best_t)
                ):
                    best_t = t_self
                    best_pt = [round(p0[0] + t_self * dx), round(p0[1] + t_self * dy)]

            if best_pt is None:
                continue
            other_pt = seg[1 - end_idx]
            if math.hypot(best_pt[0] - other_pt[0], best_pt[1] - other_pt[1]) < 6.0:
                continue
            sub_contrast = _sample_face_contrast(
                [best_pt, end_pt],
                unmasked_gray,
                silhouette_mask,
                offset_x,
                offset_y,
                np,
            )
            if sub_contrast is not None and sub_contrast < 12.0:
                seg[end_idx] = best_pt

    return result


def _extend_segments_to_junctions(
    segments: list[list[list[int]]],
    points_px: list[list[int]],
    min_dimension: int,
    unmasked_blackhat=None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[list[list[int]]]:
    """Close small erosion/border gaps by snapping endpoints onto walls and T-junctions."""
    if not segments or len(points_px) < 3:
        return segments

    base_max_snap = min(10.0, max(7.0, float(min_dimension) * 0.045))
    ink_max_snap = min(24.0, max(15.0, float(min_dimension) * 0.10))
    contour_edges = [
        (points_px[idx], points_px[(idx + 1) % len(points_px)])
        for idx in range(len(points_px))
    ]
    result = [[list(seg[0]), list(seg[1])] for seg in segments]
    bh_shape = unmasked_blackhat.shape[:2] if unmasked_blackhat is not None else None

    for _pass in range(2):
        for seg_idx, segment in enumerate(result):
            for end_idx in (0, 1):
                px, py = segment[end_idx]
                qx, qy = segment[1 - end_idx]
                dx = px - qx
                dy = py - qy
                seg_len = math.hypot(dx, dy)
                if seg_len < 4.0:
                    continue
                ux = dx / seg_len
                uy = dy / seg_len
                nx, ny = -uy, ux

                best_t: float | None = None
                candidate_edges = [(edge[0], edge[1], 1.5) for edge in contour_edges]
                for other_idx, other in enumerate(result):
                    if other_idx != seg_idx:
                        candidate_edges.append((other[0], other[1], 3.5))

                for a, b, s_pad_px in candidate_edges:
                    vx = b[0] - a[0]
                    vy = b[1] - a[1]
                    v_len = math.hypot(vx, vy)
                    if v_len < 1e-6:
                        continue
                    denom = ux * vy - uy * vx
                    if abs(denom) / v_len < 0.35:
                        continue
                    ap_x = a[0] - px
                    ap_y = a[1] - py
                    t = (ap_x * vy - ap_y * vx) / denom
                    s = (ap_x * uy - ap_y * ux) / denom
                    s_tol = s_pad_px / v_len
                    if not (-s_tol <= s <= 1.0 + s_tol):
                        continue
                    if -1.5 <= t <= base_max_snap:
                        if best_t is None or abs(t) < abs(best_t):
                            best_t = t
                    elif base_max_snap < t <= ink_max_snap and bh_shape is not None:
                        bh_h, bh_w = bh_shape
                        steps = max(3, int(t))
                        ink_hits = 0
                        for step in range(1, steps + 1):
                            dist = t * step / (steps + 1)
                            rx = px + ux * dist - offset_x
                            ry = py + uy * dist - offset_y
                            if any(
                                0 <= round(rx + nx * lat) < bh_w
                                and 0 <= round(ry + ny * lat) < bh_h
                                and int(unmasked_blackhat[round(ry + ny * lat), round(rx + nx * lat)]) >= 16
                                for lat in (-1, 0, 1)
                            ):
                                ink_hits += 1
                        if ink_hits / steps >= 0.5:
                            if best_t is None or abs(t) < abs(best_t):
                                best_t = t

                if best_t is not None:
                    segment[end_idx] = [round(px + best_t * ux), round(py + best_t * uy)]

    return result


def _snap_segment(segment: list[list[float]], angle_tol_deg: float = 2.5) -> list[list[float]]:
    (x0, y0), (x1, y1) = segment
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length <= 0:
        return segment
    tan_tol = math.tan(math.radians(angle_tol_deg))
    if abs(dy) <= tan_tol * abs(dx):
        mean_y = (y0 + y1) * 0.5
        return [[float(x0), mean_y], [float(x1), mean_y]]
    if abs(dx) <= tan_tol * abs(dy):
        mean_x = (x0 + x1) * 0.5
        return [[mean_x, float(y0)], [mean_x, float(y1)]]
    return [[float(x0), float(y0)], [float(x1), float(y1)]]


def _merge_parallel_segments(
    segments: list[list[list[float]]],
    angle_tol_deg: float = 6.0,
    perp_tol_px: float = 5.5,
    gap_tol_px: float = 12.0,
) -> list[list[list[float]]]:
    if len(segments) <= 1:
        return segments

    def seg_len(seg):
        return math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])

    ordered = sorted(segments, key=seg_len, reverse=True)
    cos_tol = math.cos(math.radians(angle_tol_deg))
    merged: list[list[list[float]]] = []

    for candidate in ordered:
        c0, c1 = candidate
        c_dx, c_dy = c1[0] - c0[0], c1[1] - c0[1]
        c_len = math.hypot(c_dx, c_dy)
        if c_len < 1e-6:
            continue
        c_ux, c_uy = c_dx / c_len, c_dy / c_len

        absorbed = False
        for index, existing in enumerate(merged):
            e0, e1 = existing
            e_dx, e_dy = e1[0] - e0[0], e1[1] - e0[1]
            e_len = math.hypot(e_dx, e_dy)
            if e_len < 1e-6:
                continue
            e_ux, e_uy = e_dx / e_len, e_dy / e_len

            if abs(c_ux * e_ux + c_uy * e_uy) < cos_tol:
                continue

            # Perpendicular offset from candidate midpoint to existing line
            mid_cx = (c0[0] + c1[0]) * 0.5 - e0[0]
            mid_cy = (c0[1] + c1[1]) * 0.5 - e0[1]
            perp_dist = abs(mid_cx * (-e_uy) + mid_cy * e_ux)
            if perp_dist > perp_tol_px:
                continue

            # Project endpoints onto existing line axis
            t_e0, t_e1 = 0.0, e_len
            t_c0 = (c0[0] - e0[0]) * e_ux + (c0[1] - e0[1]) * e_uy
            t_c1 = (c1[0] - e0[0]) * e_ux + (c1[1] - e0[1]) * e_uy
            c_min, c_max = min(t_c0, t_c1), max(t_c0, t_c1)
            if c_max < t_e0 - gap_tol_px or c_min > t_e1 + gap_tol_px:
                continue

            # Weighted normal shift so parallel double lines merge onto their true centerline
            signed_perp = mid_cx * (-e_uy) + mid_cy * e_ux
            weight = c_len / (e_len + c_len)
            shift_x = (-e_uy) * signed_perp * weight
            shift_y = e_ux * signed_perp * weight

            new_min = min(t_e0, c_min)
            new_max = max(t_e1, c_max)
            merged[index] = _snap_segment([
                [e0[0] + e_ux * new_min + shift_x, e0[1] + e_uy * new_min + shift_y],
                [e0[0] + e_ux * new_max + shift_x, e0[1] + e_uy * new_max + shift_y],
            ])
            absorbed = True
            break

        if not absorbed:
            merged.append(candidate)

    return merged


def _is_boundary_parallel_ghost(
    segment: list[list[float]],
    contour_edges: list[tuple[list[int], list[int]]],
) -> bool:
    (s0x, s0y), (s1x, s1y) = segment
    s_dx, s_dy = s1x - s0x, s1y - s0y
    s_len = math.hypot(s_dx, s_dy)
    if s_len < 1e-6:
        return True
    s_ux, s_uy = s_dx / s_len, s_dy / s_len
    mid_x, mid_y = (s0x + s1x) * 0.5, (s0y + s1y) * 0.5
    cos_tol = math.cos(math.radians(8.0))

    for p0, p1 in contour_edges:
        e_dx, e_dy = p1[0] - p0[0], p1[1] - p0[1]
        e_len = math.hypot(e_dx, e_dy)
        if e_len < 6.0:
            continue
        e_ux, e_uy = e_dx / e_len, e_dy / e_len
        if abs(s_ux * e_ux + s_uy * e_uy) < cos_tol:
            continue
        rel_x, rel_y = mid_x - p0[0], mid_y - p0[1]
        perp = abs(rel_x * (-e_uy) + rel_y * e_ux)
        if perp > 7.5:
            continue
        t0 = (s0x - p0[0]) * e_ux + (s0y - p0[1]) * e_uy
        t1 = (s1x - p0[0]) * e_ux + (s1y - p0[1]) * e_uy
        overlap = min(max(t0, t1), e_len + 4.0) - max(min(t0, t1), -4.0)
        if overlap >= min(s_len * 0.5, 10.0):
            return True
    return False


def _is_circle_annotation_line(
    segment: list[list[float]],
    circles_px: list[dict[str, Any]],
) -> bool:
    (x0, y0), (x1, y1) = segment
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        return True
    ux, uy = dx / seg_len, dy / seg_len

    for circle in circles_px:
        cx, cy = circle["center_px"]
        radius = circle["radius_px"]
        if _point_segment_distance((cx, cy), segment) <= max(4.0, radius * 0.25):
            return True

        # Extension line or leader pointing straight through the circle center
        line_dist = abs((cx - x0) * (-uy) + (cy - y0) * ux)
        d0 = math.hypot(x0 - cx, y0 - cy)
        d1 = math.hypot(x1 - cx, y1 - cy)
        min_end_dist = min(d0, d1)
        if line_dist <= max(4.5, radius * 0.25) and min_end_dist <= max(radius * 2.0, radius + 18.0):
            return True

        # Rim chord / leader segment ending on or inside the circle collar
        if max(d0, d1) <= radius * 1.45 and _point_segment_distance((cx, cy), segment) <= radius * 1.25:
            return True

    return False


def _suppress_arrowhead_clusters(
    segments: list[list[list[int]]],
    min_dimension: int,
) -> list[list[list[int]]]:
    """Suppress short arrowhead barbs and any diagonal leader stem attached to them."""
    if len(segments) < 2:
        return segments
    barb_max_len = max(16.0, float(min_dimension) * 0.055)
    drop_indices: set[int] = set()

    for idx, seg_a in enumerate(segments):
        len_a = math.hypot(seg_a[1][0] - seg_a[0][0], seg_a[1][1] - seg_a[0][1])
        if len_a > barb_max_len:
            continue
        for jdx, seg_b in enumerate(segments):
            if idx == jdx:
                continue
            len_b = math.hypot(seg_b[1][0] - seg_b[0][0], seg_b[1][1] - seg_b[0][1])
            if len_b < len_a * 1.4:
                continue
            shared = min(
                math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                for pa in seg_a
                for pb in seg_b
            )
            if shared > 5.0:
                continue
            ux_a = (seg_a[1][0] - seg_a[0][0]) / max(len_a, 1e-6)
            uy_a = (seg_a[1][1] - seg_a[0][1]) / max(len_a, 1e-6)
            ux_b = (seg_b[1][0] - seg_b[0][0]) / max(len_b, 1e-6)
            uy_b = (seg_b[1][1] - seg_b[0][1]) / max(len_b, 1e-6)
            dot = abs(ux_a * ux_b + uy_a * uy_b)
            angle = math.degrees(math.acos(min(1.0, max(0.0, dot))))
            if 10.0 <= angle <= 42.0:
                drop_indices.add(idx)
                # Drop angled leader stem if it is non-orthogonal
                axis_angle = abs(math.degrees(math.atan2(uy_b, ux_b))) % 180.0
                if min(axis_angle, abs(axis_angle - 90.0), abs(axis_angle - 180.0)) > 10.0:
                    drop_indices.add(jdx)

    return [seg for idx, seg in enumerate(segments) if idx not in drop_indices]


def _detect_internal_circles(
    unmasked_gray,
    gray,
    binary,
    contours,
    hierarchy,
    primary_contour_index,
    trace_method,
    silhouette_mask,
    interior_mask,
    internal_edges,
    raw_ocr_boxes,
    offset_x,
    offset_y,
    cv2,
    np,
):
    min_dimension = min(gray.shape[:2])
    min_radius = max(3, int(min_dimension * 0.025))
    max_radius = max(min_radius + 1, int(min_dimension * 0.42))

    # (priority_score, min_edge_support, cx, cy, radius, requires_contrast, is_hough)
    raw_candidates: list[tuple[float, float, float, float, float, bool, bool]] = []

    if trace_method == "shaded_surface":
        bright = np.where(
            (unmasked_gray > 200) & (interior_mask > 0),
            255,
            0,
        ).astype(np.uint8)
        bright_closed = cv2.morphologyEx(
            bright,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        bright_contours, _ = cv2.findContours(
            bright_closed,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in bright_contours:
            hull = cv2.convexHull(contour)
            area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(hull, True))
            if perim <= 0 or area < np.pi * (min_radius ** 2) * 0.65:
                continue
            if area > np.pi * (max_radius ** 2) * 1.35:
                continue
            circularity = 4.0 * np.pi * area / (perim * perim)
            if circularity <= 0.80:
                continue
            if len(hull) >= 5:
                try:
                    _, (axis_a, axis_b), _ = cv2.fitEllipse(hull)
                    if max(axis_a, axis_b) <= 0 or min(axis_a, axis_b) / max(axis_a, axis_b) < 0.84:
                        continue
                except cv2.error:
                    pass
            (cx, cy), radius = cv2.minEnclosingCircle(hull)
            if min_radius <= radius <= max_radius:
                raw_candidates.append((1.0 + circularity, 0.42, float(cx), float(cy), float(radius), True, False))

    if hierarchy is not None:
        tree = hierarchy[0]
        for idx, contour in enumerate(contours):
            if idx == primary_contour_index or tree[idx][3] != primary_contour_index:
                continue
            hull = cv2.convexHull(contour)
            area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(hull, True))
            if perim <= 0 or area < np.pi * (min_radius ** 2) * 0.65:
                continue
            if area > np.pi * (max_radius ** 2) * 1.35:
                continue
            circularity = 4.0 * np.pi * area / (perim * perim)
            if circularity <= 0.80:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(hull)
            if min_radius <= radius <= max_radius:
                raw_candidates.append((0.95 + circularity * 0.1, 0.45, float(cx), float(cy), float(radius), trace_method == "shaded_surface", False))

    blurred_for_hough = cv2.GaussianBlur(gray, (5, 5), 1.0)
    detections = cv2.HoughCircles(
        blurred_for_hough,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, int(min_dimension * 0.08)),
        param1=110,
        param2=max(24, min(30, int(min_dimension * 0.15))),
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if detections is not None:
        for center_x, center_y, radius in np.asarray(detections).reshape(-1, 3):
            raw_candidates.append((0.75, 0.68, float(center_x), float(center_y), float(radius), False, True))

    if not raw_candidates:
        return []

    local_bg = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
    )
    blackhat = cv2.subtract(local_bg, gray)
    circle_stroke_mask = np.where(
        (blackhat >= 24) & (interior_mask > 0),
        255,
        0,
    ).astype(np.uint8)
    stroke_ring_mask = cv2.dilate(
        circle_stroke_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    edge_mask_contour = cv2.dilate(
        internal_edges,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    edge_mask_hough = cv2.dilate(
        internal_edges,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    circles: list[dict[str, Any]] = []
    raw_candidates.sort(key=lambda item: (item[6], -item[0], -item[4]))

    for _score, min_support, center_x, center_y, radius, check_contrast, is_hough in raw_candidates:
        if radius < min_radius or radius > max_radius:
            continue

        sample_x = np.rint(center_x + radius * np.cos(angles)).astype(int)
        sample_y = np.rint(center_y + radius * np.sin(angles)).astype(int)
        if (
            np.any(sample_x < 0)
            or np.any(sample_y < 0)
            or np.any(sample_x >= gray.shape[1])
            or np.any(sample_y >= gray.shape[0])
            or np.any(silhouette_mask[sample_y, sample_x] == 0)
        ):
            continue

        active_edge_mask = edge_mask_hough if is_hough else edge_mask_contour
        edge_support = np.count_nonzero(active_edge_mask[sample_y, sample_x]) / len(angles)
        if edge_support < min_support:
            continue

        if is_hough:
            stroke_hits = stroke_ring_mask[sample_y, sample_x] > 0
            stroke_support = int(np.count_nonzero(stroke_hits)) / len(angles)
            if stroke_support < 0.62:
                continue
            octants_covered = int(np.sum(np.sum(stroke_hits.reshape(8, 6), axis=1) >= 2))
            if octants_covered < 6:
                continue

        if check_contrast:
            in_x = np.clip(np.rint(center_x + radius * 0.5 * np.cos(angles)).astype(int), 0, gray.shape[1] - 1)
            in_y = np.clip(np.rint(center_y + radius * 0.5 * np.sin(angles)).astype(int), 0, gray.shape[0] - 1)
            out_x = np.clip(np.rint(center_x + radius * 1.3 * np.cos(angles)).astype(int), 0, gray.shape[1] - 1)
            out_y = np.clip(np.rint(center_y + radius * 1.3 * np.sin(angles)).astype(int), 0, gray.shape[0] - 1)
            inside_ring = silhouette_mask[out_y, out_x] > 0
            if int(np.count_nonzero(inside_ring)) < 6:
                out_x = np.clip(np.rint(center_x + (radius + 4.0) * np.cos(angles)).astype(int), 0, gray.shape[1] - 1)
                out_y = np.clip(np.rint(center_y + (radius + 4.0) * np.sin(angles)).astype(int), 0, gray.shape[0] - 1)
                inside_ring = silhouette_mask[out_y, out_x] > 0
            ring_vals = unmasked_gray[out_y[inside_ring], out_x[inside_ring]] if np.any(inside_ring) else unmasked_gray[out_y, out_x]
            if float(np.percentile(unmasked_gray[in_y, in_x], 75)) - float(np.median(ring_vals)) < 35.0:
                continue

        global_center = [
            round(center_x + offset_x, 2),
            round(center_y + offset_y, 2),
        ]
        global_radius = round(radius, 2)
        circle_left = global_center[0] - global_radius
        circle_right = global_center[0] + global_radius
        circle_top = global_center[1] - global_radius
        circle_bottom = global_center[1] + global_radius
        touches_dimension_text = any(
            circle_right >= box_left
            and circle_left <= box_right
            and circle_bottom >= box_top
            and circle_top <= box_bottom
            for box_left, box_top, box_right, box_bottom in raw_ocr_boxes
        )
        if touches_dimension_text:
            continue

        duplicate_or_circle_fragment = False
        for existing in circles:
            center_distance = math.hypot(
                global_center[0] - existing["center_px"][0],
                global_center[1] - existing["center_px"][1],
            )
            existing_radius = existing["radius_px"]
            is_concentric_ring = (
                center_distance <= max(6.0, min(global_radius, existing_radius) * 0.25)
                and abs(global_radius - existing_radius) >= max(4.0, min(global_radius, existing_radius) * 0.25)
            )
            if center_distance < global_radius + existing_radius - 3.0 and not is_concentric_ring:
                duplicate_or_circle_fragment = True
                break
        if duplicate_or_circle_fragment:
            continue
        circles.append({"center_px": global_center, "radius_px": global_radius})

    return circles


def _point_line_distance(point, start, end) -> float:
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        return math.hypot(point[0] - x0, point[1] - y0)
    return abs((point[0] - x0) * (-dy) + (point[1] - y0) * dx) / length


def _point_segment_distance(point, segment):
    (x0, y0), (x1, y1) = segment
    dx = x1 - x0
    dy = y1 - y0
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return float("inf")
    projection = max(
        0.0,
        min(1.0, ((point[0] - x0) * dx + (point[1] - y0) * dy) / length_squared),
    )
    nearest_x = x0 + projection * dx
    nearest_y = y0 + projection * dy
    delta_x = point[0] - nearest_x
    delta_y = point[1] - nearest_y
    return (delta_x * delta_x + delta_y * delta_y) ** 0.5


def _render_sketch_sheet(views, source_shape, cv2, np):
    source_height, source_width = source_shape
    if not views:
        return np.full((1, 1, 3), 255, dtype=np.uint8), [0, 0]

    boxes = [view["bbox_px"] for view in views]
    xs_min = [float(box["x"]) for box in boxes]
    ys_min = [float(box["y"]) for box in boxes]
    xs_max = [float(box["x"]) + float(box["width"]) for box in boxes]
    ys_max = [float(box["y"]) + float(box["height"]) for box in boxes]
    for view in views:
        for pt in view.get("points_px", []):
            xs_min.append(float(pt[0]))
            xs_max.append(float(pt[0]))
            ys_min.append(float(pt[1]))
            ys_max.append(float(pt[1]))
        for seg in view.get("segments_px", []):
            for pt in seg:
                xs_min.append(float(pt[0]))
                xs_max.append(float(pt[0]))
                ys_min.append(float(pt[1]))
                ys_max.append(float(pt[1]))
        for circle in view.get("circles_px", []):
            cx, cy = circle["center_px"]
            r = float(circle["radius_px"])
            xs_min.append(cx - r)
            xs_max.append(cx + r)
            ys_min.append(cy - r)
            ys_max.append(cy + r)

    left = max(0, int(min(xs_min)))
    top = max(0, int(min(ys_min)))
    right = min(source_width, int(max(xs_max) + 0.999))
    bottom = min(source_height, int(max(ys_max) + 0.999))
    margin = 16
    sheet_origin = [left - margin, top - margin]
    canvas = np.full(
        (bottom - top + margin * 2, right - left + margin * 2, 3),
        255,
        dtype=np.uint8,
    )

    for view in views:
        shift = np.asarray(sheet_origin, dtype=np.int32)
        points = np.asarray(view["points_px"], dtype=np.int32)
        if points.size:
            points -= shift
            cv2.polylines(
                canvas,
                [points.reshape(-1, 1, 2)],
                True,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
        for segment in view["segments_px"]:
            mapped = np.asarray(segment, dtype=np.int32) - shift
            cv2.line(
                canvas,
                tuple(mapped[0]),
                tuple(mapped[1]),
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
        for circle in view["circles_px"]:
            center = np.rint(circle["center_px"]).astype(np.int32) - shift
            cv2.circle(
                canvas,
                tuple(center),
                max(1, round(circle["radius_px"])),
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

    return canvas, sheet_origin