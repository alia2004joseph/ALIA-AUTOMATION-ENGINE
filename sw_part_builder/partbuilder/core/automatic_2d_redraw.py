"""Automatically trace model-detected orthographic views for visual review."""
from __future__ import annotations

from typing import Any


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
    regions = non_isometric_view_regions(
        predictions,
        isometric_regions=heuristic_view_regions,
    )
    views = []
    dimension_boxes = []
    for word in ocr_words or []:
        if not any(character.isdigit() for character in str(word.get("text", ""))):
            continue
        box = word.get("bbox_px") or {}
        if all(key in box for key in ("x0", "top", "x1", "bottom")):
            dimension_boxes.append((
                max(0, int(box["x0"]) - 18),
                max(0, int(box["top"]) - 18),
                min(width, int(box["x1"]) + 18),
                min(height, int(box["bottom"]) + 18),
            ))

    for region in regions:
        box = region["bbox_px"]
        left = max(0, int(box["x"]))
        top = max(0, int(box["y"]))
        right = min(width, int(box["x"] + box["width"] + 0.999))
        bottom = min(height, int(box["y"] + box["height"] + 0.999))
        if right - left < 8 or bottom - top < 8:
            continue

        crop = source_rgb[top:bottom, left:right]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        for box_left, box_top, box_right, box_bottom in dimension_boxes:
            local_left = max(0, box_left - left - 2)
            local_top = max(0, box_top - top - 2)
            local_right = min(crop.shape[1], box_right - left + 2)
            local_bottom = min(crop.shape[0], box_bottom - top + 2)
            if local_right > local_left and local_bottom > local_top:
                gray[local_top:local_bottom, local_left:local_right] = 255

        shaded_surface = cv2.inRange(gray, 32, 220)
        shaded_ratio = cv2.countNonZero(shaded_surface) / shaded_surface.size
        if shaded_ratio >= 0.05:
            binary = shaded_surface
            trace_method = "shaded_surface"
        else:
            binary = cv2.threshold(
                gray,
                0,
                255,
                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
            )[1]
            trace_method = "otsu"
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        contours, _hierarchy = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour))
        if contour_area < max(20.0, crop.shape[0] * crop.shape[1] * 0.002):
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        approximation = cv2.approxPolyDP(contour, perimeter * 0.004, True)
        if len(approximation) < 3 or len(approximation) > 256:
            continue

        silhouette_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(silhouette_mask, [contour], -1, 255, thickness=cv2.FILLED)
        interior_mask = cv2.erode(
            silhouette_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        edges = cv2.Canny(gray, 50, 150)
        internal_edges = cv2.bitwise_and(edges, interior_mask)
        min_dimension = min(crop.shape[:2])
        line_segments = cv2.HoughLinesP(
            internal_edges,
            1,
            np.pi / 180.0,
            threshold=max(10, int(min_dimension * 0.04)),
            minLineLength=max(8, int(min_dimension * 0.06)),
            maxLineGap=max(3, int(min_dimension * 0.02)),
        )
        segments_px = []
        if line_segments is not None:
            for segment in np.asarray(line_segments).reshape(-1, 4):
                x0, y0, x1, y1 = map(int, segment)
                midpoint_x = min(max((x0 + x1) // 2, 0), crop.shape[1] - 1)
                midpoint_y = min(max((y0 + y1) // 2, 0), crop.shape[0] - 1)
                if interior_mask[midpoint_y, midpoint_x] == 0:
                    continue
                global_segment = [
                    [x0 + left, y0 + top],
                    [x1 + left, y1 + top],
                ]
                segment_left = min(global_segment[0][0], global_segment[1][0])
                segment_right = max(global_segment[0][0], global_segment[1][0])
                segment_top = min(global_segment[0][1], global_segment[1][1])
                segment_bottom = max(global_segment[0][1], global_segment[1][1])
                touches_dimension_text = any(
                    segment_right >= box_left - 12
                    and segment_left <= box_right + 12
                    and segment_bottom >= box_top - 12
                    and segment_top <= box_bottom + 12
                    for box_left, box_top, box_right, box_bottom in dimension_boxes
                )
                if touches_dimension_text:
                    continue
                if global_segment[0] == global_segment[1]:
                    continue
                segments_px.append(global_segment)

        circles_px = _detect_internal_circles(
            gray,
            silhouette_mask,
            internal_edges,
            dimension_boxes,
            left,
            top,
            cv2,
            np,
        )
        segments_px = [
            segment
            for segment in segments_px
            if not any(
                _point_segment_distance(circle["center_px"], segment) <= max(
                    2.0,
                    circle["radius_px"] * 0.08,
                )
                for circle in circles_px
            )
        ]

        global_contour = approximation.copy()
        global_contour[:, 0, 0] += left
        global_contour[:, 0, 1] += top
        local_points = approximation.reshape(-1, 2)
        points_px = [
            [int(point[0]) + left, int(point[1]) + top]
            for point in local_points
        ]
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


def _detect_internal_circles(
    gray,
    silhouette_mask,
    internal_edges,
    dimension_boxes,
    offset_x,
    offset_y,
    cv2,
    np,
):
    min_dimension = min(gray.shape[:2])
    min_radius = max(3, int(min_dimension * 0.025))
    max_radius = max(min_radius + 1, int(min_dimension * 0.22))
    detections = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, int(min_dimension * 0.08)),
        param1=120,
        param2=22,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if detections is None:
        return []

    edge_mask = cv2.dilate(
        internal_edges,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    circles = []
    raw_candidates = sorted(
        np.asarray(detections).reshape(-1, 3),
        key=lambda candidate: -float(candidate[2]),
    )
    for center_x, center_y, radius in raw_candidates:
        center_x = float(center_x)
        center_y = float(center_y)
        radius = float(radius)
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

        edge_support = np.count_nonzero(edge_mask[sample_y, sample_x]) / len(angles)
        if edge_support < 0.75:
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
            for box_left, box_top, box_right, box_bottom in dimension_boxes
        )
        if touches_dimension_text:
            continue

        duplicate_or_circle_fragment = False
        for existing in circles:
            center_distance = np.hypot(
                global_center[0] - existing["center_px"][0],
                global_center[1] - existing["center_px"][1],
            )
            existing_radius = existing["radius_px"]
            if center_distance < min(global_radius, existing_radius) * 0.5:
                duplicate_or_circle_fragment = True
                break
            if (
                global_radius <= existing_radius * 0.65
                and existing_radius * 0.2 < center_distance < existing_radius * 0.75
            ):
                duplicate_or_circle_fragment = True
                break
        if duplicate_or_circle_fragment:
            continue
        circles.append({"center_px": global_center, "radius_px": global_radius})

    return circles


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
    left = max(0, int(min(box["x"] for box in boxes)))
    top = max(0, int(min(box["y"] for box in boxes)))
    right = min(
        source_width,
        int(max(box["x"] + box["width"] for box in boxes) + 0.999),
    )
    bottom = min(
        source_height,
        int(max(box["y"] + box["height"] for box in boxes) + 0.999),
    )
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