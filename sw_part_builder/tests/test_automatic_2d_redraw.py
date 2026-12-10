import pytest


def test_automatic_redraw_traces_2d_views_and_omits_isometric():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((240, 340, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (35, 125), (125, 195), (70, 70, 70), thickness=-1)
    cv2.line(image, (80, 140), (80, 180), (0, 0, 0), thickness=2)
    cv2.line(image, (25, 210), (135, 210), (0, 0, 0), thickness=2)
    cv2.rectangle(image, (190, 25), (290, 115), (90, 90, 90), thickness=-1)
    predictions = [
        {"class": "orthographic", "score": 0.98, "box_xyxy": [25, 115, 135, 225]},
        {"class": "orthographic", "score": 0.91, "box_xyxy": [45, 135, 100, 180]},
        {"class": "isometric", "score": 0.99, "box_xyxy": [180, 15, 300, 125]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["status"] == "ok"
    assert result["coordinate_system"] == {
        "unit": "pixels",
        "origin": "source image top-left",
    }
    assert result["view_count"] == 1
    assert len(result["views"][0]["points_px"]) == 4
    assert result["views"][0]["trace_method"] == "shaded_surface"
    segments = result["views"][0]["segments_px"]
    assert any(
        abs((segment[0][0] + segment[1][0]) / 2 - 80) <= 3
        and min(segment[0][1], segment[1][1]) >= 138
        and max(segment[0][1], segment[1][1]) <= 182
        for segment in segments
    )
    assert all(
        not (
            min(segment[0][1], segment[1][1]) <= 212
            and max(segment[0][1], segment[1][1]) >= 208
        )
        for segment in segments
    )
    assert min(point[0] for point in result["views"][0]["points_px"]) >= 35
    assert max(point[0] for point in result["views"][0]["points_px"]) <= 125


def test_automatic_redraw_falls_back_to_otsu_for_unfilled_line_drawing():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((180, 220, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (35, 40), (155, 140), (0, 0, 0), thickness=3)
    predictions = [
        {"class": "orthographic", "score": 0.97, "box_xyxy": [25, 30, 165, 150]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 1
    assert result["views"][0]["trace_method"] == "otsu"
    points = result["views"][0]["points_px"]
    assert 4 <= len(points) <= 8
    assert min(point[0] for point in points) == pytest.approx(33, abs=2)
    assert max(point[0] for point in points) == pytest.approx(157, abs=2)


def test_automatic_redraw_masks_dimension_line_around_numeric_ocr_word():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((220, 260, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (220, 180), (70, 70, 70), thickness=-1)
    cv2.line(image, (80, 60), (80, 155), (0, 0, 0), thickness=2)
    cv2.line(image, (125, 110), (205, 110), (0, 0, 0), thickness=2)
    predictions = [
        {"class": "orthographic", "score": 0.97, "box_xyxy": [30, 30, 230, 190]},
    ]
    ocr_words = [{
        "text": "8.00",
        "bbox_px": {"x0": 148, "top": 100, "x1": 164, "bottom": 118},
    }]

    result = redraw_model_views(image, predictions, ocr_words=ocr_words)

    segments = result["views"][0]["segments_px"]
    assert any(
        abs((segment[0][0] + segment[1][0]) / 2 - 80) <= 3
        and min(segment[0][1], segment[1][1]) <= 70
        and max(segment[0][1], segment[1][1]) >= 145
        for segment in segments
    )
    assert not any(
        abs((segment[0][1] + segment[1][1]) / 2 - 110) <= 3
        and max(segment[0][0], segment[1][0]) - min(segment[0][0], segment[1][0]) >= 20
        for segment in segments
    )


def test_redraw_detects_circles_and_preserves_relative_view_positions():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((240, 380, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 60), (130, 180), (70, 70, 70), thickness=-1)
    cv2.circle(image, (80, 120), 22, (0, 0, 0), thickness=2)
    cv2.line(image, (50, 120), (110, 120), (0, 0, 0), thickness=2)
    cv2.line(image, (80, 90), (80, 150), (0, 0, 0), thickness=2)
    cv2.rectangle(image, (240, 30), (340, 150), (70, 70, 70), thickness=-1)
    cv2.circle(image, (290, 90), 18, (0, 0, 0), thickness=2)
    predictions = [
        {"class": "orthographic", "score": 0.98, "box_xyxy": [20, 50, 140, 190]},
        {"class": "orthographic", "score": 0.97, "box_xyxy": [230, 20, 350, 160]},
        {"class": "isometric", "score": 0.99, "box_xyxy": [150, 180, 220, 235]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 2
    assert [len(view["circles_px"]) for view in result["views"]] == [1, 1]
    assert result["views"][0]["circles_px"][0]["center_px"] == pytest.approx(
        [290, 90], abs=3
    )
    assert result["views"][1]["circles_px"][0]["center_px"] == pytest.approx(
        [80, 120], abs=3
    )
    first_circle = result["views"][1]["circles_px"][0]
    for segment in result["views"][1]["segments_px"]:
        (x0, y0), (x1, y1) = segment
        dx = x1 - x0
        dy = y1 - y0
        length_squared = dx * dx + dy * dy
        projection = max(
            0.0,
            min(
                1.0,
                (
                    (first_circle["center_px"][0] - x0) * dx
                    + (first_circle["center_px"][1] - y0) * dy
                )
                / length_squared,
            ),
        )
        closest = (x0 + projection * dx, y0 + projection * dy)
        distance = (
            (first_circle["center_px"][0] - closest[0]) ** 2
            + (first_circle["center_px"][1] - closest[1]) ** 2
        ) ** 0.5
        assert distance > max(2.0, first_circle["radius_px"] * 0.08)
    assert (
        result["views"][0]["bbox_px"]["x"]
        - result["views"][1]["bbox_px"]["x"]
        == 210
    )

    sheet = result["sketch_sheet_rgb"]
    dark_columns = np.flatnonzero(np.any(np.any(sheet < 100, axis=2), axis=0))
    left_group = dark_columns[dark_columns < 180]
    right_group = dark_columns[dark_columns > 180]
    assert left_group.size and right_group.size
    assert right_group.min() - left_group.min() == 210


def test_redraw_recovers_bright_hole_with_crosshair_and_leader_and_deduplicates_thick_edges():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((320, 320, 3), 255, dtype=np.uint8)
    # Shaded body with thick outer outline and internal step line
    cv2.rectangle(image, (40, 40), (280, 260), (90, 90, 90), thickness=-1)
    cv2.rectangle(image, (40, 40), (280, 260), (0, 0, 0), thickness=3)
    # Small origin-triad protrusion on top-left corner
    cv2.rectangle(image, (34, 34), (44, 44), (90, 90, 90), thickness=-1)
    # Thick internal horizontal edge that previously produced double Canny lines
    cv2.line(image, (40, 140), (280, 140), (0, 0, 0), thickness=3)
    # Bright circular hole with + crosshair, extension lines, and diagonal leader arrow
    cv2.circle(image, (210, 200), 24, (255, 255, 255), thickness=-1)
    cv2.circle(image, (210, 200), 24, (0, 0, 0), thickness=2)
    cv2.line(image, (176, 200), (280, 200), (0, 0, 0), thickness=1)
    cv2.line(image, (210, 166), (210, 260), (0, 0, 0), thickness=1)
    cv2.line(image, (150, 255), (193, 217), (0, 0, 0), thickness=1)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [20, 20, 300, 280]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 1
    view = result["views"][0]
    assert len(view["circles_px"]) == 1
    assert view["circles_px"][0]["center_px"] == pytest.approx([210, 200], abs=3)
    assert view["circles_px"][0]["radius_px"] == pytest.approx(24, abs=3)

    # Thick internal edge at y=140 must be deduplicated to a single line segment
    horizontal_step_lines = [
        seg for seg in view["segments_px"]
        if abs((seg[0][1] + seg[1][1]) / 2 - 140) <= 4
        and abs(seg[1][0] - seg[0][0]) >= 100
    ]
    assert len(horizontal_step_lines) == 1

    # Crosshair, hole extension lines, and diagonal leader must be suppressed
    assert len(view["segments_px"]) == 1

    # Origin triad ear at (34, 34) should collapse to an exact sharp 4-corner rectangle
    assert len(view["points_px"]) == 4
    assert min(pt[0] for pt in view["points_px"]) >= 38
    assert min(pt[1] for pt in view["points_px"]) >= 38


def test_redraw_snaps_tilted_edges_closes_junctions_and_ignores_external_ocr():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((260, 320, 3), 255, dtype=np.uint8)
    # Shaded body with a 3 px slant along top & bottom and thick internal T-junction strokes
    pts = np.array([[40, 70], [260, 73], [260, 210], [40, 207]], dtype=np.int32)
    cv2.fillPoly(image, [pts], (90, 90, 90))
    cv2.polylines(image, [pts], True, (0, 0, 0), thickness=3)
    cv2.line(image, (40, 150), (260, 150), (0, 0, 0), thickness=3)
    cv2.line(image, (150, 72), (150, 150), (0, 0, 0), thickness=3)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [25, 35, 280, 230]},
    ]
    # External dimension number hovering 14 px above the top edge must not carve a notch
    ocr_words = [{
        "text": "12",
        "bbox_px": {"x0": 142, "top": 42, "x1": 162, "bottom": 57},
    }]

    result = redraw_model_views(image, predictions, ocr_words=ocr_words)

    assert result["view_count"] == 1
    view = result["views"][0]
    assert len(view["points_px"]) == 4
    ys = sorted(pt[1] for pt in view["points_px"])
    assert ys[0] == ys[1]
    assert ys[2] == ys[3]

    # Horizontal internal line must bridge cleanly across the T-junction and touch x=40..260
    horiz = [
        seg for seg in view["segments_px"]
        if abs(seg[0][1] - seg[1][1]) <= 2 and abs(seg[0][1] - 150) <= 4
    ]
    assert len(horiz) == 1
    assert min(horiz[0][0][0], horiz[0][1][0]) <= 42
    assert max(horiz[0][0][0], horiz[0][1][0]) >= 258

    # Vertical internal line must extend cleanly to the top wall and T-junction
    vert = [
        seg for seg in view["segments_px"]
        if abs(seg[0][0] - seg[1][0]) <= 2 and abs(seg[0][0] - 150) <= 4
    ]
    assert len(vert) == 1
    assert min(vert[0][0][1], vert[0][1][1]) <= ys[0] + 2
    assert max(vert[0][0][1], vert[0][1][1]) >= 148