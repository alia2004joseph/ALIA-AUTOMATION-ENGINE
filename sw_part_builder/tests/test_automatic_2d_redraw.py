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


def test_redraw_rejects_mottled_texture_false_circles_and_preserves_seamed_post():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((340, 360, 3), 255, dtype=np.uint8)
    # Top view: tapered mottled metallic arm with two bright circular holes
    arm_pts = np.array([[65, 45], [275, 65], [275, 115], [65, 135]], dtype=np.int32)
    cv2.fillPoly(image, [arm_pts], (125, 125, 125))
    cv2.circle(image, (75, 90), 46, (125, 125, 125), thickness=-1)
    cv2.circle(image, (275, 90), 25, (125, 125, 125), thickness=-1)

    # Apply deterministic mottled metallic texture across the top view
    yy, xx = np.ogrid[:340, :360]
    mottle = (32 * np.sin(xx * 0.35) * np.cos(yy * 0.32) + 18 * np.sin((xx + yy) * 0.65)).astype(np.int16)
    arm_mask = np.all(image < 240, axis=2)
    textured = np.clip(image.astype(np.int16) + mottle[..., None], 35, 220).astype(np.uint8)
    image[arm_mask] = textured[arm_mask]

    cv2.circle(image, (75, 90), 20, (255, 255, 255), thickness=-1)
    cv2.circle(image, (75, 90), 20, (0, 0, 0), thickness=2)
    cv2.circle(image, (275, 90), 10, (255, 255, 255), thickness=-1)
    cv2.circle(image, (275, 90), 10, (0, 0, 0), thickness=2)

    # Bottom view: horizontal bar with a vertical cylindrical drop separated by a dark seam
    cv2.rectangle(image, (50, 200), (295, 235), (105, 105, 105), thickness=-1)
    cv2.rectangle(image, (255, 235), (295, 315), (95, 95, 95), thickness=-1)
    cv2.line(image, (255, 235), (295, 235), (0, 0, 0), thickness=3)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [20, 30, 320, 150]},
        {"class": "orthographic", "score": 0.98, "box_xyxy": [35, 185, 315, 330]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 2
    top_view, bottom_view = result["views"]
    assert len(top_view["circles_px"]) == 2
    radii = sorted(round(c["radius_px"]) for c in top_view["circles_px"])
    assert radii[0] == pytest.approx(10, abs=3)
    assert radii[1] == pytest.approx(20, abs=3)
    assert top_view["segments_px"] == []
    assert len(top_view["points_px"]) >= 10
    assert max(pt[1] for pt in bottom_view["points_px"]) >= 310


def test_redraw_suppresses_extension_lines_and_dangling_arc_ticks():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((280, 320, 3), 255, dtype=np.uint8)
    # Shaded stepped body with two distinct shading regions
    cv2.rectangle(image, (50, 40), (260, 220), (115, 115, 115), thickness=-1)
    cv2.rectangle(image, (50, 120), (160, 175), (75, 75, 75), thickness=-1)
    cv2.rectangle(image, (50, 40), (260, 220), (0, 0, 0), thickness=2)
    # Real step lines (thick + separating faces)
    cv2.line(image, (50, 120), (160, 120), (0, 0, 0), thickness=2)
    cv2.line(image, (50, 175), (160, 175), (0, 0, 0), thickness=2)
    cv2.line(image, (160, 120), (160, 175), (0, 0, 0), thickness=2)
    # Thin 1px extension line continuing outside bottom wall & overshooting above y=120
    cv2.line(image, (160, 75), (160, 120), (0, 0, 0), thickness=1)
    cv2.line(image, (160, 220), (160, 255), (0, 0, 0), thickness=1)
    # Thin 1px diagonal extension line crossing uniform face and continuing into whitespace
    cv2.line(image, (190, 95), (295, 150), (0, 0, 0), thickness=1)
    # Short dangling 1px tick inside uniform face
    cv2.line(image, (215, 220), (205, 196), (0, 0, 0), thickness=1)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [30, 25, 305, 265]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 1
    segments = result["views"][0]["segments_px"]
    # Real horizontal step lines must remain
    assert any(
        abs((seg[0][1] + seg[1][1]) / 2 - 120) <= 3
        and max(seg[0][0], seg[1][0]) >= 155
        for seg in segments
    )
    # Vertical step segment at x=160 must NOT overshoot up to y=75
    vert_steps = [
        seg for seg in segments
        if abs((seg[0][0] + seg[1][0]) / 2 - 160) <= 3
        and abs(seg[1][1] - seg[0][1]) >= 25
    ]
    assert len(vert_steps) == 1
    assert min(vert_steps[0][0][1], vert_steps[0][1][1]) >= 115
    # Diagonal extension line and dangling tick must be suppressed
    assert not any(
        abs(seg[0][1] - seg[1][1]) >= 10 and abs(seg[0][0] - seg[1][0]) >= 8
        for seg in segments
    )


def test_redraw_expands_clipped_post_recovers_large_hole_and_blocks_arrow_spike():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((340, 320, 3), 255, dtype=np.uint8)
    # Top view: tight crop around circular boss with large hole (radius ~ 0.28 * min_dim)
    cv2.circle(image, (85, 75), 50, (115, 115, 115), thickness=-1)
    arm = np.array([[85, 25], [250, 48], [250, 102], [85, 125]], dtype=np.int32)
    cv2.fillPoly(image, [arm], (115, 115, 115))
    cv2.circle(image, (250, 75), 27, (115, 115, 115), thickness=-1)
    cv2.circle(image, (85, 75), 31, (255, 255, 255), thickness=-1)
    cv2.circle(image, (85, 75), 31, (0, 0, 0), thickness=2)
    cv2.line(image, (30, 75), (140, 75), (0, 0, 0), thickness=1)
    cv2.line(image, (85, 20), (85, 130), (0, 0, 0), thickness=1)

    # Bottom view: horizontal bar with vertical cylinder post extending well past predicted box
    cv2.rectangle(image, (40, 175), (275, 215), (90, 90, 90), thickness=-1)
    cv2.rectangle(image, (235, 215), (275, 305), (90, 90, 90), thickness=-1)
    cv2.line(image, (235, 215), (275, 215), (0, 0, 0), thickness=2)
    # External black arrow below bottom edge must NOT weld onto the silhouette
    cv2.line(image, (115, 215), (115, 232), (0, 0, 0), thickness=2)
    cv2.line(image, (109, 222), (115, 215), (0, 0, 0), thickness=2)
    cv2.line(image, (121, 222), (115, 215), (0, 0, 0), thickness=2)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [25, 20, 290, 132]},
        {"class": "orthographic", "score": 0.98, "box_xyxy": [25, 160, 290, 245]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 2
    top_view, bottom_view = result["views"]
    assert any(
        circle["center_px"] == pytest.approx([85, 75], abs=4)
        and circle["radius_px"] == pytest.approx(31, abs=4)
        for circle in top_view["circles_px"]
    )
    assert max(pt[1] for pt in bottom_view["points_px"]) >= 300
    # Ensure bottom edge at x=115 is clean (no arrow spike protruding past y=218)
    bar_bottom_points = [
        pt for pt in bottom_view["points_px"]
        if 90 <= pt[0] <= 140 and pt[1] >= 205
    ]
    assert all(pt[1] <= 218 for pt in bar_bottom_points)
    # Ensure sketch_sheet_rgb includes the expanded post without clipping
    sheet = result["sketch_sheet_rgb"]
    origin_y = result["sketch_sheet_origin_px"][1]
    bottom_row = 305 - origin_y
    assert bottom_row < sheet.shape[0]
    assert np.any(sheet[max(0, bottom_row - 5):bottom_row + 3, :, :] < 100)


def test_redraw_preserves_flat_dark_face_step_lines_with_external_extension_lines():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((300, 280, 3), 255, dtype=np.uint8)
    # Uniform dark-gray stepped profile (L + 2 steps) with corner bevel and extension lines
    step_pts = np.array([
        [70, 40], [125, 40], [125, 100], [165, 100],
        [165, 150], [220, 150], [220, 245], [70, 245],
    ], dtype=np.int32)
    cv2.fillPoly(image, [step_pts], (75, 75, 75))
    cv2.polylines(image, [step_pts], True, (0, 0, 0), thickness=2)
    # Small top-left origin triad ear
    cv2.rectangle(image, (63, 35), (74, 46), (75, 75, 75), thickness=-1)
    # Two internal horizontal step lines spanning wall-to-step-corner across uniform faces
    cv2.line(image, (70, 100), (125, 100), (0, 0, 0), thickness=2)
    cv2.line(image, (70, 150), (165, 150), (0, 0, 0), thickness=2)
    # External 1px dimension extension lines collinear with those horizontal step lines
    cv2.line(image, (25, 100), (64, 100), (0, 0, 0), thickness=1)
    cv2.line(image, (25, 150), (64, 150), (0, 0, 0), thickness=1)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [20, 25, 245, 265]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 1
    view = result["views"][0]
    assert len(view["points_px"]) == 8
    horiz_steps = [
        seg for seg in view["segments_px"]
        if abs(seg[0][1] - seg[1][1]) <= 2
        and abs(seg[1][0] - seg[0][0]) >= 35
    ]
    ys = sorted(round((seg[0][1] + seg[1][1]) / 2) for seg in horiz_steps)
    assert any(abs(y - 100) <= 3 for y in ys)
    assert any(abs(y - 150) <= 3 for y in ys)


def test_redraw_strips_cylinder_centerline_flattens_wall_notches_and_snaps_angled_step():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((320, 340, 3), 255, dtype=np.uint8)
    # Left view: shaded post with cylindrical shading gradient + 1px dashed centerline exiting bottom,
    # real 2px top seam, and a small notch from an external extension line on the left wall
    cv2.rectangle(image, (40, 40), (140, 260), (95, 95, 95), thickness=-1)
    for x in range(40, 140):
        grad = int(75 + 45 * ((x - 40) / 100.0))
        image[130:260, x] = (grad, grad, grad)
    # Apply slight metallic mottling on cylinder
    yy, xx = np.ogrid[:320, :340]
    mottle = (18 * np.sin(xx * 0.4) * np.cos(yy * 0.4)).astype(np.int16)
    cyl_mask = np.zeros((320, 340), dtype=bool)
    cyl_mask[130:260, 40:140] = True
    textured = np.clip(image.astype(np.int16) + mottle[..., None], 40, 220).astype(np.uint8)
    image[cyl_mask] = textured[cyl_mask]
    # Real 2px horizontal seam at y=130
    cv2.line(image, (40, 130), (140, 130), (0, 0, 0), thickness=2)
    # 1px vertical centerline down cylinder exiting below y=260
    cv2.line(image, (90, 132), (90, 285), (0, 0, 0), thickness=1)
    # Small extension-line notch on left wall at y=180
    cv2.rectangle(image, (40, 177), (45, 183), (255, 255, 255), thickness=-1)

    # Right view: polygon with 65-degree slanted wall and horizontal step line stopping 13px short
    poly = np.array([[185, 160], [235, 160], [275, 65], [315, 65], [315, 250], [185, 250]], dtype=np.int32)
    cv2.fillPoly(image, [poly], (105, 105, 105))
    cv2.polylines(image, [poly], True, (0, 0, 0), thickness=2)
    # Draw ink step line all the way to x=255, simulating a gap in thinned ridge detection near diagonal wall
    cv2.line(image, (185, 210), (255, 210), (0, 0, 0), thickness=2)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [25, 25, 155, 295]},
        {"class": "orthographic", "score": 0.98, "box_xyxy": [170, 50, 330, 265]},
    ]

    result = redraw_model_views(image, predictions)

    assert result["view_count"] == 2
    left_view, right_view = result["views"]
    # Left wall notch should be flattened to a clean rectangle
    assert len(left_view["points_px"]) == 4
    # Centerline at x=90 must be suppressed while real horizontal seam at y=130 stays
    assert not any(
        abs((seg[0][0] + seg[1][0]) / 2 - 90) <= 4
        and abs(seg[1][1] - seg[0][1]) >= 40
        for seg in left_view["segments_px"]
    )
    assert any(
        abs((seg[0][1] + seg[1][1]) / 2 - 130) <= 3
        and abs(seg[1][0] - seg[0][0]) >= 60
        for seg in left_view["segments_px"]
    )
    # Right view horizontal step line must snap close to the wall/boundary
    horiz_right = [
        seg for seg in right_view["segments_px"]
        if abs((seg[0][1] + seg[1][1]) / 2 - 210) <= 3
    ]
    assert len(horiz_right) == 1


def test_redraw_squares_large_triad_bevel_and_drops_ocr_aligned_leader_line():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core.automatic_2d_redraw import redraw_model_views

    image = np.full((380, 420, 3), 255, dtype=np.uint8)
    # High-DPI-sized stepped view with a 20px origin-triad ear at bottom-left
    cv2.rectangle(image, (80, 50), (340, 320), (80, 80, 80), thickness=-1)
    cv2.rectangle(image, (80, 50), (340, 320), (0, 0, 0), thickness=3)
    # 20px bottom-left origin triad ear
    cv2.fillPoly(image, [np.array([[64, 305], [80, 300], [96, 336], [80, 320]], dtype=np.int32)], (80, 80, 80))
    # Real 3px horizontal step line
    cv2.line(image, (80, 180), (340, 180), (0, 0, 0), thickness=3)
    # Thin 1px dimension leader line inside the face pointing straight into external OCR "38"
    cv2.line(image, (150, 250), (260, 250), (0, 0, 0), thickness=1)

    predictions = [
        {"class": "orthographic", "score": 0.99, "box_xyxy": [45, 30, 375, 355]},
    ]
    ocr_words = [{
        "text": "38",
        "bbox_px": {"x0": 278, "top": 240, "x1": 302, "bottom": 260},
    }]

    result = redraw_model_views(image, predictions, ocr_words=ocr_words)

    assert result["view_count"] == 1
    view = result["views"][0]
    assert len(view["points_px"]) == 4
    # Real horizontal step line at y=180 stays, thin leader pointing to OCR "38" at y=250 is dropped
    assert any(
        abs((seg[0][1] + seg[1][1]) / 2 - 180) <= 3
        and abs(seg[1][0] - seg[0][0]) >= 200
        for seg in view["segments_px"]
    )
    assert not any(
        abs((seg[0][1] + seg[1][1]) / 2 - 250) <= 4
        for seg in view["segments_px"]
    )