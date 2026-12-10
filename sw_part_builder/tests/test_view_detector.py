from partbuilder.core.view_detector import non_isometric_view_regions


def test_non_isometric_view_regions_excludes_isometric_and_nested_duplicates():
    predictions = [
        {"class": "isometric", "score": 0.99, "box_xyxy": [0, 0, 100, 100]},
        {"class": "orthographic", "score": 0.98, "box_xyxy": [120, 10, 320, 210]},
        {"class": "orthographic", "score": 0.90, "box_xyxy": [140, 30, 250, 150]},
        {"class": "orthographic", "score": 0.95, "box_xyxy": [10, 140, 90, 220]},
        {"class": "section", "score": 0.94, "box_xyxy": [340, 140, 420, 220]},
        {"class": "detail", "score": 0.92, "box_xyxy": [430, 140, 500, 210]},
    ]

    regions = non_isometric_view_regions(predictions)

    assert [region["view_id"] for region in regions] == [
        "model-orthographic-01",
        "model-orthographic-02",
        "model-section-03",
        "model-detail-04",
    ]
    assert [region["bbox_px"] for region in regions] == [
        {"x": 120.0, "y": 10.0, "width": 200.0, "height": 200.0},
        {"x": 10.0, "y": 140.0, "width": 80.0, "height": 80.0},
        {"x": 340.0, "y": 140.0, "width": 80.0, "height": 80.0},
        {"x": 430.0, "y": 140.0, "width": 70.0, "height": 70.0},
    ]
    assert [region["classification"] for region in regions] == [
        "orthographic", "orthographic", "section", "detail",
    ]


def test_non_isometric_view_regions_rejects_detector_detail_overlapping_isometric():
    predictions = [
        {"class": "orthographic", "score": 0.98, "box_xyxy": [30, 100, 160, 240]},
        {"class": "detail", "score": 0.80, "box_xyxy": [200, 20, 430, 250]},
    ]
    heuristic_regions = [{
        "classification": "isometric_reference",
        "bbox_px": {"x": 210, "y": 30, "width": 210, "height": 210},
    }]

    regions = non_isometric_view_regions(
        predictions,
        isometric_regions=heuristic_regions,
    )

    assert len(regions) == 1
    assert regions[0]["classification"] == "orthographic"