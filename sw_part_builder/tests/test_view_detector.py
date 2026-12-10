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


def test_non_isometric_view_regions_keeps_section_overlapping_tilted_heuristic_box():
    predictions = [
        {"class": "orthographic", "score": 0.98, "box_xyxy": [20, 180, 180, 320]},
        {"class": "section", "score": 0.95, "box_xyxy": [260, 20, 420, 160]},
    ]
    heuristic_regions = [{
        "classification": "isometric_reference",
        "bbox_px": {"x": 262, "y": 22, "width": 156, "height": 136},
    }]

    regions = non_isometric_view_regions(
        predictions,
        isometric_regions=heuristic_regions,
    )

    assert [region["classification"] for region in regions] == ["section", "orthographic"]


def test_non_isometric_view_regions_rejects_prediction_overlapping_model_isometric():
    predictions = [
        {"class": "isometric", "score": 0.96, "box_xyxy": [200, 20, 420, 240]},
        {"class": "section", "score": 0.72, "box_xyxy": [205, 25, 415, 235]},
        {"class": "orthographic", "score": 0.97, "box_xyxy": [20, 180, 180, 320]},
    ]

    regions = non_isometric_view_regions(predictions)

    assert [region["classification"] for region in regions] == ["orthographic"]



def test_load_detector_model_caches_until_checkpoint_mtime_changes(tmp_path, monkeypatch):
    import os
    import pytest

    torch = pytest.importorskip("torch")
    from partbuilder.core import view_detector

    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"v1")

    class DummyModel:
        def to(self, _device):
            return self

        def load_state_dict(self, _state):
            return None

        def eval(self):
            return self

    build_calls = []
    monkeypatch.setattr(view_detector, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        view_detector,
        "_build_model",
        lambda num_classes: build_calls.append(num_classes) or DummyModel(),
    )
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {"model": {}})

    first = view_detector._load_detector_model(checkpoint, torch.device("cpu"))
    second = view_detector._load_detector_model(checkpoint, torch.device("cpu"))
    assert first is second
    assert len(build_calls) == 1

    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    third = view_detector._load_detector_model(checkpoint, torch.device("cpu"))
    assert third is not first
    assert len(build_calls) == 2