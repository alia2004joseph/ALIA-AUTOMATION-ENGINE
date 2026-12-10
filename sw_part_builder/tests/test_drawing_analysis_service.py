import json

from partbuilder.services import drawing_analysis


def test_analyze_drawing_source_writes_reports_without_optional_model(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "sample.pdf"
    output_dir = tmp_path / "analysis"
    report = {"page_count": 1, "pages": []}
    interpretation = {
        "summary": {"dimension_candidate_count": 2, "symbol_annotation_count": 1}
    }

    def fake_inspect(path, *, dpi, output_dir, run_ocr):
        assert path == source_path
        assert dpi == 300
        assert output_dir == tmp_path / "analysis"
        assert run_ocr is True
        return report

    def fake_interpret(received_report):
        assert received_report is report
        return interpretation

    monkeypatch.setattr(drawing_analysis, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(drawing_analysis, "interpret_drawing", fake_interpret)
    monkeypatch.setattr(
        drawing_analysis, "VIEW_DETECTOR_CHECKPOINT", output_dir / "missing.pt"
    )

    actual_report, actual_interpretation = drawing_analysis.analyze_drawing_source(
        source_path, output_dir
    )

    assert actual_report is report
    assert actual_interpretation is interpretation
    assert report["view_detector_evaluation"]["status"] == "checkpoint_missing"
    assert json.loads((output_dir / "report.json").read_text(encoding="utf-8")) == report
    assert json.loads(
        (output_dir / "drawing-interpretation.json").read_text(encoding="utf-8")
    ) == interpretation


def test_source_pixel_view_regions_maps_scaled_analyzer_boxes():
    raster = {
        "analysis_scale": 0.5,
        "crop_offset_px": {"left": 10, "top": 20},
        "view_regions": [{
            "view_id": "view-01",
            "classification": "isometric_reference",
            "bbox_px": {"x": 100, "y": 40, "width": 80, "height": 60},
        }],
    }

    mapped = drawing_analysis._source_pixel_view_regions(raster)

    assert len(mapped) == 1
    assert mapped[0]["classification"] == "isometric_reference"
    assert mapped[0]["bbox_px"] == {
        "x": 220.0,
        "y": 120.0,
        "width": 160.0,
        "height": 120.0,
    }