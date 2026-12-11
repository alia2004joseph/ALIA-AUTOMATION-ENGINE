import json

import pytest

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


def test_source_pixel_view_regions_backfills_heuristic_metadata_from_layout():
    raster = {
        "view_regions": [{
            "view_id": "view-01",
            "classification": "orthographic",
            "heuristic_score": 0.87,
            "recognition_method": "hough_line_orientation_heuristic",
            "modeling_role": "candidate_model_source",
            "evidence": ["axis-aligned-line-dominance"],
            "bbox_px": {"x": 10, "y": 20, "width": 100, "height": 80},
        }],
        "drawing_view_layout": {
            "regions": [{
                "view_id": "view-01",
                "classification": "orthographic",
                "bbox_source_px": {"x": 20, "y": 40, "width": 200, "height": 160},
            }]
        },
    }

    mapped = drawing_analysis._source_pixel_view_regions(raster)

    assert len(mapped) == 1
    assert mapped[0]["heuristic_score"] == 0.87
    assert mapped[0]["recognition_method"] == "hough_line_orientation_heuristic"
    assert mapped[0]["modeling_role"] == "candidate_model_source"
    assert mapped[0]["evidence"] == ["axis-aligned-line-dominance"]
    assert mapped[0]["bbox_px"] == {"x": 20, "y": 40, "width": 200, "height": 160}


def test_resolve_ocr_source_png_prefers_drawing_views_and_falls_back_to_render(tmp_path):
    rendered_png = tmp_path / "page-001.png"
    rendered_png.write_bytes(b"png")
    drawing_png = tmp_path / "page-001-drawing-view-layout.png"
    drawing_png.write_bytes(b"png")

    page_with_drawing = {
        "render": {"file": rendered_png.name},
        "raster_analysis": {"drawing_views_png": str(drawing_png)},
    }
    assert drawing_analysis._resolve_ocr_source_png(page_with_drawing, tmp_path) == drawing_png

    page_render_only = {"render": {"file": rendered_png.name}, "raster_analysis": {}}
    assert drawing_analysis._resolve_ocr_source_png(page_render_only, tmp_path) == rendered_png


def test_add_ocr_overlay_pngs_writes_annotated_png_and_keeps_source(tmp_path):
    Image = pytest.importorskip("PIL.Image")

    source_png = tmp_path / "page-001-drawing-view-layout.png"
    Image.new("RGB", (120, 80), color=(255, 255, 255)).save(source_png)

    report = {
        "pages": [{
            "page_number": 1,
            "raster_analysis": {
                "drawing_views_png": str(source_png),
                "ocr_text": [{
                    "text": "12",
                    "bbox_px": {"x0": 20, "top": 20, "x1": 45, "bottom": 40},
                }],
            },
        }]
    }

    drawing_analysis._add_ocr_overlay_pngs(report, tmp_path)

    raster = report["pages"][0]["raster_analysis"]
    assert raster["ocr_source_png"] == str(source_png)
    overlay_path = tmp_path / "page-001-ocr-overlay.png"
    assert raster["ocr_overlay_png"] == str(overlay_path)
    assert overlay_path.is_file()