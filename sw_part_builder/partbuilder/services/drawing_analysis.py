import json
from pathlib import Path

from ..core.drawing_interpreter import interpret_drawing
from ..core.drawing_sources import inspect_drawing_source

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
VIEW_DETECTOR_CHECKPOINT = (
    _DATA_DIR / "training" / "view_detection" / "models" / "view_detector.pt"
)
VIEW_DETECTOR_PREDICTIONS = (
    _DATA_DIR / "training" / "view_detection" / "images" / "model-predictions"
)


def analyze_drawing_source(source_path, output_dir):
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = inspect_drawing_source(
        source_path,
        dpi=300,
        output_dir=output_dir,
        run_ocr=True,
    )
    interpretation = interpret_drawing(report)

    if VIEW_DETECTOR_CHECKPOINT.is_file():
        from ..core.view_detector import evaluate_report

        report["view_detector_evaluation"] = evaluate_report(
            report,
            VIEW_DETECTOR_CHECKPOINT,
            VIEW_DETECTOR_PREDICTIONS,
            output_prefix=source_path.stem,
        )
    else:
        report["view_detector_evaluation"] = {
            "status": "checkpoint_missing",
            "checkpoint": str(VIEW_DETECTOR_CHECKPOINT),
            "prediction_count": 0,
            "pages": [],
        }

    _add_automatic_2d_redraws(report, output_dir)

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "drawing-interpretation.json").write_text(
        json.dumps(interpretation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report, interpretation


def _add_automatic_2d_redraws(report, output_dir):
    from PIL import Image

    from ..core.automatic_2d_redraw import redraw_model_views

    detector_available = report.get("view_detector_evaluation", {}).get("status") == "ok"
    for page in report.get("pages", []):
        raster = page.get("raster_analysis") or {}
        predictions = raster.get("view_detector_predictions", [])
        image_path = raster.get("drawing_views_png")
        if not detector_available or not image_path or not Path(image_path).is_file():
            raster["automatic_2d_redraw"] = {
                "status": "view_detector_unavailable",
                "coordinate_system": {
                    "unit": "pixels",
                    "origin": "source image top-left",
                },
                "view_count": 0,
                "views": [],
            }
            continue

        source_heuristic_regions = _source_pixel_view_regions(raster)
        with Image.open(image_path) as source:
            result = redraw_model_views(
                source.convert("RGB"),
                predictions,
                ocr_words=raster.get("ocr_text") or page.get("ocr_text") or [],
                heuristic_view_regions=source_heuristic_regions,
            )

        sketch_sheet_path = Path(output_dir) / (
            f"page-{int(page['page_number']):03d}-reconstructed-sketches.png"
        )
        Image.fromarray(result["sketch_sheet_rgb"]).save(sketch_sheet_path)
        raster["automatic_2d_redraw"] = {
            "status": result["status"],
            "coordinate_system": result["coordinate_system"],
            "sketch_sheet_origin_px": result["sketch_sheet_origin_px"],
            "view_count": result["view_count"],
            "views": result["views"],
            "sketch_sheet_png": str(sketch_sheet_path),
        }


def _source_pixel_view_regions(raster: dict) -> list[dict]:
    """Return heuristic view regions in source-image pixel coordinates."""
    layout_regions = (raster.get("drawing_view_layout") or {}).get("regions")
    if isinstance(layout_regions, list) and layout_regions:
        mapped = []
        for region in layout_regions:
            box = region.get("bbox_source_px")
            if isinstance(box, dict):
                mapped.append({
                    **region,
                    "bbox_px": box,
                })
        if mapped:
            return mapped

    scale = float(raster.get("analysis_scale", 1.0) or 1.0)
    offset = raster.get("crop_offset_px") or {}
    left_offset = float(offset.get("left", 0.0) or 0.0)
    top_offset = float(offset.get("top", 0.0) or 0.0)
    mapped = []
    for region in raster.get("view_regions", []):
        box = region.get("bbox_px")
        if not isinstance(box, dict):
            mapped.append(region)
            continue
        mapped.append({
            **region,
            "bbox_px": {
                "x": (float(box.get("x", 0.0)) + left_offset) / max(scale, 1e-9),
                "y": (float(box.get("y", 0.0)) + top_offset) / max(scale, 1e-9),
                "width": float(box.get("width", 0.0)) / max(scale, 1e-9),
                "height": float(box.get("height", 0.0)) / max(scale, 1e-9),
            },
        })
    return mapped