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

    if VIEW_DETECTOR_CHECKPOINT.is_file():
        from concurrent.futures import ThreadPoolExecutor

        from ..core.view_detector import evaluate_report

        with ThreadPoolExecutor(max_workers=2) as pool:
            detector_future = pool.submit(
                evaluate_report,
                report,
                VIEW_DETECTOR_CHECKPOINT,
                VIEW_DETECTOR_PREDICTIONS,
                output_prefix=source_path.stem,
            )
            interpretation = interpret_drawing(report)
            _add_ocr_overlay_pngs(report, output_dir)
            report["view_detector_evaluation"] = detector_future.result()
    else:
        interpretation = interpret_drawing(report)
        _add_ocr_overlay_pngs(report, output_dir)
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


def _resolve_ocr_source_png(page: dict, output_dir: Path) -> Path | None:
    """Return the extracted drawing or rendered page PNG used for OCR/visual inspection."""
    raster = page.get("raster_analysis") or {}
    candidates = [
        raster.get("ocr_source_png"),
        raster.get("drawing_views_png"),
        raster.get("full_page_overlay_png"),
        raster.get("overlay_png"),
    ]
    rendered = (page.get("render") or {}).get("file")
    if rendered:
        candidates.append(Path(output_dir) / rendered)

    for candidate in candidates:
        if candidate:
            path = Path(candidate)
            if path.is_file():
                return path
    return None


def _add_ocr_overlay_pngs(report: dict, output_dir: Path) -> None:
    """Attach source PNG and optional OCR-annotated overlay PNG paths per page."""
    pages = report.get("pages", [])
    if not pages:
        return

    for page in pages:
        source_png = _resolve_ocr_source_png(page, Path(output_dir))
        if source_png is None:
            continue
        raster = page.setdefault("raster_analysis", {})
        raster["ocr_source_png"] = str(source_png)

        ocr_words = raster.get("ocr_text") or page.get("ocr_text") or []
        if not ocr_words:
            continue

        from PIL import Image, ImageDraw

        overlay_path = Path(output_dir) / (
            f"page-{int(page.get('page_number', 1)):03d}-ocr-overlay.png"
        )
        with Image.open(source_png) as source:
            canvas = source.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for word in ocr_words:
            box = word.get("bbox_px") or {}
            if not all(key in box for key in ("x0", "top", "x1", "bottom")):
                continue
            x0 = int(box["x0"])
            top = int(box["top"])
            x1 = int(box["x1"])
            bottom = int(box["bottom"])
            text = str(word.get("text", "")).strip()
            has_digit = any(ch.isdigit() for ch in text)
            color = (0, 140, 220) if has_digit else (130, 130, 130)
            draw.rectangle((x0, top, x1, bottom), outline=color, width=2)
            if text:
                label_y = max(0, top - 12)
                draw.text((x0, label_y), text, fill=color)
        canvas.save(overlay_path, format="PNG", compress_level=1)
        canvas.close()
        raster["ocr_overlay_png"] = str(overlay_path)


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
        Image.fromarray(result["sketch_sheet_rgb"]).save(
            sketch_sheet_path, format="PNG", compress_level=1
        )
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
    raw_by_id = {
        str(region.get("view_id") or ""): region
        for region in (raster.get("view_regions") or [])
        if region.get("view_id")
    }
    layout_regions = (raster.get("drawing_view_layout") or {}).get("regions")
    if isinstance(layout_regions, list) and layout_regions:
        mapped = []
        for region in layout_regions:
            box = region.get("bbox_source_px")
            if isinstance(box, dict):
                raw_fallback = raw_by_id.get(str(region.get("view_id") or ""), {})
                merged = {
                    **raw_fallback,
                    **{k: v for k, v in region.items() if v is not None},
                    "bbox_px": box,
                }
                if not merged.get("evidence") and raw_fallback.get("evidence"):
                    merged["evidence"] = list(raw_fallback["evidence"])
                mapped.append(merged)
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