"""Load and run the trained view detector on analyzer images."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


CLASS_NAMES = ("__background__", "orthographic", "section", "detail", "isometric")


def non_isometric_view_regions(
    predictions: list[dict[str, Any]],
    *,
    score_threshold: float = 0.50,
    containment_threshold: float = 0.90,
    isometric_regions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return top-level 2D model-view predictions, excluding isometric views."""
    included_classes = {"orthographic", "section", "detail"}
    candidates = [
        prediction
        for prediction in predictions
        if prediction.get("class") in included_classes
        and float(prediction.get("score", 0.0)) >= score_threshold
    ]
    candidates.sort(
        key=lambda prediction: (
            -(
                max(0.0, prediction["box_xyxy"][2] - prediction["box_xyxy"][0])
                * max(0.0, prediction["box_xyxy"][3] - prediction["box_xyxy"][1])
            ),
            -float(prediction.get("score", 0.0)),
        )
    )

    regions = []
    accepted_boxes = []
    isometric_boxes = [
        region["bbox_px"]
        for region in isometric_regions or []
        if region.get("classification") == "isometric_reference"
        and isinstance(region.get("bbox_px"), dict)
    ]
    model_isometric_boxes = [
        (
            float(prediction["box_xyxy"][0]),
            float(prediction["box_xyxy"][1]),
            float(prediction["box_xyxy"][2]),
            float(prediction["box_xyxy"][3]),
            float(prediction.get("score", 0.0)),
        )
        for prediction in predictions
        if prediction.get("class") == "isometric"
        and float(prediction.get("score", 0.0)) >= score_threshold
    ]
    for prediction in candidates:
        left, top, right, bottom = map(float, prediction["box_xyxy"])
        width = max(0.0, right - left)
        height = max(0.0, bottom - top)
        area = width * height
        if area <= 0:
            continue

        pred_score = float(prediction.get("score", 0.0))
        overlaps_model_isometric = False
        for iso_left, iso_top, iso_right, iso_bottom, iso_score in model_isometric_boxes:
            intersection_width = max(0.0, min(right, iso_right) - max(left, iso_left))
            intersection_height = max(0.0, min(bottom, iso_bottom) - max(top, iso_top))
            intersection = intersection_width * intersection_height
            iso_area = max(0.0, iso_right - iso_left) * max(0.0, iso_bottom - iso_top)
            union = area + iso_area - intersection
            if union > 0 and intersection / union >= 0.30 and iso_score >= pred_score * 0.75:
                overlaps_model_isometric = True
                break
        if overlaps_model_isometric:
            continue

        overlaps_isometric = False
        if prediction.get("class") != "section":
            for box in isometric_boxes:
                iso_left = float(box["x"])
                iso_top = float(box["y"])
                iso_right = iso_left + float(box["width"])
                iso_bottom = iso_top + float(box["height"])
                intersection_width = max(0.0, min(right, iso_right) - max(left, iso_left))
                intersection_height = max(0.0, min(bottom, iso_bottom) - max(top, iso_top))
                intersection = intersection_width * intersection_height
                union = area + float(box["width"]) * float(box["height"]) - intersection
                if union > 0 and intersection / union >= 0.30:
                    overlaps_isometric = True
                    break
        if overlaps_isometric:
            continue

        contained = False
        for accepted_left, accepted_top, accepted_right, accepted_bottom in accepted_boxes:
            intersection_width = max(
                0.0, min(right, accepted_right) - max(left, accepted_left)
            )
            intersection_height = max(
                0.0, min(bottom, accepted_bottom) - max(top, accepted_top)
            )
            if intersection_width * intersection_height / area >= containment_threshold:
                contained = True
                break
        if contained:
            continue

        accepted_boxes.append((left, top, right, bottom))
        regions.append({
            "view_id": "",
            "bbox_px": {
                "x": left,
                "y": top,
                "width": width,
                "height": height,
            },
            "classification": prediction["class"],
            "classification_method": "trained_view_detector",
            "score": float(prediction["score"]),
        })

    regions.sort(key=lambda region: (region["bbox_px"]["y"], region["bbox_px"]["x"]))
    for index, region in enumerate(regions, start=1):
        region["view_id"] = f"model-{region['classification']}-{index:02d}"
    return regions


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return stem or "drawing"


def _build_model(num_classes: int):
    import torch
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


_MODEL_CACHE_LOCK = None
_MODEL_CACHE: dict[tuple[str, int, str], Any] = {}


def _load_detector_model(checkpoint_path: Path, device):
    import threading
    import torch

    global _MODEL_CACHE_LOCK
    if _MODEL_CACHE_LOCK is None:
        _MODEL_CACHE_LOCK = threading.Lock()

    resolved = checkpoint_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns, str(device))
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        model = _build_model(len(CLASS_NAMES)).to(device)
        checkpoint = torch.load(resolved, map_location=device)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(f"Unsupported detector checkpoint: {checkpoint_path}")
        model.load_state_dict(checkpoint["model"])
        model.eval()
        _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = model
        return model


def evaluate_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    score_threshold: float = 0.50,
) -> dict[str, Any]:
    """Run inference, save a labeled preview, and return predictions."""
    import torch
    from PIL import Image, ImageDraw
    from torchvision.transforms.functional import pil_to_tensor

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Detector image does not exist: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Detector checkpoint does not exist: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_detector_model(checkpoint_path, device)

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    tensor = pil_to_tensor(image).float().div(255).to(device)
    with torch.inference_mode():
        result = model([tensor])[0]

    predictions: list[dict[str, Any]] = []
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for box, label, score in zip(
        result["boxes"].cpu().tolist(),
        result["labels"].cpu().tolist(),
        result["scores"].cpu().tolist(),
    ):
        if score < score_threshold or label <= 0 or label >= len(CLASS_NAMES):
            continue
        class_name = CLASS_NAMES[label]
        box = [float(value) for value in box]
        predictions.append(
            {"class": class_name, "score": float(score), "box_xyxy": box}
        )
        draw.rectangle(box, outline="red", width=max(2, image.width // 500))
        draw.text(
            (box[0] + 4, max(0, box[1] - 18)),
            f"{class_name} {score:.2f}",
            fill="red",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path, compress_level=1)
    return {
        "status": "ok",
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "image": str(image_path),
        "score_threshold": score_threshold,
        "predictions": predictions,
        "overlay": str(output_path),
    }


def evaluate_report(
    report: dict[str, Any],
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    score_threshold: float = 0.50,
    output_prefix: str = "drawing",
) -> dict[str, Any]:
    """Evaluate every clean raster page in an analyzer report."""
    output_dir = Path(output_dir)
    pages: list[dict[str, Any]] = []
    for page in report.get("pages", []):
        image_path = (page.get("raster_analysis") or {}).get("drawing_views_png")
        if not image_path:
            continue
        image_path = Path(image_path)
        if not image_path.is_file():
            continue
        result = evaluate_image(
            image_path,
            checkpoint_path,
            output_dir
            / f"{_safe_stem(output_prefix)}-page-{int(page['page_number']):03d}-view-detector.png",
            score_threshold=score_threshold,
        )
        pages.append(
            {
                "page_number": int(page["page_number"]),
                "overlay": result["overlay"],
                "prediction_count": len(result["predictions"]),
                "predictions": result["predictions"],
            }
        )
        page.setdefault("raster_analysis", {})["view_detector_overlay_png"] = result["overlay"]
        page["raster_analysis"]["view_detector_predictions"] = result["predictions"]
    result = {
        "status": "ok",
        "checkpoint": str(checkpoint_path),
        "score_threshold": score_threshold,
        "pages": pages,
        "prediction_count": sum(page["prediction_count"] for page in pages),
    }
    return result
