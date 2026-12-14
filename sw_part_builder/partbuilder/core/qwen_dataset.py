"""Draft annotation generation, validation, and Qwen2.5-VL-3B JSONL packaging."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import re
from typing import Any


QWEN_SYSTEM_PROMPT = (
    "You are an engineering drawing parser. Return only compact valid JSON matching the "
    "requested schema. Keep written dimensions separate from 2D sketch entities, never treat "
    "hatching or dimension/center lines as part geometry, and output 'unknown' or null when "
    "a field is not supported by the image."
)

TASK_PROMPTS: dict[str, str] = {
    "orthographic_sheet": (
        "Analyze this orthographic engineering drawing image. Return compact JSON with keys: "
        "view_type, is_2d_sketch_source, projection_standard, views (list of view_id, role, "
        "bbox_2d, dimensions, sketch_entities). Use absolute pixel [x1, y1, x2, y2] coordinates "
        "for bbox_2d."
    ),
    "section": (
        "Analyze this section view image. Return compact JSON with keys: view_type, "
        "is_2d_sketch_source, section_id, scale, ignore_hatching, dimensions, internal_features."
    ),
    "detail": (
        "Analyze this detail view image. Return compact JSON with keys: view_type, "
        "is_2d_sketch_source, detail_id, scale, dimensions, local_features."
    ),
    "isometric": (
        "Classify this engineering drawing view image. Return compact JSON with keys: "
        "view_type, is_2d_sketch_source, topology_summary."
    ),
}

VALID_VIEW_ROLES = frozenset({
    "front",
    "top",
    "bottom",
    "left",
    "right",
    "back",
    "auxiliary",
    "unknown",
})

VALID_PROJECTION_STANDARDS = frozenset({
    "third_angle",
    "first_angle",
    "single_view",
    "unknown",
})

DEFAULT_IMAGE_FACTOR = 28
DEFAULT_MIN_PIXELS = 256 * 28 * 28   # 200,704 px
DEFAULT_MAX_PIXELS = 784 * 28 * 28   # 614,656 px (~784x784 cap for CPU-friendly 6470b inference)

_SCALE_IN_TEXT_RE = re.compile(r"\bSCALE\s+(\d+\s*:\s*\d+)\b", re.IGNORECASE)


def smart_resize_dimensions(
    width: int,
    height: int,
    *,
    factor: int = DEFAULT_IMAGE_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Mirror Qwen2.5-VL's factor-28 aspect-preserving resize bounds deterministically."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(width, height)}.")
    if factor <= 0 or min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError("Invalid smart_resize_dimensions parameters.")

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(w_bar), int(h_bar)


def _clamp_bbox_2d(
    bbox_2d: list[Any],
    width: int,
    height: int,
) -> list[int]:
    x1, y1, x2, y2 = (float(v) for v in bbox_2d)
    cx1 = max(0, min(width - 1, int(round(x1))))
    cy1 = max(0, min(height - 1, int(round(y1))))
    cx2 = max(cx1 + 1, min(width, int(round(x2))))
    cy2 = max(cy1 + 1, min(height, int(round(y2))))
    return [cx1, cy1, cx2, cy2]


def scale_bbox_2d(
    bbox_2d: list[Any],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[int]:
    """Scale [x1, y1, x2, y2] from source PNG pixels to resized Qwen input pixels."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Source and destination dimensions must be positive.")
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    x1, y1, x2, y2 = (float(v) for v in bbox_2d)
    return _clamp_bbox_2d([x1 * sx, y1 * sy, x2 * sx, y2 * sy], dst_w, dst_h)


def _view_bbox_in_crop_px(
    view_bbox_px: dict[str, Any],
    crop_coords: dict[str, Any],
    crop_w: int,
    crop_h: int,
) -> list[int]:
    cx = float(crop_coords.get("x", 0.0))
    cy = float(crop_coords.get("y", 0.0))
    vx = float(view_bbox_px.get("x", 0.0)) - cx
    vy = float(view_bbox_px.get("y", 0.0)) - cy
    vw = float(view_bbox_px.get("width", 1.0))
    vh = float(view_bbox_px.get("height", 1.0))
    return _clamp_bbox_2d([vx, vy, vx + vw, vy + vh], crop_w, crop_h)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON '{path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in '{path}'.")
    return payload


def _extract_scale_from_label(associated_label: dict[str, Any] | None) -> str | None:
    if not isinstance(associated_label, dict):
        return None
    raw = str(associated_label.get("raw_text") or "")
    match = _SCALE_IN_TEXT_RE.search(raw)
    if match:
        return re.sub(r"\s+", "", match.group(1))
    return None


def build_draft_annotation_from_metadata(
    meta: dict[str, Any],
    dataset_root: Path,
) -> dict[str, Any] | None:
    """Create one pre-filled draft Qwen annotation record from batch_dataset metadata."""
    image_id = str(meta.get("image_id") or "")
    status = str(meta.get("extraction_status") or "")
    if status not in {"accepted", "preserved_other_view"}:
        return None

    rel_image = str(meta.get("output_image_path") or "").replace("\\", "/")
    if not rel_image:
        return None
    crop_dims = meta.get("crop_dimensions") or {}
    crop_w = int(crop_dims.get("width") or 0)
    crop_h = int(crop_dims.get("height") or 0)
    if crop_w <= 0 or crop_h <= 0:
        return None

    view_category = str(meta.get("view_category") or "")
    crop_coords = meta.get("crop_coordinates") or {}

    if view_category == "orthographic":
        task = "orthographic_sheet"
        included = list(meta.get("included_views") or [])
        projection_standard = "single_view" if len(included) == 1 else "third_angle"
        views_payload = []
        for idx, view in enumerate(included, start=1):
            bbox_2d = _view_bbox_in_crop_px(
                view.get("bbox_px") or {},
                crop_coords,
                crop_w,
                crop_h,
            )
            views_payload.append({
                "view_id": str(view.get("view_id") or f"view-{idx:02d}"),
                "role": "front" if len(included) == 1 else "unknown",
                "bbox_2d": bbox_2d,
                "dimensions": [],
                "sketch_entities": [],
            })
        target: dict[str, Any] = {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": projection_standard,
            "views": views_payload,
        }
        review_status = "draft"
    elif view_category == "section":
        task = "section"
        assoc = meta.get("associated_label")
        ident = str(assoc.get("identifier")) if isinstance(assoc, dict) and assoc.get("identifier") else "unknown"
        target = {
            "view_type": "section",
            "is_2d_sketch_source": True,
            "section_id": ident,
            "scale": _extract_scale_from_label(assoc),
            "ignore_hatching": True,
            "dimensions": [],
            "internal_features": [],
        }
        review_status = "draft"
    elif view_category == "detailed":
        task = "detail"
        assoc = meta.get("associated_label")
        ident = str(assoc.get("identifier")) if isinstance(assoc, dict) and assoc.get("identifier") else "unknown"
        target = {
            "view_type": "detail",
            "is_2d_sketch_source": True,
            "detail_id": ident,
            "scale": _extract_scale_from_label(assoc),
            "dimensions": [],
            "local_features": [],
        }
        review_status = "draft"
    elif view_category == "isometric":
        task = "isometric"
        target = {
            "view_type": "isometric",
            "is_2d_sketch_source": False,
            "topology_summary": "",
        }
        review_status = "auto_seeded"
    else:
        return None

    return {
        "schema_version": 1,
        "image_id": image_id,
        "task": task,
        "source_drawing_id": str(meta.get("source_drawing_id") or image_id),
        "source_filename": str(meta.get("source_filename") or ""),
        "image_rel_path": rel_image,
        "image_size_px": {"width": crop_w, "height": crop_h},
        "review_status": review_status,
        "target": target,
    }


def prepare_qwen_draft_annotations(
    dataset_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    include_section: bool = True,
    include_detail: bool = True,
    include_isometric: bool = True,
    iso_limit: int = 30,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate draft per-image JSON files under OUTPUT_DIR/drafts from orthographic_v1."""
    dataset_root = Path(dataset_dir).resolve()
    metadata_dir = dataset_root / "metadata"
    if not metadata_dir.is_dir():
        raise FileNotFoundError(f"Metadata directory does not exist: {metadata_dir}")

    out_root = Path(output_dir).resolve() if output_dir else dataset_root / "qwen_annotations"
    drafts_dir = out_root / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    skipped_existing = 0
    iso_written = 0

    meta_files = sorted(
        p for p in metadata_dir.glob("*.json")
        if p.name != "extraction_report.json" and not p.name.startswith("extraction_report_")
    )
    for meta_path in meta_files:
        meta = _read_json(meta_path)
        record = build_draft_annotation_from_metadata(meta, dataset_root)
        if record is None:
            continue
        task = record["task"]
        if task == "section" and not include_section:
            continue
        if task == "detail" and not include_detail:
            continue
        if task == "isometric":
            if not include_isometric or (iso_limit >= 0 and iso_written >= iso_limit):
                continue
            iso_written += 1

        img_file = dataset_root / record["image_rel_path"]
        if not img_file.is_file():
            raise FileNotFoundError(f"Referenced dataset image missing: {img_file}")

        target_path = drafts_dir / f"{record['image_id']}.json"
        if target_path.exists() and not overwrite:
            skipped_existing += 1
            continue
        target_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        counts[task] += 1

    index_payload = {
        "schema_version": 1,
        "dataset_dir": str(dataset_root),
        "drafts_dir": str(drafts_dir),
        "generated_counts": dict(sorted(counts.items())),
        "skipped_existing": skipped_existing,
        "total_generated": sum(counts.values()),
    }
    (out_root / "drafts_index.json").write_text(
        json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index_payload


def validate_qwen_annotation(
    record: dict[str, Any],
    dataset_root: Path,
    *,
    require_verified: bool = True,
) -> list[str]:
    """Return validation error messages for one Qwen annotation record."""
    errors: list[str] = []
    image_id = str(record.get("image_id") or "<unknown>")
    task = str(record.get("task") or "")
    if task not in TASK_PROMPTS:
        errors.append(f"{image_id}: invalid task '{task}'.")
        return errors

    review_status = str(record.get("review_status") or "")
    if require_verified and review_status not in {"verified", "auto_seeded"}:
        errors.append(
            f"{image_id}: review_status is '{review_status}', expected 'verified' before export."
        )

    rel_path = str(record.get("image_rel_path") or "")
    if not rel_path or not (dataset_root / rel_path).is_file():
        errors.append(f"{image_id}: missing image file '{rel_path}'.")

    size = record.get("image_size_px") or {}
    try:
        width = int(size["width"])
        height = int(size["height"])
    except (KeyError, TypeError, ValueError):
        errors.append(f"{image_id}: invalid image_size_px.")
        return errors
    if width <= 0 or height <= 0:
        errors.append(f"{image_id}: non-positive image_size_px.")
        return errors

    target = record.get("target")
    if not isinstance(target, dict):
        errors.append(f"{image_id}: target must be a JSON object.")
        return errors

    if task == "orthographic_sheet":
        if target.get("view_type") != "orthographic_sheet":
            errors.append(f"{image_id}: target.view_type must be 'orthographic_sheet'.")
        if target.get("is_2d_sketch_source") is not True:
            errors.append(f"{image_id}: orthographic_sheet must have is_2d_sketch_source=true.")
        proj = str(target.get("projection_standard") or "")
        if proj not in VALID_PROJECTION_STANDARDS:
            errors.append(f"{image_id}: invalid projection_standard '{proj}'.")
        views = target.get("views")
        if not isinstance(views, list) or not views:
            errors.append(f"{image_id}: orthographic_sheet must contain >= 1 view.")
            return errors
        for idx, view in enumerate(views):
            if not isinstance(view, dict):
                errors.append(f"{image_id}: view[{idx}] is not an object.")
                continue
            role = str(view.get("role") or "")
            if role not in VALID_VIEW_ROLES:
                errors.append(f"{image_id}: view[{idx}] has invalid role '{role}'.")
            if require_verified and len(views) > 1 and role == "unknown":
                errors.append(
                    f"{image_id}: multi-view view[{idx}] still has role 'unknown'."
                )
            bbox = view.get("bbox_2d")
            if not isinstance(bbox, list) or len(bbox) != 4:
                errors.append(f"{image_id}: view[{idx}] bbox_2d must have 4 numbers.")
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in bbox)
            except (TypeError, ValueError):
                errors.append(f"{image_id}: view[{idx}] bbox_2d has non-numeric values.")
                continue
            if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                errors.append(
                    f"{image_id}: view[{idx}] bbox_2d {bbox} out of bounds {(width, height)}."
                )
            if not isinstance(view.get("dimensions"), list):
                errors.append(f"{image_id}: view[{idx}].dimensions must be a list.")
            if not isinstance(view.get("sketch_entities"), list):
                errors.append(f"{image_id}: view[{idx}].sketch_entities must be a list.")

    elif task == "section":
        if target.get("view_type") != "section":
            errors.append(f"{image_id}: target.view_type must be 'section'.")
        if target.get("is_2d_sketch_source") is not True:
            errors.append(f"{image_id}: section must have is_2d_sketch_source=true.")
        if target.get("ignore_hatching") is not True:
            errors.append(f"{image_id}: section must have ignore_hatching=true.")
        if not isinstance(target.get("dimensions"), list) or not isinstance(
            target.get("internal_features"), list
        ):
            errors.append(f"{image_id}: section dimensions and internal_features must be lists.")

    elif task == "detail":
        if target.get("view_type") != "detail":
            errors.append(f"{image_id}: target.view_type must be 'detail'.")
        if target.get("is_2d_sketch_source") is not True:
            errors.append(f"{image_id}: detail must have is_2d_sketch_source=true.")
        if not isinstance(target.get("dimensions"), list) or not isinstance(
            target.get("local_features"), list
        ):
            errors.append(f"{image_id}: detail dimensions and local_features must be lists.")

    elif task == "isometric":
        if target.get("view_type") != "isometric":
            errors.append(f"{image_id}: target.view_type must be 'isometric'.")
        if target.get("is_2d_sketch_source") is not False:
            errors.append(f"{image_id}: isometric must have is_2d_sketch_source=false.")

    return errors


def _assign_drawing_splits(
    drawing_ids: list[str],
    *,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> dict[str, str]:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be >= 0 and < 1.")
    unique_ids = list(dict.fromkeys(drawing_ids))
    random.Random(seed).shuffle(unique_ids)
    total = len(unique_ids)
    test_count = round(total * test_ratio) if total >= 5 else (1 if total >= 3 and test_ratio > 0 else 0)
    val_count = round(total * val_ratio) if total >= 5 else (1 if total >= 2 and val_ratio > 0 else 0)
    if test_count + val_count >= total and total > 1:
        val_count = max(0, total - test_count - 1)

    splits: dict[str, str] = {}
    for idx, did in enumerate(unique_ids):
        if idx < test_count:
            splits[did] = "test"
        elif idx < test_count + val_count:
            splits[did] = "val"
        else:
            splits[did] = "train"
    return splits


def export_qwen_jsonl_dataset(
    annotations_dir: str | Path,
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    require_verified: bool = True,
    resize_images: bool = True,
) -> dict[str, Any]:
    """Validate annotations, resize images to exact Qwen factor-28 dimensions, and write JSONL."""
    ann_root = Path(annotations_dir).resolve()
    dataset_root = Path(dataset_dir).resolve()
    out_root = Path(output_dir).resolve()
    if not ann_root.is_dir():
        raise FileNotFoundError(f"Annotations directory does not exist: {ann_root}")

    annotation_files = sorted(
        p for p in ann_root.glob("*.json")
        if p.name != "drafts_index.json"
    )
    if not annotation_files:
        raise ValueError(f"No annotation JSON files found in: {ann_root}")

    records: list[dict[str, Any]] = []
    all_errors: list[str] = []
    for ann_path in annotation_files:
        record = _read_json(ann_path)
        errs = validate_qwen_annotation(record, dataset_root, require_verified=require_verified)
        if errs:
            all_errors.extend(errs)
        records.append(record)

    if all_errors:
        preview = "\n".join(f"- {err}" for err in all_errors[:25])
        more = f"\n- ... and {len(all_errors) - 25} more" if len(all_errors) > 25 else ""
        raise ValueError(f"Annotation validation failed with {len(all_errors)} error(s):\n{preview}{more}")

    split_by_drawing = _assign_drawing_splits(
        [str(r["source_drawing_id"]) for r in records],
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    resized_dir = out_root / "images"
    if resize_images:
        resized_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image

    split_lines: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    task_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }

    for record in records:
        split = split_by_drawing[str(record["source_drawing_id"])]
        src_img_path = dataset_root / str(record["image_rel_path"])
        src_w = int(record["image_size_px"]["width"])
        src_h = int(record["image_size_px"]["height"])
        dst_w, dst_h = smart_resize_dimensions(
            src_w, src_h, min_pixels=min_pixels, max_pixels=max_pixels
        )

        if resize_images:
            dst_img_path = resized_dir / f"{record['image_id']}.png"
            with Image.open(src_img_path) as img:
                rgb = img.convert("RGB")
                if rgb.size != (dst_w, dst_h):
                    resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)
                    out_img = rgb.resize((dst_w, dst_h), resample)
                    rgb.close()
                else:
                    out_img = rgb
                out_img.save(dst_img_path, format="PNG")
                out_img.close()
            exported_image_rel = f"images/{record['image_id']}.png"
        else:
            exported_image_rel = str(src_img_path)
            dst_w, dst_h = src_w, src_h

        target_payload = json.loads(json.dumps(record["target"]))
        if record["task"] == "orthographic_sheet":
            for view in target_payload.get("views", []):
                view["bbox_2d"] = scale_bbox_2d(
                    view["bbox_2d"],
                    (src_w, src_h),
                    (dst_w, dst_h),
                )

        sample = {
            "id": record["image_id"],
            "task": record["task"],
            "source_drawing_id": record["source_drawing_id"],
            "images": [exported_image_rel],
            "image_size_px": {"width": dst_w, "height": dst_h},
            "messages": [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": f"<image>\n{TASK_PROMPTS[record['task']]}"},
                {
                    "role": "assistant",
                    "content": json.dumps(target_payload, ensure_ascii=False, separators=(",", ":")),
                },
            ],
        }
        split_lines[split].append(json.dumps(sample, ensure_ascii=False))
        task_counts[split][record["task"]] += 1

    for split_name, lines in split_lines.items():
        (out_root / f"{split_name}.jsonl").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )

    summary = {
        "schema_version": 1,
        "seed": seed,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "resize_images": resize_images,
        "total_samples": len(records),
        "unique_source_drawings": len(split_by_drawing),
        "split_counts": {k: len(v) for k, v in split_lines.items()},
        "split_task_counts": {k: dict(sorted(v.items())) for k, v in task_counts.items()},
    }
    (out_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
