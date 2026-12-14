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


VALID_REVIEW_STATUSES = frozenset({"draft", "auto_seeded", "verified"})

TASK_DISPLAY_ORDER: dict[str, int] = {
    "orthographic_sheet": 0,
    "section": 1,
    "detail": 2,
    "isometric": 3,
}

COMMON_SKETCH_ENTITY_TAGS: dict[str, tuple[str, ...]] = {
    "orthographic_sheet": (
        "outer_profile",
        "through_hole",
        "blind_hole",
        "counterbore",
        "countersink",
        "slot",
        "fillet",
        "chamfer",
        "rib",
        "boss",
        "pocket",
        "keyway",
    ),
    "section": (
        "stepped_bore",
        "through_bore",
        "counterbore",
        "internal_groove",
        "keyway",
        "wall_thickness",
        "thread",
        "chamfer",
        "fillet",
    ),
    "detail": (
        "fillet",
        "chamfer",
        "undercut",
        "o_ring_groove",
        "thread_relief",
        "stepped_edge",
        "corner_radius",
    ),
    "isometric": (
        "3d_isometric_reference",
        "flanged_housing",
        "bracket_with_holes",
        "stepped_shaft",
        "machined_block",
        "ribbed_casting",
    ),
}

_SCALE_CANDIDATE_RE = re.compile(r"\bSCALE\s+(\d+\s*:\s*\d+)\b", re.IGNORECASE)


def sort_qwen_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order Qwen records cleanly by task priority then image_id."""
    return sorted(
        records,
        key=lambda rec: (
            TASK_DISPLAY_ORDER.get(str(rec.get("task") or ""), 99),
            str(rec.get("image_id") or ""),
        ),
    )


def load_qwen_annotation_records(annotations_dir: str | Path) -> list[dict[str, Any]]:
    """Load all per-image Qwen annotation JSON records from a drafts directory."""
    ann_root = Path(annotations_dir).resolve()
    if not ann_root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(ann_root.glob("*.json")):
        if path.name == "drafts_index.json":
            continue
        records.append(_read_json(path))
    return sort_qwen_records(records)


def save_qwen_annotation_record(
    record: dict[str, Any],
    annotations_dir: str | Path,
) -> Path:
    """Persist one Qwen annotation record to ANNOTATIONS_DIR/{image_id}.json."""
    image_id = str(record.get("image_id") or "").strip()
    if not image_id:
        raise ValueError("Annotation record is missing a valid 'image_id'.")
    ann_root = Path(annotations_dir).resolve()
    ann_root.mkdir(parents=True, exist_ok=True)
    clean_payload = {
        key: value
        for key, value in record.items()
        if not str(key).startswith("_")
    }
    target_path = ann_root / f"{image_id}.json"
    target_path.write_text(
        json.dumps(clean_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target_path


def filter_qwen_records(
    records: list[dict[str, Any]],
    *,
    status_filter: str = "all",
    task_filter: str = "all",
    search_query: str = "",
) -> list[dict[str, Any]]:
    """Filter loaded Qwen annotation records by review status, task, and text query."""
    status_norm = str(status_filter or "all").strip().lower()
    task_norm = str(task_filter or "all").strip().lower()
    query_norm = str(search_query or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    for rec in records:
        status = str(rec.get("review_status") or "draft").lower()
        task = str(rec.get("task") or "").lower()
        if status_norm == "needs_review":
            if status == "verified":
                continue
        elif status_norm != "all" and status != status_norm:
            continue
        if task_norm != "all" and task != task_norm:
            continue
        if query_norm:
            haystack = " ".join(
                [
                    str(rec.get("image_id") or ""),
                    str(rec.get("source_filename") or ""),
                    str(rec.get("source_drawing_id") or ""),
                    str(rec.get("image_rel_path") or ""),
                ]
            ).lower()
            if query_norm not in haystack:
                continue
        filtered.append(rec)
    return filtered


def summarize_qwen_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute progress and per-task counts for the GUI header and export check."""
    status_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    verified_by_task: Counter[str] = Counter()

    for rec in records:
        status = str(rec.get("review_status") or "draft")
        task = str(rec.get("task") or "unknown")
        status_counts[status] += 1
        task_counts[task] += 1
        if status in {"verified", "auto_seeded"}:
            verified_by_task[task] += 1

    total = len(records)
    ready_count = status_counts["verified"] + status_counts["auto_seeded"]
    return {
        "total": total,
        "verified": status_counts["verified"],
        "auto_seeded": status_counts["auto_seeded"],
        "draft": status_counts["draft"],
        "ready_for_strict_export": total > 0 and status_counts["draft"] == 0,
        "ready_ratio": (ready_count / total) if total else 0.0,
        "task_counts": dict(sorted(task_counts.items())),
        "verified_by_task": dict(sorted(verified_by_task.items())),
    }


def parse_tag_input(raw_text: str) -> list[str]:
    """Split comma/newline-separated dimension or feature tags cleanly without empty entries."""
    items: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"[,;\n]+", str(raw_text or "")):
        cleaned = " ".join(chunk.strip().split())
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        items.append(cleaned)
    return items


def _clean_ocr_dimension_text(raw_text: str, kind: str) -> str | None:
    text = " ".join(str(raw_text or "").strip().split())
    if not text:
        return None
    if kind == "linear":
        # Ignore bare decimals/integers equal to 0 or wildly noisy > 100000
        try:
            numeric = float(re.sub(r"[^0-9.\-+]", "", text.split()[0]))
        except (ValueError, IndexError):
            return None
        if numeric <= 0 or numeric > 100000:
            return None
    return text


def extract_dimension_candidates_from_ocr_words(
    words: list[dict[str, Any]],
    *,
    views: list[dict[str, Any]] | None = None,
    image_size_px: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Extract clean CAD dimension strings and hints from offline OCR word detections."""
    from .drawing_interpreter import (
        _dimension_annotations,
        _projection_convention,
        _text_lines,
    )

    lines = _text_lines(words)
    projection_hint = _projection_convention(lines)

    scale_hint: str | None = None
    filtered_lines: list[dict[str, Any]] = []
    for line in lines:
        line_text = str(line.get("text") or "")
        scale_match = _SCALE_CANDIDATE_RE.search(line_text)
        if scale_match:
            if scale_hint is None:
                scale_hint = re.sub(r"\s+", "", scale_match.group(1))
            stripped = _SCALE_CANDIDATE_RE.sub(" ", line_text).strip()
            if not stripped:
                continue
            cloned = dict(line)
            cloned["text"] = stripped
            filtered_lines.append(cloned)
        else:
            filtered_lines.append(line)

    interp_views: list[dict[str, Any]] = []
    for idx, view in enumerate(views or [], start=1):
        bbox = view.get("bbox_2d")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        interp_views.append({
            "view_id": str(view.get("view_id") or f"view-{idx:02d}"),
            "bbox_px": {
                "x": x1,
                "y": y1,
                "width": max(1.0, x2 - x1),
                "height": max(1.0, y2 - y1),
            },
        })

    if image_size_px is not None:
        img_w, img_h = image_size_px
    else:
        max_x = max((float(w.get("bbox_px", {}).get("x1", 0)) for w in words), default=800.0)
        max_y = max((float(w.get("bbox_px", {}).get("bottom", 0)) for w in words), default=600.0)
        img_w, img_h = int(max(1.0, max_x)), int(max(1.0, max_y))

    page_stub = {"width_px": img_w, "height_px": img_h}
    annotations = _dimension_annotations(filtered_lines, interp_views, page_stub)

    all_candidates: list[str] = []
    by_view: dict[str, list[str]] = {v["view_id"]: [] for v in interp_views}
    unassigned: list[str] = []
    tokens: list[dict[str, Any]] = []

    for ann in annotations:
        cleaned = _clean_ocr_dimension_text(
            ann.get("raw_text", ""),
            str(ann.get("dimension_type") or ""),
        )
        if not cleaned:
            continue
        if cleaned not in all_candidates:
            all_candidates.append(cleaned)
        cand_view_id = ann.get("candidate_view_id")
        if cand_view_id and cand_view_id in by_view:
            if cleaned not in by_view[cand_view_id]:
                by_view[cand_view_id].append(cleaned)
        else:
            if cleaned not in unassigned:
                unassigned.append(cleaned)

        box = ann.get("bbox_px") or {}
        if all(k in box for k in ("x0", "top", "x1", "bottom")):
            tok_box = _clamp_bbox_2d(
                [box["x0"], box["top"], box["x1"], box["bottom"]],
                max(2, int(img_w)),
                max(2, int(img_h)),
            )
            tokens.append({
                "text": cleaned,
                "bbox_2d": tok_box,
                "kind": str(ann.get("dimension_type") or "linear"),
                "candidate_view_id": cand_view_id,
            })

    return {
        "all_candidates": all_candidates,
        "by_view": by_view,
        "unassigned": unassigned,
        "tokens": tokens,
        "projection_hint": projection_hint,
        "scale_hint": scale_hint,
    }


def compute_canvas_fit_transform(
    img_w: int,
    img_h: int,
    canvas_w: int,
    canvas_h: int,
    *,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    padding: int = 16,
) -> tuple[float, float, float]:
    """Compute (scale, offset_x, offset_y) mapping original image px to canvas px."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Image dimensions must be positive.")
    avail_w = max(32.0, float(canvas_w) - 2.0 * padding)
    avail_h = max(32.0, float(canvas_h) - 2.0 * padding)
    base_scale = min(avail_w / float(img_w), avail_h / float(img_h))
    scale = max(0.05, base_scale * max(0.1, float(zoom)))
    drawn_w = float(img_w) * scale
    drawn_h = float(img_h) * scale
    offset_x = (float(canvas_w) - drawn_w) / 2.0 + float(pan_x)
    offset_y = (float(canvas_h) - drawn_h) / 2.0 + float(pan_y)
    return scale, offset_x, offset_y


def image_bbox_to_canvas(
    bbox_2d: list[Any],
    transform: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Map an image-pixel [x1, y1, x2, y2] box to canvas display coordinates."""
    scale, offset_x, offset_y = transform
    x1, y1, x2, y2 = (float(v) for v in bbox_2d)
    return (
        x1 * scale + offset_x,
        y1 * scale + offset_y,
        x2 * scale + offset_x,
        y2 * scale + offset_y,
    )


def canvas_bbox_to_image(
    canvas_bbox: tuple[float, float, float, float],
    transform: tuple[float, float, float],
    img_w: int,
    img_h: int,
) -> list[int]:
    """Convert canvas display coordinates back to clamped original-image [x1, y1, x2, y2]."""
    scale, offset_x, offset_y = transform
    if scale <= 0:
        raise ValueError("Transform scale must be positive.")
    cx1, cy1, cx2, cy2 = (float(v) for v in canvas_bbox)
    lx1, lx2 = min(cx1, cx2), max(cx1, cx2)
    ly1, ly2 = min(cy1, cy2), max(cy1, cy2)
    ix1 = (lx1 - offset_x) / scale
    iy1 = (ly1 - offset_y) / scale
    ix2 = (lx2 - offset_x) / scale
    iy2 = (ly2 - offset_y) / scale
    return _clamp_bbox_2d([ix1, iy1, ix2, iy2], int(img_w), int(img_h))


def hit_test_bbox_handle(
    cx: float,
    cy: float,
    canvas_bbox: tuple[float, float, float, float],
    *,
    handle_radius: float = 8.0,
) -> str | None:
    """Return resize handle ('nw','ne','sw','se','n','s','e','w'), 'move', or None."""
    x1, y1, x2, y2 = canvas_bbox
    mx = (x1 + x2) / 2.0
    my = (y1 + y2) / 2.0
    handles = (
        ("nw", x1, y1),
        ("ne", x2, y1),
        ("sw", x1, y2),
        ("se", x2, y2),
        ("n", mx, y1),
        ("s", mx, y2),
        ("w", x1, my),
        ("e", x2, my),
    )
    for name, hx, hy in handles:
        if abs(cx - hx) <= handle_radius and abs(cy - hy) <= handle_radius:
            return name
    if x1 <= cx <= x2 and y1 <= cy <= y2:
        return "move"
    return None


def infer_orthographic_view_roles(
    views: list[dict[str, Any]],
    projection_standard: str = "third_angle",
) -> list[str]:
    """Heuristically guess orthographic roles ('front', 'top', 'right', etc.) from layout."""
    if not views:
        return []
    if len(views) == 1:
        return ["front"]

    boxes: list[tuple[float, float, float, float]] = []
    for v in views:
        b = v.get("bbox_2d") or [0, 0, 10, 10]
        x1, y1, x2, y2 = (float(x) for x in b)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        boxes.append((x1 + w / 2.0, y1 + h / 2.0, w, h))

    # Anchor candidate: most orthogonal projections aligned (same row or column), tie-break by area
    def _anchor_score(idx: int) -> tuple[int, float]:
        ax, ay, aw, ah = boxes[idx]
        aligned_count = 0
        for j, (bx, by, bw, bh) in enumerate(boxes):
            if j == idx:
                continue
            same_col = abs(bx - ax) <= max(aw, bw) * 0.65
            same_row = abs(by - ay) <= max(ah, bh) * 0.65
            if same_col or same_row:
                aligned_count += 1
        return (aligned_count, aw * ah)

    anchor_idx = max(range(len(views)), key=_anchor_score)
    ax, ay, aw, ah = boxes[anchor_idx]
    roles = ["unknown"] * len(views)
    roles[anchor_idx] = "front"
    used_roles = {"front"}

    is_first = str(projection_standard or "").lower() == "first_angle"

    # Sort remaining views by proximity to anchor so primary views claim cardinal roles first
    other_indices = sorted(
        (i for i in range(len(views)) if i != anchor_idx),
        key=lambda i: math.hypot(boxes[i][0] - ax, boxes[i][1] - ay),
    )

    for idx in other_indices:
        bx, by, bw, bh = boxes[idx]
        dx = bx - ax
        dy = by - ay
        same_col = abs(dx) <= max(aw, bw) * 0.65
        same_row = abs(dy) <= max(ah, bh) * 0.65

        candidate: str | None = None
        if same_col and not same_row:
            if dy < 0:
                candidate = "bottom" if is_first else "top"
            else:
                candidate = "top" if is_first else "bottom"
        elif same_row and not same_col:
            if dx > 0:
                candidate = "left" if is_first else "right"
            else:
                candidate = "right" if is_first else "left"
        else:
            # Diagonal or secondary offset: pick dominant axis
            if abs(dy) >= abs(dx):
                candidate = ("bottom" if is_first else "top") if dy < 0 else ("top" if is_first else "bottom")
            else:
                candidate = ("left" if is_first else "right") if dx > 0 else ("right" if is_first else "left")

        if candidate in used_roles:
            if candidate in {"left", "right"} and "back" not in used_roles:
                candidate = "back"
            else:
                candidate = "auxiliary"
        roles[idx] = candidate
        used_roles.add(candidate)

    return roles


def estimate_geometry_feature_tags(
    gray_pixels: Any,
    *,
    bbox_2d: list[Any] | None = None,
    task: str = "orthographic_sheet",
) -> list[str]:
    """Deterministically pre-seed coarse 2D CAD feature tags from grayscale crop geometry."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        if task == "orthographic_sheet":
            return ["outer_profile"]
        if task == "section":
            return ["stepped_bore"]
        if task == "detail":
            return ["fillet"]
        return []

    arr = np.asarray(gray_pixels)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if arr.ndim != 2 or arr.size == 0:
        return []

    h_img, w_img = arr.shape[:2]
    if bbox_2d is not None and len(bbox_2d) == 4:
        x1, y1, x2, y2 = _clamp_bbox_2d(bbox_2d, w_img, h_img)
        roi = arr[y1:y2, x1:x2]
    else:
        roi = arr

    if roi.size == 0 or min(roi.shape[:2]) < 16:
        return []

    _, inv = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    roi_area = float(roi.shape[0] * roi.shape[1])
    has_outer = False
    has_circle_hole = False
    has_slot = False
    has_fillet_or_step = False

    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        if area < max(36.0, roi_area * 0.0015):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        perim = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
        aspect = max(w, h) / max(1.0, min(w, h))
        is_inner = hierarchy is not None and hierarchy[0][idx][3] != -1

        if not is_inner and area >= roi_area * 0.03:
            has_outer = True
        if circularity >= 0.72 and area < roi_area * 0.45 and 0.75 <= (w / max(1, h)) <= 1.33:
            has_circle_hole = True
        elif is_inner and aspect >= 2.2 and circularity >= 0.35:
            has_slot = True
        elif len(cv2.approxPolyDP(cnt, 0.015 * perim, True)) >= 6:
            has_fillet_or_step = True

    # Also detect prominent circles via HoughCircles for dashed/centerlined bore holes
    if not has_circle_hole:
        blurred = cv2.GaussianBlur(roi, (5, 5), 1.0)
        min_r = max(5, min(roi.shape[:2]) // 32)
        max_r = max(min_r + 2, min(roi.shape[:2]) // 3)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(12, min_r * 2),
            param1=100,
            param2=32,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None and circles.size > 0:
            has_circle_hole = True

    tags: list[str] = []
    if task == "orthographic_sheet":
        if has_outer or not has_circle_hole:
            tags.append("outer_profile")
        if has_circle_hole:
            tags.append("through_hole")
        if has_slot:
            tags.append("slot")
        if has_fillet_or_step and "fillet" not in tags:
            tags.append("fillet")
    elif task == "section":
        if has_circle_hole or has_outer:
            tags.append("stepped_bore")
        tags.append("wall_thickness")
        if has_fillet_or_step:
            tags.append("chamfer")
    elif task == "detail":
        if has_fillet_or_step:
            tags.append("fillet")
        if has_circle_hole:
            tags.append("o_ring_groove")
        if not tags:
            tags.append("stepped_edge")
    return tags


