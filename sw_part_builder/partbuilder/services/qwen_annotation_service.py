"""Service workflows for GUI-assisted Qwen2.5-VL-3B annotation and Colab export."""
from __future__ import annotations

from collections.abc import Callable
import copy
import json
from pathlib import Path
from typing import Any

from ..core.offline_ocr import get_offline_ocr_status, recognize_image_text
from ..core.qwen_dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    build_draft_annotation_from_metadata,
    export_qwen_jsonl_dataset,
    extract_dimension_candidates_from_ocr_words,
    load_qwen_annotation_records,
    prepare_qwen_draft_annotations,
    save_qwen_annotation_record,
    summarize_qwen_records,
    validate_qwen_annotation,
)
from .batch_dataset import DEFAULT_OUTPUT_DIR as DEFAULT_QWEN_DATASET_DIR


def _annotations_root(dataset_root: Path, annotations_dir: Path | None = None) -> Path:
    if annotations_dir is not None:
        return Path(annotations_dir).resolve()
    return dataset_root / "qwen_annotations" / "drafts"


def open_qwen_dataset_folder(
    dataset_dir: str | Path,
    *,
    auto_seed: bool = True,
    include_section: bool = True,
    include_detail: bool = True,
    include_isometric: bool = True,
    iso_limit: int = 30,
) -> dict[str, Any]:
    """Open an orthographic_v1 dataset folder, seed missing drafts, and load records."""
    dataset_root = Path(dataset_dir).expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {dataset_root}")

    metadata_dir = dataset_root / "metadata"
    annotations_dir = _annotations_root(dataset_root)

    if not metadata_dir.is_dir() and not annotations_dir.is_dir():
        raise FileNotFoundError(
            "Selected folder is not a recognized ALIA dataset folder (expected a "
            f"'metadata' or 'qwen_annotations/drafts' subfolder inside {dataset_root})."
        )

    seed_summary: dict[str, Any] | None = None
    if auto_seed and metadata_dir.is_dir():
        seed_summary = prepare_qwen_draft_annotations(
            dataset_root,
            output_dir=dataset_root / "qwen_annotations",
            include_section=include_section,
            include_detail=include_detail,
            include_isometric=include_isometric,
            iso_limit=iso_limit,
            overwrite=False,
        )

    records = load_qwen_annotation_records(annotations_dir)
    if not records:
        raise ValueError(
            f"No Qwen annotation drafts were found or generated under {annotations_dir}."
        )

    return {
        "dataset_dir": dataset_root,
        "annotations_dir": annotations_dir,
        "export_dir": dataset_root / "qwen_export",
        "seed_summary": seed_summary,
        "summary": summarize_qwen_records(records),
        "records": records,
    }


def regenerate_single_draft_from_metadata(
    image_id: str,
    dataset_dir: str | Path,
    annotations_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild one draft annotation record directly from its batch metadata JSON."""
    dataset_root = Path(dataset_dir).resolve()
    meta_path = dataset_root / "metadata" / f"{image_id}.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rebuilt = build_draft_annotation_from_metadata(meta, dataset_root)
    if rebuilt is None:
        raise ValueError(
            f"Metadata for '{image_id}' cannot be seeded as a Qwen training draft."
        )
    ann_root = _annotations_root(dataset_root, Path(annotations_dir) if annotations_dir else None)
    save_qwen_annotation_record(rebuilt, ann_root)
    return rebuilt


def save_annotation_record(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    annotations_dir: str | Path | None = None,
    mark_verified: bool = False,
) -> tuple[bool, list[str], Path | None]:
    """Validate and save one annotation record, optionally promoting it to verified."""
    dataset_root = Path(dataset_dir).resolve()
    ann_root = _annotations_root(
        dataset_root,
        Path(annotations_dir) if annotations_dir else None,
    )
    candidate = copy.deepcopy(record)
    if mark_verified:
        candidate["review_status"] = "verified"

    errors = validate_qwen_annotation(
        candidate,
        dataset_root,
        require_verified=mark_verified,
    )
    if errors:
        return False, errors, None

    saved_path = save_qwen_annotation_record(candidate, ann_root)
    record["review_status"] = candidate["review_status"]
    return True, [], saved_path


def _merge_dimension_list(
    existing: list[Any],
    candidates: list[str],
    *,
    overwrite_existing: bool = False,
) -> tuple[list[str], int]:
    base = [] if overwrite_existing else [str(v) for v in existing if str(v).strip()]
    seen = set(base)
    added = 0
    for item in candidates:
        if item not in seen:
            seen.add(item)
            base.append(item)
            added += 1
    return base, added


def prefill_ocr_dimensions_for_record(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Run local Tesseract OCR on one crop and merge dimension candidates into target."""
    task = str(record.get("task") or "")
    if task == "isometric":
        return {
            "status": "skipped",
            "added_count": 0,
            "all_candidates": [],
            "unassigned": [],
            "message": "Isometric negative-guard samples do not require 2D sketch dimensions.",
        }

    dataset_root = Path(dataset_dir).resolve()
    rel_path = str(record.get("image_rel_path") or "")
    img_path = dataset_root / rel_path
    if not img_path.is_file():
        return {
            "status": "missing_image",
            "added_count": 0,
            "all_candidates": [],
            "unassigned": [],
            "error": f"Image file not found: {img_path}",
        }

    ocr_status = get_offline_ocr_status()
    if ocr_status.get("status") != "available":
        return {
            "status": ocr_status.get("status", "unavailable"),
            "added_count": 0,
            "all_candidates": [],
            "unassigned": [],
            "error": ocr_status.get("error", "Offline OCR is unavailable."),
        }

    from PIL import Image

    with Image.open(img_path) as source:
        gray = source.convert("L")
        img_size = gray.size
        words, recog_status = recognize_image_text(gray)

    if recog_status.get("status") != "available":
        return {
            "status": recog_status.get("status", "recognition_error"),
            "added_count": 0,
            "all_candidates": [],
            "unassigned": [],
            "error": recog_status.get("error", "OCR recognition failed."),
        }

    target = record.setdefault("target", {})
    views = target.get("views") if task == "orthographic_sheet" else None
    extracted = extract_dimension_candidates_from_ocr_words(
        words,
        views=views,
        image_size_px=img_size,
    )

    added_total = 0
    if task == "orthographic_sheet":
        view_list = target.get("views") or []
        if len(view_list) == 1:
            combined = list(
                dict.fromkeys(
                    extracted["all_candidates"] + extracted["unassigned"]
                )
            )
            merged, added = _merge_dimension_list(
                view_list[0].get("dimensions") or [],
                combined,
                overwrite_existing=overwrite_existing,
            )
            view_list[0]["dimensions"] = merged
            added_total += added
            extracted["unassigned"] = []
        else:
            for view in view_list:
                vid = str(view.get("view_id") or "")
                view_cands = extracted["by_view"].get(vid, [])
                merged, added = _merge_dimension_list(
                    view.get("dimensions") or [],
                    view_cands,
                    overwrite_existing=overwrite_existing,
                )
                view["dimensions"] = merged
                added_total += added
        if (
            target.get("projection_standard") in {None, "", "unknown"}
            and extracted.get("projection_hint") in {"first", "third"}
        ):
            target["projection_standard"] = (
                "first_angle" if extracted["projection_hint"] == "first" else "third_angle"
            )
    elif task in {"section", "detail"}:
        merged, added = _merge_dimension_list(
            target.get("dimensions") or [],
            extracted["all_candidates"],
            overwrite_existing=overwrite_existing,
        )
        target["dimensions"] = merged
        added_total += added
        if not target.get("scale") and extracted.get("scale_hint"):
            target["scale"] = extracted["scale_hint"]

    return {
        "status": "ok",
        "added_count": added_total,
        "all_candidates": extracted["all_candidates"],
        "unassigned": extracted["unassigned"],
        "projection_hint": extracted["projection_hint"],
        "scale_hint": extracted["scale_hint"],
    }


def prefill_ocr_dimensions_for_dataset(
    records: list[dict[str, Any]],
    dataset_dir: str | Path,
    *,
    annotations_dir: str | Path | None = None,
    only_drafts: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run offline OCR dimension pre-fill across eligible records and persist updates."""
    ocr_status = get_offline_ocr_status()
    if ocr_status.get("status") != "available":
        return {
            "status": ocr_status.get("status", "unavailable"),
            "processed": 0,
            "updated_records": 0,
            "added_dimensions": 0,
            "error": ocr_status.get("error", "Offline Tesseract OCR is not available."),
        }

    dataset_root = Path(dataset_dir).resolve()
    ann_root = _annotations_root(
        dataset_root,
        Path(annotations_dir) if annotations_dir else None,
    )

    eligible = [
        rec for rec in records
        if str(rec.get("task") or "") in {"orthographic_sheet", "section", "detail"}
        and (not only_drafts or str(rec.get("review_status") or "draft") == "draft")
    ]
    updated_records = 0
    added_dimensions = 0

    for idx, rec in enumerate(eligible, start=1):
        image_id = str(rec.get("image_id") or "")
        if progress_callback:
            progress_callback(f"OCR pre-fill {idx}/{len(eligible)}: {image_id}")
        result = prefill_ocr_dimensions_for_record(rec, dataset_root, overwrite_existing=False)
        if result.get("status") == "ok" and result.get("added_count", 0) > 0:
            save_qwen_annotation_record(rec, ann_root)
            updated_records += 1
            added_dimensions += int(result["added_count"])

    return {
        "status": "ok",
        "processed": len(eligible),
        "updated_records": updated_records,
        "added_dimensions": added_dimensions,
    }


def export_dataset_for_colab(
    annotations_dir: str | Path,
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    require_verified: bool = True,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> dict[str, Any]:
    """Validate annotations and write Colab-ready train/val/test JSONL + resized PNGs."""
    return export_qwen_jsonl_dataset(
        annotations_dir,
        dataset_dir,
        output_dir,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        require_verified=require_verified,
        resize_images=True,
    )
