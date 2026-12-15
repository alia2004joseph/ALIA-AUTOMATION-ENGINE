"""Service workflows for GUI-assisted Qwen2.5-VL-3B annotation, auto-pre-annotation, source PDF lookup, and Colab export."""
from __future__ import annotations

from collections.abc import Callable
import copy
import json
from pathlib import Path
from typing import Any

from ..core.annotation_schema_v2 import (
    SCHEMA_VERSION_V2,
    build_v2_envelope_from_record,
    classify_safe_feature_candidates,
    detect_projection_evidence,
    extract_coordinate_context,
    is_legacy_v1_record,
    parse_structured_dimension,
    sync_legacy_target_from_v2,
)
from ..core.offline_ocr import get_offline_ocr_status, recognize_image_text
from ..core.qwen_dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    FULL_SHEET_MAX_PIXELS,
    build_draft_annotation_from_metadata,
    estimate_geometry_feature_tags,
    export_qwen_jsonl_dataset,
    extract_dimension_candidates_from_ocr_words,
    infer_orthographic_view_roles,
    load_qwen_annotation_records,
    prepare_qwen_draft_annotations,
    save_qwen_annotation_record,
    suggest_orthographic_view_roles,
    summarize_qwen_records,
    validate_qwen_annotation,
)
from .batch_dataset import DEFAULT_OUTPUT_DIR as DEFAULT_QWEN_DATASET_DIR


def _annotations_root(dataset_root: Path, annotations_dir: Path | None = None) -> Path:
    if annotations_dir is not None:
        return Path(annotations_dir).resolve()
    return dataset_root / "qwen_annotations" / "drafts"


def _token_cache_dir(dataset_root: Path) -> Path:
    return dataset_root / "qwen_annotations" / ".token_cache"


def _studio_config_path(dataset_root: Path) -> Path:
    return dataset_root / "qwen_annotations" / "studio_config.json"


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def resolve_source_input_dir(dataset_dir: str | Path) -> Path | None:
    """Resolve the original source drawings root folder from studio config or extraction_report.json."""
    dataset_root = Path(dataset_dir).expanduser().resolve()
    cfg = _read_json_safe(_studio_config_path(dataset_root))
    if cfg and cfg.get("source_input_dir"):
        cand = Path(str(cfg["source_input_dir"])).expanduser()
        if cand.is_dir():
            return cand.resolve()

    report = _read_json_safe(dataset_root / "metadata" / "extraction_report.json")
    if report and report.get("input_directory"):
        cand = Path(str(report["input_directory"])).expanduser()
        if cand.is_dir():
            return cand.resolve()
    return None


def save_source_input_dir(dataset_dir: str | Path, source_dir: str | Path) -> Path:
    """Remember a user-selected source PDF/drawings root for side-by-side preview."""
    dataset_root = Path(dataset_dir).expanduser().resolve()
    cfg_path = _studio_config_path(dataset_root)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = _read_json_safe(cfg_path) or {}
    resolved = Path(source_dir).expanduser().resolve()
    cfg["source_input_dir"] = str(resolved)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return resolved


def load_image_metadata_context(image_id: str, dataset_dir: str | Path) -> dict[str, Any]:
    """Load source file, page number, and crop coordinates for an image from metadata/."""
    dataset_root = Path(dataset_dir).resolve()
    meta = _read_json_safe(dataset_root / "metadata" / f"{image_id}.json") or {}
    return {
        "image_id": image_id,
        "source_filename": str(meta.get("source_filename") or ""),
        "source_reference": str(meta.get("source_reference") or ""),
        "page_number": int(meta.get("page_number") or 1),
        "crop_coordinates": meta.get("crop_coordinates") or None,
        "original_image_dimensions": meta.get("original_image_dimensions") or None,
    }


def resolve_source_file_for_image(
    meta_ctx: dict[str, Any],
    source_root: str | Path | None,
) -> Path | None:
    """Locate the original PDF or raster drawing file corresponding to a metadata record."""
    if source_root is None:
        return None
    root = Path(source_root).expanduser()
    if not root.is_dir():
        return None

    rel_ref = str(meta_ctx.get("source_reference") or "").strip()
    if rel_ref:
        cand = Path(rel_ref)
        if not cand.is_absolute():
            cand = root / rel_ref
        if cand.is_file():
            return cand.resolve()

    filename = str(meta_ctx.get("source_filename") or "").strip()
    if filename:
        direct = root / filename
        if direct.is_file():
            return direct.resolve()
        for found in root.rglob(filename):
            if found.is_file():
                return found.resolve()
    return None


def _map_pdf_words_to_crop_px(
    raw_words: list[dict[str, Any]],
    *,
    page_width_pt: float,
    page_height_pt: float,
    orig_w: int,
    orig_h: int,
    crop_coords: dict[str, Any] | None,
    region_pt: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Transform pdfplumber page words into crop-relative pixel boxes matching Qwen crop."""
    if page_width_pt <= 0 or page_height_pt <= 0 or orig_w <= 0 or orig_h <= 0:
        return []

    if region_pt is not None:
        rx0, rtop, rx1, rbottom = region_pt
        rw = max(1e-6, rx1 - rx0)
        rh = max(1e-6, rbottom - rtop)
    else:
        rx0, rtop, rw, rh = 0.0, 0.0, page_width_pt, page_height_pt

    sx = float(orig_w) / rw
    sy = float(orig_h) / rh
    cx = float((crop_coords or {}).get("x", 0.0))
    cy = float((crop_coords or {}).get("y", 0.0))
    cw = float((crop_coords or {}).get("width", orig_w))
    ch = float((crop_coords or {}).get("height", orig_h))

    mapped: list[dict[str, Any]] = []
    for word in raw_words:
        text = str(word.get("text") or "").strip()
        if not text:
            continue
        x0 = (float(word["x0"]) - rx0) * sx - cx
        top = (float(word["top"]) - rtop) * sy - cy
        x1 = (float(word["x1"]) - rx0) * sx - cx
        bottom = (float(word["bottom"]) - rtop) * sy - cy
        if x1 < -12 or bottom < -12 or x0 > cw + 12 or top > ch + 12:
            continue
        mapped.append({
            "text": text,
            "bbox_px": {
                "x0": max(0.0, x0),
                "top": max(0.0, top),
                "x1": min(cw, max(x0 + 1.0, x1)),
                "bottom": min(ch, max(top + 1.0, bottom)),
            },
            "recognition_method": "native_pdf_text_pattern",
        })
    return mapped


def _matching_embedded_region_pt(
    page: Any,
    orig_w: int,
    orig_h: int,
) -> tuple[float, float, float, float] | None:
    """Return placed PDF box (x0, top, x1, bottom) if orig_w×orig_h matches an embedded image."""
    for img in getattr(page, "images", None) or []:
        srcsize = img.get("srcsize") or (0, 0)
        if len(srcsize) != 2:
            continue
        if abs(int(srcsize[0]) - orig_w) <= 2 and abs(int(srcsize[1]) - orig_h) <= 2:
            return (
                float(img.get("x0", 0.0)),
                float(img.get("top", 0.0)),
                float(img.get("x1", page.width)),
                float(img.get("bottom", page.height)),
            )
    return None


def load_source_page_reference(
    image_id: str,
    dataset_dir: str | Path,
    *,
    source_root: str | Path | None = None,
    render_dpi: int = 150,
    include_image: bool = True,
) -> dict[str, Any]:
    """Load the original PDF/raster drawing page + crop highlight rectangle + native PDF words."""
    dataset_root = Path(dataset_dir).resolve()
    resolved_root = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_root)
    meta_ctx = load_image_metadata_context(image_id, dataset_root)
    src_path = resolve_source_file_for_image(meta_ctx, resolved_root)
    page_num = int(meta_ctx.get("page_number") or 1)
    crop_coords = meta_ctx.get("crop_coordinates")
    orig_dims = meta_ctx.get("original_image_dimensions") or {}
    orig_w = int(orig_dims.get("width") or 0)
    orig_h = int(orig_dims.get("height") or 0)

    if src_path is None:
        return {
            "status": "missing_source",
            "source_path": None,
            "source_filename": meta_ctx.get("source_filename", ""),
            "page_number": page_num,
            "image": None,
            "crop_bbox_on_page": None,
            "native_words_in_crop": [],
            "error": (
                f"Original drawing '{meta_ctx.get('source_filename') or image_id}' not found. "
                "Click 'Source PDFs...' to point to your drawings folder."
            ),
        }

    try:
        if src_path.suffix.lower() == ".pdf":
            import pdfplumber

            with pdfplumber.open(src_path) as pdf:
                if not pdf.pages:
                    raise ValueError("PDF has 0 pages.")
                p_idx = max(0, min(len(pdf.pages) - 1, page_num - 1))
                page = pdf.pages[p_idx]
                raw_words = page.extract_words(
                    keep_blank_chars=False,
                    x_tolerance=2,
                    y_tolerance=2,
                ) or []
                embedded_region = (
                    _matching_embedded_region_pt(page, orig_w, orig_h)
                    if orig_w > 0 and orig_h > 0
                    else None
                )
                native_words = _map_pdf_words_to_crop_px(
                    raw_words,
                    page_width_pt=float(page.width),
                    page_height_pt=float(page.height),
                    orig_w=orig_w,
                    orig_h=orig_h,
                    crop_coords=crop_coords,
                    region_pt=embedded_region,
                )

                page_image = None
                crop_bbox_on_page = None
                if include_image:
                    rendered = page.to_image(resolution=render_dpi).original.convert("RGB")
                    rw, rh = rendered.size
                    page_image = rendered
                    if crop_coords and orig_w > 0 and orig_h > 0:
                        cx = float(crop_coords.get("x", 0.0))
                        cy = float(crop_coords.get("y", 0.0))
                        cw = float(crop_coords.get("width", 0.0))
                        ch = float(crop_coords.get("height", 0.0))
                        if embedded_region is not None:
                            rx0, rtop, rx1, rbottom = embedded_region
                            sx_pt = (rx1 - rx0) / float(orig_w)
                            sy_pt = (rbottom - rtop) / float(orig_h)
                            x1_pt = rx0 + cx * sx_pt
                            y1_pt = rtop + cy * sy_pt
                            x2_pt = rx0 + (cx + cw) * sx_pt
                            y2_pt = rtop + (cy + ch) * sy_pt
                            crop_bbox_on_page = [
                                int(round(x1_pt * rw / float(page.width))),
                                int(round(y1_pt * rh / float(page.height))),
                                int(round(x2_pt * rw / float(page.width))),
                                int(round(y2_pt * rh / float(page.height))),
                            ]
                        else:
                            crop_bbox_on_page = [
                                int(round(cx * rw / float(orig_w))),
                                int(round(cy * rh / float(orig_h))),
                                int(round((cx + cw) * rw / float(orig_w))),
                                int(round((cy + ch) * rh / float(orig_h))),
                            ]
            return {
                "status": "ok",
                "source_path": src_path,
                "source_filename": src_path.name,
                "page_number": page_num,
                "image": page_image,
                "crop_bbox_on_page": crop_bbox_on_page,
                "native_words_in_crop": native_words,
            }

        # Raster source drawing
        from PIL import Image

        page_image = None
        crop_bbox_on_page = None
        if include_image:
            with Image.open(src_path) as src:
                page_image = src.convert("RGB")
            if crop_coords:
                cx = int(round(float(crop_coords.get("x", 0.0))))
                cy = int(round(float(crop_coords.get("y", 0.0))))
                cw = int(round(float(crop_coords.get("width", 0.0))))
                ch = int(round(float(crop_coords.get("height", 0.0))))
                crop_bbox_on_page = [cx, cy, cx + cw, cy + ch]
        return {
            "status": "ok",
            "source_path": src_path,
            "source_filename": src_path.name,
            "page_number": page_num,
            "image": page_image,
            "crop_bbox_on_page": crop_bbox_on_page,
            "native_words_in_crop": [],
        }
    except Exception as exc:
        return {
            "status": "error",
            "source_path": src_path,
            "source_filename": src_path.name,
            "page_number": page_num,
            "image": None,
            "crop_bbox_on_page": None,
            "native_words_in_crop": [],
            "error": str(exc),
        }


def load_cached_token_info(image_id: str, dataset_dir: str | Path) -> dict[str, Any]:
    """Load cached clickable dimension token boxes & auto-annotation marker."""
    cache_path = _token_cache_dir(Path(dataset_dir).resolve()) / f"{image_id}.json"
    return _read_json_safe(cache_path) or {}


def save_cached_token_info(
    image_id: str,
    dataset_dir: str | Path,
    payload: dict[str, Any],
) -> Path:
    cache_dir = _token_cache_dir(Path(dataset_dir).resolve())
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{image_id}.json"
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cache_path


def open_qwen_dataset_folder(
    dataset_dir: str | Path,
    *,
    auto_seed: bool = True,
    include_section: bool = True,
    include_detail: bool = True,
    include_isometric: bool = True,
    iso_limit: int = 30,
) -> dict[str, Any]:
    """Open an orthographic_v1 dataset folder, seed missing drafts, and load records compatibly into v2 runtime form."""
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

    raw_records = load_qwen_annotation_records(annotations_dir)
    if not raw_records:
        raise ValueError(
            f"No Qwen annotation drafts were found or generated under {annotations_dir}."
        )

    records: list[dict[str, Any]] = []
    for raw_rec in raw_records:
        img_id = str(raw_rec.get("image_id") or "")
        meta = _read_json_safe(metadata_dir / f"{img_id}.json")
        # Wrap compatibly in runtime without mutating legacy v1 files on disk until edited/saved
        records.append(build_v2_envelope_from_record(raw_rec, metadata=meta, mark_legacy_flag=True))

    return {
        "dataset_dir": dataset_root,
        "annotations_dir": annotations_dir,
        "export_dir": dataset_root / "qwen_export",
        "source_input_dir": resolve_source_input_dir(dataset_root),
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
    """Validate and save one annotation record as Schema v2.0, preserving v1 provenance."""
    dataset_root = Path(dataset_dir).resolve()
    ann_root = _annotations_root(
        dataset_root,
        Path(annotations_dir) if annotations_dir else None,
    )
    meta = _read_json_safe(dataset_root / "metadata" / f"{record.get('image_id', '')}.json")
    was_legacy = bool(record.get("_is_legacy_v1")) or is_legacy_v1_record(record)
    legacy_ver = record.get("_legacy_schema_version", record.get("schema_version", 1))

    candidate = build_v2_envelope_from_record(copy.deepcopy(record), metadata=meta, mark_legacy_flag=False)
    candidate["schema_version"] = SCHEMA_VERSION_V2
    if was_legacy:
        candidate.setdefault("legacy_migrated_from", legacy_ver)

    if mark_verified:
        candidate["review_status"] = "verified"
        drawing_blk = candidate.setdefault("drawing", {})
        proj_std = str(drawing_blk.get("projection_standard") or "unknown")
        drawing_blk["projection_status"] = "verified" if proj_std != "unknown" else "unresolved"
        for v in candidate.get("views") or []:
            if isinstance(v, dict):
                v["verification_status"] = "verified"
                if str(v.get("view_role") or "unknown") != "unknown":
                    v["role_status"] = "verified"
        for g in candidate.get("geometry") or []:
            if isinstance(g, dict) and str(g.get("verification_status") or "") in {"detected", "suggested", "reviewed"}:
                g["verification_status"] = "verified"
        for d in candidate.get("dimensions") or []:
            if isinstance(d, dict) and str(d.get("verification_status") or "") in {"reviewed", "verified"}:
                d["verification_status"] = "verified"

    sync_legacy_target_from_v2(candidate)

    errors = validate_qwen_annotation(
        candidate,
        dataset_root,
        require_verified=mark_verified,
    )
    if errors:
        return False, errors, None

    saved_path = save_qwen_annotation_record(candidate, ann_root)
    # Sync updated canonical fields back onto live runtime record
    record.clear()
    record.update(candidate)
    record["_is_legacy_v1"] = False
    return True, [], saved_path


def _merge_list_unique(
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


def _run_upscaled_offline_ocr(gray_img: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run offline Tesseract OCR with automatic 2x/3x upscaling on small CAD crops."""
    ocr_status = get_offline_ocr_status()
    if ocr_status.get("status") != "available" or gray_img is None:
        return [], ocr_status

    w, h = gray_img.size
    min_dim = min(w, h)
    scale = 3 if min_dim < 300 else (2 if min_dim < 600 else 1)

    ocr_pil = gray_img
    try:
        if scale > 1:
            from PIL import Image

            resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)
            ocr_pil = gray_img.resize((w * scale, h * scale), resample)
        words, recog_status = recognize_image_text(ocr_pil)
    finally:
        if ocr_pil is not gray_img:
            ocr_pil.close()

    if recog_status.get("status") not in {"completed", "available"}:
        return [], recog_status

    if scale == 1:
        return words, recog_status

    scaled_words: list[dict[str, Any]] = []
    for word in words:
        wb = word.get("bbox_px")
        if not wb:
            scaled_words.append(word)
            continue
        scaled_words.append({
            **word,
            "bbox_px": {
                "x0": float(wb["x0"]) / scale,
                "top": float(wb["top"]) / scale,
                "x1": float(wb["x1"]) / scale,
                "bottom": float(wb["bottom"]) / scale,
            },
        })
    return scaled_words, recog_status


def _collect_words_for_record(
    record: dict[str, Any],
    dataset_root: Path,
    *,
    source_root: Path | None = None,
) -> tuple[list[dict[str, Any]], tuple[int, int] | None, Any, str]:
    """Return (word_boxes, img_size, gray_image_or_none, source_tag)."""
    image_id = str(record.get("image_id") or "")
    rel_path = str(record.get("image_rel_path") or "")
    img_path = dataset_root / rel_path
    gray_img = None
    img_size: tuple[int, int] | None = None

    if img_path.is_file():
        from PIL import Image

        with Image.open(img_path) as source:
            gray_img = source.convert("L")
            img_size = gray_img.size

    # Prefer native PDF text when it yields real dimension candidates inside the crop
    native_words: list[dict[str, Any]] = []
    if source_root is not None:
        ref = load_source_page_reference(
            image_id,
            dataset_root,
            source_root=source_root,
            include_image=False,
        )
        native_words = list(ref.get("native_words_in_crop") or [])

    if native_words:
        native_probe = extract_dimension_candidates_from_ocr_words(
            native_words,
            image_size_px=img_size,
        )
        if native_probe.get("tokens"):
            return native_words, img_size, gray_img, "pdf_native"

    # Fallback to offline Tesseract OCR (handles raster PDFs / embedded CAD screenshots)
    if gray_img is not None:
        words, recog_status = _run_upscaled_offline_ocr(gray_img)
        if recog_status.get("status") in {"completed", "available"}:
            return words, img_size, gray_img, "offline_ocr"

    if native_words:
        return native_words, img_size, gray_img, "pdf_native"

    return [], img_size, gray_img, "none"


def _build_ocr_suppress_boxes(
    tokens: list[dict[str, Any]],
    recovered_words: list[dict[str, Any]],
    image_size_px: tuple[int, int],
) -> list[list[float]]:
    """Collect text bounding boxes inside the crop so OCR text is masked before contour analysis."""
    suppress_boxes: list[list[float]] = []
    img_w = max(1.0, float(image_size_px[0]))
    img_h = max(1.0, float(image_size_px[1]))
    for tok in tokens:
        tb = tok.get("bbox_2d")
        if isinstance(tb, list) and len(tb) == 4:
            suppress_boxes.append([float(v) for v in tb])
    for rw in recovered_words:
        rb = rw.get("bbox_px")
        if isinstance(rb, dict) and all(k in rb for k in ("x0", "top", "x1", "bottom")):
            rw_w = float(rb["x1"]) - float(rb["x0"])
            rw_h = float(rb["bottom"]) - float(rb["top"])
            if 0.0 < rw_w <= img_w * 0.35 and 0.0 < rw_h <= img_h * 0.25:
                suppress_boxes.append([
                    float(rb["x0"]),
                    float(rb["top"]),
                    float(rb["x1"]),
                    float(rb["bottom"]),
                ])
    return suppress_boxes


def _words_near_bbox(
    words: list[dict[str, Any]],
    bbox_2d: list[Any] | None,
    *,
    pad: float = 32.0,
) -> list[dict[str, Any]]:
    if not words or not isinstance(bbox_2d, list) or len(bbox_2d) != 4:
        return list(words or [])
    x1, y1, x2, y2 = (float(v) for v in bbox_2d)
    kept: list[dict[str, Any]] = []
    for word in words:
        box = word.get("bbox_px") or word.get("bbox_pt") or {}
        if not box:
            continue
        cx = (float(box.get("x0", 0.0)) + float(box.get("x1", 0.0))) / 2.0
        cy = (float(box.get("top", 0.0)) + float(box.get("bottom", 0.0))) / 2.0
        if (x1 - pad) <= cx <= (x2 + pad) and (y1 - pad) <= cy <= (y2 + pad):
            kept.append(word)
    return kept


def _upgrade_dimensions_with_recovered_symbols(
    existing: list[Any],
    candidates: list[str],
) -> tuple[list[str], int]:
    """Upgrade bare v1/v2 numeric dims (e.g. '250' -> 'Ø250') and append newly recovered callouts."""
    result = [str(item).strip() for item in existing if str(item).strip()]
    changes = 0
    cand_set = {c for c in candidates if str(c).strip()}

    upgraded: list[str] = []
    seen: set[str] = set()
    for item in result:
        replacement = item
        if f"Ø{item}" in cand_set:
            replacement = f"Ø{item}"
        elif f"±{item}" in cand_set:
            replacement = f"±{item}"
        elif f"{item}°" in cand_set:
            replacement = f"{item}°"
        if replacement != item:
            changes += 1
        if replacement not in seen:
            seen.add(replacement)
            upgraded.append(replacement)

    for cand in candidates:
        c = str(cand).strip()
        if not c or c in seen:
            continue
        if (
            c.startswith(("Ø", "C", "↧", "CBORE", "CSK", "±"))
            or "°" in c
            or "x" in c.lower()
            or "×" in c
        ):
            seen.add(c)
            upgraded.append(c)
            changes += 1
    return upgraded, changes


def prefill_ocr_dimensions_for_record(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    source_root: str | Path | None = None,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Extract PDF-native or offline OCR dimension candidates with clickable token boxes."""
    task = str(record.get("task") or "")
    image_id = str(record.get("image_id") or "")
    if task == "isometric":
        return {
            "status": "skipped",
            "added_count": 0,
            "all_candidates": [],
            "unassigned": [],
            "tokens": [],
            "message": "Isometric negative-guard samples do not require 2D sketch dimensions.",
        }

    dataset_root = Path(dataset_dir).resolve()
    resolved_source = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_root)

    words, img_size, gray_img, word_source = _collect_words_for_record(
        record, dataset_root, source_root=resolved_source
    )
    try:
        if word_source == "none":
            ocr_status = get_offline_ocr_status()
            if ocr_status.get("status") != "available":
                return {
                    "status": ocr_status.get("status", "unavailable"),
                    "added_count": 0,
                    "all_candidates": [],
                    "unassigned": [],
                    "tokens": [],
                    "error": ocr_status.get("error", "Offline OCR and native PDF text unavailable."),
                }

        target = record.setdefault("target", {})
        views = target.get("views") if task == "orthographic_sheet" else None
        extracted = extract_dimension_candidates_from_ocr_words(
            words,
            views=views,
            image_size_px=img_size,
            gray_image=gray_img,
        )
    finally:
        if gray_img is not None:
            gray_img.close()

    tokens = list(extracted.get("tokens") or [])
    for tok in tokens:
        tok["source"] = word_source

    save_cached_token_info(
        image_id,
        dataset_root,
        {
            "image_id": image_id,
            "word_source": word_source,
            "tokens": tokens,
            "unassigned": list(extracted.get("unassigned") or []),
            "projection_hint": extracted.get("projection_hint"),
            "scale_hint": extracted.get("scale_hint"),
            "auto_annotated": word_source != "none",
            "auto_annotate_version": 2,
        },
    )

    added_total = 0
    if task == "orthographic_sheet":
        view_list = target.get("views") or []
        if len(view_list) == 1:
            combined = list(dict.fromkeys(extracted["all_candidates"] + extracted["unassigned"]))
            merged, added = _merge_list_unique(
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
                merged, added = _merge_list_unique(
                    view.get("dimensions") or [],
                    view_cands,
                    overwrite_existing=overwrite_existing,
                )
                view["dimensions"] = merged
                added_total += added
        coord_ctx = extract_coordinate_context(record)
        record.setdefault("coordinate_context", coord_ctx)
        default_vid = (
            str(view_list[0].get("view_id") or "view-01")
            if (task == "orthographic_sheet" and len(view_list) == 1)
            else ("view-01" if task in {"section", "detail"} else None)
        )
        struct_dims, _ = _merge_structured_dimensions(
            list(record.get("dimensions") or []),
            tokens,
            extracted["all_candidates"],
            coord_ctx=coord_ctx,
            default_view_id=default_vid,
            word_source=word_source,
            overwrite_existing=overwrite_existing,
        )
        record["dimensions"] = struct_dims
        if (
            target.get("projection_standard") in {None, "", "unknown"}
            and extracted.get("projection_hint") in {"first", "third"}
        ):
            proj_std = "first_angle" if extracted["projection_hint"] == "first" else "third_angle"
            target["projection_standard"] = proj_std
            drawing_blk = record.setdefault("drawing", {})
            drawing_blk["projection_standard"] = proj_std
            drawing_blk["projection_status"] = "explicit"
    elif task in {"section", "detail"}:
        merged, added = _merge_list_unique(
            target.get("dimensions") or [],
            extracted["all_candidates"],
            overwrite_existing=overwrite_existing,
        )
        target["dimensions"] = merged
        added_total += added
        if not target.get("scale") and extracted.get("scale_hint"):
            target["scale"] = extracted["scale_hint"]
        coord_ctx = extract_coordinate_context(record)
        record.setdefault("coordinate_context", coord_ctx)
        struct_dims, _ = _merge_structured_dimensions(
            list(record.get("dimensions") or []),
            tokens,
            extracted["all_candidates"],
            coord_ctx=coord_ctx,
            default_view_id="view-01",
            word_source=word_source,
            overwrite_existing=overwrite_existing,
        )
        record["dimensions"] = struct_dims

    return {
        "status": "ok",
        "word_source": word_source,
        "added_count": added_total,
        "all_candidates": extracted["all_candidates"],
        "unassigned": extracted["unassigned"],
        "tokens": tokens,
        "projection_hint": extracted["projection_hint"],
        "scale_hint": extracted["scale_hint"],
    }


def _merge_structured_dimensions(
    existing_dims: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    cand_strings: list[str],
    *,
    coord_ctx: dict[str, Any],
    default_view_id: str | None,
    word_source: str,
    overwrite_existing: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Merge OCR/PDF detected dimension tokens into Schema v2.0 structured dimensions without overwriting verified links."""
    base = [] if overwrite_existing else [copy.deepcopy(d) for d in existing_dims if isinstance(d, dict)]
    by_text: dict[str, dict[str, Any]] = {}
    max_idx = 0
    for d in base:
        raw = str(d.get("raw_text") or "").strip()
        if raw and raw not in by_text:
            by_text[raw] = d
        m = str(d.get("dimension_id") or "").split("_")[-1]
        if m.isdigit():
            max_idx = max(max_idx, int(m))

    added = 0
    tok_by_text: dict[str, dict[str, Any]] = {}
    for tok in tokens:
        t = str(tok.get("text") or "").strip()
        if t and t not in tok_by_text:
            tok_by_text[t] = tok

    ordered_texts = list(tok_by_text.keys()) + [c for c in cand_strings if c not in tok_by_text]
    for raw_text in ordered_texts:
        tok = tok_by_text.get(raw_text) or {}
        tok_box = tok.get("bbox_2d")
        view_id = tok.get("candidate_view_id") or default_view_id
        if raw_text in by_text:
            existing = by_text[raw_text]
            if not existing.get("bbox") and tok_box:
                parsed = parse_structured_dimension(
                    raw_text,
                    dimension_id=existing.get("dimension_id"),
                    dimension_type=tok.get("kind"),
                    bbox=tok_box,
                    bbox_is_page_coords=False,
                    coord_ctx=coord_ctx,
                    source_view_id=existing.get("source_view_id") or view_id,
                    evidence=f"source:{word_source}",
                    verification_status=str(existing.get("verification_status") or "detected"),
                )
                existing["bbox"] = parsed["bbox"]
                if not existing.get("dimension_type") or existing.get("dimension_type") == "unknown":
                    existing["dimension_type"] = parsed["dimension_type"]
            continue

        max_idx += 1
        new_dim = parse_structured_dimension(
            raw_text,
            dimension_id=f"DIM_{max_idx:03d}",
            dimension_type=tok.get("kind"),
            bbox=tok_box,
            bbox_is_page_coords=False,
            coord_ctx=coord_ctx,
            source_view_id=view_id,
            target_geometry_id=None,
            association_status="unresolved",
            evidence=f"source:{word_source}",
            verification_status="detected",
        )
        base.append(new_dim)
        by_text[raw_text] = new_dim
        added += 1
    return base, added


def auto_annotate_record(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    source_root: str | Path | None = None,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Auto-populate suggested roles, structured OCR/PDF dimensions, and conservative feature suggestions."""
    task = str(record.get("task") or "")
    image_id = str(record.get("image_id") or "")
    if task == "isometric":
        return {"status": "skipped", "changes": 0, "tokens": [], "feature_evidence": {}}

    dataset_root = Path(dataset_dir).resolve()
    resolved_source = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_root)
    meta = _read_json_safe(dataset_root / "metadata" / f"{image_id}.json")
    coord_ctx = extract_coordinate_context(record, metadata=meta)
    record.setdefault("coordinate_context", coord_ctx)
    drawing_blk = record.setdefault("drawing", {})

    prev_cached = load_cached_token_info(image_id, dataset_root)
    upgrading_stale_draft = (
        (not overwrite_existing)
        and str(record.get("review_status") or "draft") == "draft"
        and bool(prev_cached.get("auto_annotated"))
        and int(prev_cached.get("auto_annotate_version") or 1) < 3
    )

    words, img_size, gray_img, word_source = _collect_words_for_record(
        record, dataset_root, source_root=resolved_source
    )
    changes = 0
    target = record.setdefault("target", {})
    views = target.get("views") if task == "orthographic_sheet" else None
    feature_evidence: dict[str, dict[str, str]] = {}

    try:
        extracted = extract_dimension_candidates_from_ocr_words(
            words,
            views=views,
            image_size_px=img_size,
            gray_image=gray_img,
        )
        tokens = list(extracted.get("tokens") or [])
        for tok in tokens:
            tok["source"] = word_source
        recovered_words = list(extracted.get("recovered_words") or words)
        suppress_boxes = _build_ocr_suppress_boxes(tokens, recovered_words, img_size)

        # 1. Explicit projection evidence check (NEVER default blindly to third_angle)
        proj_detect = detect_projection_evidence(recovered_words, metadata=meta, gray_image=gray_img)
        if proj_detect.get("evidence"):
            drawing_blk["projection_evidence"] = proj_detect["evidence"]

        if task == "orthographic_sheet":
            view_list = target.get("views") or []
            detected_std = proj_detect.get("projection_standard")
            if detected_std not in {"first_angle", "third_angle"} and extracted.get("projection_hint") in {"first", "third"}:
                detected_std = "first_angle" if extracted["projection_hint"] == "first" else "third_angle"

            cur_proj = str(drawing_blk.get("projection_standard") or target.get("projection_standard") or "unknown")
            if cur_proj == "single_view":
                cur_proj = "unknown"
            if (overwrite_existing or cur_proj == "unknown") and detected_std in {"first_angle", "third_angle"}:
                target["projection_standard"] = detected_std
                drawing_blk["projection_standard"] = detected_std
                drawing_blk["projection_status"] = "explicit"
                changes += 1
            else:
                target["projection_standard"] = cur_proj if cur_proj in {"first_angle", "third_angle", "unknown"} else "unknown"
                drawing_blk["projection_standard"] = target["projection_standard"]
                drawing_blk["projection_status"] = "unresolved" if drawing_blk["projection_standard"] == "unknown" else drawing_blk.get("projection_status", "suggested")

            proj = str(drawing_blk.get("projection_standard") or "unknown")
            role_suggestions = suggest_orthographic_view_roles(view_list, projection_standard=proj)
            v2_views = record.setdefault("views", [])
            v2_by_id = {str(v.get("view_id") or ""): v for v in v2_views if isinstance(v, dict)}

            for view, sugg in zip(view_list, role_suggestions):
                vid = str(view.get("view_id") or "")
                guessed = str(sugg.get("suggested_role") or "unknown")
                view["suggested_role"] = guessed
                cur_role = str(view.get("role") or "unknown")
                if overwrite_existing or cur_role == "unknown":
                    if guessed != cur_role:
                        view["role"] = guessed
                        changes += 1
                v2v = v2_by_id.get(vid)
                if v2v is not None:
                    v2v["suggested_role"] = guessed
                    v2v["view_role"] = view["role"]
                    if v2v.get("role_status") != "verified":
                        v2v["role_status"] = "suggested" if view["role"] != "unknown" else "unresolved"

            # 2. Legacy dim strings + v2 spatially grounded structured dimensions
            if len(view_list) == 1:
                combined = list(dict.fromkeys(extracted["all_candidates"] + extracted["unassigned"]))
                existing_dims = view_list[0].get("dimensions") or []
                if overwrite_existing or not existing_dims:
                    merged, added = _merge_list_unique(
                        existing_dims,
                        combined,
                        overwrite_existing=overwrite_existing,
                    )
                    view_list[0]["dimensions"] = merged
                    changes += added
                elif upgrading_stale_draft:
                    merged, added = _upgrade_dimensions_with_recovered_symbols(existing_dims, combined)
                    if merged != existing_dims:
                        view_list[0]["dimensions"] = merged
                        changes += max(1, added)
                extracted["unassigned"] = []
                default_vid = str(view_list[0].get("view_id") or "view-01")
            else:
                default_vid = None
                for view in view_list:
                    vid = str(view.get("view_id") or "")
                    view_cands = extracted["by_view"].get(vid, [])
                    existing_dims = view.get("dimensions") or []
                    if overwrite_existing or not existing_dims:
                        merged, added = _merge_list_unique(
                            existing_dims,
                            view_cands,
                            overwrite_existing=overwrite_existing,
                        )
                        view["dimensions"] = merged
                        changes += added
                    elif upgrading_stale_draft:
                        merged, added = _upgrade_dimensions_with_recovered_symbols(existing_dims, view_cands)
                        if merged != existing_dims:
                            view["dimensions"] = merged
                            changes += max(1, added)

            struct_dims, added_s = _merge_structured_dimensions(
                list(record.get("dimensions") or []),
                tokens,
                extracted["all_candidates"],
                coord_ctx=coord_ctx,
                default_view_id=default_vid,
                word_source=word_source,
                overwrite_existing=overwrite_existing,
            )
            record["dimensions"] = struct_dims
            changes += added_s

            # 3. Safe conservative suggested_features + feature_evidence (kept separate from verified_features)
            all_suggested: list[str] = []
            merged_ev: dict[str, str] = {}
            gray_arr = None
            if gray_img is not None:
                import numpy as np
                gray_arr = np.asarray(gray_img)

            for idx, view in enumerate(view_list, start=1):
                vid = str(view.get("view_id") or f"view-{idx:02d}")
                local_words = (
                    recovered_words
                    if len(view_list) == 1
                    else _words_near_bbox(recovered_words, view.get("bbox_2d"), pad=32.0)
                )
                local_geoms = [
                    g for g in (record.get("geometry") or [])
                    if isinstance(g, dict) and (g.get("source_view_id") in {vid, None})
                ]
                if gray_arr is not None:
                    feat_res = estimate_geometry_feature_tags(
                        gray_arr,
                        bbox_2d=view.get("bbox_2d"),
                        suppress_boxes=suppress_boxes,
                        dimensions=[str(d) for d in (view.get("dimensions") or [])],
                        raw_words=local_words,
                        geometry_entities=local_geoms,
                        task="orthographic_sheet",
                        return_evidence=True,
                    )
                    ev = dict(feat_res.get("evidence") or {})
                    tags = list(feat_res.get("tags") or [])
                else:
                    safe_res = classify_safe_feature_candidates(
                        view.get("dimensions") or [],
                        raw_words=local_words,
                        geometry_entities=local_geoms,
                    )
                    tags = list(safe_res["suggested_features"])
                    ev = dict(safe_res["feature_evidence"])

                if ev:
                    feature_evidence[vid] = ev
                    merged_ev.update(ev)
                for tg in tags:
                    if tg not in all_suggested:
                        all_suggested.append(tg)
                if overwrite_existing or upgrading_stale_draft or not view.get("sketch_entities"):
                    if tags and tags != (view.get("sketch_entities") or []):
                        view["sketch_entities"] = tags
                        changes += len(tags)

            record["suggested_features"] = all_suggested
            record["feature_evidence"] = merged_ev
            record.setdefault("verified_features", [])

        elif task in {"section", "detail"}:
            if (overwrite_existing or not target.get("scale")) and extracted.get("scale_hint"):
                target["scale"] = extracted["scale_hint"]
                changes += 1
            existing_dims = target.get("dimensions") or []
            if overwrite_existing or not existing_dims:
                merged, added = _merge_list_unique(
                    existing_dims,
                    extracted["all_candidates"],
                    overwrite_existing=overwrite_existing,
                )
                target["dimensions"] = merged
                changes += added
            elif upgrading_stale_draft:
                merged, added = _upgrade_dimensions_with_recovered_symbols(
                    existing_dims,
                    extracted["all_candidates"],
                )
                if merged != existing_dims:
                    target["dimensions"] = merged
                    changes += max(1, added)

            struct_dims, added_s = _merge_structured_dimensions(
                list(record.get("dimensions") or []),
                tokens,
                extracted["all_candidates"],
                coord_ctx=coord_ctx,
                default_view_id="view-01",
                word_source=word_source,
                overwrite_existing=overwrite_existing,
            )
            record["dimensions"] = struct_dims
            changes += added_s

            feat_key = "internal_features" if task == "section" else "local_features"
            tags: list[str] = []
            ev: dict[str, str] = {}
            if gray_img is not None:
                import numpy as np

                feat_res = estimate_geometry_feature_tags(
                    np.asarray(gray_img),
                    suppress_boxes=suppress_boxes,
                    dimensions=[str(d) for d in (target.get("dimensions") or [])],
                    raw_words=recovered_words,
                    geometry_entities=list(record.get("geometry") or []),
                    task=task,
                    return_evidence=True,
                )
                ev = dict(feat_res.get("evidence") or {})
                tags = list(feat_res.get("tags") or [])
            else:
                safe_res = classify_safe_feature_candidates(
                    target.get("dimensions") or [],
                    raw_words=recovered_words,
                    geometry_entities=list(record.get("geometry") or []),
                )
                tags = list(safe_res["suggested_features"])
                ev = dict(safe_res["feature_evidence"])

            if ev:
                feature_evidence["_root"] = ev
            record["suggested_features"] = tags
            record["feature_evidence"] = ev
            record.setdefault("verified_features", [])
            if overwrite_existing or upgrading_stale_draft or not target.get(feat_key):
                if tags and tags != (target.get(feat_key) or []):
                    target[feat_key] = tags
                    changes += len(tags)
    finally:
        if gray_img is not None:
            gray_img.close()

    save_cached_token_info(
        image_id,
        dataset_root,
        {
            "image_id": image_id,
            "word_source": word_source,
            "tokens": tokens,
            "unassigned": list(extracted.get("unassigned") or []),
            "projection_hint": extracted.get("projection_hint"),
            "scale_hint": extracted.get("scale_hint"),
            "feature_evidence": feature_evidence,
            "auto_annotated": word_source != "none",
            "auto_annotate_version": 3,
        },
    )

    return {
        "status": "ok",
        "word_source": word_source,
        "changes": changes,
        "tokens": tokens,
        "unassigned": list(extracted.get("unassigned") or []),
        "feature_evidence": feature_evidence,
    }


def auto_annotate_dataset(
    records: list[dict[str, Any]],
    dataset_dir: str | Path,
    *,
    annotations_dir: str | Path | None = None,
    source_root: str | Path | None = None,
    only_unprocessed: bool = True,
    overwrite_existing: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Batch auto-pre-annotate unverified drafts (roles, OCR/PDF dims, geometry tags)."""
    dataset_root = Path(dataset_dir).resolve()
    ann_root = _annotations_root(
        dataset_root,
        Path(annotations_dir) if annotations_dir else None,
    )
    resolved_source = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_root)

    eligible: list[dict[str, Any]] = []
    for rec in records:
        if str(rec.get("task") or "") not in {"orthographic_sheet", "section", "detail"}:
            continue
        if str(rec.get("review_status") or "draft") == "verified":
            continue
        if only_unprocessed and not overwrite_existing:
            cached = load_cached_token_info(str(rec.get("image_id") or ""), dataset_root)
            if (
                cached.get("auto_annotated")
                and int(cached.get("auto_annotate_version") or 1) >= 3
                and cached.get("word_source") != "none"
            ):
                continue
        eligible.append(rec)

    updated_records = 0
    total_changes = 0
    for idx, rec in enumerate(eligible, start=1):
        image_id = str(rec.get("image_id") or "")
        if progress_callback:
            progress_callback(f"Auto-annotating {idx}/{len(eligible)}: {image_id}")
        res = auto_annotate_record(
            rec,
            dataset_root,
            source_root=resolved_source,
            overwrite_existing=overwrite_existing,
        )
        if res.get("status") == "ok":
            save_qwen_annotation_record(rec, ann_root)
            if int(res.get("changes", 0)) > 0:
                updated_records += 1
                total_changes += int(res["changes"])

    return {
        "status": "ok",
        "processed": len(eligible),
        "updated_records": updated_records,
        "total_changes": total_changes,
    }


def prefill_ocr_dimensions_for_dataset(
    records: list[dict[str, Any]],
    dataset_dir: str | Path,
    *,
    annotations_dir: str | Path | None = None,
    source_root: str | Path | None = None,
    only_drafts: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run dimension pre-fill across eligible records and persist updates."""
    dataset_root = Path(dataset_dir).resolve()
    ann_root = _annotations_root(
        dataset_root,
        Path(annotations_dir) if annotations_dir else None,
    )
    resolved_source = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_root)

    if resolved_source is None:
        ocr_status = get_offline_ocr_status()
        if ocr_status.get("status") != "available":
            return {
                "status": ocr_status.get("status", "unavailable"),
                "processed": 0,
                "updated_records": 0,
                "added_dimensions": 0,
                "error": ocr_status.get("error", "Offline Tesseract OCR is not available."),
            }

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
            progress_callback(f"Scanning dimensions {idx}/{len(eligible)}: {image_id}")
        result = prefill_ocr_dimensions_for_record(
            rec,
            dataset_root,
            source_root=resolved_source,
            overwrite_existing=False,
        )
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
    full_sheet_max_pixels: int = FULL_SHEET_MAX_PIXELS,
    include_full_sheet: bool = True,
    include_qa_tasks: bool = True,
    deduplicate: bool = True,
    source_root: str | Path | None = None,
    source_collections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate annotations and write Colab-ready train/val/test JSONL + resized crop/full-sheet PNGs + manifests."""
    resolved_src = Path(source_root).resolve() if source_root else resolve_source_input_dir(dataset_dir)
    return export_qwen_jsonl_dataset(
        annotations_dir,
        dataset_dir,
        output_dir,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        full_sheet_max_pixels=full_sheet_max_pixels,
        require_verified=require_verified,
        resize_images=True,
        include_full_sheet=include_full_sheet,
        include_qa_tasks=include_qa_tasks,
        deduplicate=deduplicate,
        source_root=resolved_src,
        source_collections=source_collections,
    )
