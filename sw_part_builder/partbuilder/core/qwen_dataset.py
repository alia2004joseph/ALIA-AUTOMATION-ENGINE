"""Draft annotation generation, validation, and Qwen2.5-VL-3B JSONL packaging."""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from .annotation_schema_v2 import (
    LEGACY_PROJECTION_STATES,
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    VALID_ASSOCIATION_STATUSES,
    VALID_DIMENSION_TYPES,
    VALID_LINE_ROLES,
    VALID_PRIMITIVE_TYPES,
    VALID_PROJECTION_STATES,
    VALID_RELATIONSHIP_TYPES,
    VALID_VERIFICATION_STATUSES,
    bbox_to_dict,
    bbox_to_list,
    build_v2_envelope_from_record,
    classify_safe_feature_candidates,
    crop_to_page_bbox,
    detect_projection_evidence,
    extract_coordinate_context,
    geometry_to_crop_space,
    is_legacy_v1_record,
    page_to_crop_bbox,
    parse_structured_dimension,
    sync_legacy_target_from_v2,
    validate_geometry_entity,
    validate_relationship,
    validate_structured_dimension,
)
from .cad_symbol_recovery import (
    analyze_view_geometry_features,
    extract_extra_cad_annotations,
    normalize_cad_callout_text,
    recover_cad_symbols_in_words,
)


QWEN_SYSTEM_PROMPT = (
    "You are an engineering drawing parser. Return only compact valid JSON matching the "
    "requested schema. Keep written dimensions separate from 2D sketch entities, never treat "
    "hatching or dimension/center lines as part geometry, and output 'unknown' or null when "
    "a field is not explicitly established by the image. "
    "CAD symbol & feature semantics (ASME Y14.5 / ISO 129-1 / SolidWorks): "
    "'Ø' = circular diameter ('circular_feature'; 'through_hole' only with explicit THRU/cut evidence, "
    "'blind_hole' if '↧' depth); "
    "'R' or 'TYP' = arc/corner radius ('radius_dimension'; 'fillet' when curved corner arc or FILLET/ROUND note exists); "
    "'C<n>', '<d>x45°', or '<a>x<b>' = straight beveled edge ('chamfer'); "
    "'CBORE'/'⌴'/'SF' = flat-bottom stepped recess ('counterbore'); "
    "'CSK'/'⌵' = conical hole entry ('countersink'); "
    "'M'/'UNC'/'UNF' = screw thread ('thread'); "
    "'↧' = feature depth; '±' = symmetric tolerance; '°' = angular dimension."
)

TASK_PROMPTS: dict[str, str] = {
    "orthographic_sheet": (
        "Analyze this orthographic engineering drawing image. Return compact JSON with keys: "
        "view_type, is_2d_sketch_source, projection_standard, views (list of view_id, role, "
        "bbox_2d, dimensions, sketch_entities). Use absolute pixel [x1, y1, x2, y2] coordinates "
        "for bbox_2d and output 'unknown' when projection or role is not established."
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
    "full_sheet_context": (
        "Analyze the full engineering drawing sheet together with the highlighted region crop(s). "
        "Return compact JSON establishing sheet projection_standard, views, cross-view relationships, "
        "verified geometry/dimensions count, and unresolved items."
    ),
    "qa_grounding": (
        "Answer the engineering drawing inspection question using ONLY verified drawing evidence. "
        "Return compact JSON with keys: task, answer, established, uncertainty, evidence."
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

VALID_PROJECTION_STANDARDS = LEGACY_PROJECTION_STATES
ACTIVE_PROJECTION_STANDARDS: tuple[str, ...] = ("unknown", "first_angle", "third_angle")

DEFAULT_IMAGE_FACTOR = 28
DEFAULT_MIN_PIXELS = 256 * 28 * 28   # 200,704 px
DEFAULT_MAX_PIXELS = 784 * 28 * 28   # 614,656 px (~784x784 cap for CPU-friendly 6470b inference)
FULL_SHEET_MAX_PIXELS = 1280 * 1280  # 1,638,400 px for readable full-sheet context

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
    """Create one pre-filled Schema v2.0 draft annotation record from batch_dataset metadata.

    Projection defaults strictly to 'unknown' unless explicitly evidenced in metadata;
    inferred roles are recorded as editable suggestions rather than verified truths.
    """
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
    orig_dims = meta.get("original_image_dimensions") or {}
    coord_ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": max(crop_w, int(orig_dims.get("width") or (float(crop_coords.get("x", 0.0)) + crop_w))),
        "page_height_px": max(crop_h, int(orig_dims.get("height") or (float(crop_coords.get("y", 0.0)) + crop_h))),
        "crop_x": float(crop_coords.get("x", 0.0)),
        "crop_y": float(crop_coords.get("y", 0.0)),
        "crop_width": crop_w,
        "crop_height": crop_h,
    }

    proj_detect = detect_projection_evidence(metadata=meta)
    projection_standard = proj_detect["projection_standard"]
    projection_status = "unresolved" if projection_standard == "unknown" else "suggested"

    v2_views: list[dict[str, Any]] = []
    if view_category == "orthographic":
        task = "orthographic_sheet"
        included = list(meta.get("included_views") or [])
        views_payload = []
        for idx, view in enumerate(included, start=1):
            vid = str(view.get("view_id") or f"view-{idx:02d}")
            bbox_2d = _view_bbox_in_crop_px(
                view.get("bbox_px") or {},
                crop_coords,
                crop_w,
                crop_h,
            )
            suggested = "front" if len(included) == 1 else "unknown"
            role = "front" if len(included) == 1 else "unknown"
            views_payload.append({
                "view_id": vid,
                "role": role,
                "suggested_role": suggested,
                "bbox_2d": bbox_2d,
                "dimensions": [],
                "sketch_entities": [],
            })
            page_box = crop_to_page_bbox(bbox_2d, coord_ctx)
            v2_views.append({
                "view_id": vid,
                "view_type": "orthographic",
                "view_role": role,
                "suggested_role": suggested,
                "role_status": "suggested" if suggested != "unknown" else "unresolved",
                "bbox": bbox_to_dict(page_box) or {},
                "bbox_crop_2d": list(bbox_2d),
                "verification_status": "unverified",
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

    if not v2_views:
        full_crop = [0, 0, crop_w, crop_h]
        page_box = crop_to_page_bbox(full_crop, coord_ctx)
        v2_views = [{
            "view_id": "view-01",
            "view_type": task,
            "view_role": task,
            "suggested_role": task,
            "role_status": "suggested",
            "bbox": bbox_to_dict(page_box) or {},
            "bbox_crop_2d": full_crop,
            "verification_status": "unverified" if review_status == "draft" else "detected",
        }]

    return {
        "schema_version": SCHEMA_VERSION_V2,
        "image_id": image_id,
        "task": task,
        "source_drawing_id": str(meta.get("source_drawing_id") or image_id),
        "source_filename": str(meta.get("source_filename") or ""),
        "image_rel_path": rel_image,
        "image_size_px": {"width": crop_w, "height": crop_h},
        "review_status": review_status,
        "source": {
            "source_drawing_id": str(meta.get("source_drawing_id") or image_id),
            "source_file": str(meta.get("source_filename") or ""),
            "source_reference": str(meta.get("source_reference") or ""),
            "page_number": int(meta.get("page_number") or 1),
            "image_id": image_id,
            "image_rel_path": rel_image,
        },
        "coordinate_context": coord_ctx,
        "drawing": {
            "projection_standard": projection_standard,
            "projection_status": projection_status,
            "projection_evidence": list(proj_detect.get("evidence") or []),
            "units": "mm",
        },
        "views": v2_views,
        "geometry": [],
        "dimensions": [],
        "relationships": [],
        "suggested_features": [],
        "feature_evidence": {},
        "verified_features": [],
        "rejected_features": [],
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
    """Return comprehensive validation errors across v1 and Schema v2.0 fields."""
    errors: list[str] = []
    image_id = str(record.get("image_id") or "").strip()
    if not image_id:
        errors.append("Annotation record is missing required 'image_id'.")
        image_id = "<unknown>"

    src_drawing_id = str(
        record.get("source_drawing_id")
        or (record.get("source") or {}).get("source_drawing_id")
        or ""
    ).strip()
    if not src_drawing_id:
        errors.append(f"{image_id}: missing source_drawing_id.")

    task = str(record.get("task") or "")
    if task not in {"orthographic_sheet", "section", "detail", "isometric"}:
        errors.append(f"{image_id}: invalid task '{task}'.")
        return errors

    review_status = str(record.get("review_status") or "")
    if review_status not in VALID_REVIEW_STATUSES:
        errors.append(f"{image_id}: unsupported review_status '{review_status}'.")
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

    seen_view_ids: set[str] = set()
    if task == "orthographic_sheet":
        if target.get("view_type") != "orthographic_sheet":
            errors.append(f"{image_id}: target.view_type must be 'orthographic_sheet'.")
        if target.get("is_2d_sketch_source") is not True:
            errors.append(f"{image_id}: orthographic_sheet must have is_2d_sketch_source=true.")
        proj = str(
            (record.get("drawing") or {}).get("projection_standard")
            or target.get("projection_standard")
            or "unknown"
        )
        # Never block save/verify solely because projection_standard is 'unknown'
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
            vid = str(view.get("view_id") or "").strip()
            if not vid:
                errors.append(f"{image_id}: view[{idx}] missing view_id.")
            elif vid in seen_view_ids:
                errors.append(f"{image_id}: duplicate view_id '{vid}'.")
            else:
                seen_view_ids.add(vid)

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

    # Schema v2.0 spatial geometry, structured dimensions, and cross-view relationships checks
    if not seen_view_ids:
        for v in record.get("views") or []:
            if isinstance(v, dict) and v.get("view_id"):
                seen_view_ids.add(str(v["view_id"]))

    coord_ctx = extract_coordinate_context(record)
    page_bounds = (
        int(coord_ctx.get("page_width_px") or width),
        int(coord_ctx.get("page_height_px") or height),
    )

    seen_geo_ids: set[str] = set()
    for ent in record.get("geometry") or []:
        if not isinstance(ent, dict):
            errors.append(f"{image_id}: geometry item must be an object.")
            continue
        eid = str(ent.get("entity_id") or "").strip()
        if eid:
            if eid in seen_geo_ids:
                errors.append(f"{image_id}: duplicate geometry entity_id '{eid}'.")
            seen_geo_ids.add(eid)
        for err in validate_geometry_entity(
            ent,
            bounds_wh=page_bounds,
            valid_view_ids=seen_view_ids or None,
        ):
            errors.append(f"{image_id}: {err}")

    seen_dim_ids: set[str] = set()
    for dim in record.get("dimensions") or []:
        if not isinstance(dim, dict):
            errors.append(f"{image_id}: dimensions entry in v2 list must be an object.")
            continue
        did = str(dim.get("dimension_id") or "").strip()
        if did:
            if did in seen_dim_ids:
                errors.append(f"{image_id}: duplicate dimension_id '{did}'.")
            seen_dim_ids.add(did)
        for err in validate_structured_dimension(
            dim,
            valid_view_ids=seen_view_ids or None,
            valid_geometry_ids=seen_geo_ids,
            bounds_wh=page_bounds,
        ):
            errors.append(f"{image_id}: {err}")

    seen_rel_ids: set[str] = set()
    for rel in record.get("relationships") or []:
        if not isinstance(rel, dict):
            errors.append(f"{image_id}: relationship item must be an object.")
            continue
        rid = str(rel.get("relationship_id") or "").strip()
        if rid:
            if rid in seen_rel_ids:
                errors.append(f"{image_id}: duplicate relationship_id '{rid}'.")
            seen_rel_ids.add(rid)
        for err in validate_relationship(
            rel,
            valid_view_ids=seen_view_ids or None,
            valid_geometry_ids=seen_geo_ids or None,
        ):
            errors.append(f"{image_id}: {err}")

    return errors


def canonical_drawing_split_key(record: dict[str, Any]) -> str:
    """Normalize the original source drawing / part identity for leakage-free dataset splitting."""
    src_block = record.get("source") or {}
    did = str(
        record.get("source_drawing_id")
        or src_block.get("source_drawing_id")
        or ""
    ).strip()
    if did:
        return did.lower()
    fname = str(
        record.get("source_filename")
        or src_block.get("source_file")
        or record.get("image_id")
        or "unknown"
    ).strip()
    return Path(fname).stem.lower()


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_duplicate_records(
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detect duplicate source drawings across collections and repeated crops (by image hash / box)."""
    seen_image_hashes: dict[str, dict[str, Any]] = {}
    seen_crop_keys: dict[tuple[str, tuple[int, int, int, int] | None], dict[str, Any]] = {}
    drawing_collections: dict[str, set[str]] = {}

    duplicate_drawings: list[dict[str, Any]] = []
    repeated_crops: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    for entry in entries:
        rec = entry["record"]
        dataset_root: Path = entry["dataset_root"]
        collection_name = str(entry.get("collection_name") or dataset_root.name)
        image_id = str(rec.get("image_id") or "")
        draw_key = canonical_drawing_split_key(rec)
        drawing_collections.setdefault(draw_key, set()).add(collection_name)

        src_img = dataset_root / str(rec.get("image_rel_path") or "")
        img_hash = _sha256_file(src_img) if src_img.is_file() else ""
        cc = (rec.get("coordinate_context") or {})
        crop_sig: tuple[int, int, int, int] | None = None
        if int(cc.get("crop_width", 0) or 0) > 0:
            crop_sig = (
                int(round(float(cc.get("crop_x", 0.0)))),
                int(round(float(cc.get("crop_y", 0.0)))),
                int(cc.get("crop_width", 0)),
                int(cc.get("crop_height", 0)),
            )

        is_dup_crop = False
        if img_hash and img_hash in seen_image_hashes:
            first = seen_image_hashes[img_hash]
            repeated_crops.append({
                "reason": "identical_image_hash",
                "image_id": image_id,
                "collection": collection_name,
                "duplicate_of_image_id": first["image_id"],
                "duplicate_of_collection": first["collection"],
                "sha256": img_hash,
            })
            is_dup_crop = True
        elif crop_sig is not None and (draw_key, crop_sig) in seen_crop_keys:
            first = seen_crop_keys[(draw_key, crop_sig)]
            repeated_crops.append({
                "reason": "repeated_crop_region",
                "image_id": image_id,
                "collection": collection_name,
                "duplicate_of_image_id": first["image_id"],
                "duplicate_of_collection": first["collection"],
                "crop_signature": list(crop_sig),
            })
            is_dup_crop = True

        if not is_dup_crop:
            info = {"image_id": image_id, "collection": collection_name}
            if img_hash:
                seen_image_hashes[img_hash] = info
            if crop_sig is not None:
                seen_crop_keys[(draw_key, crop_sig)] = info
            kept.append(entry)

    for dkey, cols in sorted(drawing_collections.items()):
        if len(cols) > 1:
            duplicate_drawings.append({
                "drawing_key": dkey,
                "collections": sorted(cols),
            })

    return {
        "duplicate_drawings": duplicate_drawings,
        "repeated_crops": repeated_crops,
        "kept_entries": kept,
    }


def _scale_geometry_for_export(
    entity: dict[str, Any],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    coord_ctx: dict[str, Any],
) -> dict[str, Any]:
    crop_ent = geometry_to_crop_space(entity, coord_ctx)
    sx = dst_size[0] / float(max(1, src_size[0]))
    sy = dst_size[1] / float(max(1, src_size[1]))
    s_avg = (sx + sy) / 2.0
    coords = crop_ent.get("coordinates") or {}
    params = crop_ent.get("parameters") or {}
    ptype = str(crop_ent.get("primitive_type") or "")
    scaled_coords: dict[str, Any] = {}
    scaled_params: dict[str, Any] = dict(params)

    def _spt(pt: Any) -> list[float]:
        return [round(float(pt[0]) * sx, 1), round(float(pt[1]) * sy, 1)]

    if ptype == "line":
        if "start" in coords:
            scaled_coords["start"] = _spt(coords["start"])
        if "end" in coords:
            scaled_coords["end"] = _spt(coords["end"])
    elif ptype in {"circle", "arc", "ellipse"}:
        if "center" in coords:
            scaled_coords["center"] = _spt(coords["center"])
        if "radius" in scaled_params:
            scaled_params["radius"] = round(float(scaled_params["radius"]) * s_avg, 1)
        if "rx" in scaled_params:
            scaled_params["rx"] = round(float(scaled_params["rx"]) * sx, 1)
        if "ry" in scaled_params:
            scaled_params["ry"] = round(float(scaled_params["ry"]) * sy, 1)
    elif ptype == "polyline":
        scaled_coords["points"] = [_spt(p) for p in (coords.get("points") or []) if len(p) >= 2]
    elif ptype == "rectangle":
        if "p1" in coords:
            scaled_coords["p1"] = _spt(coords["p1"])
        if "p2" in coords:
            scaled_coords["p2"] = _spt(coords["p2"])

    return {
        "entity_id": crop_ent.get("entity_id"),
        "source_view_id": crop_ent.get("source_view_id"),
        "primitive_type": ptype,
        "line_role": crop_ent.get("line_role", "unknown"),
        "semantic_class": crop_ent.get("semantic_class", "unspecified"),
        "coordinates": scaled_coords,
        "parameters": scaled_params,
        "verification_status": crop_ent.get("verification_status"),
    }


def generate_qwen_instruction_qa_samples(
    v2_record: dict[str, Any],
    *,
    exported_crop_rel: str,
    crop_src_size: tuple[int, int],
    crop_dst_size: tuple[int, int],
    full_sheet_rel: str | None = None,
    full_sheet_src_size: tuple[int, int] | None = None,
    full_sheet_dst_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Generate grounded JSON QA samples across the 10 training objectives without inventing facts."""
    samples: list[dict[str, Any]] = []
    image_id = str(v2_record.get("image_id") or "")
    drawing_id = str(v2_record.get("source_drawing_id") or image_id)
    task = str(v2_record.get("task") or "")
    drawing = v2_record.get("drawing") or {}
    coord_ctx = v2_record.get("coordinate_context") or extract_coordinate_context(v2_record)

    proj_std = str(drawing.get("projection_standard") or "unknown")
    proj_status = str(drawing.get("projection_status") or ("unresolved" if proj_std == "unknown" else "suggested"))
    proj_evidence = list(drawing.get("projection_evidence") or [])

    views = list(v2_record.get("views") or [])
    geoms = list(v2_record.get("geometry") or [])
    dims = list(v2_record.get("dimensions") or [])
    rels = list(v2_record.get("relationships") or [])
    verified_geoms = [g for g in geoms if str(g.get("verification_status") or "") in {"reviewed", "verified"}]
    verified_dims = [d for d in dims if str(d.get("verification_status") or "") in {"reviewed", "verified"}]
    unresolved_dims = [
        d for d in dims
        if str(d.get("association_status") or "unresolved") == "unresolved"
        or str(d.get("verification_status") or "") in {"detected", "suggested", "unresolved"}
    ]
    verified_feats = list(v2_record.get("verified_features") or [])
    suggested_feats = list(v2_record.get("suggested_features") or [])
    feat_ev = dict(v2_record.get("feature_evidence") or {})

    def _emit_qa(suffix: str, q_type: str, prompt_q: str, answer_obj: dict[str, Any], imgs: list[str], sz: tuple[int, int]) -> None:
        img_tags = "\n".join("<image>" for _ in imgs)
        samples.append({
            "id": f"{image_id}__qa_{suffix}",
            "task": "qa_grounding",
            "qa_objective": q_type,
            "source_drawing_id": drawing_id,
            "schema_version": SCHEMA_VERSION_V2,
            "images": imgs,
            "image_size_px": {"width": sz[0], "height": sz[1]},
            "messages": [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": f"{img_tags}\n{prompt_q}"},
                {"role": "assistant", "content": json.dumps(answer_obj, ensure_ascii=False, separators=(",", ":"))},
            ],
        })

    # 1 + 2. View classification & view-role interpretation
    verified_roles = [
        {
            "view_id": v.get("view_id"),
            "view_type": v.get("view_type"),
            "view_role": v.get("view_role"),
            "role_status": v.get("role_status"),
        }
        for v in views
        if str(v.get("view_role") or "unknown") != "unknown"
    ]
    _emit_qa(
        "views_roles",
        "view_classification_and_roles",
        "Which views and verified view roles are present in this drawing crop?",
        {
            "task": "view_classification_and_roles",
            "drawing_category": task,
            "is_2d_sketch_source": task != "isometric",
            "established_views": verified_roles,
            "unresolved_view_ids": [v.get("view_id") for v in views if str(v.get("view_role") or "unknown") == "unknown"],
            "evidence": "verified_view_layout" if verified_roles else "role_unverified",
        },
        [exported_crop_rel],
        crop_dst_size,
    )

    # 3. Projection convention & explicit evidence
    _emit_qa(
        "projection",
        "projection_convention",
        "What is the projection convention, if explicitly established by the drawing?",
        {
            "task": "projection_convention",
            "projection_standard": proj_std,
            "projection_status": proj_status,
            "established": proj_std != "unknown" and proj_status in {"explicit", "verified"},
            "evidence": proj_evidence if proj_evidence else "no_explicit_projection_symbol_or_note",
        },
        [exported_crop_rel],
        crop_dst_size,
    )

    # 4. Geometry identification & line roles (only when reviewed/verified geometry exists)
    if verified_geoms:
        scaled_geoms = [
            _scale_geometry_for_export(g, crop_src_size, crop_dst_size, coord_ctx)
            for g in verified_geoms
        ]
        _emit_qa(
            "geometry",
            "geometry_identification",
            "List the verified 2D geometric primitives and their drafting line roles.",
            {
                "task": "geometry_identification",
                "geometry_entities": scaled_geoms,
                "line_roles_present": sorted({str(g.get("line_role") or "unknown") for g in scaled_geoms}),
            },
            [exported_crop_rel],
            crop_dst_size,
        )

    # 5 + 6. Dimension reading & verified dim-to-geometry associations
    if verified_dims:
        dim_items = [
            {
                "dimension_id": d.get("dimension_id"),
                "raw_text": d.get("raw_text"),
                "dimension_type": d.get("dimension_type"),
                "parsed_value": d.get("parsed_value"),
                "unit": d.get("unit"),
                "tolerance": d.get("tolerance"),
                "target_geometry_id": d.get("target_geometry_id"),
                "association_status": d.get("association_status"),
            }
            for d in verified_dims
        ]
        _emit_qa(
            "dimensions",
            "dimension_reading_and_association",
            "Extract the verified engineering dimensions and any verified geometry associations.",
            {
                "task": "dimension_reading_and_association",
                "dimensions": dim_items,
                "verified_associations": [d for d in dim_items if d["association_status"] == "verified" and d["target_geometry_id"]],
            },
            [exported_crop_rel],
            crop_dst_size,
        )

    # 7. Safe engineering feature interpretation & evidence
    if verified_feats or suggested_feats:
        _emit_qa(
            "features",
            "feature_interpretation_evidence",
            "What engineering features are established vs only suggested from visible evidence?",
            {
                "task": "feature_interpretation_evidence",
                "verified_features": verified_feats,
                "suggested_unverified_features": [f for f in suggested_feats if f not in verified_feats],
                "feature_evidence": feat_ev,
                "safety_note": "Diameter callouts without THRU/cut geometry remain circular_feature; radius callouts without arc evidence remain radius_dimension.",
            },
            [exported_crop_rel],
            crop_dst_size,
        )

    # 8. Cross-view correspondence (verified relationships only)
    verified_rels = [r for r in rels if str(r.get("verification_status") or "") in {"reviewed", "verified"}]
    if verified_rels:
        _emit_qa(
            "relationships",
            "cross_view_correspondence",
            "Identify the verified cross-view relationships on this drawing.",
            {
                "task": "cross_view_correspondence",
                "relationships": verified_rels,
            },
            [full_sheet_rel, exported_crop_rel] if full_sheet_rel else [exported_crop_rel],
            full_sheet_dst_size or crop_dst_size,
        )

    # 9. Uncertainty recognition (never fabricate answers for unresolved items)
    uncertainties: list[str] = []
    if proj_std == "unknown":
        uncertainties.append("projection_standard_unknown")
    if any(str(v.get("view_role") or "unknown") == "unknown" for v in views):
        uncertainties.append("view_role_unverified")
    if unresolved_dims:
        uncertainties.append("dimension_to_geometry_unresolved")
    if not verified_geoms and task != "isometric":
        uncertainties.append("geometric_primitives_not_annotated")
    if uncertainties:
        _emit_qa(
            "uncertainty",
            "uncertainty_recognition",
            "Which geometric, projection, or dimension details remain uncertain or unresolved?",
            {
                "task": "uncertainty_recognition",
                "uncertain_fields": uncertainties,
                "unresolved_dimension_ids": [d.get("dimension_id") for d in unresolved_dims],
                "do_not_guess": True,
            },
            [exported_crop_rel],
            crop_dst_size,
        )

    # 10. Full-sheet + crop multi-image drawing-level context sample
    if full_sheet_rel and full_sheet_src_size and full_sheet_dst_size:
        crop_page_box = [
            coord_ctx.get("crop_x", 0.0),
            coord_ctx.get("crop_y", 0.0),
            coord_ctx.get("crop_x", 0.0) + coord_ctx.get("crop_width", crop_src_size[0]),
            coord_ctx.get("crop_y", 0.0) + coord_ctx.get("crop_height", crop_src_size[1]),
        ]
        scaled_sheet_box = scale_bbox_2d(crop_page_box, full_sheet_src_size, full_sheet_dst_size)
        sheet_payload = {
            "view_type": "full_sheet_context",
            "source_drawing_id": drawing_id,
            "focus_image_id": image_id,
            "focus_crop_bbox_on_sheet": scaled_sheet_box,
            "projection_standard": proj_std,
            "projection_status": proj_status,
            "views": verified_roles,
            "relationships": verified_rels,
            "verified_features": verified_feats,
            "unresolved_count": len(unresolved_dims),
        }
        samples.append({
            "id": f"{image_id}__full_sheet",
            "task": "full_sheet_context",
            "source_drawing_id": drawing_id,
            "schema_version": SCHEMA_VERSION_V2,
            "images": [full_sheet_rel, exported_crop_rel],
            "image_size_px": {"width": full_sheet_dst_size[0], "height": full_sheet_dst_size[1]},
            "messages": [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": f"<image>\n<image>\n{TASK_PROMPTS['full_sheet_context']}"},
                {"role": "assistant", "content": json.dumps(sheet_payload, ensure_ascii=False, separators=(",", ":"))},
            ],
        })

    return samples


def _render_full_sheet_asset(
    record: dict[str, Any],
    dataset_root: Path,
    source_root: Path | None,
    dest_path: Path,
    *,
    max_pixels: int = FULL_SHEET_MAX_PIXELS,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Resolve and write a factor-28 resized full-sheet context image once per drawing, if found."""
    from PIL import Image

    meta_path = dataset_root / "metadata" / f"{record.get('image_id', '')}.json"
    meta = _read_json(meta_path) if meta_path.is_file() else {}
    src_block = record.get("source") or {}
    orig_dims = meta.get("original_image_dimensions") or {}
    cc = record.get("coordinate_context") or {}
    page_num = int(meta.get("page_number") or src_block.get("page_number") or 1)

    candidate_path: Path | None = None
    # 1. Explicit local full-page asset if saved under source_pages/
    sp_rel = meta.get("source_page_image_path")
    if sp_rel and (dataset_root / str(sp_rel)).is_file():
        candidate_path = (dataset_root / str(sp_rel)).resolve()

    # 2. Resolve from source_root
    if candidate_path is None and source_root is not None and source_root.is_dir():
        ref = str(meta.get("source_reference") or src_block.get("source_reference") or "").strip()
        fname = str(meta.get("source_filename") or src_block.get("source_file") or record.get("source_filename") or "").strip()
        if ref:
            p = Path(ref) if Path(ref).is_absolute() else (source_root / ref)
            if p.is_file():
                candidate_path = p.resolve()
        if candidate_path is None and fname:
            direct = source_root / fname
            if direct.is_file():
                candidate_path = direct.resolve()
            else:
                for found in source_root.rglob(fname):
                    if found.is_file():
                        candidate_path = found.resolve()
                        break

    if candidate_path is None:
        return None

    page_img: Any = None
    try:
        if candidate_path.suffix.lower() == ".pdf":
            try:
                import pdfplumber
            except ImportError:
                return None
            with pdfplumber.open(candidate_path) as pdf:
                if not pdf.pages:
                    return None
                p_idx = max(0, min(len(pdf.pages) - 1, page_num - 1))
                page_img = pdf.pages[p_idx].to_image(resolution=150).original.convert("RGB")
        else:
            with Image.open(candidate_path) as im:
                page_img = im.convert("RGB")
    except Exception:
        if page_img is not None:
            page_img.close()
        return None

    if page_img is None:
        return None

    try:
        actual_w, actual_h = page_img.size
        src_w = int(orig_dims.get("width") or cc.get("page_width_px") or actual_w)
        src_h = int(orig_dims.get("height") or cc.get("page_height_px") or actual_h)
        dst_w, dst_h = smart_resize_dimensions(
            actual_w, actual_h, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=max_pixels
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if not dest_path.is_file():
            if page_img.size != (dst_w, dst_h):
                resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)
                out_im = page_img.resize((dst_w, dst_h), resample)
                out_im.save(dest_path, format="PNG")
                out_im.close()
            else:
                page_img.save(dest_path, format="PNG")
        return (src_w, src_h), (dst_w, dst_h)
    finally:
        page_img.close()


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
    full_sheet_max_pixels: int = FULL_SHEET_MAX_PIXELS,
    require_verified: bool = True,
    resize_images: bool = True,
    include_full_sheet: bool = True,
    include_qa_tasks: bool = True,
    deduplicate: bool = True,
    source_root: str | Path | None = None,
    source_collections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate annotations, deduplicate, split globally by source drawing, and export unified JSONL + manifests."""
    out_root = Path(output_dir).resolve()
    collections_spec: list[dict[str, Any]]
    if source_collections:
        collections_spec = list(source_collections)
    else:
        collections_spec = [{
            "name": Path(dataset_dir).resolve().name,
            "annotations_dir": annotations_dir,
            "dataset_dir": dataset_dir,
            "source_root": source_root,
        }]

    raw_entries: list[dict[str, Any]] = []
    all_errors: list[str] = []
    collection_provenance: list[dict[str, Any]] = []

    for col in collections_spec:
        col_name = str(col.get("name") or "collection")
        ann_root = Path(col["annotations_dir"]).resolve()
        d_root = Path(col["dataset_dir"]).resolve()
        col_src_root = Path(col["source_root"]).resolve() if col.get("source_root") else None
        if not ann_root.is_dir():
            raise FileNotFoundError(f"Annotations directory does not exist: {ann_root}")

        ann_files = sorted(
            p for p in ann_root.glob("*.json")
            if p.name != "drafts_index.json"
        )
        col_count = 0
        for ann_path in ann_files:
            raw_rec = _read_json(ann_path)
            errs = validate_qwen_annotation(raw_rec, d_root, require_verified=require_verified)
            if errs:
                all_errors.extend(errs)
            meta_path = d_root / "metadata" / f"{raw_rec.get('image_id', '')}.json"
            meta = _read_json(meta_path) if meta_path.is_file() else None
            v2_rec = build_v2_envelope_from_record(raw_rec, metadata=meta, mark_legacy_flag=False)
            raw_entries.append({
                "collection_name": col_name,
                "dataset_root": d_root,
                "source_root": col_src_root,
                "record": raw_rec,
                "v2_record": v2_rec,
            })
            col_count += 1
        collection_provenance.append({
            "name": col_name,
            "annotations_dir": str(ann_root),
            "dataset_dir": str(d_root),
            "source_records": col_count,
        })

    if not raw_entries:
        raise ValueError("No annotation JSON files found in the provided dataset collection(s).")

    if all_errors:
        preview = "\n".join(f"- {err}" for err in all_errors[:25])
        more = f"\n- ... and {len(all_errors) - 25} more" if len(all_errors) > 25 else ""
        raise ValueError(f"Annotation validation failed with {len(all_errors)} error(s):\n{preview}{more}")

    if deduplicate:
        dedup_res = detect_duplicate_records(raw_entries)
        entries = dedup_res["kept_entries"]
        dup_info = {
            "duplicate_drawings": dedup_res["duplicate_drawings"],
            "repeated_crops": dedup_res["repeated_crops"],
            "skipped_duplicate_crops_count": len(dedup_res["repeated_crops"]),
        }
    else:
        entries = raw_entries
        dup_info = {"duplicate_drawings": [], "repeated_crops": [], "skipped_duplicate_crops_count": 0}

    split_by_drawing = _assign_drawing_splits(
        [canonical_drawing_split_key(e["record"]) for e in entries],
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    resized_dir = out_root / "images"
    full_sheet_dir = out_root / "full_sheets"
    if resize_images:
        resized_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image

    split_lines: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    task_counts: dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    split_drawings: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_views_cnt: Counter[str] = Counter()
    split_geo_cnt: Counter[str] = Counter()
    split_dim_cnt: Counter[str] = Counter()
    split_rel_cnt: Counter[str] = Counter()
    full_sheet_cache: dict[str, tuple[str, tuple[int, int], tuple[int, int]] | None] = {}
    used_sample_filenames: set[str] = set()

    for idx, entry in enumerate(entries):
        record = entry["record"]
        v2_rec = entry["v2_record"]
        # Only export items a human verified; rejected/detected/suggested items would teach wrong answers.
        for _key in ("geometry", "dimensions"):
            v2_rec[_key] = [
                _it for _it in (v2_rec.get(_key) or [])
                if str(_it.get("verification_status") or "").lower() == "verified"
            ]
        d_root: Path = entry["dataset_root"]
        col_src_root: Path | None = entry.get("source_root")
        draw_key = canonical_drawing_split_key(record)
        split = split_by_drawing[draw_key]

        split_drawings[split].add(draw_key)
        split_views_cnt[split] += len(v2_rec.get("views") or [])
        split_geo_cnt[split] += len(v2_rec.get("geometry") or [])
        split_dim_cnt[split] += len(v2_rec.get("dimensions") or [])
        split_rel_cnt[split] += len(v2_rec.get("relationships") or [])

        src_img_path = d_root / str(record["image_rel_path"])
        src_w = int(record["image_size_px"]["width"])
        src_h = int(record["image_size_px"]["height"])
        dst_w, dst_h = smart_resize_dimensions(
            src_w, src_h, min_pixels=min_pixels, max_pixels=max_pixels
        )

        safe_stem = str(record["image_id"])
        if safe_stem in used_sample_filenames:
            safe_stem = f"{entry['collection_name']}_{safe_stem}_{idx}"
        used_sample_filenames.add(safe_stem)

        if resize_images:
            dst_img_path = resized_dir / f"{safe_stem}.png"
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
            exported_image_rel = f"images/{safe_stem}.png"
        else:
            exported_image_rel = str(src_img_path)
            dst_w, dst_h = src_w, src_h

        # Preserve both legacy target keys AND v2 spatial grounding context on view-level sample
        target_payload = json.loads(json.dumps(record["target"]))
        coord_ctx = v2_rec.get("coordinate_context") or extract_coordinate_context(record)
        if record["task"] == "orthographic_sheet":
            for view in target_payload.get("views", []):
                view["bbox_2d"] = scale_bbox_2d(
                    view["bbox_2d"],
                    (src_w, src_h),
                    (dst_w, dst_h),
                )

        # Attach structured geometry & dimensions when present in v2 record
        if v2_rec.get("geometry"):
            target_payload["geometry"] = [
                _scale_geometry_for_export(g, (src_w, src_h), (dst_w, dst_h), coord_ctx)
                for g in v2_rec["geometry"]
            ]
        if v2_rec.get("dimensions"):
            scaled_dims = []
            for d in v2_rec["dimensions"]:
                dc = dict(d)
                if d.get("bbox"):
                    crop_dbox = page_to_crop_bbox(d["bbox"], coord_ctx)
                    if crop_dbox is not None:
                        dc["bbox"] = scale_bbox_2d(crop_dbox, (src_w, src_h), (dst_w, dst_h))
                scaled_dims.append(dc)
            target_payload["structured_dimensions"] = scaled_dims
        if v2_rec.get("verified_features"):
            target_payload["verified_features"] = list(v2_rec["verified_features"])
        if v2_rec.get("suggested_features"):
            target_payload["suggested_features"] = list(v2_rec["suggested_features"])

        view_sample = {
            "id": safe_stem,
            "task": record["task"],
            "source_drawing_id": record["source_drawing_id"],
            "collection": entry["collection_name"],
            "schema_version": str(record.get("schema_version") or SCHEMA_VERSION_V1),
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
        split_lines[split].append(json.dumps(view_sample, ensure_ascii=False))
        task_counts[split][record["task"]] += 1

        # Optional full-sheet image resolution (cached per source drawing)
        full_rel: str | None = None
        fs_src_sz: tuple[int, int] | None = None
        fs_dst_sz: tuple[int, int] | None = None
        if include_full_sheet and resize_images:
            if draw_key not in full_sheet_cache:
                fs_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", draw_key).strip("_") or f"sheet_{idx}"
                fs_dest = full_sheet_dir / f"{fs_slug}.png"
                rendered = _render_full_sheet_asset(
                    v2_rec,
                    d_root,
                    col_src_root,
                    fs_dest,
                    max_pixels=full_sheet_max_pixels,
                )
                if rendered is not None:
                    full_sheet_cache[draw_key] = (f"full_sheets/{fs_slug}.png", rendered[0], rendered[1])
                else:
                    full_sheet_cache[draw_key] = None
            fs_entry = full_sheet_cache.get(draw_key)
            if fs_entry is not None:
                full_rel, fs_src_sz, fs_dst_sz = fs_entry

        if include_qa_tasks:
            qa_samples = generate_qwen_instruction_qa_samples(
                v2_rec,
                exported_crop_rel=exported_image_rel,
                crop_src_size=(src_w, src_h),
                crop_dst_size=(dst_w, dst_h),
                full_sheet_rel=full_rel,
                full_sheet_src_size=fs_src_sz,
                full_sheet_dst_size=fs_dst_sz,
            )
            for qa in qa_samples:
                split_lines[split].append(json.dumps(qa, ensure_ascii=False))
                task_counts[split][str(qa["task"])] += 1

    for split_name, lines in split_lines.items():
        (out_root / f"{split_name}.jsonl").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )

    split_metrics = {
        sp: {
            "drawings": len(split_drawings[sp]),
            "views": int(split_views_cnt[sp]),
            "geometry_entities": int(split_geo_cnt[sp]),
            "dimensions": int(split_dim_cnt[sp]),
            "relationships": int(split_rel_cnt[sp]),
            "samples": len(split_lines[sp]),
        }
        for sp in ("train", "val", "test")
    }

    summary = {
        "schema_version": SCHEMA_VERSION_V2,
        "seed": seed,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "full_sheet_max_pixels": full_sheet_max_pixels,
        "resize_images": resize_images,
        "total_records": len(entries),
        "total_samples": sum(len(v) for v in split_lines.values()),
        "unique_source_drawings": len(split_by_drawing),
        "split_counts": {k: len(v) for k, v in split_lines.items()},
        "split_task_counts": {k: dict(sorted(v.items())) for k, v in task_counts.items()},
        "split_metrics": split_metrics,
        "duplicates_detected": dup_info,
    }
    (out_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    dataset_manifest = {
        "schema_version": SCHEMA_VERSION_V2,
        "seed": seed,
        "collections": collection_provenance,
        "total_unique_drawings": len(split_by_drawing),
        "total_records": len(entries),
        "total_exported_samples": sum(len(v) for v in split_lines.values()),
        "full_sheet_images_generated": sum(1 for v in full_sheet_cache.values() if v is not None),
        "duplicates_detected": dup_info,
        "split_breakdown": split_metrics,
    }
    (out_root / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    split_manifest = {
        "schema_version": SCHEMA_VERSION_V2,
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "drawing_to_split": dict(sorted(split_by_drawing.items())),
        "split_breakdown": split_metrics,
    }
    (out_root / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False) + "\n",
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
        "circular_feature",
        "through_hole",
        "blind_hole",
        "counterbore",
        "countersink",
        "thread",
        "slot",
        "fillet",
        "radius_dimension",
        "chamfer",
        "rib",
        "boss",
        "pocket",
        "keyway",
    ),
    "section": (
        "stepped_bore",
        "through_bore",
        "circular_feature",
        "counterbore",
        "internal_groove",
        "keyway",
        "wall_thickness",
        "thread",
        "chamfer",
        "fillet",
        "radius_dimension",
    ),
    "detail": (
        "fillet",
        "radius_dimension",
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
    text = normalize_cad_callout_text(raw_text)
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
    gray_image: Any = None,
) -> dict[str, Any]:
    """Extract clean CAD dimension strings and hints from OCR/PDF word detections."""
    from .drawing_interpreter import (
        _bbox_for_text_span,
        _candidate_view_link,
        _dimension_annotations,
        _projection_convention,
        _text_lines,
    )

    recovered_words = recover_cad_symbols_in_words(words, gray_image=gray_image)
    lines = _text_lines(recovered_words)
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
        max_x = max((float(w.get("bbox_px", {}).get("x1", 0)) for w in recovered_words), default=800.0)
        max_y = max((float(w.get("bbox_px", {}).get("bottom", 0)) for w in recovered_words), default=600.0)
        img_w, img_h = int(max(1.0, max_x)), int(max(1.0, max_y))

    page_stub = {"width_px": img_w, "height_px": img_h}
    base_annotations = _dimension_annotations(filtered_lines, interp_views, page_stub)
    extra_annotations = extract_extra_cad_annotations(
        filtered_lines,
        interp_views,
        page_stub,
        bbox_for_span_fn=_bbox_for_text_span,
        candidate_view_link_fn=_candidate_view_link,
    )

    merged_annotations: list[dict[str, Any]] = list(extra_annotations)
    extra_boxes = [
        (ann.get("bbox_px") or ann.get("bbox_pt") or {}, str(ann.get("raw_text") or ""))
        for ann in extra_annotations
    ]
    for ann in base_annotations:
        raw = normalize_cad_callout_text(str(ann.get("raw_text") or ""))
        abox = ann.get("bbox_px") or ann.get("bbox_pt") or {}
        ax0, ay0 = float(abox.get("x0", 0.0)), float(abox.get("top", 0.0))
        ax1, ay1 = float(abox.get("x1", 0.0)), float(abox.get("bottom", 0.0))
        subsumed = False
        for ebox, eraw in extra_boxes:
            ex0, ey0 = float(ebox.get("x0", 0.0)), float(ebox.get("top", 0.0))
            ex1, ey1 = float(ebox.get("x1", 0.0)), float(ebox.get("bottom", 0.0))
            overlap_x = min(ax1, ex1) - max(ax0, ex0)
            overlap_y = min(ay1, ey1) - max(ay0, ey0)
            if overlap_x > 2.0 and overlap_y > 2.0 and raw and raw in eraw and raw != eraw:
                subsumed = True
                break
        if not subsumed:
            merged_annotations.append(ann)

    all_candidates: list[str] = []
    by_view: dict[str, list[str]] = {v["view_id"]: [] for v in interp_views}
    unassigned: list[str] = []
    tokens: list[dict[str, Any]] = []

    for ann in merged_annotations:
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
        "recovered_words": recovered_words,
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
    projection_standard: str = "unknown",
) -> list[str]:
    """Suggest orthographic roles ('front', 'top', 'right', etc.) when projection is known.

    When projection_standard is 'unknown', never assume third-angle layout:
    single-view suggests 'front', and multi-view leaves side/top/bottom roles as 'unknown'.
    """
    if not views:
        return []
    if len(views) == 1:
        return ["front"]

    std = str(projection_standard or "unknown").strip().lower()
    if std not in {"first_angle", "third_angle"}:
        return ["unknown"] * len(views)

    boxes: list[tuple[float, float, float, float]] = []
    for v in views:
        b = v.get("bbox_2d") or [0, 0, 10, 10]
        x1, y1, x2, y2 = (float(x) for x in b)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        boxes.append((x1 + w / 2.0, y1 + h / 2.0, w, h))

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

    is_first = std == "first_angle"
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
            candidate = ("bottom" if is_first else "top") if dy < 0 else ("top" if is_first else "bottom")
        elif same_row and not same_col:
            candidate = ("left" if is_first else "right") if dx > 0 else ("right" if is_first else "left")
        else:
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


def suggest_orthographic_view_roles(
    views: list[dict[str, Any]],
    projection_standard: str = "unknown",
) -> list[dict[str, Any]]:
    """Return structured view-role suggestions explicitly marked as unverified suggestions."""
    roles = infer_orthographic_view_roles(views, projection_standard=projection_standard)
    std = str(projection_standard or "unknown").strip().lower()
    suggestions: list[dict[str, Any]] = []
    for idx, (view, role) in enumerate(zip(views, roles), start=1):
        vid = str(view.get("view_id") or f"view-{idx:02d}")
        suggestions.append({
            "view_id": vid,
            "suggested_role": role,
            "role_status": "suggested" if role != "unknown" else "unresolved",
            "requires_verification": True,
            "reason": (
                f"inferred_from_{std}_layout"
                if std in {"first_angle", "third_angle"}
                else ("single_view_default_suggestion" if len(views) == 1 else "projection_standard_unknown")
            ),
        })
    return suggestions


def estimate_geometry_feature_tags(
    gray_pixels: Any,
    *,
    bbox_2d: list[Any] | None = None,
    task: str = "orthographic_sheet",
    suppress_boxes: list[list[Any]] | tuple[list[Any], ...] = (),
    dimensions: list[str] = (),
    raw_words: list[dict[str, Any]] | None = None,
    geometry_entities: list[dict[str, Any]] | None = None,
    return_evidence: bool = False,
) -> Any:
    """Evidence-backed 2D CAD feature tags from callouts and OCR-masked contour geometry."""
    result = analyze_view_geometry_features(
        gray_pixels,
        bbox_2d=bbox_2d,
        suppress_boxes=suppress_boxes,
        dimensions=dimensions,
        raw_words=raw_words,
        geometry_entities=geometry_entities,
        task=task,
    )
    if return_evidence:
        return result
    return list(result.get("tags") or [])



