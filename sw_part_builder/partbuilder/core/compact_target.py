"""Compact Qwen training targets built from Schema v2.0 records.

Schema v2.0 stays the *storage / review* format.  This module converts a v2 record
into short, task-split samples so the model learns the drawing content instead of
copying boilerplate (verification_status, evidence, nulls, ...).

Three tasks per image (each answer is a short JSON object):
  views  -> {"proj": "...", "views": [{"id","role","box"}]}
  dims   -> {"dims":  [{"t","txt","box","v","f"}]}
  feats  -> {"feats": [{"id","k","v", ...geometry...}]}
  rels   -> {"rels":  [{"t","a","b","n"}]}   (section/detail/orthographic links)

All coordinates are integers in the *resized image* the model sees (crop space).
"""
from __future__ import annotations

import json
from typing import Any

from .annotation_schema_v2 import (
    bbox_to_list,
    extract_coordinate_context,
    geometry_to_crop_space,
    page_to_crop_bbox,
)
from .qwen_dataset import scale_bbox_2d

COMPACT_SYSTEM_PROMPT = (
    "You parse engineering drawings. Reply with compact valid JSON only. "
    "Coordinates are absolute pixels [x1,y1,x2,y2] in the given image. "
    "Use \"unknown\" when something is not clearly shown."
)

COMPACT_PROMPTS: dict[str, str] = {
    "views": (
        "Classify sheet task (orthographic_sheet|section|detail|isometric) and list drawing views. "
        "JSON keys: task, proj (first_angle|third_angle|unknown), views [id, role, box]."
    ),
    "dims": (
        "List every written dimension. JSON key dims, each with: t (type), txt (exact text), "
        "box, v (view id from Context views), f (feature id from Context features it measures, if clear)."
    ),
    "rels": (
        "List how views link to each other. JSON key rels, each with: t (section|detail|ortho|proj|shared), "
        "a (child/source id from Context views), b (parent/target id from Context views), "
        "n (label such as A-A or DETAIL B)."
    ),
    "feats": (
        "List the geometric features. JSON key feats, each with: id, k (kind), v (view id) "
        "and its geometry (c+r for circle/arc, c+rx+ry for ellipse, p for line, box for rectangle, pts for polyline)."
    ),
}

TASKS = tuple(COMPACT_PROMPTS)
DEFAULT_KEEP_STATUSES = frozenset({"verified"})
# The studio's "Add Relationship" button saves status "reviewed" and Mark Verified never upgrades it,
# so relationships are accepted at "reviewed" as well as "verified".
REL_KEEP_STATUSES = frozenset({"reviewed", "verified"})
_NON_ORTHO_TASKS = frozenset({"section", "detail", "isometric"})
_REL_SHORT = {
    "section_parent": "section",
    "detail_parent": "detail",
    "orthographic_correspondence": "ortho",
    "projection_pair": "proj",
    "shared_feature": "shared",
}


def estimate_tokens(text: str) -> int:
    """Rough token estimate for JSON text (about 3 characters per token)."""
    return max(1, len(text) // 3)


def _keep(item: dict[str, Any], keep: frozenset[str]) -> bool:
    return str(item.get("verification_status") or "").strip().lower() in keep


def _int_box(box: list[float] | None) -> list[int] | None:
    if box is None:
        return None
    return [int(round(v)) for v in box]


def _pt(p: Any) -> list[int]:
    return [int(round(float(p[0]))), int(round(float(p[1])))]


def _compact_view(view: dict[str, Any], ctx: dict[str, Any], src: tuple[int, int], dst: tuple[int, int]) -> dict[str, Any] | None:
    crop_box = view.get("bbox_crop_2d")
    if not (isinstance(crop_box, (list, tuple)) and len(crop_box) == 4):
        crop_box = page_to_crop_bbox(view.get("bbox"), ctx)
    if not crop_box:
        return None
    box = scale_bbox_2d(list(crop_box), src, dst)
    return {
        "id": str(view.get("view_id") or ""),
        "role": str(view.get("view_role") or "unknown"),
        "box": _int_box(box),
    }


def _compact_dim(dim: dict[str, Any], ctx: dict[str, Any], src: tuple[int, int], dst: tuple[int, int]) -> dict[str, Any] | None:
    txt = str(dim.get("raw_text") or "").strip()
    if not txt:
        return None
    out: dict[str, Any] = {"t": str(dim.get("dimension_type") or "unknown"), "txt": txt}
    page_box = bbox_to_list(dim.get("bbox"))
    if page_box is not None:
        crop_box = page_to_crop_bbox(page_box, ctx)
        if crop_box:
            out["box"] = _int_box(scale_bbox_2d(list(crop_box), src, dst))
    if dim.get("source_view_id"):
        out["v"] = str(dim["source_view_id"])
    target = dim.get("target_geometry_id")
    if target and str(dim.get("association_status") or "") != "unresolved":
        out["f"] = target if isinstance(target, str) else list(target)
    return out


def _compact_feat(ent: dict[str, Any], ctx: dict[str, Any], src: tuple[int, int], dst: tuple[int, int]) -> dict[str, Any] | None:
    crop = geometry_to_crop_space(ent, ctx)
    sx = dst[0] / float(max(1, src[0]))
    sy = dst[1] / float(max(1, src[1]))
    coords = crop.get("coordinates") or {}
    params = crop.get("parameters") or {}
    ptype = str(crop.get("primitive_type") or "")
    out: dict[str, Any] = {"id": str(crop.get("entity_id") or ""), "k": ptype}
    if crop.get("source_view_id"):
        out["v"] = str(crop["source_view_id"])
    try:
        if ptype in {"circle", "arc", "ellipse"}:
            c = coords["center"]
            out["c"] = [int(round(float(c[0]) * sx)), int(round(float(c[1]) * sy))]
            if "radius" in params:
                out["r"] = int(round(float(params["radius"]) * (sx + sy) / 2.0))
            if ptype == "ellipse":
                if "rx" in params:
                    out["rx"] = int(round(float(params["rx"]) * sx))
                if "ry" in params:
                    out["ry"] = int(round(float(params["ry"]) * sy))
                if "rotation_deg" in params:
                    out["rot"] = round(float(params["rotation_deg"]), 1)
            if ptype == "arc":
                # Schema v2 stores image-space angles (atan2 in pixel coords); sweep runs start -> end.
                out["a0"] = round(float(params.get("start_angle_deg", 0.0)), 1)
                out["a1"] = round(float(params.get("end_angle_deg", 0.0)), 1)
        elif ptype == "line":
            s, e = coords["start"], coords["end"]
            out["p"] = [int(round(float(s[0]) * sx)), int(round(float(s[1]) * sy)),
                        int(round(float(e[0]) * sx)), int(round(float(e[1]) * sy))]
        elif ptype == "rectangle":
            p1, p2 = coords["p1"], coords["p2"]
            out["box"] = [int(round(float(p1[0]) * sx)), int(round(float(p1[1]) * sy)),
                          int(round(float(p2[0]) * sx)), int(round(float(p2[1]) * sy))]
        elif ptype == "polyline":
            out["pts"] = [[int(round(float(p[0]) * sx)), int(round(float(p[1]) * sy))]
                          for p in coords.get("points") or [] if len(p) >= 2]
        else:
            return None
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    role = str(crop.get("line_role") or "visible")
    if role not in {"visible", ""}:
        out["role"] = role
    sem = str(crop.get("semantic_class") or "unspecified")
    if sem not in {"unspecified", ""}:
        out["cls"] = sem
    return out


def _feature_anchor_summary(feat: dict[str, Any]) -> dict[str, Any]:
    """Minimal feature ID + spatial anchor passed into dims prompts so feature IDs are grounded."""
    out: dict[str, Any] = {"id": feat["id"], "k": feat["k"]}
    if "v" in feat:
        out["v"] = feat["v"]
    for k in ("c", "r", "rx", "ry", "p", "box"):
        if k in feat:
            out[k] = feat[k]
    if "pts" in feat and feat["pts"]:
        out["pt0"] = feat["pts"][0]
    return out


def format_compact_user_prompt(
    task: str,
    targets: dict[str, dict[str, Any]],
    *,
    context_views: list[dict[str, Any]] | None = None,
) -> str:
    """Build the <image> + prompt text, injecting view/feature IDs when dims/rels/feats reference them."""
    base = COMPACT_PROMPTS[task]
    views_ctx = context_views if context_views is not None else (targets.get("views") or {}).get("views") or []
    feats_ctx = (targets.get("feats") or {}).get("feats") or []
    extras: list[str] = []
    if task in {"dims", "rels", "feats"} and views_ctx:
        extras.append("Context views: " + dumps_compact(views_ctx))
    if task == "dims" and feats_ctx:
        compact_anchors = [_feature_anchor_summary(f) for f in feats_ctx]
        extras.append("Context features: " + dumps_compact(compact_anchors))
    if not extras:
        return f"<image>\n{base}"
    return f"<image>\n{base}\n" + "\n".join(extras)


def build_compact_targets(
    v2_record: dict[str, Any],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    *,
    keep_statuses: frozenset[str] = DEFAULT_KEEP_STATUSES,
) -> dict[str, dict[str, Any]]:
    """Return {task: target_dict} for one record. Empty tasks are omitted (except isometric view guards)."""
    ctx = v2_record.get("coordinate_context") or extract_coordinate_context(v2_record)
    targets: dict[str, dict[str, Any]] = {}
    task_kind = str(
        v2_record.get("task")
        or (v2_record.get("target") or {}).get("view_type")
        or "orthographic_sheet"
    ).strip() or "orthographic_sheet"

    views = [
        v for v in (_compact_view(v, ctx, src_size, dst_size)
                    for v in v2_record.get("views") or []
                    if isinstance(v, dict) and _keep(v, keep_statuses))
        if v
    ]
    if task_kind == "orthographic_sheet" and views:
        proj = str((v2_record.get("drawing") or {}).get("projection_standard") or "unknown")
        if str((v2_record.get("drawing") or {}).get("projection_status") or "") != "verified":
            proj = "unknown"
        targets["views"] = {"task": task_kind, "proj": proj, "views": views}
    elif task_kind in _NON_ORTHO_TASKS and (views or task_kind == "isometric"):
        targets["views"] = {"task": task_kind, "proj": "unknown", "views": views}

    dims = [
        d for d in (_compact_dim(d, ctx, src_size, dst_size)
                    for d in v2_record.get("dimensions") or []
                    if isinstance(d, dict) and _keep(d, keep_statuses))
        if d
    ]
    if dims:
        targets["dims"] = {"dims": dims}

    feats = [
        f for f in (_compact_feat(g, ctx, src_size, dst_size)
                    for g in v2_record.get("geometry") or []
                    if isinstance(g, dict) and _keep(g, keep_statuses))
        if f
    ]
    if feats:
        targets["feats"] = {"feats": feats}

    rels = []
    for r in v2_record.get("relationships") or []:
        if not isinstance(r, dict) or str(r.get("verification_status") or "").lower() not in (REL_KEEP_STATUSES | keep_statuses):
            continue
        item: dict[str, Any] = {
            "t": _REL_SHORT.get(str(r.get("relationship_type") or ""), str(r.get("relationship_type") or "")),
            "a": str(r.get("source_id") or ""),
            "b": str(r.get("target_id") or ""),
        }
        note = str(r.get("description") or "").strip()
        if note:
            item["n"] = note
        if item["a"] and item["b"]:
            rels.append(item)
    if rels:
        targets["rels"] = {"rels": rels}
    return targets


def dumps_compact(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def export_compact_jsonl_dataset(
    annotations_dir: Any = None,
    dataset_dir: Any = None,
    output_dir: Any = None,
    *,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    require_verified: bool = True,
    keep_statuses: frozenset[str] = DEFAULT_KEEP_STATUSES,
    max_target_tokens: int = 900,
    strict: bool = False,
    source_collections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write compact train/val/test JSONL (+ resized images) from one or more reviewed v2 collections.

    Invalid records are skipped and reported (or raise with strict=True).  Targets longer
    than ``max_target_tokens`` (estimated) are not written; they are listed in the summary
    so you can crop that drawing more tightly instead of training on a truncated answer.
    """
    from pathlib import Path

    from PIL import Image

    from .annotation_schema_v2 import SCHEMA_VERSION_V2, build_v2_envelope_from_record
    from .qwen_dataset import (
        DEFAULT_MAX_PIXELS,
        DEFAULT_MIN_PIXELS,
        _assign_drawing_splits,
        _read_json,
        canonical_drawing_split_key,
        smart_resize_dimensions,
        validate_qwen_annotation,
    )

    if output_dir is None:
        raise ValueError("output_dir is required.")
    min_px = min_pixels or DEFAULT_MIN_PIXELS
    max_px = max_pixels or DEFAULT_MAX_PIXELS
    out_root = Path(output_dir).resolve()

    if source_collections:
        collections = list(source_collections)
    else:
        if annotations_dir is None or dataset_dir is None:
            raise ValueError("Provide annotations_dir and dataset_dir, or source_collections.")
        collections = [{
            "name": Path(dataset_dir).resolve().name,
            "annotations_dir": annotations_dir,
            "dataset_dir": dataset_dir,
        }]

    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for col in collections:
        col_name = str(col.get("name") or Path(col["dataset_dir"]).resolve().name)
        ann_root = Path(col["annotations_dir"]).resolve()
        d_root = Path(col["dataset_dir"]).resolve()
        if not ann_root.is_dir():
            raise FileNotFoundError(f"Annotations directory does not exist: {ann_root}")
        for ann_path in sorted(p for p in ann_root.glob("*.json") if p.name != "drafts_index.json"):
            raw = _read_json(ann_path)
            errs = validate_qwen_annotation(raw, d_root, require_verified=require_verified)
            if errs:
                if strict:
                    raise ValueError(f"{ann_path.name}: " + "; ".join(errs[:5]))
                skipped.append({"collection": col_name, "file": ann_path.name, "errors": errs[:5]})
                continue
            meta_path = d_root / "metadata" / f"{raw.get('image_id', '')}.json"
            meta = _read_json(meta_path) if meta_path.is_file() else None
            entries.append({
                "collection": col_name,
                "dataset_root": d_root,
                "raw": raw,
                "v2": build_v2_envelope_from_record(raw, metadata=meta, mark_legacy_flag=False),
            })
    if not entries:
        raise ValueError("No valid annotation records to export.")

    split_by_drawing = _assign_drawing_splits(
        [canonical_drawing_split_key(e["raw"]) for e in entries],
        seed=seed, val_ratio=val_ratio, test_ratio=test_ratio,
    )
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    lines: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    counts: dict[str, dict[str, int]] = {s: {t: 0 for t in TASKS} for s in lines}
    oversized: list[dict[str, Any]] = []
    max_seen = 0
    used_stems: set[str] = set()

    for idx, e in enumerate(entries):
        raw, v2, d_root = e["raw"], e["v2"], e["dataset_root"]
        split = split_by_drawing[canonical_drawing_split_key(raw)]
        src_w = int(raw["image_size_px"]["width"])
        src_h = int(raw["image_size_px"]["height"])
        dst_w, dst_h = smart_resize_dimensions(src_w, src_h, min_pixels=min_px, max_pixels=max_px)
        targets = build_compact_targets(v2, (src_w, src_h), (dst_w, dst_h), keep_statuses=keep_statuses)
        if not targets:
            continue
        stem = str(raw["image_id"])
        if stem in used_stems:
            stem = f"{e['collection']}_{stem}_{idx}"
        used_stems.add(stem)

        ctx = v2.get("coordinate_context") or extract_coordinate_context(v2)
        all_views_ctx = [
            cv for cv in (
                _compact_view(v, ctx, (src_w, src_h), (dst_w, dst_h))
                for v in v2.get("views") or []
                if isinstance(v, dict) and _keep(v, REL_KEEP_STATUSES | keep_statuses)
            )
            if cv
        ]

        with Image.open(d_root / str(raw["image_rel_path"])) as img:
            rgb = img.convert("RGB")
            if rgb.size != (dst_w, dst_h):
                rgb = rgb.resize((dst_w, dst_h), Image.BICUBIC)
            rgb.save(out_root / "images" / f"{stem}.png", format="PNG")
        for task, payload in targets.items():
            text = dumps_compact(payload)
            est = estimate_tokens(text)
            max_seen = max(max_seen, est)
            if est > max_target_tokens:
                oversized.append({"id": stem, "task": task, "est_tokens": est})
                continue
            user_prompt = format_compact_user_prompt(
                task,
                targets,
                context_views=all_views_ctx if task == "rels" else None,
            )
            sample = {
                "id": f"{stem}:{task}",
                "task": task,
                "collection": e["collection"],
                "source_drawing_id": raw.get("source_drawing_id"),
                "images": [f"images/{stem}.png"],
                "image_size_px": {"width": dst_w, "height": dst_h},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": text},
                ],
            }
            lines[split].append(json.dumps(sample, ensure_ascii=False))
            counts[split][task] += 1

    for name, rows in lines.items():
        (out_root / f"{name}.jsonl").write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    summary = {
        "format": "compact_v1",
        "source_schema": SCHEMA_VERSION_V2,
        "collections": [str(c.get("name") or Path(c["dataset_dir"]).name) for c in collections],
        "kept_statuses": sorted(keep_statuses),
        "records_exported": len(entries),
        "records_skipped": skipped,
        "split_counts": {k: len(v) for k, v in lines.items()},
        "task_counts": counts,
        "max_target_tokens_est": max_seen,
        "oversized_not_written": oversized,
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
