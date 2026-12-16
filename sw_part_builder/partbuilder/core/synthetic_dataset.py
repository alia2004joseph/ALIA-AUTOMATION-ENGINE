"""Build a studio-compatible synthetic dataset (images + verified Schema v2.0 labels) from DXF drawings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .dxf_labeler import parse_dxf, render_and_label
from .label_preview import draw_label_overlay
from .scan_degrade import LEVELS, params_to_dict, sample_params, degrade, transform_labels

DEFAULT_LEVEL_MIX = {"clean": 0.15, "mild": 0.25, "medium": 0.35, "heavy": 0.25}


def _stable_seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _box_wh(b: list[float]) -> dict[str, float]:
    return {"x": b[0], "y": b[1], "width": b[2] - b[0], "height": b[3] - b[1]}


def build_synthetic_dataset(
    dxf_dir: Any,
    output_dir: Any,
    *,
    variants: int = 5,
    page_px: int = 2400,
    seed: int = 42,
    projection_standard: str = "unknown",
    level_mix: dict[str, float] | None = None,
    include_plain_lines: bool = False,
    ignore_layers: str | None = None,
    preview_dir: Any = None,
    preview_per_drawing: int = 2,
) -> dict[str, Any]:
    """Render every DXF in ``dxf_dir`` ``variants`` times with random scan degradation.

    Output is ``output_dir`` (a studio dataset root: images/, metadata/, qwen_annotations/drafts/).
    All variants of one DXF share ``source_drawing_id`` so train/val/test splits never leak.

    If ``preview_dir`` is given, the first ``preview_per_drawing`` variants of every drawing are also saved
    there with the labels drawn on top (for human checking only; training images stay clean).
    """
    from . import qwen_dataset

    prev_root = Path(preview_dir).resolve() if preview_dir else None
    if prev_root:
        prev_root.mkdir(parents=True, exist_ok=True)
    mix = level_mix or DEFAULT_LEVEL_MIX
    levels = [k for k in mix if k in LEVELS]
    probs = np.array([mix[k] for k in levels], dtype=float)
    probs = probs / probs.sum()

    root = Path(output_dir).resolve()
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    dxfs = sorted(Path(dxf_dir).glob("*.dxf"))
    if not dxfs:
        raise FileNotFoundError(f"No .dxf files found in {dxf_dir}")

    skipped: list[dict[str, Any]] = []
    plan: dict[str, dict[str, Any]] = {}
    degrade_log: dict[str, Any] = {}
    for dxf in dxfs:
        try:
            rd = render_and_label(parse_dxf(dxf), page_px=page_px, projection_standard=projection_standard,
                                  include_plain_lines=include_plain_lines, ignore_layers=ignore_layers)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"file": dxf.name, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if rd.warnings or not rd.views or not rd.dimensions and not rd.geometry:
            skipped.append({"file": dxf.name, "reason": "; ".join(rd.warnings) or "no views/labels found"})
            continue
        rng = np.random.default_rng(_stable_seed(seed, dxf.stem))
        for k in range(variants):
            level = str(rng.choice(levels, p=probs))
            vseed = _stable_seed(seed, dxf.stem, k)
            params = sample_params(np.random.default_rng(vseed), level, seed=vseed)
            img, H = degrade(rd.image, params)
            views, geo, dims = transform_labels(H, rd.views, rd.geometry, rd.dimensions)
            image_id = f"SYN_{dxf.stem}_{k:02d}"
            cv2.imwrite(str(root / "images" / f"{image_id}.png"), img)
            if prev_root and k < preview_per_drawing:
                cv2.imwrite(str(prev_root / f"{image_id}_preview.png"), draw_label_overlay(img, views, geo, dims))
            h, w = img.shape[:2]
            (root / "metadata" / f"{image_id}.json").write_text(json.dumps({
                "image_id": image_id, "source_filename": dxf.name, "source_drawing_id": dxf.stem,
                "view_category": "orthographic", "extraction_status": "accepted",
                "output_image_path": f"images/{image_id}.png",
                "crop_coordinates": {"x": 0, "y": 0, "width": w, "height": h},
                "crop_dimensions": {"width": w, "height": h},
                "included_views": [{"view_id": v["view_id"], "bbox_px": _box_wh(v["bbox_2d"])} for v in views],
                "synthetic": True,
            }, indent=1), encoding="utf-8")
            plan[image_id] = {"views": views, "geometry": geo, "dimensions": dims, "projection": projection_standard}
            degrade_log[image_id] = params_to_dict(params)

    if not plan:
        raise ValueError(f"Nothing generated; skipped: {skipped}")
    qwen_dataset.prepare_qwen_draft_annotations(root)
    drafts = root / "qwen_annotations" / "drafts"
    for image_id, item in plan.items():
        path = drafts / f"{image_id}.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["review_status"] = "verified"
        rec["synthetic"] = True
        if item["projection"] in {"first_angle", "third_angle"}:
            rec["drawing"]["projection_standard"] = item["projection"]
            rec["drawing"]["projection_status"] = "verified"
            rec["target"]["projection_standard"] = item["projection"]
        rec["views"] = [{
            "view_id": v["view_id"], "view_type": "orthographic", "view_role": v["view_role"],
            "suggested_role": v["view_role"], "role_status": "verified",
            "bbox": {"x1": v["bbox_2d"][0], "y1": v["bbox_2d"][1], "x2": v["bbox_2d"][2], "y2": v["bbox_2d"][3]},
            "bbox_crop_2d": v["bbox_2d"], "verification_status": "verified",
        } for v in item["views"]]
        by_id = {v["view_id"]: v["view_role"] for v in item["views"]}
        rec["geometry"] = item["geometry"]
        rec["dimensions"] = item["dimensions"]
        from .annotation_schema_v2 import sync_legacy_target_from_v2

        sync_legacy_target_from_v2(rec)
        for tv in rec["target"]["views"]:
            tv["role"] = tv["suggested_role"] = by_id.get(tv["view_id"], tv.get("role", "unknown"))
        path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")

    summary = {
        "drawings": len({i.rsplit("_", 1)[0] for i in plan}),
        "images": len(plan),
        "skipped": skipped,
        "level_counts": {lv: sum(1 for v in degrade_log.values() if v["level"] == lv) for lv in LEVELS},
        "output_dir": str(root),
        "preview_dir": str(prev_root) if prev_root else None,
    }
    (root / "synthetic_summary.json").write_text(json.dumps({**summary, "degradation": degrade_log}, indent=1), encoding="utf-8")
    return summary
