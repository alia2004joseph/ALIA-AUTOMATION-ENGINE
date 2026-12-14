"""Tests for Qwen2.5-VL-3B draft annotation generation, validation, and JSONL packaging."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from partbuilder.core import qwen_dataset
import train_qwen25vl_colab


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_dummy_png(path: Path, width: int, height: int) -> None:
    Image = pytest.importorskip("PIL.Image")
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", (width, height), 255)
    img.save(path, format="PNG")
    img.close()


def test_smart_resize_dimensions_and_bbox_scaling():
    w, h = qwen_dataset.smart_resize_dimensions(1006, 443)
    assert w % 28 == 0
    assert h % 28 == 0
    assert qwen_dataset.DEFAULT_MIN_PIXELS <= w * h <= qwen_dataset.DEFAULT_MAX_PIXELS

    w2, h2 = qwen_dataset.smart_resize_dimensions(1600, 1200)
    assert w2 % 28 == 0
    assert h2 % 28 == 0
    assert w2 * h2 <= qwen_dataset.DEFAULT_MAX_PIXELS

    scaled = qwen_dataset.scale_bbox_2d([100, 50, 500, 250], (1000, 500), (w2, h2))
    assert len(scaled) == 4
    assert 0 <= scaled[0] < scaled[2] <= w2
    assert 0 <= scaled[1] < scaled[3] <= h2


def test_prepare_validate_and_export_qwen_dataset(tmp_path: Path):
    dataset_root = tmp_path / "orthographic_v1"
    meta_dir = dataset_root / "metadata"

    # Drawing 1: multi-view ORTHO + SECT + ISO
    img_o1 = dataset_root / "images" / "ORTHO_0001.png"
    img_s1 = dataset_root / "other_views" / "section" / "SECT_0001.png"
    img_i1 = dataset_root / "other_views" / "isometric" / "ISO_0001.png"
    _make_dummy_png(img_o1, 800, 600)
    _make_dummy_png(img_s1, 300, 220)
    _make_dummy_png(img_i1, 260, 200)

    _write_json(
        meta_dir / "ORTHO_0001.json",
        {
            "image_id": "ORTHO_0001",
            "source_filename": "PartA.pdf",
            "source_drawing_id": "PartA_p001",
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "output_image_path": "images/ORTHO_0001.png",
            "crop_coordinates": {"x": 50, "y": 100, "width": 800, "height": 600},
            "crop_dimensions": {"width": 800, "height": 600},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 100, "y": 140, "width": 220, "height": 180}},
                {"view_id": "view-02", "bbox_px": {"x": 450, "y": 380, "width": 260, "height": 220}},
            ],
        },
    )
    _write_json(
        meta_dir / "SECT_0001.json",
        {
            "image_id": "SECT_0001",
            "source_filename": "PartA.pdf",
            "source_drawing_id": "PartA_p001",
            "view_category": "section",
            "extraction_status": "preserved_other_view",
            "output_image_path": "other_views/section/SECT_0001.png",
            "crop_dimensions": {"width": 300, "height": 220},
            "associated_label": {"raw_text": "SECTION A-A SCALE 2 : 1", "identifier": "A-A"},
        },
    )
    _write_json(
        meta_dir / "ISO_0001.json",
        {
            "image_id": "ISO_0001",
            "source_filename": "PartA.pdf",
            "source_drawing_id": "PartA_p001",
            "view_category": "isometric",
            "extraction_status": "preserved_other_view",
            "output_image_path": "other_views/isometric/ISO_0001.png",
            "crop_dimensions": {"width": 260, "height": 200},
        },
    )

    # Drawing 2 & 3: single-view ORTHO + DETAIL + REJECTED (rejected must be skipped)
    _make_dummy_png(dataset_root / "images" / "ORTHO_0002.png", 900, 420)
    _make_dummy_png(dataset_root / "other_views" / "detailed" / "DETAIL_0001.png", 280, 240)
    _make_dummy_png(dataset_root / "images" / "ORTHO_0003.png", 640, 480)
    _make_dummy_png(dataset_root / "rejected" / "REJECTED_0001.png", 400, 150)

    _write_json(
        meta_dir / "ORTHO_0002.json",
        {
            "image_id": "ORTHO_0002",
            "source_filename": "PartB.pdf",
            "source_drawing_id": "PartB_p001",
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "output_image_path": "images/ORTHO_0002.png",
            "crop_coordinates": {"x": 0, "y": 200, "width": 900, "height": 420},
            "crop_dimensions": {"width": 900, "height": 420},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 40, "y": 240, "width": 800, "height": 340}},
            ],
        },
    )
    _write_json(
        meta_dir / "DETAIL_0001.json",
        {
            "image_id": "DETAIL_0001",
            "source_filename": "PartB.pdf",
            "source_drawing_id": "PartB_p001",
            "view_category": "detailed",
            "extraction_status": "preserved_other_view",
            "output_image_path": "other_views/detailed/DETAIL_0001.png",
            "crop_dimensions": {"width": 280, "height": 240},
            "associated_label": {"raw_text": "DETAIL B", "identifier": "B"},
        },
    )
    _write_json(
        meta_dir / "ORTHO_0003.json",
        {
            "image_id": "ORTHO_0003",
            "source_filename": "PartC.pdf",
            "source_drawing_id": "PartC_p001",
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "output_image_path": "images/ORTHO_0003.png",
            "crop_coordinates": {"x": 0, "y": 0, "width": 640, "height": 480},
            "crop_dimensions": {"width": 640, "height": 480},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 40, "y": 40, "width": 560, "height": 400}},
            ],
        },
    )
    _write_json(
        meta_dir / "REJECTED_0001.json",
        {
            "image_id": "REJECTED_0001",
            "source_filename": "PartC.pdf",
            "source_drawing_id": "PartC_p001",
            "view_category": "uncertain",
            "extraction_status": "rejected",
            "output_image_path": "rejected/REJECTED_0001.png",
            "crop_dimensions": {"width": 400, "height": 150},
        },
    )

    summary = qwen_dataset.prepare_qwen_draft_annotations(dataset_root, iso_limit=1)
    assert summary["total_generated"] == 6
    assert summary["generated_counts"] == {
        "detail": 1,
        "isometric": 1,
        "orthographic_sheet": 3,
        "section": 1,
    }

    drafts_dir = dataset_root / "qwen_annotations" / "drafts"
    assert not (drafts_dir / "REJECTED_0001.json").exists()

    o1_draft = json.loads((drafts_dir / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert o1_draft["target"]["projection_standard"] == "third_angle"
    # Crop origin (50, 100) subtracted from view-01 (100, 140, w=220, h=180)
    assert o1_draft["target"]["views"][0]["bbox_2d"] == [50, 40, 270, 220]
    assert o1_draft["target"]["views"][0]["role"] == "unknown"

    s1_draft = json.loads((drafts_dir / "SECT_0001.json").read_text(encoding="utf-8"))
    assert s1_draft["target"]["section_id"] == "A-A"
    assert s1_draft["target"]["scale"] == "2:1"
    assert s1_draft["target"]["ignore_hatching"] is True

    # Strict export rejects unverified drafts & unknown multi-view roles
    with pytest.raises(ValueError, match="validation failed"):
        qwen_dataset.export_qwen_jsonl_dataset(
            drafts_dir, dataset_root, tmp_path / "jsonl_fail", require_verified=True
        )

    # Mark all drafts verified & assign roles on ORTHO_0001
    for p in sorted(drafts_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["review_status"] = "verified"
        if rec["image_id"] == "ORTHO_0001":
            rec["target"]["views"][0]["role"] = "top"
            rec["target"]["views"][1]["role"] = "front"
            rec["target"]["views"][1]["dimensions"] = ["Ø20", "82"]
        p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    # Re-running draft preparation with overwrite=False preserves verified edits
    rescan = qwen_dataset.prepare_qwen_draft_annotations(dataset_root, overwrite=False)
    assert rescan["skipped_existing"] == 6

    jsonl_dir = tmp_path / "qwen_jsonl"
    export_summary = qwen_dataset.export_qwen_jsonl_dataset(
        drafts_dir,
        dataset_root,
        jsonl_dir,
        seed=42,
        val_ratio=0.30,
        test_ratio=0.30,
        require_verified=True,
        resize_images=True,
    )
    assert export_summary["total_samples"] == 6
    assert export_summary["unique_source_drawings"] == 3

    # Verify zero source_drawing_id leakage across splits
    seen_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        lines = [
            json.loads(line)
            for line in (jsonl_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        seen_by_split[split] = {row["source_drawing_id"] for row in lines}
        for row in lines:
            assert (jsonl_dir / row["images"][0]).is_file()
            asst = json.loads(row["messages"][2]["content"])
            assert "view_type" in asst
    assert not (seen_by_split["train"] & seen_by_split["val"])
    assert not (seen_by_split["train"] & seen_by_split["test"])
    assert not (seen_by_split["val"] & seen_by_split["test"])


def test_evaluate_prediction_metrics():
    gold = {
        "view_type": "orthographic_sheet",
        "is_2d_sketch_source": True,
        "projection_standard": "third_angle",
        "views": [
            {"view_id": "view-01", "role": "top", "bbox_2d": [10, 10, 100, 100], "dimensions": ["Ø12"], "sketch_entities": []},
            {"view_id": "view-02", "role": "front", "bbox_2d": [10, 120, 100, 220], "dimensions": ["50", "82"], "sketch_entities": []},
        ],
    }
    pred_text = json.dumps({
        "view_type": "orthographic_sheet",
        "is_2d_sketch_source": True,
        "projection_standard": "third_angle",
        "views": [
            {"view_id": "view-01", "role": "top", "bbox_2d": [12, 12, 98, 98], "dimensions": ["Ø12"], "sketch_entities": []},
            {"view_id": "view-02", "role": "front", "bbox_2d": [10, 120, 100, 220], "dimensions": ["50"], "sketch_entities": []},
        ],
    })
    metrics = train_qwen25vl_colab.evaluate_prediction_metrics([(gold, f"```json\n{pred_text}\n```")])
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["view_type_acc"] == 1.0
    assert metrics["role_acc"] == 1.0
    assert 0.75 <= metrics["dim_f1"] <= 0.85
