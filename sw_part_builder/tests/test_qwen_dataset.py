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
    assert o1_draft["schema_version"] == "2.0"
    assert o1_draft["target"]["projection_standard"] == "unknown"
    assert o1_draft["drawing"]["projection_standard"] == "unknown"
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

    # View-only JSONL export preserves exact per-image count (6)
    jsonl_view_dir = tmp_path / "qwen_jsonl_views"
    view_export_summary = qwen_dataset.export_qwen_jsonl_dataset(
        drafts_dir,
        dataset_root,
        jsonl_view_dir,
        seed=42,
        val_ratio=0.30,
        test_ratio=0.30,
        require_verified=True,
        resize_images=True,
        include_full_sheet=False,
        include_qa_tasks=False,
    )
    assert view_export_summary["total_samples"] == 6
    assert view_export_summary["unique_source_drawings"] == 3

    # Full unified Schema v2.0 export (views + grounded QA + manifests)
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
        include_full_sheet=True,
        include_qa_tasks=True,
    )
    assert export_summary["total_samples"] > 6
    assert export_summary["unique_source_drawings"] == 3
    assert (jsonl_dir / "dataset_manifest.json").is_file()
    assert (jsonl_dir / "split_manifest.json").is_file()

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
            assert "view_type" in asst or "task" in asst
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


def test_filter_summarize_ocr_candidates_and_canvas_math():
    assert qwen_dataset.parse_tag_input("Ø12, 50; R5\nØ12") == ["Ø12", "50", "R5"]

    records = [
        {"image_id": "ORTHO_0001", "task": "orthographic_sheet", "review_status": "draft", "source_filename": "Bracket.pdf"},
        {"image_id": "SECT_0001", "task": "section", "review_status": "verified", "source_filename": "Bracket.pdf"},
        {"image_id": "ISO_0001", "task": "isometric", "review_status": "auto_seeded", "source_filename": "Cover.pdf"},
    ]
    assert len(qwen_dataset.filter_qwen_records(records, status_filter="needs_review")) == 2
    assert len(qwen_dataset.filter_qwen_records(records, status_filter="draft")) == 1
    assert len(qwen_dataset.filter_qwen_records(records, task_filter="section")) == 1
    assert len(qwen_dataset.filter_qwen_records(records, search_query="cover")) == 1

    summary = qwen_dataset.summarize_qwen_records(records)
    assert summary["total"] == 3
    assert summary["verified"] == 1
    assert summary["draft"] == 1
    assert summary["auto_seeded"] == 1
    assert summary["ready_for_strict_export"] is False

    # Canvas <-> original image coordinate roundtrip
    transform = qwen_dataset.compute_canvas_fit_transform(1000, 500, 532, 432)
    cbox = qwen_dataset.image_bbox_to_canvas([100, 50, 400, 250], transform)
    roundtrip = qwen_dataset.canvas_bbox_to_image(cbox, transform, 1000, 500)
    assert roundtrip == [100, 50, 400, 250]
    assert qwen_dataset.hit_test_bbox_handle(cbox[0], cbox[1], cbox) == "nw"
    assert qwen_dataset.hit_test_bbox_handle((cbox[0] + cbox[2]) / 2, (cbox[1] + cbox[3]) / 2, cbox) == "move"
    assert qwen_dataset.hit_test_bbox_handle(0.0, 0.0, cbox) is None

    # OCR word parsing separates scale from dimension candidates and assigns nearest view
    words = [
        {"text": "SCALE", "bbox_px": {"x0": 20, "top": 20, "x1": 70, "bottom": 35}},
        {"text": "2:1", "bbox_px": {"x0": 75, "top": 20, "x1": 100, "bottom": 35}},
        {"text": "Ø20", "bbox_px": {"x0": 150, "top": 120, "x1": 185, "bottom": 135}},
        {"text": "82", "bbox_px": {"x0": 520, "top": 260, "x1": 545, "bottom": 275}},
    ]
    views = [
        {"view_id": "view-01", "bbox_2d": [100, 80, 320, 260]},
        {"view_id": "view-02", "bbox_2d": [460, 180, 680, 360]},
    ]
    parsed = qwen_dataset.extract_dimension_candidates_from_ocr_words(
        words, views=views, image_size_px=(800, 600)
    )
    assert parsed["scale_hint"] == "2:1"
    assert "Ø20" in parsed["by_view"]["view-01"]
    assert "82" in parsed["by_view"]["view-02"]
    assert "2:1" not in parsed["all_candidates"]


def test_qwen_annotation_service_workflow(tmp_path: Path, monkeypatch):
    from partbuilder.services import qwen_annotation_service

    dataset_root = tmp_path / "orthographic_v1"
    meta_dir = dataset_root / "metadata"
    _make_dummy_png(dataset_root / "images" / "ORTHO_0001.png", 800, 600)
    _make_dummy_png(dataset_root / "rejected" / "REJECTED_0001.png", 300, 150)

    _write_json(
        meta_dir / "ORTHO_0001.json",
        {
            "image_id": "ORTHO_0001",
            "source_filename": "Shaft.pdf",
            "source_drawing_id": "Shaft_p001",
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "output_image_path": "images/ORTHO_0001.png",
            "crop_coordinates": {"x": 0, "y": 0, "width": 800, "height": 600},
            "crop_dimensions": {"width": 800, "height": 600},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 50, "y": 50, "width": 300, "height": 220}},
                {"view_id": "view-02", "bbox_px": {"x": 420, "y": 50, "width": 300, "height": 220}},
            ],
        },
    )
    _write_json(
        meta_dir / "REJECTED_0001.json",
        {
            "image_id": "REJECTED_0001",
            "source_filename": "Shaft.pdf",
            "source_drawing_id": "Shaft_p001",
            "view_category": "uncertain",
            "extraction_status": "rejected",
            "output_image_path": "rejected/REJECTED_0001.png",
            "crop_dimensions": {"width": 300, "height": 150},
        },
    )

    session = qwen_annotation_service.open_qwen_dataset_folder(dataset_root, auto_seed=True)
    assert len(session["records"]) == 1
    rec = session["records"][0]
    assert rec["image_id"] == "ORTHO_0001"

    # Cannot mark multi-view draft verified while roles are still 'unknown'
    ok, errs, _ = qwen_annotation_service.save_annotation_record(
        rec, dataset_root, mark_verified=True
    )
    assert ok is False
    assert any("unknown" in err for err in errs)
    assert rec["review_status"] == "draft"

    # Mock offline OCR to verify dimension pre-fill stays strictly inside dimensions (never geometry)
    monkeypatch.setattr(
        qwen_annotation_service,
        "get_offline_ocr_status",
        lambda: {"status": "available", "engine": "Tesseract"},
    )
    monkeypatch.setattr(
        qwen_annotation_service,
        "recognize_image_text",
        lambda _img: (
            [
                {"text": "Ø25", "bbox_px": {"x0": 120, "top": 120, "x1": 160, "bottom": 135}},
                {"text": "M8x1.25", "bbox_px": {"x0": 500, "top": 140, "x1": 560, "bottom": 155}},
            ],
            {"status": "available"},
        ),
    )
    ocr_res = qwen_annotation_service.prefill_ocr_dimensions_for_record(rec, dataset_root)
    assert ocr_res["status"] == "ok"
    assert ocr_res["added_count"] == 2
    assert rec["target"]["views"][0]["dimensions"] == ["Ø25"]
    assert rec["target"]["views"][1]["dimensions"] == ["M8x1.25"]
    assert rec["target"]["views"][0]["sketch_entities"] == []

    # Assign roles -> save & verify succeeds -> regenerate restores original draft
    rec["target"]["views"][0]["role"] = "front"
    rec["target"]["views"][1]["role"] = "right"
    ok2, errs2, saved_path = qwen_annotation_service.save_annotation_record(
        rec, dataset_root, mark_verified=True
    )
    assert ok2 is True and errs2 == []
    assert saved_path is not None and saved_path.is_file()
    assert rec["review_status"] == "verified"

    rebuilt = qwen_annotation_service.regenerate_single_draft_from_metadata("ORTHO_0001", dataset_root)
    assert rebuilt["review_status"] == "draft"
    assert rebuilt["target"]["views"][0]["role"] == "unknown"


def test_infer_roles_tokens_and_auto_annotate_dataset(tmp_path: Path, monkeypatch):
    from partbuilder.services import qwen_annotation_service

    # 1. Orthographic role heuristics (third_angle vs first_angle)
    views_layout = [
        {"view_id": "view-01", "bbox_2d": [100, 40, 300, 140]},   # above front
        {"view_id": "view-02", "bbox_2d": [100, 180, 300, 320]},  # central anchor -> front
        {"view_id": "view-03", "bbox_2d": [360, 180, 500, 320]},  # right of front
    ]
    assert qwen_dataset.infer_orthographic_view_roles(views_layout, "third_angle") == [
        "top",
        "front",
        "right",
    ]
    assert qwen_dataset.infer_orthographic_view_roles(views_layout, "first_angle") == [
        "bottom",
        "front",
        "left",
    ]
    assert qwen_dataset.infer_orthographic_view_roles(views_layout, "unknown") == [
        "unknown",
        "unknown",
        "unknown",
    ]

    # 2. PDF word mapping to crop-relative px & token bbox extraction
    mapped = qwen_annotation_service._map_pdf_words_to_crop_px(
        [{"text": "Ø30", "x0": 150.0, "top": 120.0, "x1": 190.0, "bottom": 135.0}],
        page_width_pt=600.0,
        page_height_pt=400.0,
        orig_w=1200,
        orig_h=800,
        crop_coords={"x": 200, "y": 100, "width": 600, "height": 500},
    )
    assert len(mapped) == 1
    assert mapped[0]["bbox_px"]["x0"] == pytest.approx(100.0)
    assert mapped[0]["bbox_px"]["top"] == pytest.approx(140.0)

    # 3. Full auto-annotation on unverified drafts (and source PDF folder discovery)
    src_dir = tmp_path / "source_drawings"
    dataset_root = tmp_path / "orthographic_v1"
    meta_dir = dataset_root / "metadata"
    _make_dummy_png(src_dir / "Plate.png", 1200, 900)
    _make_dummy_png(dataset_root / "images" / "ORTHO_0001.png", 800, 500)
    _make_dummy_png(dataset_root / "images" / "ORTHO_0002.png", 500, 400)

    _write_json(
        meta_dir / "extraction_report.json",
        {"input_directory": str(src_dir)},
    )
    _write_json(
        meta_dir / "ORTHO_0001.json",
        {
            "image_id": "ORTHO_0001",
            "source_filename": "Plate.png",
            "source_reference": "Plate.png",
            "source_drawing_id": "Plate_p001",
            "page_number": 1,
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "projection_note": "THIRD ANGLE PROJECTION",
            "output_image_path": "images/ORTHO_0001.png",
            "original_image_dimensions": {"width": 1200, "height": 900},
            "crop_coordinates": {"x": 100, "y": 80, "width": 800, "height": 500},
            "crop_dimensions": {"width": 800, "height": 500},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 140, "y": 100, "width": 220, "height": 120}},
                {"view_id": "view-02", "bbox_px": {"x": 140, "y": 260, "width": 220, "height": 180}},
                {"view_id": "view-03", "bbox_px": {"x": 420, "y": 260, "width": 180, "height": 180}},
            ],
        },
    )
    _write_json(
        meta_dir / "ORTHO_0002.json",
        {
            "image_id": "ORTHO_0002",
            "source_filename": "Plate.png",
            "source_reference": "Plate.png",
            "source_drawing_id": "Plate2_p001",
            "page_number": 1,
            "view_category": "orthographic",
            "extraction_status": "accepted",
            "output_image_path": "images/ORTHO_0002.png",
            "crop_coordinates": {"x": 0, "y": 0, "width": 500, "height": 400},
            "crop_dimensions": {"width": 500, "height": 400},
            "included_views": [
                {"view_id": "view-01", "bbox_px": {"x": 40, "y": 40, "width": 400, "height": 300}},
            ],
        },
    )

    session = qwen_annotation_service.open_qwen_dataset_folder(dataset_root, auto_seed=True)
    assert session["source_input_dir"] == src_dir.resolve()

    # Pre-verify ORTHO_0002 so auto-annotate must leave it untouched
    rec2 = next(r for r in session["records"] if r["image_id"] == "ORTHO_0002")
    rec2["review_status"] = "verified"
    rec2["target"]["views"][0]["dimensions"] = ["CUSTOM_99"]
    qwen_annotation_service.save_annotation_record(rec2, dataset_root, mark_verified=True)

    monkeypatch.setattr(
        qwen_annotation_service,
        "get_offline_ocr_status",
        lambda: {"status": "available", "engine": "Tesseract"},
    )

    def _fake_ocr(ocr_img):
        # Account for automatic 2x upscaling when crop min-side < 600
        scale = ocr_img.size[0] / 800.0
        return (
            [{
                "text": "Ø18",
                "bbox_px": {
                    "x0": 80 * scale,
                    "top": 210 * scale,
                    "x1": 120 * scale,
                    "bottom": 225 * scale,
                },
            }],
            {"status": "completed"},
        )

    monkeypatch.setattr(qwen_annotation_service, "recognize_image_text", _fake_ocr)

    # Simulate stale v1 cache with empty tokens to verify automatic v2 re-annotation
    qwen_annotation_service.save_cached_token_info(
        "ORTHO_0001",
        dataset_root,
        {"image_id": "ORTHO_0001", "auto_annotated": True, "tokens": []},
    )

    res = qwen_annotation_service.auto_annotate_dataset(
        session["records"], dataset_root, only_unprocessed=True
    )
    assert res["processed"] == 1  # only ORTHO_0001; verified ORTHO_0002 skipped
    rec1 = next(r for r in session["records"] if r["image_id"] == "ORTHO_0001")
    assert [v["role"] for v in rec1["target"]["views"]] == ["top", "front", "right"]
    assert "Ø18" in rec1["target"]["views"][1]["dimensions"]
    assert rec2["target"]["views"][0]["dimensions"] == ["CUSTOM_99"]

    cached = qwen_annotation_service.load_cached_token_info("ORTHO_0001", dataset_root)
    assert cached["auto_annotated"] is True
    assert cached["auto_annotate_version"] == 3
    assert cached["tokens"][0]["text"] == "Ø18"
    assert len(cached["tokens"][0]["bbox_2d"]) == 4
    assert isinstance(cached.get("feature_evidence"), dict)

    # Fallback from non-dimension pdf_native words (e.g. PDF watermark) to offline_ocr
    with monkeypatch.context() as mp:
        mp.setattr(
            qwen_annotation_service,
            "load_source_page_reference",
            lambda *a, **kw: {
                "native_words_in_crop": [
                    {"text": "SOLIDWORKS", "bbox_px": {"x0": 5, "top": 5, "x1": 90, "bottom": 20}}
                ]
            },
        )
        words, _sz, gray_im, word_src = qwen_annotation_service._collect_words_for_record(
            rec1, dataset_root, source_root=src_dir
        )
        if gray_im is not None:
            gray_im.close()
        assert word_src == "offline_ocr"
        assert any(w["text"] == "Ø18" for w in words)

    # Stale v2 draft upgrade: bare numeric "18" upgrades to recovered "Ø18" when upgrading v2 -> v3
    rec1["target"]["views"][1]["dimensions"] = ["18", "CUSTOM_NOTE"]
    qwen_annotation_service.save_cached_token_info(
        "ORTHO_0001",
        dataset_root,
        {"image_id": "ORTHO_0001", "auto_annotated": True, "auto_annotate_version": 2, "word_source": "offline_ocr", "tokens": []},
    )
    up_res = qwen_annotation_service.auto_annotate_dataset(
        session["records"], dataset_root, only_unprocessed=True
    )
    assert up_res["processed"] == 1
    assert "Ø18" in rec1["target"]["views"][1]["dimensions"]
    assert "18" not in rec1["target"]["views"][1]["dimensions"]
    assert "CUSTOM_NOTE" in rec1["target"]["views"][1]["dimensions"]

    # Source page reference returns raster image + exact crop highlight rectangle
    src_ref = qwen_annotation_service.load_source_page_reference(
        "ORTHO_0001", dataset_root, include_image=True
    )
    assert src_ref["status"] == "ok"
    assert src_ref["crop_bbox_on_page"] == [100, 80, 900, 580]


def test_cad_symbol_recovery_quick_toggles_and_callouts():
    from partbuilder.core import cad_symbol_recovery

    assert cad_symbol_recovery.normalize_cad_callout_text("⌀ 25") == "Ø25"
    assert cad_symbol_recovery.normalize_cad_callout_text("%%c18 +/- 0.05") == "Ø18 ± 0.05"
    assert cad_symbol_recovery.normalize_cad_callout_text("30 DEG") == "30°"
    assert cad_symbol_recovery.normalize_cad_callout_text("⌴ Ø16") == "CBORE Ø16"
    assert cad_symbol_recovery.normalize_cad_callout_text("⌵ 90°") == "CSK 90°"
    assert cad_symbol_recovery.normalize_cad_callout_text("C 2") == "C2"
    assert cad_symbol_recovery.normalize_cad_callout_text("↧ 15") == "↧15"

    # Quick toolbar toggles
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("250", "Ø") == "Ø250"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("Ø250", "Ø") == "250"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("Ø250", "R") == "R250"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("2X 12", "Ø") == "2X Ø12"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("30", "°") == "30°"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("30°", "°") == "30"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("Ø18", "CBORE") == "CBORE Ø18"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("CBORE Ø18", "CBORE") == "Ø18"
    assert cad_symbol_recovery.toggle_symbol_on_dimension_text("0.05", "±") == "±0.05"

    # Recover misread Ø glyphs ("O65") and Dia neighbors ("20.0 Dia")
    words = [
        {"text": "O65", "bbox_px": {"x0": 40, "top": 40, "x1": 80, "bottom": 60}},
        {"text": "20.0", "bbox_px": {"x0": 200, "top": 40, "x1": 240, "bottom": 60}},
        {"text": "Dia", "bbox_px": {"x0": 246, "top": 40, "x1": 276, "bottom": 60}},
        {"text": "C2", "bbox_px": {"x0": 40, "top": 100, "x1": 65, "bottom": 120}},
        {"text": "2", "bbox_px": {"x0": 40, "top": 140, "x1": 50, "bottom": 160}},
        {"text": "x", "bbox_px": {"x0": 54, "top": 140, "x1": 64, "bottom": 160}},
        {"text": "45°", "bbox_px": {"x0": 68, "top": 140, "x1": 96, "bottom": 160}},
        {"text": "↧15", "bbox_px": {"x0": 40, "top": 180, "x1": 75, "bottom": 200}},
        {"text": "CBORE", "bbox_px": {"x0": 40, "top": 220, "x1": 105, "bottom": 240}},
        {"text": "Ø16", "bbox_px": {"x0": 110, "top": 220, "x1": 145, "bottom": 240}},
    ]
    parsed = qwen_dataset.extract_dimension_candidates_from_ocr_words(
        words, image_size_px=(400, 300)
    )
    assert "Ø65" in parsed["all_candidates"]
    assert "Ø20.0" in parsed["all_candidates"]
    assert "C2" in parsed["all_candidates"]
    assert "2 x 45°" in parsed["all_candidates"]
    assert "45°" not in parsed["all_candidates"]
    assert "↧15" in parsed["all_candidates"]
    assert "CBORE Ø16" in parsed["all_candidates"]

    # Enriched system prompt & preset tags include CAD semantics and thread
    assert "CBORE" in qwen_dataset.QWEN_SYSTEM_PROMPT
    assert "chamfer" in qwen_dataset.QWEN_SYSTEM_PROMPT
    assert "thread" in qwen_dataset.COMMON_SKETCH_ENTITY_TAGS["orthographic_sheet"]


def test_pixel_slashed_circle_recovery_and_fillet_vs_chamfer():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from partbuilder.core import cad_symbol_recovery

    # 1. Synthetic slashed-circle Ø pixel patch immediately left of bare OCR token "250"
    img = np.full((120, 220), 255, dtype=np.uint8)
    cv2.circle(img, (44, 60), 11, 0, 2)
    cv2.line(img, (32, 74), (56, 46), 0, 2)
    # Word bbox covers "250" to the right of the Ø glyph
    words = [{"text": "250", "bbox_px": {"x0": 62, "top": 47, "x1": 112, "bottom": 73}}]
    recovered = cad_symbol_recovery.recover_cad_symbols_in_words(words, gray_image=img)
    assert recovered[0]["text"] == "Ø250"
    assert recovered[0]["bbox_px"]["x0"] < 62

    # 2. Rounded-corner plate with inner circular hole -> detects 'fillet', NOT 'chamfer'
    fillet_img = np.full((320, 420), 255, dtype=np.uint8)
    # Build smooth rounded rectangle contour (corners radius = 26)
    r = 26
    x1, y1, x2, y2 = 40, 40, 380, 280
    pts = []
    for cx, cy, a0, a1 in (
        (x2 - r, y1 + r, -90, 0),
        (x2 - r, y2 - r, 0, 90),
        (x1 + r, y2 - r, 90, 180),
        (x1 + r, y1 + r, 180, 270),
    ):
        for deg in range(a0, a1 + 1, 6):
            rad = np.deg2rad(deg)
            pts.append([int(round(cx + r * np.cos(rad))), int(round(cy + r * np.sin(rad)))])
    cv2.polylines(fillet_img, [np.array(pts, dtype=np.int32)], True, 0, 3)
    cv2.circle(fillet_img, (210, 160), 34, 0, 3)
    # Draw sharp-edged bogus box inside an OCR-masked region to ensure OCR suppression ignores it
    cv2.rectangle(fillet_img, (100, 100), (140, 130), 0, 2)
    res_fillet = qwen_dataset.estimate_geometry_feature_tags(
        fillet_img,
        suppress_boxes=[[98, 98, 142, 132]],
        dimensions=["R26", "Ø68"],
        return_evidence=True,
    )
    assert "fillet" in res_fillet["tags"]
    assert "chamfer" not in res_fillet["tags"]
    # Bare Ø68 without THRU/depth/cut geometry MUST stay neutral circular_feature, never through_hole
    assert "circular_feature" in res_fillet["tags"]
    assert "through_hole" not in res_fillet["tags"]
    assert "fillet" in res_fillet["evidence"]

    # Explicit THRU callout + circular hole establishes through_hole
    res_thru = qwen_dataset.estimate_geometry_feature_tags(
        fillet_img,
        suppress_boxes=[[98, 98, 142, 132]],
        dimensions=["R26", "Ø68 THRU"],
        return_evidence=True,
    )
    assert "through_hole" in res_thru["tags"]

    # 3. Straight beveled chamfer plate -> detects 'chamfer', NOT 'fillet'
    chamfer_img = np.full((320, 420), 255, dtype=np.uint8)
    c = 24
    c_pts = np.array([
        [x1 + c, y1],
        [x2 - c, y1],
        [x2, y1 + c],
        [x2, y2 - c],
        [x2 - c, y2],
        [x1 + c, y2],
        [x1, y2 - c],
        [x1, y1 + c],
    ], dtype=np.int32)
    cv2.polylines(chamfer_img, [c_pts], True, 0, 3)
    res_chamfer = qwen_dataset.estimate_geometry_feature_tags(
        chamfer_img,
        dimensions=["C24"],
        return_evidence=True,
    )
    assert "chamfer" in res_chamfer["tags"]
    assert "fillet" not in res_chamfer["tags"]
    assert "chamfer" in res_chamfer["evidence"]




