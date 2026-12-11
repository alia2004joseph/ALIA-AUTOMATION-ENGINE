import json
from pathlib import Path

import pytest

from batch_generate_dataset import main as batch_cli_main
from partbuilder.services import batch_dataset


def test_discover_drawing_files_recursive_and_formats(tmp_path):
    input_dir = tmp_path / "drawings"
    sub_dir = input_dir / "nested" / "sub"
    sub_dir.mkdir(parents=True)

    f_png = input_dir / "part1.png"
    f_jpg = sub_dir / "part2.JPG"
    f_jpeg = sub_dir / "part3.jpeg"
    f_pdf = sub_dir / "sheet4.pdf"
    f_txt = input_dir / "notes.txt"
    f_dxf = sub_dir / "legacy.dxf"
    for f in (f_png, f_jpg, f_jpeg, f_pdf, f_txt, f_dxf):
        f.write_bytes(b"stub")

    # Ignored ALIA_TRAINING_DATA directory inside input_dir
    ignored_dir = input_dir / "ALIA_TRAINING_DATA" / "orthographic_v1" / "images"
    ignored_dir.mkdir(parents=True)
    (ignored_dir / "ORTHO_0001.png").write_bytes(b"ignored")

    supported_rec, unsupported_rec = batch_dataset.discover_drawing_files(
        input_dir, recursive=True, include_pdf=True
    )
    assert supported_rec == [f_jpeg, f_jpg, f_pdf, f_png]
    assert unsupported_rec == [f_dxf, f_txt]

    supported_no_pdf, unsupported_no_pdf = batch_dataset.discover_drawing_files(
        input_dir, recursive=True, include_pdf=False
    )
    assert supported_no_pdf == [f_jpeg, f_jpg, f_png]
    assert unsupported_no_pdf == [f_dxf, f_txt, f_pdf]

    supported_flat, _ = batch_dataset.discover_drawing_files(
        input_dir, recursive=False, include_pdf=True
    )
    assert supported_flat == [f_png]


def test_label_association_distinguishes_section_detail_and_cutting_plane():
    views = [
        {
            "view_id": "view-01",
            "bbox_px": {"x": 40, "y": 40, "width": 200, "height": 160},
            "classification": "orthographic",
        },
        {
            "view_id": "view-02",
            "bbox_px": {"x": 360, "y": 40, "width": 200, "height": 160},
            "classification": "orthographic",
        },
        {
            "view_id": "view-03",
            "bbox_px": {"x": 40, "y": 340, "width": 160, "height": 140},
            "classification": "orthographic",
        },
    ]
    page = {
        "page_number": 1,
        "native_text": [],
        "ocr_text": [
            {"text": "A", "bbox_px": {"x0": 135, "top": 95, "x1": 148, "bottom": 112}},
            {"text": "SECTION", "bbox_px": {"x0": 410, "top": 215, "x1": 485, "bottom": 235}},
            {"text": "A-A", "bbox_px": {"x0": 490, "top": 215, "x1": 525, "bottom": 235}},
            {"text": "DETAIL", "bbox_px": {"x0": 70, "top": 495, "x1": 135, "bottom": 515}},
            {"text": "B", "bbox_px": {"x0": 140, "top": 495, "x1": 156, "bottom": 515}},
        ],
    }
    raster = {"ocr_text": page["ocr_text"], "source_size_px": {"width": 700, "height": 600}}

    confirmed, unreadable, cutting = batch_dataset._collect_text_labels_in_source_px(
        page, {}, raster
    )
    assert unreadable == []
    assert [c["raw_text"] for c in cutting] == ["A"]
    assert {(c["category"], c["identifier"]) for c in confirmed} == {
        ("section", "A-A"),
        ("detailed", "B"),
    }

    confirmed_map, ambiguous_map, unassigned = batch_dataset._associate_labels_with_views(
        views, confirmed, unreadable, 700, 600
    )
    assert not ambiguous_map
    assert not unassigned
    assert "view-01" not in confirmed_map
    assert confirmed_map["view-02"]["category"] == "section"
    assert confirmed_map["view-03"]["category"] == "detailed"


def test_batch_extraction_organizes_views_metadata_duplicates_and_failure_recovery(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    nested_dir = input_dir / "nested"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    nested_dir.mkdir(parents=True)

    # Drawing 1 (color RGB preserved): 1 orthographic (with cutting-plane "A"), 1 isometric, 1 labeled SECTION A-A
    img1_path = input_dir / "part_a.png"
    img1 = Image.new("RGB", (900, 500), (255, 255, 255))
    d1 = ImageDraw.Draw(img1)
    d1.rectangle((40, 40, 260, 260), outline=(0, 0, 200), width=4)  # Ortho with blue line
    d1.line((150, 30, 150, 270), fill=(220, 0, 0), width=2)  # Cutting plane indicator
    d1.polygon([(350, 120), (480, 60), (540, 180), (410, 240)], outline=(0, 0, 0), width=3)  # Iso
    d1.rectangle((620, 40, 820, 260), outline=(0, 0, 0), width=4)  # Section A-A
    img1.save(img1_path)

    # Corrupt file that fails inspection
    bad_path = input_dir / "corrupt.png"
    bad_path.write_bytes(b"not_a_real_png")

    # Drawing 2 in nested directory: 1 identical ortho duplicate + 1 fresh ortho + 1 uncertain unknown view + 1 detail
    img2_path = nested_dir / "part_b.jpg"
    img2 = Image.new("RGB", (900, 500), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    # Exact same crop pixel content at (40, 40)-(260, 260) to test duplicate hash detection
    d2.rectangle((40, 40, 260, 260), outline=(0, 0, 200), width=4)
    d2.line((150, 30, 150, 270), fill=(220, 0, 0), width=2)
    # Second unique orthographic view with a tiny notch
    d2.rectangle((340, 60, 520, 260), outline=(20, 20, 20), width=4)
    d2.line((340, 140, 520, 140), fill=(20, 20, 20), width=3)
    # Unknown/uncertain view
    d2.rectangle((620, 40, 820, 260), outline=(0, 120, 0), width=4)
    img2.save(img2_path, quality=95)

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        path = Path(source_path)
        if path.name == "corrupt.png":
            raise ValueError("Corrupted image stream")
        if path.name == "part_a.png":
            ocr_text = [
                {"text": "A", "bbox_px": {"x0": 140, "top": 20, "x1": 156, "bottom": 38}},
                {"text": "SECTION", "bbox_px": {"x0": 660, "top": 275, "x1": 730, "bottom": 295}},
                {"text": "A-A", "bbox_px": {"x0": 735, "top": 275, "x1": 775, "bottom": 295}},
            ]
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.90,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 40, "y": 40, "width": 220, "height": 220},
                },
                {
                    "view_id": "view-02",
                    "classification": "isometric_reference",
                    "heuristic_score": 0.85,
                    "evidence": ["iso-angles"],
                    "bbox_px": {"x": 350, "y": 60, "width": 190, "height": 180},
                },
                {
                    "view_id": "view-03",
                    "classification": "orthographic",
                    "heuristic_score": 0.82,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 620, "y": 40, "width": 200, "height": 220},
                },
            ]
        else:
            ocr_text = []
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.90,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 40, "y": 40, "width": 220, "height": 220},
                },
                {
                    "view_id": "view-02",
                    "classification": "orthographic",
                    "heuristic_score": 0.91,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 340, "y": 60, "width": 180, "height": 200},
                },
                {
                    "view_id": "view-03",
                    "classification": "unknown",
                    "heuristic_score": 0.30,
                    "evidence": ["weak-orientation-signal"],
                    "bbox_px": {"x": 620, "y": 40, "width": 200, "height": 220},
                },
            ]
        return {
            "status": "ok",
            "source_file": path.name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 900,
                "height_px": 500,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 900, "height": 500},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                },
            }],
        }

    # Ensure part_b.jpg duplicate crop matches part_a.png's first view exactly when both are PNG-identical
    img2_exact_path = nested_dir / "part_b.png"
    img2_path.unlink()
    d2 = ImageDraw.Draw(img2)
    img2.save(img2_exact_path)

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    progress_messages = []

    def record_progress(message):
        progress_messages.append(message)

    report = batch_dataset.generate_orthographic_dataset(
        input_dir,
        output_dir,
        target_count=10,
        recursive=True,
        include_pdf=False,
        progress_callback=record_progress,
    )

    assert any("Discovered 3 supported drawing(s)" in msg for msg in progress_messages)
    assert any("Processing part_a.png" in msg for msg in progress_messages)
    assert any("FAILED corrupt.png" in msg for msg in progress_messages)
    assert progress_messages[-1] == report["processing_summary"]

    assert report["total_source_drawings_processed"] == 2
    assert report["total_source_drawings_failed"] == 1
    assert report["failed_drawings"][0]["source_filename"] == "corrupt.png"
    assert report["accepted_unique_images"] == 2
    assert report["duplicate_count"] == 1
    assert report["isometric_views_detected"] == 1
    assert report["section_views_detected"] == 1
    assert report["review_images"] == 1

    # Verify folder organization
    assert (output_dir / "images" / "ORTHO_0001.png").is_file()
    assert (output_dir / "images" / "ORTHO_0002.png").is_file()
    assert (output_dir / "other_views" / "isometric" / "ISO_0001.png").is_file()
    assert (output_dir / "other_views" / "section" / "SECT_0001.png").is_file()
    assert (output_dir / "rejected" / "images_requiring_review" / "REVIEW_0001.png").is_file()

    # Verify original RGB colors & annotations are preserved inside ORTHO_0001 (not traced/thresholded)
    with Image.open(output_dir / "images" / "ORTHO_0001.png") as ortho1:
        assert ortho1.mode == "RGB"
        assert ortho1.size[0] >= 220
        assert ortho1.size[1] >= 220

    meta1 = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta1["image_id"] == "ORTHO_0001"
    assert meta1["source_filename"] == "part_a.png"
    assert meta1["view_category"] == "orthographic"
    assert meta1["label_association_status"] == "cutting_plane_indicator_only"
    assert meta1["cutting_plane_indicators"][0]["raw_text"] == "A"
    assert meta1["original_image_dimensions"] == {"width": 900, "height": 500, "mode": "RGB"}
    assert meta1["requires_manual_review"] is False

    # Same source drawing ID shared across ortho, iso, and section from part_a.png
    iso_meta = json.loads((output_dir / "metadata" / "ISO_0001.json").read_text(encoding="utf-8"))
    sect_meta = json.loads((output_dir / "metadata" / "SECT_0001.json").read_text(encoding="utf-8"))
    assert iso_meta["source_drawing_id"] == meta1["source_drawing_id"]
    assert sect_meta["source_drawing_id"] == meta1["source_drawing_id"]
    assert sect_meta["associated_label"]["raw_text"] == "SECTION A-A"

    review_meta = json.loads((output_dir / "metadata" / "REVIEW_0001.json").read_text(encoding="utf-8"))
    assert review_meta["requires_manual_review"] is True
    assert "uncertain_view_classification" in review_meta["quality_warnings"]

    report_disk = json.loads((output_dir / "metadata" / "extraction_report.json").read_text(encoding="utf-8"))
    assert report_disk["accepted_unique_images"] == 2

    # Re-running on same dataset must NOT overwrite ORTHO_0001/0002 or create duplicate files
    report_rerun = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=10, recursive=True, include_pdf=False
    )
    assert report_rerun["accepted_unique_images"] == 0
    assert report_rerun["total_accepted_images_in_dataset"] == 2
    assert "previous_report_archived_as" in report_rerun


def test_target_count_and_visual_suspicion_protection(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    # Create 2 drawings, each containing 2 orthographic candidates; target_count=2 should stop at 2 accepted
    for idx in (1, 2):
        img = Image.new("L", (640, 320), 255)
        draw = ImageDraw.Draw(img)
        draw.rectangle((40, 40, 220, 220), outline=0, width=3 + idx)
        draw.rectangle((340, 40, 520, 220), outline=0, width=2 + idx)
        img.save(input_dir / f"sheet_{idx}.png")

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        path = Path(source_path)
        regions = [
            {
                "view_id": "view-01",
                "classification": "orthographic",
                "heuristic_score": 0.90,
                "bbox_px": {"x": 40, "y": 40, "width": 180, "height": 180},
            },
            {
                "view_id": "view-02",
                "classification": "orthographic",
                "heuristic_score": 0.90,
                "bbox_px": {"x": 340, "y": 40, "width": 180, "height": 180},
            },
        ]
        # On sheet_1, view-01 has visual detector guessing "section" without any written SECTION label
        detector_preds = (
            [{"class": "section", "score": 0.88, "box_xyxy": [40, 40, 220, 220]}]
            if path.name == "sheet_1.png"
            else []
        )
        return {
            "status": "ok",
            "source_file": path.name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 640,
                "height_px": 320,
                "native_text": [],
                "ocr_text": [],
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 640, "height": 320},
                    "view_regions": regions,
                    "view_detector_predictions": detector_preds,
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    exit_code = batch_cli_main([
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--target-count", "2",
        "--no-include-pdf",
    ])
    assert exit_code == 0

    report = json.loads((output_dir / "metadata" / "extraction_report.json").read_text(encoding="utf-8"))
    assert report["target_reached"] is True
    assert report["accepted_unique_images"] == 2
    # Visual suspicion without written label must go to review, never confirmed section!
    assert report["section_views_detected"] == 0
    assert report["review_images"] == 1
    review_meta = json.loads((output_dir / "metadata" / "REVIEW_0001.json").read_text(encoding="utf-8"))
    assert "visually_suspected_section_or_detail_without_label" in review_meta["quality_warnings"]
