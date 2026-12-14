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
    assert supported_rec == [f_jpg, f_jpeg, f_pdf, f_png]
    assert unsupported_rec == [f_dxf, f_txt]

    supported_no_pdf, unsupported_no_pdf = batch_dataset.discover_drawing_files(
        input_dir, recursive=True, include_pdf=False
    )
    assert supported_no_pdf == [f_jpg, f_jpeg, f_png]
    assert unsupported_no_pdf == [f_dxf, f_pdf, f_txt]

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
    nested_dir = input_dir / "sub_nested"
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

    # Drawing 2 in nested directory: exact duplicate of part_a's ortho view -> must be skipped!
    img2_path = nested_dir / "part_b.png"
    img2 = Image.new("RGB", (900, 500), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    d2.rectangle((40, 40, 260, 260), outline=(0, 0, 200), width=4)
    d2.line((150, 30, 150, 270), fill=(220, 0, 0), width=2)
    img2.save(img2_path)

    # Drawing 3 in nested directory: 2 unique orthographic projections + 1 unknown/uncertain view
    img3_path = nested_dir / "part_c.png"
    img3 = Image.new("RGB", (900, 500), (255, 255, 255))
    d3 = ImageDraw.Draw(img3)
    d3.rectangle((40, 40, 240, 240), outline=(20, 20, 20), width=4)
    d3.rectangle((340, 60, 520, 240), outline=(20, 20, 20), width=4)
    d3.line((340, 140, 520, 140), fill=(20, 20, 20), width=3)
    d3.rectangle((620, 40, 820, 260), outline=(0, 120, 0), width=4)
    img3.save(img3_path)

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
        elif path.name == "part_b.png":
            ocr_text = [
                {"text": "A", "bbox_px": {"x0": 140, "top": 20, "x1": 156, "bottom": 38}},
            ]
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.90,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 40, "y": 40, "width": 220, "height": 220},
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
                    "bbox_px": {"x": 40, "y": 40, "width": 200, "height": 200},
                },
                {
                    "view_id": "view-02",
                    "classification": "orthographic",
                    "heuristic_score": 0.91,
                    "evidence": ["axis-aligned"],
                    "bbox_px": {"x": 340, "y": 60, "width": 180, "height": 180},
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

    assert any("Discovered 4 supported drawing(s)" in msg for msg in progress_messages)
    assert any("Processing part_a.png" in msg for msg in progress_messages)
    assert any("FAILED corrupt.png" in msg for msg in progress_messages)
    assert progress_messages[-1] == report["processing_summary"]

    assert report["total_source_drawings_processed"] == 3
    assert report["total_source_drawings_failed"] == 1
    assert report["failed_drawings"][0]["source_filename"] == "corrupt.png"
    assert report["accepted_unique_images"] == 2
    assert report["duplicate_count"] == 1
    assert report["isometric_views_detected"] == 1
    assert report["section_views_detected"] == 1
    assert report["review_images"] == 1

    # Verify folder organization: part_a -> ORTHO_0001 + ISO_0001 + SECT_0001; part_b dup skipped;
    # part_c -> composite ORTHO_0002 (2 ortho views together) + REVIEW_0001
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

    meta2 = json.loads((output_dir / "metadata" / "ORTHO_0002.json").read_text(encoding="utf-8"))
    assert meta2["source_filename"] == "part_c.png"
    assert meta2["sheet_composition"] == "multi_view_orthographic"
    assert meta2["included_view_ids"] == ["view-01", "view-02"]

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


def test_target_count_and_strict_label_only_section_detail_rule(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    # Create 2 drawings, each containing 2 orthographic candidates combined into 1 multi-view sheet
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
        # On sheet_1, view-01 has detector guessing "section" without any written SECTION label;
        # under strict label-only rules it must stay orthographic and never go to review or section!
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
    assert report["section_views_detected"] == 0
    assert report["review_images"] == 0
    meta1 = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta1["included_view_ids"] == ["view-01", "view-02"]


def test_discover_drawing_files_excludes_analysis_folders_and_overlays(tmp_path):
    input_dir = tmp_path / "drawings"
    input_dir.mkdir()
    pdf_file = input_dir / "part_18_11.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    analysis_dir = input_dir / "part_18_11-drawing-analysis"
    analysis_dir.mkdir()
    for name in (
        "page-001.png",
        "page-001-raster-overlay.png",
        "page-001-full-page-overlay.png",
        "page-001-orthographic-views.png",
        "page-001-drawing-view-layout.png",
        "report.json",
        "drawing-interpretation.json",
    ):
        (analysis_dir / name).write_bytes(b"artifact")

    # Even outside *-drawing-analysis, explicit overlay/layout artifact suffixes are ignored,
    # and sibling report.json marks page-001.png as a generated analysis artifact.
    stray_dir = input_dir / "stray"
    stray_dir.mkdir()
    (stray_dir / "report.json").write_text("{}", encoding="utf-8")
    (stray_dir / "page-001.png").write_bytes(b"artifact")
    (stray_dir / "sheet-raster-overlay.png").write_bytes(b"artifact")
    legit_scan = input_dir / "scans" / "page-001.png"
    legit_scan.parent.mkdir()
    legit_scan.write_bytes(b"clean_scan")

    supported, unsupported = batch_dataset.discover_drawing_files(
        input_dir, recursive=True, include_pdf=True
    )
    assert supported == [pdf_file, legit_scan]
    assert unsupported == []


def test_neighbor_crop_clamps_preoverlapping_edges_and_foreign_captions():
    region = {
        "view_id": "view-02",
        "bbox_px": {"x": 100, "y": 120, "width": 200, "height": 200},
    }
    overlapping_peer = {
        "view_id": "view-03",
        "bbox_px": {"x": 280, "y": 140, "width": 180, "height": 180},
    }
    foreign_label = {"x0": 140.0, "top": 120.0, "x1": 240.0, "bottom": 138.0}

    x0, y0, x1, y1, tight = batch_dataset._compute_neighbor_aware_crop_box(
        region,
        [region, overlapping_peer],
        800,
        800,
        avoid_label_boxes=[foreign_label],
    )
    # Right edge must not expand through overlapping peer; top edge must trim foreign caption bleed
    assert x1 == 300
    assert tight["right"] is True
    assert y0 == 140
    assert tight["top"] is True
    assert x0 < 100
    assert y1 > 320


def test_synthetic_overlay_table_rejection_cross_category_dedup_and_exact_totals(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    # sheet0_detail.png: labeled DETAIL A + unique ortho
    s2 = Image.new("RGB", (1000, 500), (255, 255, 255))
    d2 = ImageDraw.Draw(s2)
    d2.rectangle((40, 40, 220, 220), outline=(0, 0, 0), width=4)
    d2.rectangle((340, 40, 540, 240), outline=(0, 0, 0), width=4)
    d2.ellipse((390, 90, 490, 190), outline=(0, 0, 0), width=3)
    s2_path = input_dir / "sheet0_detail.png"
    s2.save(s2_path)

    # sheet0_dup_ortho.png: unlabeled copy matching sheet0_detail.png's DETAIL A -> must cross-category dedup!
    sdup = Image.new("RGB", (1000, 500), (255, 255, 255))
    ddup = ImageDraw.Draw(sdup)
    ddup.rectangle((40, 40, 220, 220), outline=(0, 0, 0), width=4)
    sdup_path = input_dir / "sheet0_dup_ortho.png"
    sdup.save(sdup_path)

    # sheet1.png: clean ortho view-01 + CSWP grid table view-02 + green overlay view-03 + low-confidence view-04
    s1 = Image.new("RGB", (1000, 900), (255, 255, 255))
    d1 = ImageDraw.Draw(s1)
    d1.rectangle((320, 40, 500, 220), outline=(0, 0, 0), width=4)
    d1.line((320, 120, 500, 120), fill=(0, 0, 0), width=3)
    for y_row in (300, 340, 380, 420, 460):
        d1.line((40, y_row, 440, y_row), fill=(0, 0, 0), width=2)
    for x_col in (40, 140, 240, 340, 440):
        d1.line((x_col, 300, x_col, 460), fill=(0, 0, 0), width=2)
    d1.rectangle((550, 300, 750, 480), outline=(0, 180, 0), width=2)
    d1.rectangle((554, 304, 620, 326), fill=(35, 35, 35))
    d1.rectangle((40, 540, 220, 720), outline=(0, 0, 0), width=3)
    s1_path = input_dir / "sheet1.png"
    s1.save(s1_path)

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        path = Path(source_path)
        if path.name == "sheet0_detail.png":
            ocr_text = [
                {"text": "DETAIL", "bbox_px": {"x0": 80, "top": 255, "x1": 140, "bottom": 275}},
                {"text": "A", "bbox_px": {"x0": 145, "top": 255, "x1": 165, "bottom": 275}},
            ]
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.90,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 40, "y": 40, "width": 180, "height": 180},
                },
                {
                    "view_id": "view-02",
                    "classification": "orthographic",
                    "heuristic_score": 0.92,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 340, "y": 40, "width": 200, "height": 200},
                },
            ]
            h = 500
        elif path.name == "sheet0_dup_ortho.png":
            ocr_text = []
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.90,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 40, "y": 40, "width": 180, "height": 180},
                },
            ]
            h = 500
        else:
            ocr_text = [
                {"text": "PARAM_A", "bbox_px": {"x0": 50, "top": 310, "x1": 130, "bottom": 330}},
                {"text": "120.5", "bbox_px": {"x0": 150, "top": 350, "x1": 230, "bottom": 370}},
                {"text": "PARAM_B", "bbox_px": {"x0": 50, "top": 390, "x1": 130, "bottom": 410}},
            ]
            regions = [
                {
                    "view_id": "view-01",
                    "classification": "orthographic",
                    "heuristic_score": 0.91,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 320, "y": 40, "width": 180, "height": 180},
                },
                {
                    "view_id": "view-02",
                    "classification": "orthographic",
                    "heuristic_score": 0.88,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 40, "y": 300, "width": 400, "height": 160},
                },
                {
                    "view_id": "view-03",
                    "classification": "orthographic",
                    "heuristic_score": 0.89,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 550, "y": 300, "width": 200, "height": 180},
                },
                {
                    "view_id": "view-04",
                    "classification": "orthographic",
                    "heuristic_score": 0.32,
                    "recognition_method": "hough_line_orientation_heuristic",
                    "bbox_px": {"x": 40, "y": 540, "width": 180, "height": 180},
                },
            ]
            h = 900
        return {
            "status": "ok",
            "source_file": path.name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 1000,
                "height_px": h,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 1000, "height": h},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )

    assert report["accepted_unique_images"] == 2
    assert report["duplicate_count"] == 1
    assert report["duplicate_records"][0]["duplicate_type"] == "exact"
    assert "non_view_table_or_title_block" in report["rejection_and_review_reasons"]
    assert "synthetic_overlay_contamination" in report["rejection_and_review_reasons"]
    assert "low_heuristic_confidence" in report["rejection_and_review_reasons"]
    assert report["total_views_detected"] == (
        report["orthographic_views_detected"]
        + report["isometric_views_detected"]
        + report["section_views_detected"]
        + report["detailed_views_detected"]
        + report["uncertain_views"]
    )
    meta1 = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta1["classification_evidence"]["heuristic_score"] == 0.92
    assert meta1["classification_evidence"]["recognition_method"] == "hough_line_orientation_heuristic"


def test_multiview_sheet_masks_isometric_and_section_while_preserving_ortho_strokes(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    # Composite multi-view sheet:
    # - view-01 (Top):   (60, 60, 260, 220)
    # - view-02 (Front): (60, 280, 260, 460)
    # - view-03 (Side):  (340, 280, 520, 460)
    # - view-04 (Iso nested in top-right quadrant of union box!): (340, 60, 500, 210)
    # - view-05 (Section A-A outside right): (600, 120, 760, 320)
    sheet = Image.new("L", (840, 540), 255)
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((60, 60, 260, 220), outline=0, width=4)
    draw.rectangle((60, 280, 260, 460), outline=0, width=4)
    draw.rectangle((340, 280, 520, 460), outline=0, width=4)
    draw.polygon([(350, 100), (480, 70), (495, 195), (360, 200)], fill=0)  # Solid dark Iso inside union!
    draw.rectangle((600, 120, 760, 320), outline=0, width=4)
    sheet_path = input_dir / "multiview.png"
    sheet.save(sheet_path)

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        ocr_text = [
            {"text": "SECTION", "bbox_px": {"x0": 620, "top": 335, "x1": 690, "bottom": 355}},
            {"text": "A-A", "bbox_px": {"x0": 695, "top": 335, "x1": 735, "bottom": 355}},
        ]
        regions = [
            {"view_id": "view-01", "classification": "orthographic", "heuristic_score": 0.92, "bbox_px": {"x": 60, "y": 60, "width": 200, "height": 160}},
            {"view_id": "view-02", "classification": "orthographic", "heuristic_score": 0.94, "bbox_px": {"x": 60, "y": 280, "width": 200, "height": 180}},
            {"view_id": "view-03", "classification": "orthographic", "heuristic_score": 0.91, "bbox_px": {"x": 340, "y": 280, "width": 180, "height": 180}},
            {"view_id": "view-04", "classification": "isometric_reference", "heuristic_score": 0.80, "bbox_px": {"x": 340, "y": 60, "width": 160, "height": 150}},
            {"view_id": "view-05", "classification": "orthographic", "heuristic_score": 0.88, "bbox_px": {"x": 600, "y": 120, "width": 160, "height": 200}},
        ]
        return {
            "status": "ok",
            "source_file": Path(source_path).name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 840,
                "height_px": 540,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 840, "height": 540},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )
    assert report["accepted_unique_images"] == 1
    assert report["review_images"] == 0
    assert (output_dir / "other_views" / "isometric" / "ISO_0001.png").is_file()
    assert (output_dir / "other_views" / "section" / "SECT_0001.png").is_file()

    meta = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta["sheet_composition"] == "multi_view_orthographic"
    assert meta["included_view_ids"] == ["view-01", "view-02", "view-03"]
    assert any(m["view_category"] == "isometric" for m in meta["masked_non_orthographic_regions"])

    ux0 = meta["crop_coordinates"]["x"]
    uy0 = meta["crop_coordinates"]["y"]
    with Image.open(output_dir / "images" / "ORTHO_0001.png") as comp:
        # All 3 orthographic outlines must retain black ink (0) inside composite
        assert comp.getpixel((60 - ux0, 60 - uy0)) == 0
        assert comp.getpixel((60 - ux0, 280 - uy0)) == 0
        assert comp.getpixel((340 - ux0, 280 - uy0)) == 0
        # The nested isometric triangle at (420, 140) inside the union crop MUST be masked white (255)
        assert comp.getpixel((420 - ux0, 140 - uy0)) == 255


def test_dimensioned_orthographic_and_strong_detector_recovery_and_strict_labels(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    # Drawing mimicking ALIA_TRAINING_DATA SET-2 failures:
    # - view-01: curved orthographic where heuristic="unknown" (0.30) + detector="orthographic" (0.97)
    # - view-02: angled orthographic labeled heuristic="isometric_reference" (0.64) WITH dims (12.50, Ø10, 45°)
    # - view-03: undimensioned isometric with only "ALL FILLETS R2" -> stays isometric
    # - view-04: "DETAIL FILLET" text + orthographic lines -> ignored by strict label filter, stays ortho!
    # - view-05: heuristic="unknown" (0.30) + unlabeled detector="detail" (0.85) -> recovered as ortho!
    # - view-06: weak heuristic="isometric_reference" (0.45) + detector="orthographic" (0.95) -> stays ortho!
    img = Image.new("L", (1200, 600), 255)
    d = ImageDraw.Draw(img)
    for bx, by in ((40, 40), (340, 40), (40, 320), (340, 320), (640, 40), (640, 320)):
        d.rectangle((bx, by, bx + 200, by + 180), outline=0, width=4)
    img.save(input_dir / "pp13_2_style.png")

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        # Include duplicate overlapping native PDF & OCR dimensions to ensure deduplication works
        native_text = [
            {"text": "12.50", "bbox_pt": {"x0": 380, "top": 80, "x1": 420, "bottom": 96}},
            {"text": "Ø10", "bbox_pt": {"x0": 430, "top": 110, "x1": 465, "bottom": 126}},
            {"text": "45°", "bbox_pt": {"x0": 370, "top": 140, "x1": 398, "bottom": 156}},
        ]
        ocr_text = [
            {"text": "12.50", "bbox_px": {"x0": 380, "top": 80, "x1": 420, "bottom": 96}},
            {"text": "Ø10", "bbox_px": {"x0": 430, "top": 110, "x1": 465, "bottom": 126}},
            {"text": "ALL FILLETS R2", "bbox_px": {"x0": 70, "top": 470, "x1": 190, "bottom": 488}},
            {"text": "DETAIL", "bbox_px": {"x0": 370, "top": 510, "x1": 430, "bottom": 526}},
            {"text": "FILLET", "bbox_px": {"x0": 436, "top": 510, "x1": 495, "bottom": 526}},
        ]
        regions = [
            {"view_id": "view-01", "classification": "unknown", "heuristic_score": 0.30, "bbox_px": {"x": 40, "y": 40, "width": 200, "height": 180}},
            {"view_id": "view-02", "classification": "isometric_reference", "heuristic_score": 0.64, "bbox_px": {"x": 340, "y": 40, "width": 200, "height": 180}},
            {"view_id": "view-03", "classification": "isometric_reference", "heuristic_score": 0.72, "bbox_px": {"x": 40, "y": 320, "width": 200, "height": 180}},
            {"view_id": "view-04", "classification": "orthographic", "heuristic_score": 0.90, "bbox_px": {"x": 340, "y": 320, "width": 200, "height": 180}},
            {"view_id": "view-05", "classification": "unknown", "heuristic_score": 0.30, "bbox_px": {"x": 640, "y": 40, "width": 200, "height": 180}},
            {"view_id": "view-06", "classification": "isometric_reference", "heuristic_score": 0.45, "bbox_px": {"x": 640, "y": 320, "width": 200, "height": 180}},
        ]
        detector_preds = [
            {"class": "orthographic", "score": 0.97, "box_xyxy": [40, 40, 240, 220]},
            {"class": "isometric", "score": 0.85, "box_xyxy": [40, 320, 240, 500]},
            {"class": "detail", "score": 0.85, "box_xyxy": [640, 40, 840, 220]},
            {"class": "orthographic", "score": 0.95, "box_xyxy": [640, 320, 840, 500]},
        ]
        return {
            "status": "ok",
            "source_file": Path(source_path).name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_pt": 1200.0,
                "height_pt": 600.0,
                "native_text": native_text,
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 1200, "height": 600},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                    "view_detector_predictions": detector_preds,
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )

    assert report["accepted_unique_images"] == 1
    assert report["isometric_views_detected"] == 1
    assert report["detailed_views_detected"] == 0
    assert report["review_images"] == 0
    assert report["rejected_views"] == 0

    meta = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta["included_view_ids"] == ["view-01", "view-02", "view-04", "view-05", "view-06"]
    assert "dimension_blocked_isometric:3" in meta["classification_evidence"]["heuristic_evidence"]
    assert "detector_recovered_orthographic" in meta["classification_evidence"]["heuristic_evidence"]


def test_local_text_dedup_strict_labels_and_dimension_counter():
    views = [
        {"view_id": "view-01", "bbox_px": {"x": 40, "y": 40, "width": 200, "height": 180}},
        {"view_id": "view-02", "bbox_px": {"x": 340, "y": 40, "width": 200, "height": 180}},
    ]
    page = {
        "page_number": 1,
        "width_pt": 700.0,
        "height_pt": 500.0,
        "native_text": [
            {"text": "12.50", "bbox_pt": {"x0": 80, "top": 90, "x1": 115, "bottom": 106}},
            {"text": "Ø10", "bbox_pt": {"x0": 130, "top": 120, "x1": 162, "bottom": 136}},
            {"text": "45°", "bbox_pt": {"x0": 95, "top": 160, "x1": 122, "bottom": 176}},
        ],
        "ocr_text": [
            {"text": "12.50", "bbox_px": {"x0": 80, "top": 90, "x1": 115, "bottom": 106}},
            {"text": "Ø10", "bbox_px": {"x0": 130, "top": 120, "x1": 162, "bottom": 136}},
            {"text": "DETAIL", "bbox_px": {"x0": 70, "top": 240, "x1": 130, "bottom": 258}},
            {"text": "A", "bbox_px": {"x0": 136, "top": 244, "x1": 152, "bottom": 262}},  # 4px baseline shift
            {"text": "DETAIL", "bbox_px": {"x0": 370, "top": 240, "x1": 430, "bottom": 258}},
            {"text": "FILLET", "bbox_px": {"x0": 436, "top": 240, "x1": 495, "bottom": 258}},
            {"text": "ALL FILLETS R2", "bbox_px": {"x0": 370, "top": 120, "x1": 480, "bottom": 136}},
        ],
    }
    raster = {
        "ocr_text": page["ocr_text"],
        "source_size_px": {"width": 700, "height": 500},
    }

    confirmed, unreadable, _ = batch_dataset._collect_text_labels_in_source_px(page, {}, raster)
    assert unreadable == []
    assert [(c["category"], c["identifier"]) for c in confirmed] == [("detailed", "A")]

    dedup_boxes = batch_dataset._collect_page_text_boxes_px(page, raster)
    texts = [b["text"] for b in dedup_boxes]
    # Duplicate 12.50 and Ø10 from OCR must be deduplicated against native_text
    assert texts.count("12.50") == 1
    assert texts.count("Ø10") == 1

    assert batch_dataset._count_view_dimensions(views[0], views, dedup_boxes) == 3
    assert batch_dataset._count_view_dimensions(views[1], views, dedup_boxes) == 0


def test_audit4_fixes_shaded_views_retry_ocr_iso_tiebreak_and_outer_callouts(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    # 1. Verify gray-shaded CAD crop is NOT rejected as solid_dark_crop, while solid black IS
    shaded = Image.new("L", (160, 120), 175)
    sd = ImageDraw.Draw(shaded)
    sd.rectangle((20, 20, 140, 100), fill=140, outline=0, width=2)
    qc_shaded, warn_shaded = batch_dataset._evaluate_crop_quality(
        shaded, {"left": False, "top": False, "right": False, "bottom": False}
    )
    assert qc_shaded == "ok"
    assert warn_shaded == []

    all_black = Image.new("L", (160, 120), 12)
    qc_black, warn_black = batch_dataset._evaluate_crop_quality(
        all_black, {"left": False, "top": False, "right": False, "bottom": False}
    )
    assert qc_black == "reject"
    assert warn_black == ["solid_dark_crop"]

    # 2. Shaded plate with TYP/DRILL callouts must NOT trigger _looks_like_text_or_title_table
    plate_box = {"x": 10.0, "y": 10.0, "width": 140.0, "height": 100.0}
    plate_text = [
        {"text": "30 TYP", "bbox_px": {"x0": 20.0, "top": 20.0, "x1": 65.0, "bottom": 34.0}},
        {"text": "Ø8 DRILL", "bbox_px": {"x0": 70.0, "top": 40.0, "x1": 120.0, "bottom": 54.0}},
        {"text": "CHAMFER 0.5X45°", "bbox_px": {"x0": 25.0, "top": 70.0, "x1": 130.0, "bottom": 84.0}},
    ]
    assert batch_dataset._looks_like_text_or_title_table(plate_box, shaded, plate_text) is False

    # 3. End-to-end drawing verifying:
    # - view-01: ortho with overhanging outer callout "30 TYP" to the right (must be preserved unclipped!)
    # - view-02: weak iso heuristic (0.62) overridden by det ortho (0.95) vs iso (0.67) -> included in ORTHO
    # - view-03: bare "DETAIL" in page OCR recovered by retry OCR into "DETAIL C" -> DETAIL_0001 (not REVIEW)
    # - foreign "VIEW B-B" caption sitting inside ORTHO union margin -> masked white!
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    sheet = Image.new("L", (1000, 600), 255)
    d = ImageDraw.Draw(sheet)
    d.rectangle((60, 80, 260, 260), fill=175, outline=0, width=3)  # view-01 shaded ortho
    d.text((310, 150), "30 TYP", fill=0)  # overhanging callout outside bbox
    d.text((70, 310), "VIEW B-B", fill=0)  # foreign caption inside union margin
    d.rectangle((60, 360, 260, 520), fill=180, outline=0, width=3)  # view-02 ortho rescued from iso
    d.rectangle((620, 80, 860, 280), outline=0, width=3)  # view-03 detail C
    sheet_path = input_dir / "audit4_case.png"
    sheet.save(sheet_path)

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        ocr_text = [
            {"text": "30", "bbox_px": {"x0": 308, "top": 148, "x1": 328, "bottom": 164}},
            {"text": "TYP", "bbox_px": {"x0": 332, "top": 148, "x1": 362, "bottom": 164}},
            {"text": "VIEW", "bbox_px": {"x0": 68, "top": 308, "x1": 106, "bottom": 324}},
            {"text": "B-B", "bbox_px": {"x0": 110, "top": 308, "x1": 140, "bottom": 324}},
            # Page-level OCR dropped "C" after "DETAIL"
            {"text": "DETAIL", "bbox_px": {"x0": 700, "top": 295, "x1": 760, "bottom": 312}},
        ]
        regions = [
            {
                "view_id": "view-01",
                "classification": "orthographic",
                "heuristic_score": 0.90,
                "bbox_px": {"x": 60, "y": 80, "width": 200, "height": 180},
            },
            {
                "view_id": "view-02",
                "classification": "isometric_reference",
                "heuristic_score": 0.62,
                "bbox_px": {"x": 60, "y": 360, "width": 200, "height": 160},
            },
            {
                "view_id": "view-03",
                "classification": "isometric_reference",
                "heuristic_score": 0.66,
                "bbox_px": {"x": 620, "y": 80, "width": 240, "height": 200},
            },
        ]
        detector_preds = [
            {"class": "orthographic", "score": 0.95, "box_xyxy": [60, 360, 260, 520]},
            {"class": "isometric", "score": 0.67, "box_xyxy": [60, 360, 260, 520]},
            {"class": "orthographic", "score": 0.58, "box_xyxy": [620, 80, 860, 280]},
        ]
        return {
            "status": "ok",
            "source_file": Path(source_path).name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 1000,
                "height_px": 600,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 1000, "height": 600},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                    "view_detector_predictions": detector_preds,
                },
            }],
        }

    def fake_retry_ocr(source_img, region_box, *, target_region=None, all_regions=None):
        if float(region_box["x"]) >= 600:
            return {
                "category": "detailed",
                "raw_text": "DETAIL C",
                "identifier": "C",
                "bbox_px": {"x0": 700.0, "top": 295.0, "x1": 780.0, "bottom": 312.0},
                "source": "offline_tesseract_crop_retry",
                "distance_px": 15.0,
                "association_status": "confirmed",
            }, None
        return None, None

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")
    monkeypatch.setattr(batch_dataset, "_retry_local_crop_label_ocr", fake_retry_ocr)

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )

    assert report["accepted_unique_images"] == 1
    assert report["detailed_views_detected"] == 1
    assert report["isometric_views_detected"] == 0
    assert report["review_images"] == 0
    assert report["rejected_views"] == 0

    meta = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta["included_view_ids"] == ["view-01", "view-02"]
    cc = meta["crop_coordinates"]
    # Overhanging "30 TYP" (ending at x=362) must be fully inside the composite crop
    assert cc["x"] + cc["width"] >= 362

    # Foreign "VIEW B-B" inside margin must be masked white
    with Image.open(output_dir / "images" / "ORTHO_0001.png") as comp:
        region_patch = comp.crop((68 - cc["x"], 308 - cc["y"], 140 - cc["x"], 324 - cc["y"]))
        patch_pixels = (
            region_patch.get_flattened_data()
            if hasattr(region_patch, "get_flattened_data")
            else region_patch.getdata()
        )
        assert min(patch_pixels) == 255


def test_audit5_fixes_table_false_rejects_fasteners_ties_and_thin_views(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    # 1. Dimensioned engineering view with many callout & watermark tokens must NOT false-reject in Branch 1
    pawn_img = Image.new("L", (320, 420), 255)
    pd = ImageDraw.Draw(pawn_img)
    pd.rectangle((80, 50, 240, 380), fill=175, outline=0, width=2)
    pawn_box = {"x": 80.0, "y": 50.0, "width": 160.0, "height": 330.0}
    pawn_texts = [
        {"text": "Ø13", "bbox_px": {"x0": 130.0, "top": 60.0, "x1": 180.0, "bottom": 85.0}},
        {"text": "R7.5", "bbox_px": {"x0": 185.0, "top": 100.0, "x1": 235.0, "bottom": 125.0}},
        {"text": "DS", "bbox_px": {"x0": 90.0, "top": 150.0, "x1": 230.0, "bottom": 210.0}},
        {"text": "SOLIDWORKS", "bbox_px": {"x0": 85.0, "top": 220.0, "x1": 235.0, "bottom": 290.0}},
        {"text": "CSK M2 Flat Head", "bbox_px": {"x0": 90.0, "top": 300.0, "x1": 230.0, "bottom": 325.0}},
        {"text": "Machine Screw", "bbox_px": {"x0": 100.0, "top": 330.0, "x1": 225.0, "bottom": 355.0}},
        {"text": "Ø18", "bbox_px": {"x0": 130.0, "top": 356.0, "x1": 185.0, "bottom": 378.0}},
    ]
    assert batch_dataset._looks_like_text_or_title_table(pawn_box, pawn_img, pawn_texts) is False

    # 2. Thin valid orthographic bar projection (242x24 px) must NOT reject as crop_too_small
    thin_bar = Image.new("L", (242, 24), 255)
    td = ImageDraw.Draw(thin_bar)
    td.rectangle((6, 4, 236, 19), fill=165, outline=0, width=2)
    thin_qc, thin_warn = batch_dataset._evaluate_crop_quality(
        thin_bar, {"left": False, "top": False, "right": False, "bottom": False}
    )
    assert thin_qc == "ok"
    assert thin_warn == []

    # 3. Label touching top of lower view and bottom of upper view (dist=0) breaks cleanly toward upper view
    views = [
        {"view_id": "view-top", "bbox_px": {"x": 200.0, "y": 40.0, "width": 200.0, "height": 180.0}},
        {"view_id": "view-bot", "bbox_px": {"x": 180.0, "y": 235.0, "width": 240.0, "height": 220.0}},
    ]
    confirmed_lbls, ambiguous_lbls, _ = batch_dataset._associate_labels_with_views(
        views,
        [{
            "category": "detailed",
            "raw_text": "DETAIL A",
            "identifier": "A",
            "bbox_px": {"x0": 265.0, "top": 212.0, "x1": 335.0, "bottom": 240.0},
            "source": "offline_tesseract_ocr",
        }],
        [],
        600,
        500,
    )
    assert "view-top" in confirmed_lbls
    assert ambiguous_lbls == {}

    # 4. End-to-end composite check:
    # - view-01 ortho with overhanging multi-line "CBORE for #8" + "Socket Head Cap Screw X 9"
    # - foreign "VIEW B-B" sitting slightly inside view-01 padded perimeter must be masked completely
    # - view-02 thin orthographic top projection (240x24) included in ORTHO
    # - view-03 confirmed DETAIL B touching left border preserved in DETAIL_0001 (not REVIEW)
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    sheet = Image.new("L", (1000, 600), 255)
    d = ImageDraw.Draw(sheet)
    d.rectangle((60, 120, 260, 320), fill=175, outline=0, width=3)  # view-01 front
    d.text((300, 180), "CBORE for #8", fill=0)
    d.text((300, 200), "Socket Head Cap Screw X 9", fill=0)
    d.text((75, 130), "VIEW B-B", fill=0)  # inside view-01 box perimeter
    d.rectangle((60, 60, 300, 84), fill=170, outline=0, width=2)  # view-02 thin top bar (240x24)
    d.rectangle((640, 120, 860, 340), outline=0, width=3)  # view-03 detail B
    d.line((640, 120, 640, 340), fill=0, width=4)  # touches boundary left
    d.text((710, 355), "DETAIL B", fill=0)
    sheet.save(input_dir / "audit5_case.png")

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        ocr_text = [
            {"text": "CBORE", "bbox_px": {"x0": 300, "top": 180, "x1": 345, "bottom": 194}},
            {"text": "for", "bbox_px": {"x0": 349, "top": 180, "x1": 370, "bottom": 194}},
            {"text": "#8", "bbox_px": {"x0": 374, "top": 180, "x1": 392, "bottom": 194}},
            {"text": "Socket", "bbox_px": {"x0": 300, "top": 200, "x1": 342, "bottom": 214}},
            {"text": "Head", "bbox_px": {"x0": 346, "top": 200, "x1": 380, "bottom": 214}},
            {"text": "Cap", "bbox_px": {"x0": 384, "top": 200, "x1": 408, "bottom": 214}},
            {"text": "Screw", "bbox_px": {"x0": 412, "top": 200, "x1": 450, "bottom": 214}},
            {"text": "X", "bbox_px": {"x0": 454, "top": 200, "x1": 464, "bottom": 214}},
            {"text": "9", "bbox_px": {"x0": 468, "top": 200, "x1": 478, "bottom": 214}},
            {"text": "VIEW", "bbox_px": {"x0": 75, "top": 130, "x1": 110, "bottom": 144}},
            {"text": "B-B", "bbox_px": {"x0": 114, "top": 130, "x1": 140, "bottom": 144}},
            {"text": "DETAIL", "bbox_px": {"x0": 710, "top": 355, "x1": 765, "bottom": 370}},
            {"text": "B", "bbox_px": {"x0": 770, "top": 355, "x1": 784, "bottom": 370}},
        ]
        regions = [
            {
                "view_id": "view-01",
                "classification": "orthographic",
                "heuristic_score": 0.90,
                "bbox_px": {"x": 60, "y": 120, "width": 200, "height": 200},
            },
            {
                "view_id": "view-02",
                "classification": "orthographic",
                "heuristic_score": 0.88,
                "bbox_px": {"x": 60, "y": 60, "width": 240, "height": 24},
            },
            {
                "view_id": "view-03",
                "classification": "orthographic",
                "heuristic_score": 0.85,
                "bbox_px": {"x": 640, "y": 120, "width": 220, "height": 220},
            },
        ]
        return {
            "status": "ok",
            "source_file": Path(source_path).name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 1000,
                "height_px": 600,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 1000, "height": 600},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                    "view_detector_predictions": [],
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )

    assert report["accepted_unique_images"] == 1
    assert report["detailed_views_detected"] == 1
    assert report["review_images"] == 0
    assert report["rejected_views"] == 0

    meta = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta["included_view_ids"] == ["view-01", "view-02"]
    cc = meta["crop_coordinates"]
    # Overhanging "Socket Head Cap Screw X 9" (ending at x=478) must be preserved
    assert cc["x"] + cc["width"] >= 478

    # Foreign "VIEW B-B" inside view-01 perimeter must be completely masked white
    with Image.open(output_dir / "images" / "ORTHO_0001.png") as comp:
        vb_patch = comp.crop((75 - cc["x"], 130 - cc["y"], 140 - cc["x"], 144 - cc["y"]))
        vb_pixels = (
            vb_patch.get_flattened_data()
            if hasattr(vb_patch, "get_flattened_data")
            else vb_patch.getdata()
        )
        assert min(vb_pixels) == 255


def test_audit6_fixes_section_cutting_plane_swap_oversized_watermark_and_foreign_callouts(
    tmp_path, monkeypatch
):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    # 1. Section label sandwiched 29px below hatched section view (view-top) and 5px above
    #    parent orthographic view containing cutting plane arrows A..A (view-bot).
    view_top = {
        "view_id": "view-top",
        "bbox_px": {"x": 380.0, "y": 10.0, "width": 260.0, "height": 295.0},
        "evidence": ["isometric-angle-clusters"],
    }
    view_bot = {
        "view_id": "view-bot",
        "bbox_px": {"x": 360.0, "y": 350.0, "width": 300.0, "height": 420.0},
        "evidence": ["axis-aligned-line-dominance"],
    }
    section_lbl = {
        "category": "section",
        "raw_text": "SECTION A-A",
        "identifier": "A-A",
        "bbox_px": {"x0": 455.0, "top": 334.0, "x1": 565.0, "bottom": 345.0},
        "source": "native_pdf_text",
    }
    cutting_tokens = [
        {"raw_text": "A", "bbox_px": {"x0": 410.0, "top": 520.0, "x1": 424.0, "bottom": 536.0}},
        {"raw_text": "A", "bbox_px": {"x0": 410.0, "top": 620.0, "x1": 424.0, "bottom": 636.0}},
    ]
    assert batch_dataset._view_owns_section_cutting_plane(view_bot, section_lbl, cutting_tokens) is True
    assert batch_dataset._view_owns_section_cutting_plane(view_top, section_lbl, cutting_tokens) is False

    confirmed_lbls, ambiguous_lbls, _ = batch_dataset._associate_labels_with_views(
        [view_top, view_bot],
        [section_lbl],
        [],
        800,
        900,
        cutting_tokens=cutting_tokens,
    )
    assert "view-top" in confirmed_lbls
    assert "view-bot" not in confirmed_lbls
    assert ambiguous_lbls == {}

    # 2. Giant diagonal watermark OCR boxes (> 44px height / > 15% area) must NOT inflate
    #    prose occupancy and cause a false Branch-1 table reject on a dimensioned shaft view.
    shaft_img = Image.new("L", (400, 180), 255)
    sd = ImageDraw.Draw(shaft_img)
    sd.rectangle((20, 45, 380, 135), outline=0, width=3)
    shaft_box = {"x": 0.0, "y": 0.0, "width": 400.0, "height": 180.0}
    shaft_texts = [
        {"text": "Ø50", "bbox_px": {"x0": 30.0, "top": 20.0, "x1": 65.0, "bottom": 36.0}},
        {"text": "Ø65", "bbox_px": {"x0": 120.0, "top": 20.0, "x1": 155.0, "bottom": 36.0}},
        {"text": "114", "bbox_px": {"x0": 190.0, "top": 145.0, "x1": 225.0, "bottom": 161.0}},
        {"text": "DS SOLIDWORKS", "bbox_px": {"x0": 30.0, "top": 15.0, "x1": 360.0, "bottom": 145.0}},
        {"text": "EDUCATION EDITION", "bbox_px": {"x0": 40.0, "top": 25.0, "x1": 350.0, "bottom": 95.0}},
    ]
    assert batch_dataset._looks_like_text_or_title_table(shaft_box, shaft_img, shaft_texts) is False

    # Dense prose title block without geometric dims must still reject,
    # while an un-ruled dimensioned engineering view (dimension_count=7, e.g. 6_6) must NOT.
    title_texts = [
        {"text": f"TOLERANCE NOTE LINE {i}", "bbox_px": {"x0": 15.0, "top": 12.0 + i * 24.0, "x1": 380.0, "bottom": 32.0 + i * 24.0}}
        for i in range(6)
    ]
    assert batch_dataset._looks_like_text_or_title_table(shaft_box, shaft_img, title_texts) is True
    assert batch_dataset._looks_like_text_or_title_table(
        shaft_box, shaft_img, title_texts, dimension_count=7
    ) is False

    # Shaded stepped shaft with 4 horizontal + 3 vertical extension lines must NOT trigger Branch 2,
    # while a white ruled table with multi-char headers (CONFIG/DIMS) MUST reject via Branch 2.
    shaded_shaft = Image.new("L", (400, 180), 255)
    ssd = ImageDraw.Draw(shaded_shaft)
    ssd.rectangle((40, 25, 360, 120), fill=140, outline=0, width=2)
    for hy in (25, 50, 95, 120):
        ssd.line((0, hy, 399, hy), fill=0, width=2)
    for vx in (40, 180, 320):
        ssd.line((vx, 0, vx, 179), fill=0, width=2)
    shaded_shaft_texts = [
        {"text": "Ø8", "bbox_px": {"x0": 370.0, "top": 40.0, "x1": 395.0, "bottom": 54.0}},
        {"text": "Ø26", "bbox_px": {"x0": 370.0, "top": 70.0, "x1": 398.0, "bottom": 84.0}},
        {"text": "A", "bbox_px": {"x0": 20.0, "top": 60.0, "x1": 32.0, "bottom": 74.0}},
        {"text": "A", "bbox_px": {"x0": 340.0, "top": 60.0, "x1": 352.0, "bottom": 74.0}},
    ]
    assert batch_dataset._looks_like_text_or_title_table(
        shaft_box, shaded_shaft, shaded_shaft_texts, dimension_count=7
    ) is False

    ruled_table = Image.new("L", (400, 180), 255)
    rtd = ImageDraw.Draw(ruled_table)
    for hy in (20, 60, 100, 140):
        rtd.line((10, hy, 390, hy), fill=0, width=2)
    for vx in (10, 130, 260, 390):
        rtd.line((vx, 20, vx, 140), fill=0, width=2)
    ruled_table_texts = [
        {"text": "CONFIG", "bbox_px": {"x0": 20.0, "top": 30.0, "x1": 100.0, "bottom": 48.0}},
        {"text": "DIMS", "bbox_px": {"x0": 160.0, "top": 30.0, "x1": 230.0, "bottom": 48.0}},
        {"text": "30", "bbox_px": {"x0": 160.0, "top": 70.0, "x1": 190.0, "bottom": 88.0}},
        {"text": "40", "bbox_px": {"x0": 160.0, "top": 110.0, "x1": 190.0, "bottom": 128.0}},
    ]
    assert batch_dataset._looks_like_text_or_title_table(
        shaft_box, ruled_table, ruled_table_texts, dimension_count=2
    ) is True

    assert batch_dataset._AUX_VIEW_LABEL_RE.search("VIEW B-8") is not None
    assert batch_dataset._AUX_VIEW_LABEL_RE.search("IEW C-C") is not None

    # 3. End-to-end composite ORTHO cleanup:
    # - view-01 hatched section sits above view-02 ortho with cutting tokens A..A
    # - orphaned section callout "8X R2" attached to view-01 inside composite crop is erased
    # - view-05 ("DETAIL B") + "SCALE 2 : 1" sitting near top of ortho view-04 are erased
    # - clipped "IEW C-C" caption stub inside ortho view-02 margin is erased
    # - boundary-sliced "SHELL 3" stub crossing ux1 before isometric neighbor view-03 is erased
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "dataset" / "orthographic_v1"
    input_dir.mkdir(parents=True)

    sheet = Image.new("L", (1000, 820), 255)
    d = ImageDraw.Draw(sheet)
    # view-01 hatched section (top-left)
    d.rectangle((240, 60, 460, 240), outline=0, width=3)
    d.text((300, 268), "SECTION A-A", fill=0)
    d.text((475, 220), "8X R2", fill=0)  # outer callout attached to view-01
    # view-02 ortho front (bottom-left) + view-04 ortho side (middle-right)
    d.rectangle((240, 300, 500, 600), outline=0, width=3)
    d.rectangle((560, 102, 760, 560), outline=0, width=3)
    d.text((290, 450), "A", fill=0)
    d.text((430, 450), "100", fill=0)
    # view-05 detail B above view-04, with DETAIL B + SCALE 2 : 1 entering composite top
    d.rectangle((560, 10, 740, 85), outline=0, width=3)
    d.text((610, 95), "DETAIL B", fill=0)
    d.text((610, 114), "SCALE 2 : 1", fill=0)
    # Clipped foreign caption stub inside view-02
    d.text((248, 560), "IEW C-C", fill=0)
    # Neighbor isometric view-03 to the right clamping ux1 at 819, slicing "SHELL 3"
    d.rectangle((820, 320, 970, 520), outline=0, width=3)
    d.text((796, 420), "SHELL 3", fill=0)
    sheet_path = input_dir / "audit6_case.png"
    sheet.save(sheet_path)

    def fake_inspect(source_path, *, dpi, output_dir, run_ocr):
        ocr_text = [
            {"text": "SECTION", "bbox_px": {"x0": 300, "top": 268, "x1": 358, "bottom": 281}},
            {"text": "A-A", "bbox_px": {"x0": 362, "top": 268, "x1": 390, "bottom": 281}},
            {"text": "8X", "bbox_px": {"x0": 475, "top": 220, "x1": 493, "bottom": 234}},
            {"text": "R2", "bbox_px": {"x0": 497, "top": 220, "x1": 515, "bottom": 234}},
            {"text": "A", "bbox_px": {"x0": 290, "top": 450, "x1": 302, "bottom": 464}},
            {"text": "100", "bbox_px": {"x0": 430, "top": 450, "x1": 456, "bottom": 464}},
            {"text": "DETAIL", "bbox_px": {"x0": 610, "top": 95, "x1": 656, "bottom": 108}},
            {"text": "B", "bbox_px": {"x0": 660, "top": 95, "x1": 672, "bottom": 108}},
            {"text": "SCALE", "bbox_px": {"x0": 610, "top": 114, "x1": 650, "bottom": 126}},
            {"text": "2", "bbox_px": {"x0": 654, "top": 114, "x1": 662, "bottom": 126}},
            {"text": ":", "bbox_px": {"x0": 665, "top": 114, "x1": 670, "bottom": 126}},
            {"text": "1", "bbox_px": {"x0": 673, "top": 114, "x1": 681, "bottom": 126}},
            {"text": "IEW", "bbox_px": {"x0": 248, "top": 560, "x1": 274, "bottom": 574}},
            {"text": "C-C", "bbox_px": {"x0": 278, "top": 560, "x1": 302, "bottom": 574}},
            {"text": "SHELL", "bbox_px": {"x0": 796, "top": 420, "x1": 836, "bottom": 434}},
            {"text": "3", "bbox_px": {"x0": 839, "top": 420, "x1": 849, "bottom": 434}},
        ]
        regions = [
            {
                "view_id": "view-01",
                "classification": "orthographic",
                "heuristic_score": 0.72,
                "evidence": ["isometric-angle-clusters"],
                "bbox_px": {"x": 240, "y": 60, "width": 220, "height": 180},
            },
            {
                "view_id": "view-02",
                "classification": "orthographic",
                "heuristic_score": 0.96,
                "evidence": ["axis-aligned-line-dominance"],
                "bbox_px": {"x": 240, "y": 300, "width": 260, "height": 300},
            },
            {
                "view_id": "view-03",
                "classification": "isometric_reference",
                "heuristic_score": 0.78,
                "evidence": ["isometric-angle-clusters"],
                "bbox_px": {"x": 820, "y": 320, "width": 150, "height": 200},
            },
            {
                "view_id": "view-04",
                "classification": "orthographic",
                "heuristic_score": 0.94,
                "evidence": ["axis-aligned-line-dominance"],
                "bbox_px": {"x": 560, "y": 102, "width": 200, "height": 458},
            },
            {
                "view_id": "view-05",
                "classification": "orthographic",
                "heuristic_score": 0.82,
                "evidence": ["axis-aligned-line-dominance"],
                "bbox_px": {"x": 560, "y": 10, "width": 180, "height": 75},
            },
        ]
        detector_preds = [
            {"class": "isometric", "score": 0.88, "box_xyxy": [820, 320, 970, 520]},
        ]
        return {
            "status": "ok",
            "source_file": Path(source_path).name,
            "input_type": "raster_image",
            "pages": [{
                "page_number": 1,
                "width_px": 1000,
                "height_px": 820,
                "native_text": [],
                "ocr_text": ocr_text,
                "raster_analysis": {
                    "status": "ok",
                    "analysis_scale": 1.0,
                    "crop_offset_px": {"left": 0, "top": 0},
                    "source_size_px": {"width": 1000, "height": 820},
                    "ocr_text": ocr_text,
                    "view_regions": regions,
                    "view_detector_predictions": detector_preds,
                },
            }],
        }

    monkeypatch.setattr(batch_dataset, "inspect_drawing_source", fake_inspect)
    monkeypatch.setattr(batch_dataset, "VIEW_DETECTOR_CHECKPOINT", tmp_path / "missing.pt")

    report = batch_dataset.generate_orthographic_dataset(
        input_dir, output_dir, target_count=5, recursive=True, include_pdf=False
    )

    assert report["accepted_unique_images"] == 1
    assert report["section_views_detected"] == 1
    assert report["isometric_views_detected"] == 1
    assert report["detailed_views_detected"] == 1
    assert report["review_images"] == 0
    assert report["rejected_views"] == 0

    meta = json.loads((output_dir / "metadata" / "ORTHO_0001.json").read_text(encoding="utf-8"))
    assert meta["included_view_ids"] == ["view-02", "view-04"]
    assert meta["label_association_status"] == "cutting_plane_indicator_only"
    cc = meta["crop_coordinates"]

    with Image.open(output_dir / "images" / "ORTHO_0001.png") as comp:
        # Orthographic view outlines & cutting token must remain inked
        assert comp.getpixel((240 - cc["x"], 300 - cc["y"])) == 0
        assert comp.getpixel((560 - cc["x"], 102 - cc["y"])) == 0

        def _patch_min(x0: int, y0: int, x1: int, y1: int) -> int:
            px0 = max(0, x0 - cc["x"])
            py0 = max(0, y0 - cc["y"])
            px1 = min(comp.width, x1 - cc["x"])
            py1 = min(comp.height, y1 - cc["y"])
            if px1 <= px0 or py1 <= py0:
                return 255
            patch = comp.crop((px0, py0, px1, py1))
            data = patch.get_flattened_data() if hasattr(patch, "get_flattened_data") else patch.getdata()
            return min(data)

        assert _patch_min(475, 220, 515, 234) == 255  # orphaned section callout "8X R2"
        assert _patch_min(610, 114, 681, 126) == 255  # "SCALE 2 : 1" under erased DETAIL B
        assert _patch_min(248, 560, 302, 574) == 255  # clipped "IEW C-C" stub
        assert _patch_min(796, 420, 819, 434) == 255  # boundary-sliced "SHELL 3" stub





