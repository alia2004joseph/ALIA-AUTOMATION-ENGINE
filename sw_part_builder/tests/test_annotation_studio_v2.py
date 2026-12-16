"""Comprehensive tests for ALIA Annotation Studio Schema v2.0 upgrades.

Covers:
1. Canonical original-page <-> crop coordinate transforms & zoom/pan math
2. Geometric primitives (line, circle, arc, polyline, rectangle, ellipse) & invalid geometry rejection
3. Spatially grounded structured dimensions & geometry association / unresolved workflow
4. Evidence-backed projection detection, unknown-projection save safety, and suggested vs verified roles
5. Conservative neutral feature classification (circular_feature vs through_hole, radius_dimension vs fillet)
6. Schema v1 -> v2 compatibility, cross-view relationships, multi-collection deduplication, full-sheet & QA export
7. Headless Undo/Redo & mode switching state preservation
"""
from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path

import pytest

from partbuilder.core import annotation_schema_v2 as schema_v2
from partbuilder.core import cad_symbol_recovery, qwen_dataset
from partbuilder.services import qwen_annotation_service


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_dummy_png(path: Path, width: int, height: int) -> None:
    Image = pytest.importorskip("PIL.Image")
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", (width, height), 255)
    img.save(path, format="PNG")
    img.close()


# ================================================================ 1. Coordinates & Canvas Math
def test_canonical_coordinate_roundtrips_and_canvas_zoom_pan():
    ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": 2400,
        "page_height_px": 1800,
        "crop_x": 320.0,
        "crop_y": 180.0,
        "crop_width": 900,
        "crop_height": 600,
    }

    px, py = schema_v2.crop_to_page_point(125.5, 84.25, ctx)
    assert (px, py) == (445.5, 264.25)
    assert schema_v2.page_to_crop_point(px, py, ctx) == [125.5, 84.25]

    pbox = schema_v2.crop_to_page_bbox([10, 20, 210, 140], ctx)
    assert pbox == [330, 200, 530, 320]
    assert schema_v2.page_to_crop_bbox(pbox, ctx) == [10, 20, 210, 140]

    # Geometry conversion across all 6 primitive types remains invariant across crop <-> page roundtrip
    sample_entities = [
        schema_v2.make_geometry_entity(
            "GEO_1", "line", {"start": [20, 30], "end": [120, 30]},
            in_page_coords=False, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_2", "circle", {"center": [100, 110]}, parameters={"radius": 25.0},
            in_page_coords=False, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_3", "arc", {"center": [50, 60]}, parameters={"radius": 18.0, "start_angle_deg": 0.0, "end_angle_deg": 90.0},
            in_page_coords=False, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_4", "polyline", {"points": [[10, 10], [80, 10], [80, 70]]}, parameters={"closed": True},
            in_page_coords=False, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_5", "rectangle", {"p1": [40, 40], "p2": [140, 120]},
            in_page_coords=False, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_6", "ellipse", {"center": [200, 150]}, parameters={"rx": 30.0, "ry": 15.0},
            in_page_coords=False, coord_ctx=ctx,
        ),
    ]
    for ent in sample_entities:
        crop_back = schema_v2.geometry_to_crop_space(ent, ctx)
        page_again = schema_v2.geometry_to_page_space(crop_back, ctx)
        assert page_again["coordinates"] == ent["coordinates"]

    # Canvas zoom + pan transform preserves roundtrip accuracy
    transform = qwen_dataset.compute_canvas_fit_transform(
        900, 600, 800, 600, zoom=1.8, pan_x=-35.0, pan_y=22.0
    )
    cbox = qwen_dataset.image_bbox_to_canvas([100, 80, 460, 340], transform)
    assert qwen_dataset.canvas_bbox_to_image(cbox, transform, 900, 600) == [100, 80, 460, 340]


# ================================================================ 2. Geometry Primitives & Validation
def test_geometry_primitives_create_move_hit_test_and_validation():
    ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": 1000,
        "page_height_px": 800,
        "crop_x": 50.0,
        "crop_y": 50.0,
        "crop_width": 600,
        "crop_height": 500,
    }
    line = schema_v2.make_geometry_entity(
        "GEO_L", "line", {"start": [10, 20], "end": [110, 20]},
        source_view_id="view-01", line_role="visible", verification_status="verified",
        in_page_coords=False, coord_ctx=ctx,
    )
    assert line["coordinates"] == {"start": [60.0, 70.0], "end": [160.0, 70.0]}
    assert schema_v2.hit_test_geometry_entity(60.0, 22.0, line, ctx, tol_px=6.0) is True
    assert schema_v2.hit_test_geometry_entity(60.0, 80.0, line, ctx, tol_px=6.0) is False

    schema_v2.move_geometry_entity(line, 15.0, -5.0)
    assert line["coordinates"] == {"start": [75.0, 65.0], "end": [175.0, 65.0]}

    valid_entities = [
        line,
        schema_v2.make_geometry_entity(
            "GEO_C", "circle", {"center": [200, 200]}, parameters={"radius": 32.0},
            source_view_id="view-01", line_role="visible", in_page_coords=True, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_A", "arc", {"center": [300, 200]}, parameters={"radius": 20.0, "start_angle_deg": 0.0, "end_angle_deg": 90.0},
            source_view_id="view-01", line_role="visible", semantic_class="fillet", in_page_coords=True, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_P", "polyline", {"points": [[100, 100], [200, 100], [200, 180]]},
            parameters={"closed": True}, source_view_id="view-01", line_role="visible", in_page_coords=True, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_R", "rectangle", {"p1": [120, 120], "p2": [260, 240]},
            source_view_id="view-01", line_role="hidden", in_page_coords=True, coord_ctx=ctx,
        ),
        schema_v2.make_geometry_entity(
            "GEO_E", "ellipse", {"center": [400, 300]}, parameters={"rx": 40.0, "ry": 20.0},
            source_view_id="view-01", line_role="centre", in_page_coords=True, coord_ctx=ctx,
        ),
    ]
    bounds = (ctx["page_width_px"], ctx["page_height_px"])
    for ent in valid_entities:
        assert schema_v2.validate_geometry_entity(ent, bounds_wh=bounds, valid_view_ids={"view-01"}) == []

    # Invalid geometry cases must be caught cleanly
    bad_line = schema_v2.make_geometry_entity(
        "BAD_L", "line", {"start": [50, 50], "end": [50, 50]}, in_page_coords=True, coord_ctx=ctx
    )
    assert schema_v2.validate_geometry_entity(bad_line, bounds_wh=bounds)

    bad_circle = schema_v2.make_geometry_entity(
        "BAD_C", "circle", {"center": [100, 100]}, parameters={"radius": -4.0}, in_page_coords=True, coord_ctx=ctx
    )
    assert schema_v2.validate_geometry_entity(bad_circle, bounds_wh=bounds)

    bad_arc = schema_v2.make_geometry_entity(
        "BAD_A", "arc", {"center": [100, 100]}, parameters={"radius": 15.0, "start_angle_deg": 45.0, "end_angle_deg": 45.0},
        in_page_coords=True, coord_ctx=ctx,
    )
    assert schema_v2.validate_geometry_entity(bad_arc, bounds_wh=bounds)

    bad_poly = schema_v2.make_geometry_entity(
        "BAD_P", "polyline", {"points": [[10, 10], [50, 50]]}, parameters={"closed": True}, in_page_coords=True, coord_ctx=ctx
    )
    assert schema_v2.validate_geometry_entity(bad_poly, bounds_wh=bounds)

    bad_role = schema_v2.make_geometry_entity(
        "BAD_ROLE", "line", {"start": [10, 10], "end": [80, 10]}, source_view_id="view-99",
        in_page_coords=True, coord_ctx=ctx,
    )
    bad_role["line_role"] = "rainbow"
    errs = schema_v2.validate_geometry_entity(bad_role, bounds_wh=bounds, valid_view_ids={"view-01"})
    assert any("line_role" in e for e in errs)
    assert any("source_view_id" in e for e in errs)

    out_of_bounds = schema_v2.make_geometry_entity(
        "BAD_OOB", "line", {"start": [10, 10], "end": [1250, 10]}, in_page_coords=True, coord_ctx=ctx
    )
    assert any("outside bounds" in e for e in schema_v2.validate_geometry_entity(out_of_bounds, bounds_wh=bounds))


# ================================================================ 3. Structured Dimensions & Links
def test_structured_dimensions_parsing_linking_and_unresolved():
    ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": 1200,
        "page_height_px": 900,
        "crop_x": 100.0,
        "crop_y": 50.0,
        "crop_width": 600,
        "crop_height": 400,
    }
    d_dia = schema_v2.parse_structured_dimension(
        "Ø20 THRU",
        dimension_id="DIM_001",
        bbox=[40, 60, 120, 82],
        bbox_is_page_coords=False,
        coord_ctx=ctx,
        source_view_id="view-01",
    )
    assert d_dia["dimension_type"] == "diameter"
    assert d_dia["parsed_value"] == 20.0
    assert d_dia["bbox"] == [140, 110, 220, 132]

    d_rad = schema_v2.parse_structured_dimension("R10", dimension_id="DIM_002")
    assert d_rad["dimension_type"] == "radius"
    assert d_rad["parsed_value"] == 10.0

    d_thr = schema_v2.parse_structured_dimension("M8x1.25", dimension_id="DIM_003")
    assert d_thr["dimension_type"] == "thread"

    d_chf = schema_v2.parse_structured_dimension("2 x 45°", dimension_id="DIM_004")
    assert d_chf["dimension_type"] == "chamfer"

    d_tol = schema_v2.parse_structured_dimension("100 ±0.05 MM", dimension_id="DIM_005")
    assert d_tol["tolerance"] is not None
    assert d_tol["unit"] == "mm"

    # Link validation: verified link succeeds, broken target_geometry_id fails, explicit unresolved succeeds
    d_linked = dict(d_dia, target_geometry_id="GEO_001", association_status="verified", verification_status="verified")
    assert schema_v2.validate_structured_dimension(d_linked, valid_geometry_ids={"GEO_001"}, valid_view_ids={"view-01"}) == []

    d_broken = dict(d_dia, target_geometry_id="GEO_MISSING", association_status="verified")
    assert any(
        "broken target_geometry_id" in e
        for e in schema_v2.validate_structured_dimension(d_broken, valid_geometry_ids={"GEO_001"}, valid_view_ids={"view-01"})
    )

    d_unresolved = dict(d_rad, target_geometry_id=None, association_status="unresolved", verification_status="unresolved")
    assert schema_v2.validate_structured_dimension(d_unresolved, valid_geometry_ids={"GEO_001"}, valid_view_ids={"view-01"}) == []


# ================================================================ 4. Projection Evidence & View Roles
def test_projection_evidence_and_view_role_separation(tmp_path: Path):
    # Without explicit evidence: unknown, never forced to third_angle
    no_ev = schema_v2.detect_projection_evidence([{"text": "Ø20"}], metadata={})
    assert no_ev["projection_standard"] == "unknown"
    assert no_ev["status"] == "unknown"

    # Explicit notes detected cleanly
    first_ev = schema_v2.detect_projection_evidence([{"text": "FIRST ANGLE PROJECTION"}])
    assert first_ev["projection_standard"] == "first_angle"
    assert first_ev["status"] == "explicit"

    iso_e = schema_v2.detect_projection_evidence([{"text": "ISO-E"}])
    assert iso_e["projection_standard"] == "first_angle"

    # Conflicting notes remain unknown
    conflict = schema_v2.detect_projection_evidence([{"text": "FIRST ANGLE"}, {"text": "THIRD ANGLE"}])
    assert conflict["projection_standard"] == "unknown"
    assert conflict["status"] == "conflicting"

    # Multi-view role suggestions when projection known vs unknown
    views_layout = [
        {"view_id": "view-01", "bbox_2d": [100, 40, 300, 140]},
        {"view_id": "view-02", "bbox_2d": [100, 180, 300, 320]},
        {"view_id": "view-03", "bbox_2d": [360, 180, 500, 320]},
    ]
    sugg_first = qwen_dataset.suggest_orthographic_view_roles(views_layout, projection_standard="first_angle")
    assert [s["suggested_role"] for s in sugg_first] == ["bottom", "front", "left"]
    assert all(s["requires_verification"] is True for s in sugg_first)

    sugg_unk = qwen_dataset.suggest_orthographic_view_roles(views_layout, projection_standard="unknown")
    assert [s["suggested_role"] for s in sugg_unk] == ["unknown", "unknown", "unknown"]

    # Saving & verifying with projection_standard='unknown' MUST SUCCEED when view roles are assigned
    img_rel = "images/ORTHO_UNK.png"
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)
    (tmp_path / img_rel).write_bytes(b"png-stub")
    rec = schema_v2.build_v2_envelope_from_record({
        "image_id": "ORTHO_UNK",
        "task": "orthographic_sheet",
        "source_drawing_id": "D_UNK",
        "image_rel_path": img_rel,
        "image_size_px": {"width": 640, "height": 480},
        "review_status": "verified",
        "target": {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": "unknown",
            "views": [
                {"view_id": "view-01", "role": "front", "bbox_2d": [20, 20, 300, 220], "dimensions": ["Ø20"], "sketch_entities": []},
                {"view_id": "view-02", "role": "right", "bbox_2d": [340, 20, 600, 220], "dimensions": [], "sketch_entities": []},
            ],
        },
    })
    assert qwen_dataset.validate_qwen_annotation(rec, tmp_path, require_verified=True) == []


# ================================================================ 5. Safe Neutral Feature Classification
def test_safe_neutral_feature_classification_no_blind_claims():
    # Bare Ø20 -> circular_feature (NOT through_hole)
    dia_only = schema_v2.classify_safe_feature_candidates(["Ø20"])
    assert "circular_feature" in dia_only["suggested_features"]
    assert "through_hole" not in dia_only["suggested_features"]

    # Explicit Ø20 THRU -> through_hole
    dia_thru = schema_v2.classify_safe_feature_candidates(["Ø20 THRU"])
    assert "through_hole" in dia_thru["suggested_features"]

    # Bare R10 -> radius_dimension (NOT fillet without curved corner arc or FILLET/ROUND keyword)
    rad_only = schema_v2.classify_safe_feature_candidates(["R10"])
    assert "radius_dimension" in rad_only["suggested_features"]
    assert "fillet" not in rad_only["suggested_features"]

    # Unverified arc still keeps R10 as radius_dimension; verified arc enables fillet suggestion
    unverified_arc = schema_v2.make_geometry_entity(
        "GEO_ARC_0", "arc", {"center": [50, 50]}, parameters={"radius": 10.0, "start_angle_deg": 0.0, "end_angle_deg": 90.0},
        verification_status="reviewed",
    )
    rad_unverified_arc = schema_v2.classify_safe_feature_candidates(["R10"], geometry_entities=[unverified_arc])
    assert "radius_dimension" in rad_unverified_arc["suggested_features"]
    assert "fillet" not in rad_unverified_arc["suggested_features"]

    # R10 + verified arc entity -> fillet suggested with evidence
    arc_ent = schema_v2.make_geometry_entity(
        "GEO_ARC_1", "arc", {"center": [50, 50]}, parameters={"radius": 10.0, "start_angle_deg": 0.0, "end_angle_deg": 90.0},
        verification_status="verified",
    )
    rad_with_arc = schema_v2.classify_safe_feature_candidates(["R10"], geometry_entities=[arc_ent])
    assert "fillet" in rad_with_arc["suggested_features"]
    assert "verified corner arc" in rad_with_arc["feature_evidence"]["fillet"]

    # Thread callout emits thread without blind through_hole
    thr_only = schema_v2.classify_safe_feature_candidates(["M10x1.5"])
    assert "thread" in thr_only["suggested_features"]
    assert "through_hole" not in thr_only["suggested_features"]

    # Existing cad_symbol_recovery text extractor follows the exact same safe rule
    callout_ev = cad_symbol_recovery.extract_callout_feature_evidence(["Ø18", "R5", "M6x1.0", "2 x 45°"])
    assert "circular_feature" in callout_ev
    assert "through_hole" not in callout_ev
    assert "radius_dimension" in callout_ev
    assert "fillet" not in callout_ev
    assert "thread" in callout_ev
    assert "chamfer" in callout_ev


# ================================================================ 6. V1/V2 Migration, Dedup & Grounded QA
def test_v1_v2_compatibility_dedup_relationships_and_grounded_qa(tmp_path: Path):
    col1 = tmp_path / "batch_a"
    col2 = tmp_path / "batch_b"
    img_bytes = b"identical-png-payload-for-hash-dedup"

    (col1 / "images").mkdir(parents=True, exist_ok=True)
    (col2 / "images").mkdir(parents=True, exist_ok=True)
    (col1 / "images" / "ORTHO_A1.png").write_bytes(img_bytes)
    (col2 / "images" / "ORTHO_B1.png").write_bytes(img_bytes)  # duplicate identical image
    (col2 / "images" / "ORTHO_B2.png").write_bytes(b"distinct-crop-image-payload")

    # Legacy v1 draft file (no schema_version, has legacy projection_standard='single_view')
    v1_path = col1 / "qwen_annotations" / "drafts" / "ORTHO_A1.json"
    v1_payload = {
        "image_id": "ORTHO_A1",
        "task": "orthographic_sheet",
        "source_drawing_id": "Plate01_p001",
        "source_filename": "Plate01.pdf",
        "image_rel_path": "images/ORTHO_A1.png",
        "image_size_px": {"width": 600, "height": 400},
        "review_status": "draft",
        "target": {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": "single_view",
            "views": [
                {
                    "view_id": "view-01",
                    "role": "front",
                    "bbox_2d": [20, 20, 560, 360],
                    "dimensions": ["Ø24"],
                    "sketch_entities": [],
                }
            ],
        },
    }
    _write_json(v1_path, v1_payload)

    # Opening compatibly wraps in v2 WITHOUT modifying original v1 JSON on disk
    session = qwen_annotation_service.open_qwen_dataset_folder(col1, auto_seed=False)
    rec_a1 = session["records"][0]
    assert rec_a1["_is_legacy_v1"] is True
    assert rec_a1["drawing"]["projection_standard"] == "unknown"
    assert isinstance(rec_a1["geometry"], list) and isinstance(rec_a1["dimensions"], list)
    disk_before = json.loads(v1_path.read_text(encoding="utf-8"))
    assert "schema_version" not in disk_before  # untouched until saved

    # Add v2 geometry, verified dimension link, and cross-view/feature relationship, then save
    ctx = rec_a1["coordinate_context"]
    geo = schema_v2.make_geometry_entity(
        "GEO_001", "circle", {"center": [200, 180]}, parameters={"radius": 30.0},
        source_view_id="view-01", line_role="visible", verification_status="reviewed",
        in_page_coords=True, coord_ctx=ctx,
    )
    rec_a1["geometry"].append(geo)
    rec_a1["dimensions"][0]["target_geometry_id"] = "GEO_001"
    rec_a1["dimensions"][0]["association_status"] = "verified"
    rec_a1["dimensions"][0]["verification_status"] = "reviewed"
    rec_a1["relationships"].append(
        schema_v2.make_relationship(
            "REL_001", "shared_feature", "view-01", "GEO_001",
            description="Primary bore circle in front view", verification_status="reviewed",
        )
    )

    ok, errs, saved_path = qwen_annotation_service.save_annotation_record(rec_a1, col1, mark_verified=True)
    assert ok is True and errs == []
    assert saved_path is not None
    disk_after = json.loads(saved_path.read_text(encoding="utf-8"))
    assert disk_after["schema_version"] == "2.0"
    assert disk_after["legacy_migrated_from"] == 1
    assert disk_after["target"]["views"][0]["role"] == "front"

    # Grounded QA generation respects verified facts vs uncertainty without fabricating
    rec_b2 = schema_v2.build_v2_envelope_from_record({
        "image_id": "ORTHO_B2",
        "task": "orthographic_sheet",
        "source_drawing_id": "Plate01_p001",  # same drawing as A1 across collection 2!
        "source_filename": "Plate01.pdf",
        "image_rel_path": "images/ORTHO_B2.png",
        "image_size_px": {"width": 500, "height": 350},
        "review_status": "verified",
        "target": {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": "unknown",
            "views": [
                {"view_id": "view-01", "role": "front", "bbox_2d": [10, 10, 480, 330], "dimensions": ["R8"], "sketch_entities": []},
            ],
        },
    })
    qa_samples = qwen_dataset.generate_qwen_instruction_qa_samples(
        rec_a1,
        exported_crop_rel="images/ORTHO_A1.png",
        crop_src_size=(600, 400),
        crop_dst_size=(588, 392),
        full_sheet_rel="full_sheets/Plate01_p001.png",
        full_sheet_src_size=(1200, 900),
        full_sheet_dst_size=(840, 616),
    )
    qa_types = {s.get("qa_objective") or s.get("task") for s in qa_samples}
    assert "view_classification_and_roles" in qa_types
    assert "projection_convention" in qa_types
    assert "geometry_identification" in qa_types
    assert "dimension_reading_and_association" in qa_types
    assert "cross_view_correspondence" in qa_types
    assert "uncertainty_recognition" in qa_types
    assert "full_sheet_context" in qa_types

    # Uncertainty QA never fabricates projection standard when unknown
    proj_qa = next(s for s in qa_samples if s.get("qa_objective") == "projection_convention")
    proj_ans = json.loads(proj_qa["messages"][2]["content"])
    assert proj_ans["projection_standard"] == "unknown"
    assert proj_ans["established"] is False

    # Global deduplication across collections catches duplicate image hash & multi-collection drawing key
    dedup = qwen_dataset.detect_duplicate_records([
        {"collection_name": "batch_a", "dataset_root": col1, "record": disk_after},
        {"collection_name": "batch_b", "dataset_root": col2, "record": {"image_id": "ORTHO_B1", "source_drawing_id": "Plate01_p001", "image_rel_path": "images/ORTHO_B1.png"}},
        {"collection_name": "batch_b", "dataset_root": col2, "record": rec_b2},
    ])
    assert len(dedup["kept_entries"]) == 2
    assert len(dedup["repeated_crops"]) == 1
    assert dedup["repeated_crops"][0]["reason"] == "identical_image_hash"
    assert len(dedup["duplicate_drawings"]) == 1
    assert dedup["duplicate_drawings"][0]["collections"] == ["batch_a", "batch_b"]


# ================================================================ 7. Headless Undo/Redo & Mode Switching
def test_headless_undo_redo_and_mode_preservation():
    from partbuilder.ui.qwen_annotator import QwenAnnotationWindow

    rec = schema_v2.build_v2_envelope_from_record({
        "image_id": "ORTHO_UI",
        "task": "orthographic_sheet",
        "source_drawing_id": "UI_Drawing",
        "image_rel_path": "images/ORTHO_UI.png",
        "image_size_px": {"width": 600, "height": 400},
        "target": {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": "unknown",
            "views": [{"view_id": "view-01", "role": "front", "bbox_2d": [20, 20, 560, 360], "dimensions": [], "sketch_entities": []}],
        },
    })
    rec["_is_legacy_v1"] = True

    class _DummyVar:
        def __init__(self, val):
            self.val = val
        def get(self):
            return self.val
        def set(self, v):
            self.val = v

    class _NoOp:
        def __getattr__(self, _name):
            return lambda *a, **kw: None

    fake = types.SimpleNamespace(
        _filtered_records=[rec],
        _current_index=0,
        _undo_stack=[],
        _redo_stack=[],
        _dirty=False,
        _drag_state=None,
        _poly_points_crop=[],
        _arc_points_crop=[],
        _overlays_popover=None,
        workspace_mode_var=_DummyVar("Views"),
        canvas=_NoOp(),
        btn_undo=_NoOp(),
        btn_redo=_NoOp(),
    )
    # Bind real QwenAnnotationWindow pure-state methods onto lightweight fake instance
    fake._current_record = lambda: QwenAnnotationWindow._current_record(fake)
    fake._record_snapshot = lambda r: QwenAnnotationWindow._record_snapshot(fake, r)
    fake._push_undo_state = lambda: QwenAnnotationWindow._push_undo_state(fake)
    fake._refresh_undo_redo_buttons = lambda: QwenAnnotationWindow._refresh_undo_redo_buttons(fake)
    fake._mark_dirty = lambda d=True: setattr(fake, "_dirty", d)
    fake._close_overlays_popover = lambda: None
    fake._redraw_overlays = lambda: None
    fake._build_structured_form = lambda: None
    fake._refresh_raw_json_box = lambda: None
    fake._set_footer_status = lambda *_a, **_kw: None
    fake._rebuild_mode_palette = lambda: None
    fake._update_canvas_cursor = lambda: None

    # Push undo before adding geometry, then switch modes cleanly without losing geometry
    fake._push_undo_state()
    rec["geometry"].append(
        schema_v2.make_geometry_entity("GEO_UI", "line", {"start": [10, 10], "end": [90, 10]})
    )
    QwenAnnotationWindow._on_workspace_mode_changed(fake, "Measurements")
    assert len(rec["geometry"]) == 1  # preserved across mode switch

    # Undo removes GEO_UI while keeping legacy flag; Redo restores it cleanly
    QwenAnnotationWindow._undo_edit(fake)
    assert len(rec["geometry"]) == 0
    assert rec["_is_legacy_v1"] is True

    QwenAnnotationWindow._redo_edit(fake)
    assert len(rec["geometry"]) == 1


def test_target_sync_on_save_preserves_role_and_dimension_edits(tmp_path: Path):
    """Ensure direct edits to target['views'] roles and dimensions persist on v2 save."""
    dataset_root = tmp_path / "orthographic_v1"
    (dataset_root / "images").mkdir(parents=True, exist_ok=True)
    (dataset_root / "images" / "ORTHO_0001.png").write_bytes(b"png-stub")
    _write_json(
        dataset_root / "qwen_annotations" / "drafts" / "ORTHO_0001.json",
        {
            "schema_version": "2.0",
            "image_id": "ORTHO_0001",
            "task": "orthographic_sheet",
            "source_drawing_id": "PartSync_p001",
            "source_filename": "PartSync.pdf",
            "image_rel_path": "images/ORTHO_0001.png",
            "image_size_px": {"width": 800, "height": 600},
            "review_status": "draft",
            "drawing": {"projection_standard": "unknown", "projection_status": "unresolved"},
            "views": [
                {"view_id": "view-01", "view_type": "orthographic", "view_role": "unknown", "role_status": "unresolved", "bbox": {"x1": 20, "y1": 20, "x2": 320, "y2": 220}, "bbox_crop_2d": [20, 20, 320, 220], "verification_status": "unverified"},
                {"view_id": "view-02", "view_type": "orthographic", "view_role": "unknown", "role_status": "unresolved", "bbox": {"x1": 380, "y1": 20, "x2": 680, "y2": 220}, "bbox_crop_2d": [380, 20, 680, 220], "verification_status": "unverified"},
            ],
            "geometry": [],
            "dimensions": [],
            "relationships": [],
            "target": {
                "view_type": "orthographic_sheet",
                "is_2d_sketch_source": True,
                "projection_standard": "unknown",
                "views": [
                    {"view_id": "view-01", "role": "unknown", "bbox_2d": [20, 20, 320, 220], "dimensions": [], "sketch_entities": []},
                    {"view_id": "view-02", "role": "unknown", "bbox_2d": [380, 20, 680, 220], "dimensions": [], "sketch_entities": []},
                ],
            },
        },
    )

    session = qwen_annotation_service.open_qwen_dataset_folder(dataset_root, auto_seed=False)
    rec = session["records"][0]
    rec["target"]["views"][0]["role"] = "front"
    rec["target"]["views"][1]["role"] = "right"
    rec["target"]["views"][0]["dimensions"] = ["CUSTOM_99"]

    ok, errs, saved_path = qwen_annotation_service.save_annotation_record(
        rec, dataset_root, mark_verified=True
    )
    assert ok is True and errs == []
    assert saved_path is not None and saved_path.is_file()
    assert rec["target"]["views"][0]["role"] == "front"
    assert rec["target"]["views"][1]["role"] == "right"
    assert rec["target"]["views"][0]["dimensions"] == ["CUSTOM_99"]
    assert [d["raw_text"] for d in rec["dimensions"]] == ["CUSTOM_99"]


# ================================================================ 8. Precision CAD Snap, Handle Editing & Decluttered UI
def test_cad_snap_ortho_handles_and_assist_workflow():
    from partbuilder.core import annotation_geometry_assist as geo_assist

    ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": 1000,
        "page_height_px": 800,
        "crop_x": 50.0,
        "crop_y": 25.0,
        "crop_width": 600,
        "crop_height": 400,
    }
    line = schema_v2.make_geometry_entity(
        "GEO_001", "line", {"start": [40.0, 60.0], "end": [180.0, 60.0]},
        in_page_coords=False, coord_ctx=ctx,
    )
    circle = schema_v2.make_geometry_entity(
        "GEO_002", "circle", {"center": [260.0, 140.0]}, parameters={"radius": 30.0},
        in_page_coords=False, coord_ctx=ctx,
    )

    # 1. Endpoint / Center snap overrides jittered pointer coords
    v_snap = geo_assist.resolve_snapped_crop_point(
        177.2, 63.4, geometry_entities=[line, circle], coord_ctx=ctx, snap_enabled=True, ortho_enabled=False
    )
    assert v_snap["snap_kind"] == "vertex"
    assert v_snap["point"] == [180.0, 60.0]

    c_snap = geo_assist.resolve_snapped_crop_point(
        263.0, 137.0, geometry_entities=[line, circle], coord_ctx=ctx, snap_enabled=True, ortho_enabled=False
    )
    assert c_snap["snap_kind"] == "center"
    assert c_snap["point"] == [260.0, 140.0]

    # 2. Orthogonal lock forces exact horizontal/vertical axis alignment relative to anchor
    ortho_h = geo_assist.resolve_snapped_crop_point(
        220.0, 65.5, geometry_entities=[], coord_ctx=ctx, anchor_pt=(40.0, 60.0),
        snap_enabled=True, ortho_enabled=True,
    )
    assert ortho_h["snap_kind"] == "ortho"
    assert ortho_h["point"] == [220.0, 60.0]

    # 3. Draggable handle extraction & mutation keep canonical page coordinates synchronized
    handles = geo_assist.get_geometry_handles(line, ctx)
    assert {h["id"] for h in handles} == {"start", "end"}
    hit = geo_assist.hit_test_geometry_handle(179.0, 61.0, line, ctx, tol_px=8.0)
    assert hit is not None and hit["id"] == "end"
    assert geo_assist.apply_geometry_handle_move(line, "end", 210.0, 60.0, ctx) is True
    assert line["coordinates"]["end"] == [260.0, 85.0]  # 210 + 50, 60 + 25

    c_hit = geo_assist.hit_test_geometry_handle(290.0, 140.0, circle, ctx, tol_px=8.0)
    assert c_hit is not None and c_hit["id"] == "radius"
    assert geo_assist.apply_geometry_handle_move(circle, "radius", 305.0, 140.0, ctx) is True
    assert circle["parameters"]["radius"] == 45.0


def test_ink_snap_and_optional_opencv_view_detection():
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    from partbuilder.core import annotation_geometry_assist as geo_assist

    img = Image.new("L", (240, 180), 255)
    draw = ImageDraw.Draw(img)
    # Draw crisp dark CAD rectangle & bore circle
    draw.rectangle([40, 40, 180, 140], outline=0, width=2)
    draw.ellipse([90, 70, 130, 110], outline=0, width=2)

    ctx = {
        "canonical_space": "original_page_px",
        "page_width_px": 240,
        "page_height_px": 180,
        "crop_x": 0.0,
        "crop_y": 0.0,
        "crop_width": 240,
        "crop_height": 180,
    }
    # Pointer slightly off ink (43, 42) nudges onto the drawn edge (y=40 or x=40)
    ink = geo_assist.resolve_snapped_crop_point(
        42.5, 42.0, geometry_entities=[], coord_ctx=ctx, pil_image=img, snap_enabled=True, ortho_enabled=False
    )
    assert ink["snap_kind"] == "ink"
    assert ink["point"][0] <= 41.0 or ink["point"][1] <= 41.0

    # When OpenCV is installed, detect_view_geometry_candidates returns 'suggested' entities only
    res = geo_assist.detect_view_geometry_candidates(
        img, [20, 20, 200, 160], view_id="view-01", coord_ctx=ctx, ocr_tokens=[]
    )
    assert res["status"] in {"ok", "unavailable"}
    if res["status"] == "ok":
        assert len(res["entities"]) >= 1
        assert all(e["verification_status"] == "suggested" for e in res["entities"])


def test_headless_decluttered_overlays_columns_wraps_and_suggest_actions():
    from partbuilder.ui.qwen_annotator import QwenAnnotationWindow

    class _DummyVar:
        def __init__(self, val):
            self.val = val
        def get(self):
            return self.val
        def set(self, v):
            self.val = v

    class _MockWidget:
        def __init__(self):
            self.configs = {}
            self.columns = {}
        def configure(self, **kwargs):
            self.configs.update(kwargs)
        def winfo_exists(self):
            return True
        def grid_columnconfigure(self, idx, **kwargs):
            self.columns[idx] = kwargs

    rec = schema_v2.build_v2_envelope_from_record({
        "image_id": "ORTHO_UI_DECLUTTER",
        "task": "orthographic_sheet",
        "source_drawing_id": "UI_Declutter",
        "image_rel_path": "images/ORTHO_UI_DECLUTTER.png",
        "image_size_px": {"width": 600, "height": 400},
        "target": {
            "view_type": "orthographic_sheet",
            "is_2d_sketch_source": True,
            "projection_standard": "unknown",
            "views": [{"view_id": "view-01", "role": "front", "bbox_2d": [20, 20, 560, 360], "dimensions": [], "sketch_entities": []}],
        },
    })
    rec["geometry"].append(
        schema_v2.make_geometry_entity(
            "GEO_SUG_1", "line", {"start": [20, 20], "end": [120, 20]},
            verification_status="suggested",
        )
    )

    lbl_full = _MockWidget()
    lbl_btn = _MockWidget()
    fake = types.SimpleNamespace(
        _filtered_records=[rec],
        _current_index=0,
        _undo_stack=[],
        _redo_stack=[],
        _dirty=False,
        _selected_geo_id="GEO_SUG_1",
        show_dim_tags_var=_DummyVar(True),
        show_boxes_var=_DummyVar(True),
        show_geometry_var=_DummyVar(True),
        show_pdf_panel_var=_DummyVar(True),
        btn_overlays=_MockWidget(),
        btn_undo=_MockWidget(),
        btn_redo=_MockWidget(),
        body_frame=_MockWidget(),
        structured_scroll=_MockWidget(),
        _wrap_labels=[(lbl_full, 48), (lbl_btn, 125)],
    )
    fake._current_record = lambda: QwenAnnotationWindow._current_record(fake)
    fake._record_snapshot = lambda r: QwenAnnotationWindow._record_snapshot(fake, r)
    fake._push_undo_state = lambda: QwenAnnotationWindow._push_undo_state(fake)
    fake._refresh_undo_redo_buttons = lambda: QwenAnnotationWindow._refresh_undo_redo_buttons(fake)
    fake._mark_dirty = lambda d=True: setattr(fake, "_dirty", d)
    fake._redraw_overlays = lambda: None
    fake._build_structured_form = lambda: None
    fake._refresh_raw_json_box = lambda: None
    fake._set_footer_status = lambda *_a, **_kw: None
    fake._overlays_button_label = lambda: QwenAnnotationWindow._overlays_button_label(fake)

    # 1. Overlays button label tracks checked layers accurately
    assert fake._overlays_button_label() == "Overlays (3/3) ▾"
    fake.show_dim_tags_var.set(False)
    QwenAnnotationWindow._on_overlay_toggled(fake)
    assert fake.btn_overlays.configs["text"] == "Overlays (2/3) ▾"

    # 2. Body columns rebalance weights cleanly (18 / 48 / 34 when PDF shown)
    QwenAnnotationWindow._configure_body_columns(fake)
    assert fake.body_frame.columns[0]["weight"] == 18
    assert fake.body_frame.columns[1]["weight"] == 48
    assert fake.body_frame.columns[2]["weight"] == 34

    # 3. Right scroll wrap helper accounts for label-specific button padding
    QwenAnnotationWindow._on_right_scroll_configure(fake, types.SimpleNamespace(width=360))
    assert lbl_full.configs["wraplength"] == 312
    assert lbl_btn.configs["wraplength"] == 235

    # 4. Suggested geometry Verify / Clear + Undo workflow
    QwenAnnotationWindow._verify_suggested_geometry(fake, rec)
    assert rec["geometry"][0]["verification_status"] == "reviewed"
    QwenAnnotationWindow._undo_edit(fake)
    assert rec["geometry"][0]["verification_status"] == "suggested"
    QwenAnnotationWindow._clear_suggested_geometry(fake, rec)
    assert rec["geometry"] == []


