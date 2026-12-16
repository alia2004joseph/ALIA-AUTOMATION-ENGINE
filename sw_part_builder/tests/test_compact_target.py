"""Tests for compact Qwen targets built from Schema v2.0 records."""
from __future__ import annotations

import json
from pathlib import Path

from partbuilder.core.annotation_schema_v2 import make_geometry_entity, parse_structured_dimension
from partbuilder.core.compact_target import build_compact_targets, dumps_compact, estimate_tokens


def _record():
    ctx = {"canonical_space": "original_page_px", "page_width_px": 2000, "page_height_px": 1000,
           "crop_x": 100.0, "crop_y": 50.0, "crop_width": 1000, "crop_height": 500}
    hole = make_geometry_entity("h1", "circle", {"center": [600.0, 300.0]}, parameters={"radius": 40.0},
                                source_view_id="view-01", verification_status="verified")
    rejected = make_geometry_entity("h2", "circle", {"center": [700.0, 300.0]}, parameters={"radius": 10.0},
                                    source_view_id="view-01", verification_status="rejected")
    hidden = make_geometry_entity("l1", "line", {"start": [200.0, 100.0], "end": [500.0, 100.0]},
                                  line_role="hidden", source_view_id="view-01", verification_status="verified")
    d_ok = parse_structured_dimension("Ø12.5 ±0.1", bbox=[650, 330, 750, 360], source_view_id="view-01",
                                      target_geometry_id="h1", association_status="verified",
                                      verification_status="verified")
    d_bad = parse_structured_dimension("R5", bbox=[10, 10, 20, 20], verification_status="detected")
    return {
        "task": "orthographic_sheet",
        "coordinate_context": ctx,
        "drawing": {"projection_standard": "first_angle", "projection_status": "verified"},
        "views": [{"view_id": "view-01", "view_role": "front", "bbox_crop_2d": [10, 20, 510, 320],
                   "verification_status": "verified"},
                  {"view_id": "view-02", "view_role": "top", "bbox_crop_2d": [0, 0, 5, 5],
                   "verification_status": "unverified"}],
        "geometry": [hole, rejected, hidden],
        "dimensions": [d_ok, d_bad],
    }


def test_only_verified_items_exported():
    t = build_compact_targets(_record(), (1000, 500), (1000, 500))
    assert [v["id"] for v in t["views"]["views"]] == ["view-01"]
    assert [d["txt"] for d in t["dims"]["dims"]] == ["Ø12.5 ±0.1"]
    assert [f["id"] for f in t["feats"]["feats"]] == ["h1", "l1"]


def test_coordinates_scaled_and_in_crop_space():
    t = build_compact_targets(_record(), (1000, 500), (500, 250))
    hole = t["feats"]["feats"][0]
    # page (600,300) -> crop (500,250) -> scaled by 0.5 -> (250,125); radius 40 -> 20
    assert hole["c"] == [250, 125] and hole["r"] == 20
    assert t["views"]["views"][0]["box"] == [5, 10, 255, 160]
    assert t["dims"]["dims"][0]["box"] == [275, 140, 325, 155]


def test_hidden_line_role_and_dimension_link_kept():
    t = build_compact_targets(_record(), (1000, 500), (1000, 500))
    line = t["feats"]["feats"][1]
    assert line["role"] == "hidden" and len(line["p"]) == 4
    assert t["dims"]["dims"][0]["f"] == "h1" and t["dims"]["dims"][0]["t"] == "diameter"


def test_compact_is_much_shorter_than_full_v2_dump():
    rec = _record()
    t = build_compact_targets(rec, (1000, 500), (1000, 500))
    compact = estimate_tokens(dumps_compact(t["dims"]))
    full = estimate_tokens(json.dumps(rec["dimensions"], ensure_ascii=False, separators=(",", ":")))
    assert compact < full * 0.6


def test_unknown_projection_when_not_verified():
    rec = _record()
    rec["drawing"]["projection_status"] = "suggested"
    assert build_compact_targets(rec, (1000, 500), (1000, 500))["views"]["proj"] == "unknown"


def test_end_to_end_compact_export(tmp_path):
    from PIL import Image

    from partbuilder.core import qwen_dataset
    from partbuilder.core.compact_target import export_compact_jsonl_dataset

    root = tmp_path / "orthographic_v1"
    (root / "images").mkdir(parents=True)
    (root / "metadata").mkdir()
    Image.new("L", (800, 600), 255).save(root / "images" / "ORTHO_0001.png")
    (root / "metadata" / "ORTHO_0001.json").write_text(json.dumps({
        "image_id": "ORTHO_0001", "source_filename": "PartA.pdf", "source_drawing_id": "PartA_p001",
        "view_category": "orthographic", "extraction_status": "accepted",
        "output_image_path": "images/ORTHO_0001.png",
        "crop_coordinates": {"x": 50, "y": 100, "width": 800, "height": 600},
        "crop_dimensions": {"width": 800, "height": 600},
        "included_views": [{"view_id": "view-01", "bbox_px": {"x": 100, "y": 140, "width": 220, "height": 180}}],
    }), encoding="utf-8")
    qwen_dataset.prepare_qwen_draft_annotations(root)
    drafts = root / "qwen_annotations" / "drafts"
    p = drafts / "ORTHO_0001.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["review_status"] = "verified"
    rec["target"]["views"][0]["role"] = "front"
    rec["views"] = [{"view_id": "view-01", "view_role": "front", "role_status": "verified",
                     "bbox": {"x1": 100, "y1": 140, "x2": 320, "y2": 320},
                     "bbox_crop_2d": [50, 40, 270, 220], "verification_status": "verified"}]
    rec["geometry"] = [make_geometry_entity("h1", "circle", {"center": [200.0, 220.0]}, parameters={"radius": 20.0},
                                            source_view_id="view-01", verification_status="verified")]
    rec["dimensions"] = [
        parse_structured_dimension("Ø20", dimension_id="d1", bbox=[220, 250, 260, 270], source_view_id="view-01",
                                   target_geometry_id="h1", association_status="verified", verification_status="verified"),
        parse_structured_dimension("82", dimension_id="d2", bbox=[10, 10, 40, 30], source_view_id="view-01", verification_status="detected"),
    ]
    p.write_text(json.dumps(rec), encoding="utf-8")

    out = tmp_path / "compact"
    s = export_compact_jsonl_dataset(drafts, root, out, val_ratio=0.0, test_ratio=0.0)
    assert not s["records_skipped"], s["records_skipped"]
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    by_task = {r["task"]: json.loads(r["messages"][2]["content"]) for r in rows}
    assert set(by_task) == {"views", "dims", "feats"}
    assert [d["txt"] for d in by_task["dims"]["dims"]] == ["Ø20"]  # unverified "82" dropped
    assert by_task["feats"]["feats"][0]["k"] == "circle"
    assert (out / rows[0]["images"][0]).is_file()
    assert s["max_target_tokens_est"] < 200


def test_compact_metrics_normalise_symbols_and_score_boxes():
    import train_qwen25vl_colab as t

    gold = {"dims": [{"txt": "Ø12.5", "box": [0, 0, 10, 10]}],
            "feats": [{"k": "circle", "c": [100, 100], "r": 20}]}
    pred = '{"dims":[{"txt":"⌀ 12,5","box":[0,0,10,10]}],"feats":[{"k":"circle","c":[103,104],"r":19}]}'
    m = t.evaluate_compact_metrics([(gold, pred)])
    assert t.is_compact_gold(gold)
    assert m["json_valid_rate"] == 1.0 and m["dim_text_f1"] == 1.0 and m["dim_box_iou"] == 1.0
    assert m["circle_centre_px_median"] == 5.0
    assert t.evaluate_compact_metrics([(gold, "not json")])["json_valid_rate"] == 0.0


def test_relationships_exported_with_short_types():
    from partbuilder.core.annotation_schema_v2 import make_relationship

    rec = _record()
    rec["relationships"] = [
        make_relationship("R1", "section_parent", "view-02", "view-01", description="A-A", verification_status="reviewed"),
        make_relationship("R2", "detail_parent", "view-02", "view-01", verification_status="suggested"),
    ]
    t = build_compact_targets(rec, (1000, 500), (1000, 500))
    assert t["rels"]["rels"] == [{"t": "section", "a": "view-02", "b": "view-01", "n": "A-A"}]


def test_arc_angles_and_semantic_class_exported():
    rec = _record()
    rec["geometry"] = [
        make_geometry_entity("a1", "arc", {"center": [600.0, 300.0]},
                             parameters={"radius": 30.0, "start_angle_deg": 270.0, "end_angle_deg": 0.0},
                             semantic_class="fillet", source_view_id="view-01", verification_status="verified"),
    ]
    arc = build_compact_targets(rec, (1000, 500), (1000, 500))["feats"]["feats"][0]
    assert arc["k"] == "arc" and arc["a0"] == 270.0 and arc["a1"] == 0.0 and arc["cls"] == "fillet"


def test_ellipse_compact_export():
    rec = _record()
    rec["geometry"] = [
        make_geometry_entity(
            "e1",
            "ellipse",
            {"center": [600.0, 300.0]},
            parameters={"rx": 40.0, "ry": 20.0, "rotation_deg": 15.0},
            source_view_id="view-01",
            verification_status="verified",
        ),
    ]
    ell = build_compact_targets(rec, (1000, 500), (500, 250))["feats"]["feats"][0]
    assert ell["k"] == "ellipse"
    assert ell["c"] == [250, 125] and ell["rx"] == 20 and ell["ry"] == 10 and ell["rot"] == 15.0


def test_non_orthographic_and_isometric_negative_guard_preserved():
    iso = _record()
    iso["task"] = "isometric"
    iso["views"] = []
    iso["geometry"] = []
    iso["dimensions"] = []
    iso_targets = build_compact_targets(iso, (1000, 500), (1000, 500))
    assert iso_targets["views"] == {"task": "isometric", "proj": "unknown", "views": []}

    sec = _record()
    sec["task"] = "section"
    sec["views"][0]["view_role"] = "section"
    sec_targets = build_compact_targets(sec, (1000, 500), (1000, 500))
    assert sec_targets["views"]["task"] == "section"
    assert sec_targets["views"]["proj"] == "unknown"
    assert sec_targets["views"]["views"][0]["role"] == "section"

    det = _record()
    det["task"] = "detail"
    det["views"][0]["view_role"] = "detail"
    det_targets = build_compact_targets(det, (1000, 500), (1000, 500))
    assert det_targets["views"]["task"] == "detail"


def test_grounded_prompts_inject_view_and_feature_ids():
    from partbuilder.core.annotation_schema_v2 import make_relationship
    from partbuilder.core.compact_target import format_compact_user_prompt

    rec = _record()
    rec["relationships"] = [
        make_relationship("R1", "section_parent", "view-01", "view-02", verification_status="reviewed"),
    ]
    targets = build_compact_targets(rec, (1000, 500), (1000, 500))
    views_prompt = format_compact_user_prompt("views", targets)
    dims_prompt = format_compact_user_prompt("dims", targets)
    feats_prompt = format_compact_user_prompt("feats", targets)
    rels_prompt = format_compact_user_prompt(
        "rels",
        targets,
        context_views=[{"id": "view-01", "role": "front", "box": [10, 20, 510, 320]},
                       {"id": "view-02", "role": "top", "box": [0, 0, 5, 5]}],
    )
    assert "Context views:" not in views_prompt
    assert "Context views:" in dims_prompt and "view-01" in dims_prompt
    assert "Context features:" in dims_prompt and '"id":"h1"' in dims_prompt
    assert "Context views:" in feats_prompt and "view-01" in feats_prompt
    assert "Context views:" in rels_prompt and "view-02" in rels_prompt


def test_compact_metrics_scores_views_task_proj_and_rels():
    import train_qwen25vl_colab as t

    preds = [
        (
            {"task": "orthographic_sheet", "proj": "third_angle",
             "views": [{"id": "view-01", "role": "front", "box": [0, 0, 100, 100]}]},
            '{"task":"orthographic_sheet","proj":"third_angle","views":[{"id":"view-01","role":"front","box":[0,0,100,100]}]}',
        ),
        (
            {"rels": [{"t": "section", "a": "v2", "b": "v1"}]},
            '{"rels":[{"t":"section","a":"v2","b":"v1"}]}',
        ),
    ]
    m = t.evaluate_compact_metrics(preds)
    assert m["json_valid_rate"] == 1.0
    assert m["view_box_iou"] == 1.0
    assert m["view_role_acc"] == 1.0
    assert m["task_acc"] == 1.0
    assert m["proj_acc"] == 1.0
    assert m["rel_f1"] == 1.0


def test_multi_collection_merge_preserves_projections_and_unique_images(tmp_path):
    from PIL import Image

    import export_compact_dataset
    from partbuilder.core import qwen_dataset

    def _make_col(name: str, proj: str, image_id: str, drawing_id: str) -> tuple[Path, Path]:
        root = tmp_path / name
        (root / "images").mkdir(parents=True)
        (root / "metadata").mkdir()
        Image.new("L", (800, 600), 255).save(root / "images" / f"{image_id}.png")
        (root / "metadata" / f"{image_id}.json").write_text(json.dumps({
            "image_id": image_id, "source_filename": f"{drawing_id}.pdf", "source_drawing_id": drawing_id,
            "view_category": "orthographic", "extraction_status": "accepted",
            "output_image_path": f"images/{image_id}.png",
            "crop_coordinates": {"x": 0, "y": 0, "width": 800, "height": 600},
            "crop_dimensions": {"width": 800, "height": 600},
            "included_views": [{"view_id": "view-01", "bbox_px": {"x": 50, "y": 50, "width": 200, "height": 150}}],
        }), encoding="utf-8")
        qwen_dataset.prepare_qwen_draft_annotations(root)
        drafts = root / "qwen_annotations" / "drafts"
        p = drafts / f"{image_id}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["review_status"] = "verified"
        rec["drawing"]["projection_standard"] = proj
        rec["drawing"]["projection_status"] = "verified"
        rec["target"]["projection_standard"] = proj
        rec["target"]["views"][0]["role"] = "front"
        rec["views"] = [{"view_id": "view-01", "view_role": "front", "role_status": "verified",
                         "bbox": {"x1": 50, "y1": 50, "x2": 250, "y2": 200},
                         "bbox_crop_2d": [50, 50, 250, 200], "verification_status": "verified"}]
        p.write_text(json.dumps(rec), encoding="utf-8")
        return drafts, root

    _, r_first = _make_col("dxf_first", "first_angle", "SHARED_001", "part_first")
    _, r_third = _make_col("dxf_third", "third_angle", "SHARED_001", "part_third")
    out = tmp_path / "merged_compact"
    rc = export_compact_dataset.main([
        "--collection", str(r_first),
        "--collection", str(r_third),
        "--output-dir", str(out),
        "--val-ratio", "0.0",
        "--test-ratio", "0.0",
    ])
    assert rc == 0
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    view_rows = [r for r in rows if r["task"] == "views"]
    projs = {json.loads(r["messages"][2]["content"])["proj"] for r in view_rows}
    assert projs == {"first_angle", "third_angle"}
    img_paths = {r["images"][0] for r in view_rows}
    assert len(img_paths) == 2
    for rel in img_paths:
        assert (out / rel).is_file()

