"""Tests for DXF labeling, scan degradation (label alignment) and the synthetic dataset builder."""
from __future__ import annotations

import math

import numpy as np

from partbuilder.core.dxf_demo import make_demo_plate_dxf
from partbuilder.core.dxf_labeler import parse_dxf, render_and_label
from partbuilder.core.scan_degrade import DegradeParams, degrade, transform_labels


def _render(tmp_path):
    return render_and_label(parse_dxf(make_demo_plate_dxf(tmp_path / "plate.dxf")), projection_standard="third_angle")


def test_labeler_finds_views_features_and_dimensions(tmp_path):
    r = _render(tmp_path)
    assert [v["view_role"] for v in r.views] == ["top", "front", "right"]
    sem = sorted(g["semantic_class"] for g in r.geometry)
    assert sem.count("fillet") == 3 and sem.count("chamfer") == 1 and sem.count("centre_line") == 4
    assert sem.count("circular_feature") == 2 and sem.count("hidden_edge") == 6
    texts = {d["raw_text"]: d for d in r.dimensions}
    assert set(texts) == {"100", "60", "Ø12", "R8", "20"}
    assert texts["Ø12"]["association_status"] == "verified" and texts["R8"]["association_status"] == "verified"
    assert texts["100"]["association_status"] == "unresolved"
    # diameter dimension must point at a hole (circle), radius dimension at a fillet arc
    by_id = {g["entity_id"]: g for g in r.geometry}
    assert by_id[texts["Ø12"]["target_geometry_id"]]["primitive_type"] == "circle"
    assert by_id[texts["R8"]["target_geometry_id"]]["semantic_class"] == "fillet"


def test_dimension_boxes_contain_ink(tmp_path):
    r = _render(tmp_path)
    for d in r.dimensions:
        x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
        crop = r.image[y0:y1, x0:x1]
        assert crop.size > 0 and (crop < 128).mean() > 0.08, d["raw_text"]


def _ring_darkness(img, cx, cy, rad, n=90):
    vals = []
    for k in range(n):
        a = 2 * math.pi * k / n
        x, y = int(round(cx + rad * math.cos(a))), int(round(cy + rad * math.sin(a)))
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            vals.append(255 - img[max(0, y - 2):y + 3, max(0, x - 2):x + 3].min())
    return float(np.mean(vals))


def test_geometric_degrade_keeps_labels_on_pixels(tmp_path):
    r = _render(tmp_path)
    p = DegradeParams(level="test", rotation_deg=1.6, persp=0.004, shift_px=(9.0, -7.0), seed=3)
    out, H = degrade(r.image, p)
    gray = out[:, :, 0]
    views, geo, dims = transform_labels(H, r.views, r.geometry, r.dimensions)
    circles = [g for g in geo if g["primitive_type"] == "circle"]
    assert circles
    for g in circles:
        (cx, cy), rad = g["coordinates"]["center"], g["parameters"]["radius"]
        on = _ring_darkness(gray, cx, cy, rad)
        off = _ring_darkness(gray, cx, cy, rad * 1.35)
        assert on > 140 and on > off + 90, (on, off)
    for d in dims:
        x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
        assert ((gray[y0:y1, x0:x1]) < 128).mean() > 0.05, d["raw_text"]
    # transform_labels works on copies: the clean labels are untouched
    assert r.geometry[0]["coordinates"] != geo[0]["coordinates"]


def test_photometric_only_degrade_leaves_labels_unchanged(tmp_path):
    r = _render(tmp_path)
    p = DegradeParams(level="test", blur_sigma=0.8, paper_noise=5.0, binarize="otsu", jpeg_quality=50, resample_factor=0.5, seed=1)
    _, H = degrade(r.image, p)
    assert np.allclose(H, np.eye(3))


def test_synthetic_dataset_to_compact_export_end_to_end(tmp_path):
    import json

    from partbuilder.core.compact_target import export_compact_jsonl_dataset
    from partbuilder.core.synthetic_dataset import build_synthetic_dataset

    dxf_dir = tmp_path / "dxf"
    dxf_dir.mkdir()
    for name in ("plateA", "plateB", "plateC"):
        make_demo_plate_dxf(dxf_dir / f"{name}.dxf")
    root = tmp_path / "syn"
    s = build_synthetic_dataset(dxf_dir, root, variants=3, page_px=1600, projection_standard="third_angle")
    assert s["images"] == 9 and not s["skipped"]

    out = tmp_path / "compact"
    summ = export_compact_jsonl_dataset(root / "qwen_annotations" / "drafts", root, out, val_ratio=0.34, test_ratio=0.0)
    assert not summ["records_skipped"], summ["records_skipped"]
    assert summ["records_exported"] == 9 and not summ["oversized_not_written"]
    assert summ["max_target_tokens_est"] < 600
    rows = [json.loads(x) for f in ("train", "val") for x in (out / f"{f}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert {r["task"] for r in rows} == {"views", "dims", "feats"}
    # variants of one drawing never straddle train/val
    split_of = {}
    for f in ("train", "val"):
        for line in (out / f"{f}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                assert split_of.setdefault(r["source_drawing_id"], f) == f


def test_preview_overlay_written_and_training_image_stays_clean(tmp_path):
    import cv2

    from partbuilder.core.synthetic_dataset import build_synthetic_dataset

    dxf_dir = tmp_path / "dxf"
    dxf_dir.mkdir()
    make_demo_plate_dxf(dxf_dir / "p.dxf")
    prev = tmp_path / "prev"
    s = build_synthetic_dataset(dxf_dir, tmp_path / "syn", variants=3, page_px=1400,
                                projection_standard="third_angle", level_mix={"clean": 1.0},
                                preview_dir=prev, preview_per_drawing=2)
    previews = sorted(prev.glob("*_preview.png"))
    assert len(previews) == 2 and s["preview_dir"]
    clean = cv2.imread(str(tmp_path / "syn" / "images" / "SYN_p_00.png"))
    marked = cv2.imread(str(previews[0]))
    assert marked.shape[1] == clean.shape[1] and marked.shape[0] > clean.shape[0]   # legend strip is below the drawing
    marked = marked[:clean.shape[0]]
    # a clean render is black on white (no colour); the preview must contain coloured label pixels
    chroma = lambda im: int((im.max(axis=2).astype(int) - im.min(axis=2).astype(int) > 60).sum())
    assert chroma(clean) == 0 and chroma(marked) > 500


def test_transform_labels_warps_ellipse_rectangle_and_polyline():
    from partbuilder.core.annotation_schema_v2 import make_geometry_entity

    theta = math.radians(90.0)
    H = np.array([
        [math.cos(theta), -math.sin(theta), 500.0],
        [math.sin(theta), math.cos(theta), 10.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    geo = [
        make_geometry_entity(
            "e1", "ellipse", {"center": [100.0, 50.0]},
            parameters={"rx": 30.0, "ry": 12.0, "rotation_deg": 10.0},
        ),
        make_geometry_entity(
            "r1", "rectangle", {"p1": [10.0, 20.0], "p2": [60.0, 40.0]},
        ),
        make_geometry_entity(
            "p1", "polyline", {"points": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]},
        ),
    ]
    _, out_geo, _ = transform_labels(H, [], geo, [])
    ell, rect, poly = out_geo
    # 90-deg rotation + shift (500, 10): (x, y) -> (500 - y, 10 + x)
    assert ell["coordinates"]["center"] == [450.0, 110.0]
    assert ell["parameters"]["rx"] == 30.0 and ell["parameters"]["ry"] == 12.0
    assert ell["parameters"]["rotation_deg"] == 100.0
    assert rect["coordinates"]["p1"] == [460.0, 20.0] and rect["coordinates"]["p2"] == [480.0, 70.0]
    assert poly["coordinates"]["points"] == [[500.0, 10.0], [500.0, 20.0], [490.0, 20.0]]
    # Original input geometry must remain untouched
    assert geo[0]["coordinates"]["center"] == [100.0, 50.0]


def test_build_synthetic_dataset_syncs_legacy_target_views_and_roles(tmp_path):
    import json

    from partbuilder.core.synthetic_dataset import build_synthetic_dataset

    dxf_dir = tmp_path / "dxf"
    dxf_dir.mkdir()
    make_demo_plate_dxf(dxf_dir / "plate.dxf")
    root = tmp_path / "syn"
    build_synthetic_dataset(dxf_dir, root, variants=1, page_px=1400, projection_standard="first_angle")
    rec = json.loads((root / "qwen_annotations" / "drafts" / "SYN_plate_00.json").read_text(encoding="utf-8"))
    assert rec["drawing"]["projection_standard"] == "first_angle"
    assert rec["target"]["projection_standard"] == "first_angle"
    legacy_roles = [v["role"] for v in rec["target"]["views"]]
    assert legacy_roles == [v["view_role"] for v in rec["views"]]
    assert all(v["suggested_role"] == v["role"] for v in rec["target"]["views"])
    assert any(v["dimensions"] for v in rec["target"]["views"])
    assert [v["bbox_2d"] for v in rec["target"]["views"]] == [v["bbox_crop_2d"] for v in rec["views"]]
    assert rec["geometry"]

