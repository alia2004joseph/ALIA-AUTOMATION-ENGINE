"""Turn DXF drawings into a synthetic, scan-degraded, fully labelled dataset (studio + trainer compatible)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from partbuilder.core.synthetic_dataset import build_synthetic_dataset


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dxf-dir", type=Path, required=True, help="Folder with .dxf drawings")
    p.add_argument("--output-dir", type=Path, required=True, help="New dataset root (e.g. data/synthetic_v1)")
    p.add_argument("--variants", type=int, default=5, help="Degraded copies per DXF")
    p.add_argument("--page-px", type=int, default=2400, help="Longest side of the rendered page in pixels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--projection", choices=["first_angle", "third_angle", "unknown"], default="unknown",
                   help="Required for multi-view drawings so view roles can be assigned")
    p.add_argument("--include-plain-lines", action="store_true", help="Also label plain visible edges (long targets)")
    p.add_argument("--ignore-layers", default=None, help="Regex of layers to skip (title block, border)")
    p.add_argument("--preview-dir", type=Path, default=None,
                   help="Also save copies with the labels drawn on them (for checking by eye)")
    p.add_argument("--preview-per-drawing", type=int, default=2, help="How many variants per DXF to preview")
    a = p.parse_args(argv)
    try:
        s = build_synthetic_dataset(a.dxf_dir, a.output_dir, variants=a.variants, page_px=a.page_px, seed=a.seed,
                                    projection_standard=a.projection, include_plain_lines=a.include_plain_lines,
                                    ignore_layers=a.ignore_layers,
                                    preview_dir=a.preview_dir, preview_per_drawing=a.preview_per_drawing)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Drawings: {s['drawings']}  images: {s['images']}  levels: {s['level_counts']}")
    for sk in s["skipped"]:
        print(f"SKIPPED {sk['file']}: {sk['reason']}")
    print(f"Dataset written to {s['output_dir']}")
    if s.get("preview_dir"):
        print(f"Label previews written to {s['preview_dir']}")
    print("Next: python export_compact_dataset.py --annotations-dir <out>/qwen_annotations/drafts --dataset-dir <out> --output-dir <compact_out>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
