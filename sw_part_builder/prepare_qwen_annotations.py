"""Generate pre-filled Qwen2.5-VL-3B draft annotation JSONs from orthographic_v1 metadata."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from partbuilder.core.qwen_dataset import prepare_qwen_draft_annotations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-populate draft Qwen2.5-VL-3B JSON annotations from batch_dataset "
            "metadata (ORTHO, SECT, DETAIL, and optional ISO guard samples)."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("../ALIA_TRAINING_DATA/orthographic_v1"),
        help="Path to the orthographic_v1 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder for drafts/ (defaults to DATASET_DIR/qwen_annotations).",
    )
    parser.add_argument(
        "--include-section",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include other_views/section samples (default: enabled).",
    )
    parser.add_argument(
        "--include-detail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include other_views/detailed samples (default: enabled).",
    )
    parser.add_argument(
        "--include-isometric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include negative-guard other_views/isometric samples (default: enabled).",
    )
    parser.add_argument(
        "--iso-limit",
        type=int,
        default=30,
        help="Maximum number of isometric guard samples to seed (default: 30; -1 for all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing draft JSON files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = prepare_qwen_draft_annotations(
            args.dataset_dir,
            args.output_dir,
            include_section=args.include_section,
            include_detail=args.include_detail,
            include_isometric=args.include_isometric,
            iso_limit=args.iso_limit,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Generated {summary['total_generated']} Qwen draft annotation(s) in {summary['drafts_dir']}")
    print(f"Counts by task: {summary['generated_counts']}")
    if summary["skipped_existing"]:
        print(f"Preserved {summary['skipped_existing']} existing file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
