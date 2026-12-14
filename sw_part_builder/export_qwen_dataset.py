"""Validate reviewed Qwen annotations and export train/val/test JSONL for Colab."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from partbuilder.core.qwen_dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    export_qwen_jsonl_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Qwen2.5-VL annotations, enforce drawing-level splits, apply "
            "consistent factor-28 image resizing, and write train/val/test JSONL files."
        )
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        required=True,
        help="Directory containing reviewed *.json annotation files (e.g. qwen_annotations/drafts).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Root orthographic_v1 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output folder for train.jsonl, val.jsonl, test.jsonl, and resized images.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument(
        "--allow-drafts",
        action="store_true",
        help="Allow unverified drafts and 'unknown' multi-view roles (for smoke tests only).",
    )
    parser.add_argument(
        "--no-resize-images",
        action="store_true",
        help="Keep original image paths without writing factor-28 resized PNG copies.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = export_qwen_jsonl_dataset(
            args.annotations_dir,
            args.dataset_dir,
            args.output_dir,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            require_verified=not args.allow_drafts,
            resize_images=not args.no_resize_images,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"Exported {summary['total_samples']} sample(s) across "
        f"{summary['unique_source_drawings']} unique source drawing(s)."
    )
    print(f"Splits: {summary['split_counts']}")
    print(f"Task breakdown: {summary['split_task_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
