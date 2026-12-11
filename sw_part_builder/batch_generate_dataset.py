"""CLI entry point for generating ALIA's clean orthographic training dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from partbuilder.services.batch_dataset import (
    DEFAULT_OUTPUT_DIR,
    generate_orthographic_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-process engineering drawings with ALIA's offline pipeline and "
            "save clean original orthographic view crops with provenance metadata."
        )
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing source engineering drawings (PNG, JPG, JPEG, optional PDF).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output dataset directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=100,
        help="Stop once this many accepted unique orthographic views are collected (default: 100).",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scan --input-dir recursively (default: enabled).",
    )
    parser.add_argument(
        "--include-pdf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include PDF engineering drawings using ALIA's PDF raster pipeline (default: enabled).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = generate_orthographic_dataset(
            args.input_dir,
            args.output_dir,
            target_count=args.target_count,
            recursive=args.recursive,
            include_pdf=args.include_pdf,
        )
    except Exception as exc:
        print(f"Batch dataset generation failed: {exc}", file=sys.stderr)
        return 1

    print(report["processing_summary"])
    print(f"Dataset directory: {report['output_directory']}")
    print(f"Extraction report: {Path(report['output_directory']) / 'metadata' / 'extraction_report.json'}")
    print(
        "Counts: "
        f"accepted={report['accepted_unique_images']} "
        f"(total_in_dataset={report['total_accepted_images_in_dataset']}), "
        f"review={report['review_images']}, "
        f"rejected={report['rejected_views']}, "
        f"duplicates={report['duplicate_count']}, "
        f"isometric={report['isometric_views_detected']}, "
        f"section={report['section_views_detected']}, "
        f"detailed={report['detailed_views_detected']}, "
        f"failed_files={report['total_source_drawings_failed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
