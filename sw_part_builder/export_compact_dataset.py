"""Export short, task-split Qwen2.5-VL training data from reviewed Schema v2.0 annotations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from partbuilder.core.compact_target import DEFAULT_KEEP_STATUSES, export_compact_jsonl_dataset


def _parse_collection(spec: str) -> dict[str, Path | str]:
    if "::" in spec:
        ann_s, ds_s = spec.split("::", 1)
        ds = Path(ds_s)
        ann = Path(ann_s)
    else:
        ds = Path(spec)
        ann = ds / "qwen_annotations" / "drafts"
    return {"name": ds.resolve().name, "annotations_dir": ann, "dataset_dir": ds}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations-dir", type=Path, default=None)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument(
        "--collection",
        action="append",
        default=[],
        help="Additional (or standalone) collection: DATASET_DIR or ANNOTATIONS_DIR::DATASET_DIR (repeatable).",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--max-target-tokens", type=int, default=900)
    p.add_argument("--include-reviewed", action="store_true",
                   help="Also export items with status 'reviewed' (default: verified only).")
    p.add_argument("--allow-drafts", action="store_true", help="Smoke tests only.")
    p.add_argument("--strict", action="store_true", help="Fail on the first invalid record instead of skipping it.")
    a = p.parse_args(argv)
    keep = DEFAULT_KEEP_STATUSES | ({"reviewed"} if a.include_reviewed else set())
    collections = [_parse_collection(spec) for spec in a.collection]
    if a.dataset_dir is not None or a.annotations_dir is not None:
        if a.dataset_dir is None or a.annotations_dir is None:
            p.error("--annotations-dir and --dataset-dir must be provided together.")
        if collections:
            collections.insert(0, {
                "name": a.dataset_dir.resolve().name,
                "annotations_dir": a.annotations_dir,
                "dataset_dir": a.dataset_dir,
            })
    elif not collections:
        p.error("Provide --annotations-dir + --dataset-dir, or at least one --collection.")
    try:
        s = export_compact_jsonl_dataset(
            a.annotations_dir, a.dataset_dir, a.output_dir, seed=a.seed,
            val_ratio=a.val_ratio, test_ratio=a.test_ratio,
            require_verified=not a.allow_drafts, keep_statuses=frozenset(keep),
            max_target_tokens=a.max_target_tokens, strict=a.strict,
            source_collections=collections or None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Records exported: {s['records_exported']}  skipped: {len(s['records_skipped'])}")
    print(f"Splits: {s['split_counts']}")
    print(f"Tasks: {s['task_counts']}")
    print(f"Longest target (est. tokens): {s['max_target_tokens_est']}")
    if s["oversized_not_written"]:
        print(f"WARNING: {len(s['oversized_not_written'])} target(s) too long and not written; see dataset_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
