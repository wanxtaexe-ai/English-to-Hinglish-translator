#!/usr/bin/env python3
"""Create reproducible, leak-free train/validation/test splits with integrity verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.schema import iter_canonical_jsonl, write_canonical_jsonl
from hinglish.data.splitter import split_canonical_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leak-free grouped train/validation/test splits.")
    parser.add_argument("--input", required=True, nargs="+", help="One or more cleaned canonical JSONL files.")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory for split JSONL files.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio (default: 0.1).")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument(
        "--report",
        default="data/manifests/split_report.json",
        help="Output split integrity report JSON path.",
    )
    args = parser.parse_args()

    records = []
    for inp in args.input:
        p = Path(inp)
        if not p.exists():
            print(f"ERROR: Input file not found: {p}", file=sys.stderr)
            return 1
        records.extend(iter_canonical_jsonl(p))

    if not records:
        print("ERROR: No records found to split.", file=sys.stderr)
        return 1

    splits, report = split_canonical_dataset(
        records=records,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    for name in ("train", "validation", "test"):
        write_canonical_jsonl(splits[name], out_dir / f"{name}.jsonl")

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.integrity_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
