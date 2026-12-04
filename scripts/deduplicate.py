#!/usr/bin/env python3
"""SQLite-backed exact & near-duplicate detector with quarantine output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.deduplicate import deduplicate_records
from hinglish.data.schema import (
    append_quarantine_jsonl,
    iter_canonical_jsonl,
    write_canonical_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deduplicate canonical JSONL records with quarantine.")
    parser.add_argument("--input", required=True, nargs="+", help="One or more input canonical JSONL files.")
    parser.add_argument("--output", required=True, help="Output deduplicated JSONL path.")
    parser.add_argument(
        "--quarantine",
        default="data/rejected/deduplicate_quarantined.jsonl",
        help="Path for quarantined duplicate records.",
    )
    parser.add_argument(
        "--report",
        default="data/manifests/deduplicate_report.json",
        help="Path for JSON deduplication report.",
    )
    parser.add_argument(
        "--jaccard",
        type=float,
        default=0.85,
        help="Near-duplicate Jaccard similarity threshold (default: 0.85).",
    )
    args = parser.parse_args()

    def stream_all():
        for inp in args.input:
            p = Path(inp)
            if not p.exists():
                raise FileNotFoundError(f"Input file not found: {p}")
            yield from iter_canonical_jsonl(p)

    try:
        kept, quarantined, report = deduplicate_records(
            stream_all(), near_dup_jaccard=args.jaccard
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    write_canonical_jsonl(kept, args.output)
    append_quarantine_jsonl(quarantined, args.quarantine)

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
