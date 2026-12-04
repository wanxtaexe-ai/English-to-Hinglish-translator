#!/usr/bin/env python3
"""Safely normalize Unicode, whitespace, and tokenized punctuation in canonical JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.normalize import normalize_record
from hinglish.data.schema import iter_canonical_jsonl, write_canonical_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize canonical English -> Roman Hinglish JSONL.")
    parser.add_argument("--input", required=True, help="Input canonical JSONL path.")
    parser.add_argument("--output", required=True, help="Output normalized JSONL path.")
    parser.add_argument("--report", default=None, help="Optional JSON normalization report path.")
    parser.add_argument(
        "--no-punct-repair",
        action="store_true",
        help="Disable repair of tokenized punctuation spacing (e.g., '9 : 30 am').",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: Input file not found: {in_path}", file=sys.stderr)
        return 1

    total = 0
    changed = 0
    out_records = []
    for rec in iter_canonical_jsonl(in_path):
        total += 1
        norm_rec, did_change = normalize_record(rec, repair_tokenized_punct=not args.no_punct_repair)
        if did_change:
            changed += 1
        out_records.append(norm_rec)

    write_canonical_jsonl(out_records, args.output)
    summary = {
        "input": str(in_path),
        "output": args.output,
        "total_rows": total,
        "rows_normalized": changed,
        "rows_unchanged": total - changed,
    }
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
