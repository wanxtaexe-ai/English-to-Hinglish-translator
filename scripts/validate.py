#!/usr/bin/env python3
"""Validate canonical English -> Roman Hinglish records and quarantine failures with reasons."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.schema import (
    append_quarantine_jsonl,
    iter_canonical_jsonl,
    write_canonical_jsonl,
)
from hinglish.data.validate import validate_stream


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate canonical JSONL records and quarantine issues.")
    parser.add_argument("--input", required=True, help="Input canonical JSONL path.")
    parser.add_argument("--output", required=True, help="Output accepted/cleaned JSONL path.")
    parser.add_argument(
        "--quarantine",
        default="data/rejected/validate_quarantined.jsonl",
        help="Output path for quarantined records.",
    )
    parser.add_argument(
        "--report",
        default="data/manifests/validation_report.json",
        help="Output JSON validation report path.",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: Input file not found: {in_path}", file=sys.stderr)
        return 1

    accepted, quarantined, summary = validate_stream(iter_canonical_jsonl(in_path))
    write_canonical_jsonl(accepted, args.output)
    append_quarantine_jsonl(quarantined, args.quarantine)

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
