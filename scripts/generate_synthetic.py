#!/usr/bin/env python3
"""Generate controlled, quality-gated synthetic English -> Roman Hinglish records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.schema import append_quarantine_jsonl, write_canonical_jsonl
from hinglish.data.synthetic import generate_controlled_synthetic_batch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate controlled, strictly-labeled synthetic Roman Hinglish dataset batch."
    )
    parser.add_argument(
        "--output",
        default="data/synthetic/synthetic_v1.jsonl",
        help="Output JSONL path for QC-passed synthetic records.",
    )
    parser.add_argument(
        "--quarantine",
        default="data/rejected/synthetic_qc_quarantined.jsonl",
        help="Output JSONL path for QC-failed synthetic records.",
    )
    parser.add_argument(
        "--report",
        default="data/manifests/synthetic_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on generated records.",
    )
    args = parser.parse_args()

    passed, quarantined, report = generate_controlled_synthetic_batch(max_records=args.max_records)
    write_canonical_jsonl(passed, args.output)
    if quarantined:
        append_quarantine_jsonl(quarantined, args.quarantine)

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
