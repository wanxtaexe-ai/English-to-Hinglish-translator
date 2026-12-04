#!/usr/bin/env python3
"""Generate comprehensive dataset statistics, provenance counts, samples, and disk usage reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.reporting import build_dataset_report, render_markdown_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate dataset pipeline statistics report.")
    parser.add_argument("--data-root", default="data", help="Root data directory (default: data).")
    parser.add_argument(
        "--json-out",
        default="data/manifests/dataset_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--md-out",
        default="data/manifests/dataset_report.md",
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help="Representative samples per source dataset (default: 4).",
    )
    args = parser.parse_args()

    report = build_dataset_report(data_root=args.data_root, sample_per_source=args.samples)
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_out = Path(args.md_out)
    md_out.write_text(render_markdown_report(report), encoding="utf-8")
    print(json.dumps(report["counts"], indent=2))
    print(f"Saved JSON report -> {json_out}")
    print(f"Saved Markdown report -> {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
