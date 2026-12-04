"""Reproducible dataset statistics, provenance breakdown, samples, and disk usage reporting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from hinglish.data.schema import (
    AuditStatus,
    CanonicalRecord,
    DATASET_REGISTRY,
    QualityStatus,
    SourceType,
    iter_canonical_jsonl,
)


def compute_disk_usage(data_root: Path) -> dict[str, int]:
    usage: dict[str, int] = {}
    for sub in ("raw", "processed", "synthetic", "gold", "rejected", "manifests"):
        p = data_root / sub
        total = 0
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size
        usage[sub] = total
    usage["total_bytes"] = sum(v for k, v in usage.items() if k != "total_bytes")
    return usage


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())


def build_dataset_report(
    data_root: str | Path = "data",
    sample_per_source: int = 3,
) -> dict[str, Any]:
    root = Path(data_root)

    # 1. Raw imported counts (from raw canonical imports)
    raw_imported_files = sorted((root / "processed").glob("imported_*.jsonl"))
    raw_imported_rows = sum(count_jsonl_lines(p) for p in raw_imported_files)

    # 2. Final usable canonical records (cleaned + split)
    split_files = [
        root / "processed" / "train.jsonl",
        root / "processed" / "validation.jsonl",
        root / "processed" / "test.jsonl",
    ]
    usable_records: list[CanonicalRecord] = []
    if any(p.exists() for p in split_files):
        for p in split_files:
            if p.exists():
                usable_records.extend(iter_canonical_jsonl(p))
    else:
        combined = root / "processed" / "cleaned_all.jsonl"
        if combined.exists():
            usable_records.extend(iter_canonical_jsonl(combined))

    # 3. Rejected / quarantined counts
    rejected_files = sorted((root / "rejected").glob("*.jsonl"))
    rejected_rows = 0
    rejection_reasons: Counter[str] = Counter()
    rejection_stages: Counter[str] = Counter()
    for rf in rejected_files:
        with rf.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rejected_rows += 1
                obj = json.loads(ln)
                rejection_stages[obj.get("quarantine_stage", "unknown")] += 1
                for r in obj.get("rejection_reasons", []):
                    rejection_reasons[r] += 1

    # 4. Gold records (strictly human-reviewed)
    gold_files = sorted((root / "gold").glob("*.jsonl"))
    gold_rows = sum(count_jsonl_lines(p) for p in gold_files)

    # 5. Breakdown across usable records
    unique_ids: set[str] = set()
    by_source: Counter[str] = Counter()
    by_source_type: Counter[str] = Counter()
    by_context_type: Counter[str] = Counter()
    by_quality_status: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    by_category_tag: Counter[str] = Counter()
    license_approved_rows = 0
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in usable_records:
        unique_ids.add(rec.id)
        by_source[rec.source_dataset] += 1
        by_source_type[rec.source_type] += 1
        by_context_type[rec.context_type] += 1
        by_quality_status[rec.quality_status] += 1
        by_split[rec.split or "unassigned"] += 1

        meta = DATASET_REGISTRY.get(rec.source_dataset)
        if meta and meta.audit_status in (
            AuditStatus.APPROVED,
            AuditStatus.APPROVED_WITH_RESTRICTIONS,
        ):
            license_approved_rows += 1

        for tag in rec.provenance.category_tags:
            by_category_tag[tag] += 1
        if rec.provenance.domain:
            by_category_tag[f"domain:{rec.provenance.domain}"] += 1

        if len(samples[rec.source_dataset]) < sample_per_source:
            samples[rec.source_dataset].append(
                {
                    "id": rec.id,
                    "source_text": rec.source_text,
                    "target_text": rec.target_text,
                    "source_type": rec.source_type,
                    "context_type": rec.context_type,
                    "license": rec.license,
                    "split": rec.split,
                }
            )

    human_authored_rows = by_source_type[SourceType.HUMAN.value]
    synthetic_rows = by_source_type[SourceType.SYNTHETIC.value]
    human_reviewed_rows = by_quality_status[QualityStatus.HUMAN_REVIEWED.value] + by_quality_status[QualityStatus.GOLD.value]

    return {
        "counts": {
            "raw_imported_rows": raw_imported_rows,
            "unique_usable_rows": len(unique_ids),
            "license_approved_rows": license_approved_rows,
            "cleaned_rows": by_quality_status[QualityStatus.CLEANED.value] + human_reviewed_rows,
            "human_authored_rows": human_authored_rows,
            "synthetic_rows": synthetic_rows,
            "human_reviewed_rows": human_reviewed_rows,
            "gold_standard_rows": gold_rows,
            "rejected_quarantined_rows": rejected_rows,
        },
        "target_progress_vs_100k_plan": {
            "target_total": 100000,
            "current_unique_usable": len(unique_ids),
            "pct_of_target": round(100.0 * len(unique_ids) / 100000.0, 2),
            "note": "Planning target only; numbers reflect actual validated rows on disk.",
        },
        "breakdown": {
            "by_source_dataset": dict(by_source.most_common()),
            "by_source_type": dict(by_source_type.most_common()),
            "by_context_type": dict(by_context_type.most_common()),
            "by_quality_status": dict(by_quality_status.most_common()),
            "by_split": dict(by_split.most_common()),
            "by_category_or_domain": dict(by_category_tag.most_common(25)),
        },
        "quarantine_summary": {
            "by_stage": dict(rejection_stages.most_common()),
            "by_reason": dict(rejection_reasons.most_common()),
        },
        "representative_samples": dict(samples),
        "disk_usage_bytes": compute_disk_usage(root),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    c = report["counts"]
    lines = [
        "# Dataset Pipeline Statistics Report",
        "",
        "## Core Counts (Measured On Disk)",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Raw imported rows | {c['raw_imported_rows']} |",
        f"| Unique usable rows | {c['unique_usable_rows']} |",
        f"| License-approved rows | {c['license_approved_rows']} |",
        f"| Cleaned rows | {c['cleaned_rows']} |",
        f"| Human-authored rows | {c['human_authored_rows']} |",
        f"| Synthetic rows | {c['synthetic_rows']} |",
        f"| Human-reviewed rows | {c['human_reviewed_rows']} |",
        f"| Gold-standard rows | {c['gold_standard_rows']} |",
        f"| Rejected / quarantined rows | {c['rejected_quarantined_rows']} |",
        "",
        f"**Progress toward 100,000 planning target:** `{c['unique_usable_rows']} / 100,000` (`{report['target_progress_vs_100k_plan']['pct_of_target']}%`).",
        "",
        "## Breakdown by Source Dataset",
        "",
    ]
    for k, v in report["breakdown"]["by_source_dataset"].items():
        lines.append(f"- `{k}`: **{v}** rows")

    lines.extend(["", "## Split Counts", ""])
    for k, v in report["breakdown"]["by_split"].items():
        lines.append(f"- `{k}`: **{v}** rows")

    lines.extend(["", "## Quarantine / Rejection Reasons", ""])
    if report["quarantine_summary"]["by_reason"]:
        for k, v in report["quarantine_summary"]["by_reason"].items():
            lines.append(f"- `{k}`: **{v}**")
    else:
        lines.append("- None")

    lines.extend(["", "## Representative Samples", ""])
    for ds, items in report["representative_samples"].items():
        lines.append(f"### `{ds}`")
        for s in items:
            lines.append(
                f"- **EN:** `{s['source_text']}` → **hi-Latn:** `{s['target_text']}` "
                f"(`type={s['source_type']}`, `context={s['context_type']}`, `split={s['split']}`)"
            )
        lines.append("")

    lines.append("## Actual Disk Usage (`data/`)")
    lines.append("")
    for sub, sz in report["disk_usage_bytes"].items():
        lines.append(f"- `{sub}`: `{sz:,}` bytes ({sz / 1024.0:.1f} KiB)")

    return "\n".join(lines) + "\n"
