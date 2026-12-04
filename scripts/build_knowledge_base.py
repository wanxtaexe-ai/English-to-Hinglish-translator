#!/usr/bin/env python3
"""Build/verify the SQLite Hinglish Knowledge Base, run governance & coverage reports, and run the 13-suite benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.knowledge import (
    DEFAULT_KNOWLEDGE_DB_PATH,
    KnowledgeStore,
    KnowledgeValidator,
    generate_coverage_report,
    populate_knowledge_store,
    run_knowledge_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit the Hinglish Linguistic Knowledge Base.")
    parser.add_argument("--db", default=str(DEFAULT_KNOWLEDGE_DB_PATH), help="SQLite DB path")
    parser.add_argument("--rebuild", action="store_true", help="Remove existing DB and rebuild cleanly")
    parser.add_argument("--manifests-dir", default="data/manifests", help="Directory for JSON/Markdown reports")
    args = parser.parse_args()

    db_path = Path(args.db)
    if args.rebuild and db_path.exists():
        db_path.unlink()

    store = KnowledgeStore(db_path)
    try:
        seed_res = populate_knowledge_store(store, include_synthetic_pilot=True)
        audit = KnowledgeValidator(store).audit_database()

        manifests = Path(args.manifests_dir)
        cov = generate_coverage_report(
            store,
            json_out=manifests / "knowledge_coverage_report.json",
            md_out=manifests / "knowledge_coverage_report.md",
        )
        bench = run_knowledge_benchmark(
            store,
            json_out=manifests / "knowledge_benchmark_report.json",
            md_out=manifests / "knowledge_benchmark_report.md",
        )
        store.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        store.commit()

        summary = {
            "db_path": str(db_path),
            "db_size_kb": round(db_path.stat().st_size / 1024.0, 2) if db_path.exists() else 0.0,
            "table_counts": seed_res["counts"],
            "pilot_summary": seed_res["pilot"],
            "audit_all_passed": audit["all_passed"],
            "audit_checks": f"{audit['checks_passed']}/{audit['checks_total']}",
            "benchmark_result": f"{bench['total_passed']}/{bench['total_cases']} ({bench['overall_pass_rate'] * 100:.1f}%)",
            "coverage_report_md": str(manifests / "knowledge_coverage_report.md"),
            "benchmark_report_md": str(manifests / "knowledge_benchmark_report.md"),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if (audit["all_passed"] and bench["total_passed"] == bench["total_cases"]) else 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
