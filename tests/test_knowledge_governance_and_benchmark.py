"""Tests for governance validation, synthetic pilot quarantine, coverage report, and 13-suite benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hinglish.knowledge import (
    KnowledgeStore,
    KnowledgeValidator,
    generate_coverage_report,
    populate_knowledge_store,
    run_knowledge_benchmark,
)


class TestKnowledgeGovernanceAndBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = KnowledgeStore(":memory:")
        cls.seed_info = populate_knowledge_store(cls.store, include_synthetic_pilot=True)
        cls.validator = KnowledgeValidator(cls.store)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store.close()

    def test_pilot_synthetic_provenance_and_quarantine(self) -> None:
        pilot = self.seed_info["pilot"]
        self.assertEqual(pilot["accepted_count"], 8)
        self.assertEqual(pilot["quarantined_count"], 1)
        self.assertEqual(pilot["quarantined"][0]["example_id"], "syn_pilot_09_quarantine_deva_trap")
        self.assertEqual(pilot["provenance_policy"]["source_type"], "synthetic")
        self.assertEqual(pilot["provenance_policy"]["review_status"], "unreviewed")
        self.assertFalse(pilot["provenance_policy"]["is_gold"])

    def test_validator_rejects_bad_candidates(self) -> None:
        # Devanagari leak rejected
        ok, issues = self.validator.validate_contextual_candidate(
            {
                "granularity": "sentence",
                "source_english": "Hello",
                "hinglish_primary": "नमस्ते yaar",
                "source_type": "synthetic",
                "source_id": "prov_project_pilot_synthetic_v1",
            }
        )
        self.assertFalse(ok)
        self.assertTrue(any("non_roman_target" in i for i in issues))

        # Synthetic marked as gold or human_reviewed rejected
        ok2, issues2 = self.validator.validate_contextual_candidate(
            {
                "granularity": "sentence",
                "source_english": "Hello",
                "hinglish_primary": "Hello yaar",
                "source_type": "synthetic",
                "review_status": "human_reviewed",
                "is_gold": True,
                "source_id": "prov_project_pilot_synthetic_v1",
            }
        )
        self.assertFalse(ok2)
        self.assertIn("synthetic_cannot_be_auto_marked_human_reviewed", issues2)
        self.assertIn("synthetic_cannot_be_gold", issues2)

        # Blocked dataset source rejected
        ok3, issues3 = self.validator.validate_contextual_candidate(
            {
                "granularity": "sentence",
                "source_english": "Hello",
                "hinglish_primary": "Hello yaar",
                "source_type": "human",
                "source_id": "gupshup_import",
            }
        )
        self.assertFalse(ok3)
        self.assertTrue(any("blocked_source_detected" in i for i in issues3))

    def test_full_database_audit_passes(self) -> None:
        audit = self.validator.audit_database()
        self.assertTrue(audit["all_passed"], f"Audit failed: {audit}")
        self.assertEqual(audit["checks_passed"], audit["checks_total"])

    def test_coverage_report_and_13_suite_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cov = generate_coverage_report(
                self.store,
                json_out=td_path / "cov.json",
                md_out=td_path / "cov.md",
            )
            self.assertTrue((td_path / "cov.json").is_file())
            self.assertTrue((td_path / "cov.md").is_file())
            self.assertTrue(cov["audit"]["all_passed"])

            bench = run_knowledge_benchmark(
                self.store,
                json_out=td_path / "bench.json",
                md_out=td_path / "bench.md",
            )
            self.assertEqual(bench["total_suites"], 13)
            self.assertEqual(bench["total_passed"], bench["total_cases"], f"Benchmark failures: {bench}")


if __name__ == "__main__":
    unittest.main()
