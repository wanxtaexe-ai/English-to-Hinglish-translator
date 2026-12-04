import tempfile
import unittest
from pathlib import Path

from hinglish.data import DatasetRecord, save_jsonl
from hinglish.training import dry_run_training, load_training_config


class TestTrainingScaffold(unittest.TestCase):
    def test_both_configs_validate_and_dry_run_honestly_reports_no_gpu(self) -> None:
        for cfg_name in ("configs/train_lora_qwen.json", "configs/train_seq2seq_nllb.json"):
            cfg = load_training_config(cfg_name)
            self.assertIn("base_model_id", cfg)

            with tempfile.TemporaryDirectory() as tmp:
                ds_path = Path(tmp) / "sample.jsonl"
                save_jsonl(
                    [
                        DatasetRecord(
                            record_id="s1",
                            group_id="conv1",
                            source_en="I am tired.",
                            target_hinglish="Main thak gayi hoon.",
                            speaker_gender="female",
                        )
                    ],
                    ds_path,
                )
                report = dry_run_training(cfg_name, ds_path)
                self.assertTrue(report.config_valid)
                self.assertFalse(report.can_train_here)
                self.assertEqual(report.dataset_summary["valid_records"], 1)
                self.assertIn("speaker_gender=female", report.sample_formatted_prompt)

    def test_t5_baseline_evaluator_dry_run_reports_blockers_and_contamination(self) -> None:
        from scripts.evaluate_t5_baseline import run_evaluation

        report = run_evaluation(
            model_id="findnitai/t5-hinglish-translator",
            test_file=Path("data/processed/test.jsonl"),
            limit=25,
            dry_run=True,
        )
        self.assertEqual(report["status"], "dry_run_only")
        self.assertEqual(report["test_records_loaded"], 25)
        self.assertIsNone(report["metrics"])
        self.assertIn("CONTAMINATED_BY_UPSTREAM_TRAIN_OVERLAP", report["contamination_warning"])
        self.assertFalse(report["environment"]["can_execute_here"])
        self.assertTrue(report["environment"]["blockers"])


if __name__ == "__main__":
    unittest.main()
