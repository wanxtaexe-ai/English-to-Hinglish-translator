import tempfile
import unittest
from pathlib import Path

from hinglish.data import (
    DatasetRecord,
    clean_and_deduplicate,
    format_for_training,
    grouped_split,
    is_roman_script_pure,
    load_jsonl,
    save_jsonl,
    validate_records,
)
from hinglish.evaluation import (
    corpus_bleu,
    corpus_chrf_pp,
    evaluate_predictions,
    script_purity_rate,
)


class TestDataAndEvaluation(unittest.TestCase):
    def test_roman_script_purity_detects_devanagari(self) -> None:
        self.assertTrue(is_roman_script_pure("Main thak gaya hoon, deadline tight hai."))
        self.assertFalse(is_roman_script_pure("मैं थक गया हूँ।"))
        self.assertFalse(is_roman_script_pure("Main थक gaya hoon."))
        self.assertFalse(is_roman_script_pure("   "))

    def test_dataset_validation_cleaning_and_leak_free_grouped_split(self) -> None:
        records = [
            DatasetRecord("r1", "ep1", "I am tired.", "Main thak gaya hoon.", speaker_gender="male"),
            DatasetRecord("r2", "ep1", "I am tired.", "Main thak gaya hoon.", speaker_gender="male"),  # duplicate
            DatasetRecord("r3", "ep2", "I am tired.", "मैं थक गया हूँ", speaker_gender="male"),  # Devanagari leak
            DatasetRecord("r4", "ep3", "I was thinking.", "Main soch rahi thi.", speaker_gender="female"),
            DatasetRecord("r5", "ep4", "Let's check the deadline.", "Deadline check karte hain.", keep_english_terms=["deadline"]),
            DatasetRecord("r6", "ep5", "I will do it.", "Main kar dungi.", speaker_gender="female"),
            DatasetRecord("r7", "ep5", "Don't worry about the laptop.", "Laptop ki tension mat lo.", keep_english_terms=["laptop"]),
        ]
        report = validate_records(records)
        self.assertEqual(report.total_records, 7)
        self.assertEqual(report.duplicate_records, 1)
        self.assertEqual(report.invalid_records, 2)  # dup + Devanagari

        cleaned = clean_and_deduplicate(records)
        self.assertEqual(len(cleaned), 5)

        splits = grouped_split(cleaned, val_ratio=0.2, test_ratio=0.2, seed=42)
        group_sets = [
            {r.group_id for r in splits["train"]},
            {r.group_id for r in splits["val"]},
            {r.group_id for r in splits["test"]},
        ]
        # Zero overlap between group_ids across train/val/test
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])

        # Verify JSONL roundtrip & training formatting
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            save_jsonl(cleaned, path)
            reloaded = load_jsonl(path)
            self.assertEqual(len(reloaded), 5)
            formatted = format_for_training(reloaded[0], format_type="instruction")
            self.assertIn("speaker_gender=male", formatted["prompt"])
            self.assertEqual(formatted["completion"], "Main thak gaya hoon.")

    def test_evaluation_metrics_suite(self) -> None:
        records = [
            DatasetRecord("e1", "g1", "I am tired.", "Main thak gaya hoon.", speaker_gender="male"),
            DatasetRecord("e2", "g2", "I was thinking.", "Main soch rahi thi.", speaker_gender="female"),
            DatasetRecord(
                "e3",
                "g3",
                "Check the meeting deadline.",
                "Meeting ki deadline check kar lo.",
                speaker_gender="unknown",
                keep_english_terms=["meeting", "deadline"],
            ),
        ]
        # Exact/near predictions
        preds_good = [
            "Main thak gaya hun.",  # spelling variant 'hun' vs 'hoon' -> high chrF++
            "Main soch rahi thi.",
            "Meeting ka deadline check kar lo.",
        ]
        ev = evaluate_predictions(records, preds_good)
        self.assertGreater(ev.chrf_pp, 80.0)
        self.assertEqual(ev.script_purity_pct, 100.0)
        self.assertEqual(ev.english_retention_pct, 100.0)
        self.assertEqual(ev.gender_agreement["agreement_pass_rate"], 100.0)

        # Gender mismatch prediction catches error
        preds_mismatch = [
            "Main thak gayi hoon.",  # wrong gender for male speaker
            "Main soch rahi thi.",
            "Meeting ka deadline check kar lo.",
        ]
        ev_bad = evaluate_predictions(records, preds_mismatch)
        self.assertEqual(ev_bad.gender_agreement["agreement_pass_rate"], 50.0)
        self.assertGreater(corpus_chrf_pp(["Main thak gaya hun."], ["Main thak gaya hoon."]), corpus_bleu(["Main thak gaya hun."], ["Main thak gaya hoon."]))
        self.assertEqual(script_purity_rate(["Main theek hoon", "मैं ठीक हूँ"]), 50.0)


if __name__ == "__main__":
    unittest.main()
