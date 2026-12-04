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

    def test_anime_subtitle_workflow_prepare_and_assemble_with_qa(self) -> None:
        from scripts.anime_subtitle_workflow import (
            assemble_and_audit_subtitles,
            prepare_subtitle_batches,
            profile_parallel_subtitles,
        )

        sample_srt = (
            "1\n00:00:01,000 --> 00:00:03,000\nMikasa: Don't mess with me.\n\n"
            "2\n00:00:03,500 --> 00:00:05,500\nMikasa: I am going home now.\n\n"
            "3\n00:00:06,000 --> 00:00:08,000\nEren: Shut up!\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srt_in = tmp_path / "ep01.srt"
            srt_in.write_text(sample_srt, encoding="utf-8")
            batch_dir = tmp_path / "batches"

            manifest = prepare_subtitle_batches(
                srt_in,
                batch_dir,
                series_title="Sample Anime",
                episode_label="EP01",
                batch_size=2,
                cast_sheet={
                    "characters": [
                        {"name": "Mikasa", "gender": "female", "honorific": "tum"},
                        {"name": "Eren", "gender": "male", "honorific": "tu"},
                    ]
                },
            )
            self.assertEqual(manifest["total_cues"], 3)
            self.assertEqual(manifest["total_batches"], 2)
            self.assertEqual(manifest["style_profile"], "user_anime_hinglish_v1")
            prompt_txt = (batch_dir / "batch_01_prompt.txt").read_text(encoding="utf-8")
            self.assertIn("-senpai", prompt_txt)
            self.assertIn("Episode Cast & Locked Genders", prompt_txt)

            # Clean Roman Hinglish + correct female gender passes all QA checks
            good_json = tmp_path / "good.json"
            good_json.write_text(
                '[{"index":1,"hinglish":"Mujhse panga mat le."},'
                '{"index":2,"hinglish":"Main ab ghar ja rahi hoon."},'
                '{"index":3,"hinglish":"Chup kar!"}]',
                encoding="utf-8",
            )
            good_srt = tmp_path / "ep01_hinglish.srt"
            good_qa = assemble_and_audit_subtitles(
                srt_in,
                good_json,
                good_srt,
                character_genders={"Mikasa": "female", "Eren": "male"},
            )
            self.assertTrue(good_qa["all_qa_checks_passed"])
            self.assertTrue(good_srt.exists())

            prof = profile_parallel_subtitles(srt_in, good_srt)
            self.assertTrue(prof["aligned_1_to_1"])
            self.assertEqual(prof["roman_purity_rate"], 1.0)

            # Bad output (Devanagari leak + male verb for female Mikasa) must be flagged!
            bad_json = tmp_path / "bad.json"
            bad_json.write_text(
                '[{"index":1,"hinglish":"मुझसे panga mat le."},'
                '{"index":2,"hinglish":"Main ab ghar ja raha hoon."},'
                '{"index":3,"hinglish":"Chup kar!"}]',
                encoding="utf-8",
            )
            bad_qa = assemble_and_audit_subtitles(
                srt_in,
                bad_json,
                tmp_path / "ep01_bad.srt",
                character_genders={"Mikasa": "female", "Eren": "male"},
            )
            self.assertFalse(bad_qa["all_qa_checks_passed"])
            self.assertEqual(len(bad_qa["roman_purity_failures"]), 1)
            self.assertEqual(len(bad_qa["gender_grammar_warnings"]), 1)

    def test_direct_en_to_hinglish_configs_backend_and_kaggle_dry_run(self) -> None:
        from hinglish.domain.models import CompressedContextPacket, GenderConditioning, GenderState, StyleConfig
        from hinglish.engine import DirectHinglishSeq2SeqBackend, format_direct_seq2seq_input
        from scripts.train_direct_hinglish_kaggle import dry_run_direct_training

        for cfg_path in (
            Path("configs/train_direct_hinglish_mt5_small.json"),
            Path("configs/train_direct_hinglish_flan_t5_small.json"),
        ):
            rep = dry_run_direct_training(cfg_path)
            self.assertEqual(rep["translation_paradigm"], "direct_en_to_roman_hinglish_end_to_end")
            self.assertTrue(rep["keep_original_pretrained_tokenizer"])
            self.assertTrue(rep["forbid_intermediate_hindi_step"])
            self.assertEqual(rep["splits"]["train_rows"], 7861)
            self.assertEqual(rep["splits"]["validation_rows"], 982)
            self.assertEqual(rep["splits"]["test_rows"], 982)
            self.assertFalse(rep["environment"]["can_train_here"])

        # Offline backend honestly reports unavailable when model_dir does not exist
        backend = DirectHinglishSeq2SeqBackend(Path("/nonexistent/ct2_int8_model"))
        self.assertFalse(backend.load())
        self.assertFalse(backend.status().available)

        prompt = format_direct_seq2seq_input(
            "I won't let him die.",
            CompressedContextPacket(
                active_node_id="ep1",
                scope_id="series1",
                hierarchy_summaries={"episode": "Rias protecting Issei"},
            ),
            GenderConditioning(
                speaker_gender=GenderState.FEMALE,
                addressee_gender=GenderState.MALE,
                neutral_preferred=False,
            ),
            StyleConfig(),
        )
        self.assertIn("translate en to hi-Latn:", prompt)
        self.assertIn("spk=female", prompt)
        self.assertIn("I won't let him die.", prompt)


if __name__ == "__main__":
    unittest.main()
