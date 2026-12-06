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

    def test_direct_teacher_distillation_pipeline_and_colab_notebook(self) -> None:
        import json
        from hinglish.data.schema import iter_canonical_jsonl
        from scripts.distill_hinglish_dataset import build_arg_parser, cmd_audit, cmd_generate, cmd_prepare_sources

        # Grab one real held-out test source line to confirm strict zero-leakage blocking
        first_test_rec = next(iter_canonical_jsonl(Path("data/processed/test.jsonl")))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srt_dir = tmp_path / "srts"
            srt_dir.mkdir()
            (srt_dir / "sample_ep.srt").write_text(
                "1\n00:00:01,000 --> 00:00:03,000\n[Music]\n\n"
                "2\n00:00:03,500 --> 00:00:05,500\nOkay buddy, let's head home right now.\n\n"
                "3\n00:00:06,000 --> 00:00:08,000\nSynced by OpenSubtitles.org\n\n"
                f"4\n00:00:08,500 --> 00:00:10,500\n{first_test_rec.source_text}\n",
                encoding="utf-8",
            )
            txt_in = tmp_path / "extra.txt"
            txt_in.write_text(
                "Okay buddy, let's head home right now.\n"
                "This line triggers bad_devanagari filter check.\n"
                "This line triggers bad_refusal filter check.\n"
                "This line triggers bad_literal filter check.\n"
                "Wait a second, don't run away like that!\n",
                encoding="utf-8",
            )

            pool_path = tmp_path / "source_pool.jsonl"
            parser = build_arg_parser()
            prep_args = parser.parse_args(
                [
                    "prepare-sources",
                    "--input-srt-dir",
                    str(srt_dir),
                    "--input-txt",
                    str(txt_in),
                    "--output",
                    str(pool_path),
                ]
            )
            prep_summary = cmd_prepare_sources(prep_args)
            self.assertEqual(prep_summary["kept_source_lines"], 5)
            self.assertGreaterEqual(prep_summary["skipped_breakdown"].get("heldout_leakage_blocked", 0), 1)
            self.assertGreaterEqual(prep_summary["skipped_breakdown"].get("sfx_only", 0), 1)
            self.assertGreaterEqual(prep_summary["skipped_breakdown"].get("subtitle_credit_or_noise", 0), 1)
            self.assertGreaterEqual(prep_summary["skipped_breakdown"].get("duplicate_source", 0), 1)

            # Verify --smart-curate auto-filtering (OCR glitches, opener cap, sarcasm/complexity scoring)
            curate_txt = tmp_path / "curate_raw.txt"
            curate_txt.write_text(
                "l'm going to fix this OCR glitch right now.\n"
                "THIS IS A SCREAMING ALL CAPS BANNER TITLE CARD\n"
                "I don't know why you keep saying that.\n"
                "I don't know where they hid the secret weapon.\n"
                "Oh great, another brilliant plan that will probably blow up in our faces unless we figure out an escape!\n"
                "Drop the weapon right now or I'll shoot!\n"
                "I am really sorry I hurt your feelings yesterday.\n",
                encoding="utf-8",
            )
            curate_out = tmp_path / "curated_pool.jsonl"
            curate_args = parser.parse_args(
                [
                    "prepare-sources",
                    "--input-txt",
                    str(curate_txt),
                    "--smart-curate",
                    "--max-opener-freq",
                    "1",
                    "--max-total",
                    "10",
                    "--output",
                    str(curate_out),
                ]
            )
            curate_summary = cmd_prepare_sources(curate_args)
            self.assertTrue(curate_summary["smart_curate"])
            self.assertEqual(curate_summary["skipped_breakdown"].get("ocr_glitch", 0), 1)
            self.assertEqual(curate_summary["skipped_breakdown"].get("all_caps_banner", 0), 1)
            self.assertEqual(curate_summary["curation_stats"]["opener_capped"], 1)
            self.assertIn("sarcasm_banter", curate_summary["curation_stats"]["genre_counts"])
            self.assertIn("complex", curate_summary["curation_stats"]["complexity_counts"])

            distill_dir = tmp_path / "distill_out"
            gen_args = parser.parse_args(
                [
                    "generate",
                    "--source-pool",
                    str(pool_path),
                    "--output-dir",
                    str(distill_dir),
                    "--dry-run",
                    "--resume",
                    "--quiet",
                ]
            )
            gen_summary = cmd_generate(gen_args)
            self.assertTrue(gen_summary["direct_en_to_hi_latn"])
            self.assertTrue(gen_summary["forbid_intermediate_hindi_step"])
            self.assertEqual(gen_summary["prompt_version"], "qwen_direct_hinglish_v3_adaptive")
            self.assertEqual(gen_summary["few_shot_example_pairs"], 12)
            self.assertEqual(gen_summary["accepted_this_run"], 2)
            self.assertEqual(gen_summary["rejected_this_run"], 3)
            self.assertIn("non_roman_script_leak", gen_summary["rejection_breakdown"])
            self.assertIn("llm_refusal", gen_summary["rejection_breakdown"])

            # Verify prepare-hf-pool re-hydrates a curated pool from JSONL (the HF path uses the
            # same code after download) while re-running the full quality + leakage gate.
            from scripts.distill_hinglish_dataset import cmd_prepare_hf_pool

            snap_pool = tmp_path / "snap_pool.jsonl"
            snap_pool.write_text(
                "\n".join(
                    json.dumps(r, ensure_ascii=False)
                    for r in [
                        {"id": "s1", "source_text": "What the hell do you think you're doing?", "mode": "mature",
                         "source_origin": "hf:profanity_bench", "context_before": ["Hey, stop!"]},
                        {"id": "s2", "source_text": "[Music]", "mode": "standard", "source_origin": "kaggle:anime"},
                        {"id": "s3", "source_text": "Subtitles by Addic7ed", "source_origin": "kaggle:anime"},
                        {"id": "s4", "source_text": first_test_rec.source_text, "source_origin": "kaggle:anime"},
                        {"id": "s5", "source_text": "What the hell do you think you're doing?", "source_origin": "hf:dup"},
                        {"id": "s6", "text": "We have to finish this raid before sunrise, otherwise the whole guild dies.",
                         "mode": "nsfw", "source_origin": "hg:personal"},
                        {"id": "s7", "source_text": "Get down!", "source_origin": "kaggle:anime"},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rehydrated_out = tmp_path / "rehydrated_pool.jsonl"
            rehydrate_args = parser.parse_args(
                [
                    "prepare-hf-pool",
                    "--input-jsonl",
                    str(snap_pool),
                    "--output",
                    str(rehydrated_out),
                    "--seed",
                    "42",
                ]
            )
            rehydrate_summary = cmd_prepare_hf_pool(rehydrate_args)
            self.assertEqual(rehydrate_summary["rows_read"], 7)
            self.assertEqual(rehydrate_summary["kept_source_lines"], 3)
            self.assertGreaterEqual(rehydrate_summary["skipped_breakdown"].get("heldout_leakage_blocked", 0), 1)
            self.assertGreaterEqual(rehydrate_summary["skipped_breakdown"].get("duplicate_source", 0), 1)
            self.assertGreaterEqual(rehydrate_summary["skipped_breakdown"].get("sfx_only", 0), 1)
            self.assertGreaterEqual(rehydrate_summary["skipped_breakdown"].get("subtitle_credit_or_noise", 0), 1)
            self.assertEqual(rehydrate_summary["mode_breakdown"], {"mature": 1, "nsfw": 1, "standard": 1})
            rehydrated_rows = [
                json.loads(ln) for ln in rehydrated_out.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            for row in rehydrated_rows:
                for field in ("id", "source_text", "source_origin", "context_type", "license", "mode", "complexity", "genre"):
                    self.assertIn(field, row)
            self.assertEqual(
                [len(r["source_text"]) > 0 for r in rehydrated_rows], [True, True, True]
            )

            # Re-running with --resume must skip all 5 already-processed items
            resume_summary = cmd_generate(gen_args)
            self.assertEqual(resume_summary["resumed_previously_done"], 5)
            self.assertEqual(resume_summary["processed_this_run"], 0)

            # Audit must confirm 100% Roman purity, 0 leakage, and honest synthetic provenance
            audit_args = parser.parse_args(
                ["audit", "--input-jsonl", str(distill_dir / "distilled_train.jsonl")]
            )
            audit_summary = cmd_audit(audit_args)
            self.assertTrue(audit_summary["ready_for_direct_student_training"])
            self.assertEqual(audit_summary["total_records"], 2)
            self.assertEqual(audit_summary["heldout_leakage_count"], 0)
            self.assertEqual(audit_summary["non_roman_count"], 0)
            self.assertEqual(audit_summary["mislabeled_non_synthetic_count"], 0)

        # Verify Colab/Kaggle notebook JSON structure & script references
        nb = json.loads(Path("notebooks/colab_distill_and_train_direct_hinglish.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("scripts/distill_hinglish_dataset.py", all_src)
        self.assertIn("scripts/train_nllb_direct_hinglish.py", all_src)
        self.assertIn("opus_opensubtitles", all_src)
        self.assertIn("HF_TOKEN", all_src)
        self.assertIn("nicklas373/Huihui-Qwen3.5-9B-abliterated-AWQ", all_src)

        # Verify Qwen3.5 <think>...</think> reasoning block stripping
        from scripts.distill_hinglish_dataset import postprocess_teacher_output
        self.assertEqual(
            postprocess_teacher_output("<think>\nThinking about tone...\n</think>\nAbey ruk ja yaar!"),
            "Abey ruk ja yaar!",
        )
        self.assertEqual(postprocess_teacher_output("<think>unfinished reasoning"), "")

    def test_nllb_direct_training_dry_run_and_offline_manifest_detection(self) -> None:
        import json
        from hinglish.data.schema import iter_canonical_jsonl
        from hinglish.engine import DirectHinglishSeq2SeqBackend
        from scripts.train_nllb_direct_hinglish import dry_run_nllb_training

        first_test_rec = next(iter_canonical_jsonl(Path("data/processed/test.jsonl")))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            extra = tmp_path / "extra_distilled.jsonl"
            extra.write_text(
                json.dumps({"source_text": first_test_rec.source_text, "target_text": "leaked line"}) + "\n"
                + json.dumps({"source_text": "Don't mess with me!", "target_text": "Mere saath panga mat lo!"}) + "\n"
                + json.dumps({"source_text": "Bad script line", "target_text": "खराब हिंदी"}) + "\n",
                encoding="utf-8",
            )
            rep = dry_run_nllb_training(
                Path("configs/train_direct_hinglish_nllb_600m.json"),
                extra_train_paths=[extra],
            )
            self.assertEqual(rep["architecture_family"], "nllb")
            self.assertTrue(rep["forbid_intermediate_hindi_step"])
            self.assertTrue(rep["keep_original_pretrained_tokenizer"])
            self.assertEqual(rep["source_lang_code"], "eng_Latn")
            self.assertEqual(rep["decoder_trigger_lang_code"], "hin_Deva")
            # 7,861 base rows + 1 clean extra row (leaked test row & Devanagari row both excluded!)
            self.assertEqual(rep["splits"]["train_rows"], 7862)
            self.assertEqual(rep["splits"]["validation_rows"], 982)
            self.assertEqual(rep["splits"]["test_rows"], 982)
            self.assertFalse(rep["environment"]["can_train_here"])

            # Verify NLLB manifest detection & 2-mode context-aware formatting in DirectHinglishSeq2SeqBackend
            from hinglish.domain.models import CompressedContextPacket
            fake_dir = tmp_path / "nllb_ct2"
            fake_dir.mkdir()
            (fake_dir / "direct_model_manifest.json").write_text(
                json.dumps(
                    {
                        "architecture_family": "nllb",
                        "context_mode": "ctx_mode_src_v1",
                        "source_lang_code": "eng_Latn",
                        "decoder_trigger_lang_code": "hin_Deva",
                    }
                ),
                encoding="utf-8",
            )
            backend = DirectHinglishSeq2SeqBackend(fake_dir)
            backend._load_manifest()
            self.assertEqual(backend._architecture_family, "nllb")
            self.assertEqual(backend._context_mode, "ctx_mode_src_v1")
            self.assertEqual(backend._source_lang_code, "eng_Latn")
            self.assertEqual(backend._decoder_trigger_lang_code, "hin_Deva")
            ctx_pkt = CompressedContextPacket(
                active_node_id="ep1",
                scope_id="s1",
                immediate_turns=[{"source_text": "Stop cracking these awful jokes!"}],
            )
            self.assertEqual(
                backend._format_nllb_input("You're killing me!", ctx_pkt),
                "[mode=standard] [ctx] Stop cracking these awful jokes! || [src] You're killing me!",
            )
            self.assertEqual(
                backend._format_nllb_input("You're killing me!", ctx_pkt, mode_override="mature"),
                "[mode=mature] [ctx] Stop cracking these awful jokes! || [src] You're killing me!",
            )

    def test_ass_anime_parser_csv_webtoon_normalizer_and_custom_mode_jsonl(self) -> None:
        import json
        from scripts.distill_hinglish_dataset import (
            build_arg_parser,
            cmd_prepare_sources,
            extract_dialogue_turns_from_row,
            iter_ass_dialogue_lines,
            normalize_comic_allcaps,
            parse_hf_dataset_spec,
            split_anime_quote_sentences,
        )

        # Verify generic URL / :limit / @mode spec parser & multi-turn schema extractor
        self.assertEqual(
            parse_hf_dataset_spec("https://huggingface.co/datasets/owner/my-dialogue:25000@mature"),
            ("owner/my-dialogue", 25000, "mature"),
        )
        self.assertEqual(
            parse_hf_dataset_spec("daily_dialog:40000"),
            ("daily_dialog", 40000, "standard"),
        )
        turns = extract_dialogue_turns_from_row(
            {
                "conversations": [
                    {"from": "system", "value": "Ignore system message."},
                    {"from": "human", "value": "Hey, are you ready for the match?"},
                    {"from": "gpt", "value": "Born ready, let's win this!"},
                ]
            }
        )
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[1][0], "Born ready, let's win this!")
        self.assertEqual(turns[1][1], ["Hey, are you ready for the match?"])

        ass_sample = (
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:03.00,OP_Karaoke,,0,0,0,,La la la opening song!\n"
            "Dialogue: 0,0:00:04.00,0:00:06.00,Signs,,0,0,0,,{\\pos(100,200)}TOKYO ACADEMY\n"
            "Dialogue: 0,0:00:07.00,0:00:09.00,Default,Eren,0,0,0,,{\\an8}Don't give up\\Njust yet!\n"
        )
        self.assertEqual(list(iter_ass_dialogue_lines(ass_sample)), ["Don't give up just yet!"])
        self.assertEqual(
            normalize_comic_allcaps("I CAN'T BELIEVE YOU ACTUALLY DID THAT!"),
            "I can't believe you actually did that!",
        )
        self.assertEqual(
            split_anime_quote_sentences('Vash the Stampede : "Love and peace always win in the end."'),
            ["Love and peace always win in the end."],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ass_dir = tmp_path / "anime_subs"
            ass_dir.mkdir()
            (ass_dir / "ep01.ass").write_text(ass_sample, encoding="utf-8")

            webtoon_csv = tmp_path / "webtoons_sample.csv"
            webtoon_csv.write_text(
                'text\n"ARE YOU SERIOUSLY RUNNING AWAY RIGHT NOW?"\n',
                encoding="utf-8",
            )
            custom_jsonl = tmp_path / "custom_mode.jsonl"
            custom_jsonl.write_text(
                json.dumps(
                    {
                        "source_text": "What the hell do you think you're doing?",
                        "context_before": ["Back off right now!"],
                        "mode": "mature",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_pool = tmp_path / "pool.jsonl"
            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "prepare-sources",
                    "--input-srt-dir",
                    str(ass_dir),
                    "--input-csv",
                    str(webtoon_csv),
                    "--input-jsonl",
                    str(custom_jsonl),
                    "--output",
                    str(out_pool),
                ]
            )
            summary = cmd_prepare_sources(args)
            self.assertEqual(summary["kept_source_lines"], 3)
            rows = [json.loads(ln) for ln in out_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
            modes = {r["source_text"]: r["mode"] for r in rows}
            self.assertEqual(modes["Don't give up just yet!"], "standard")
            self.assertEqual(modes["Are you seriously running away right now?"], "standard")
            self.assertEqual(modes["What the hell do you think you're doing?"], "mature")

            # Verify merge-pools deduplicates across built-in + personal pools cleanly
            from scripts.distill_hinglish_dataset import cmd_merge_pools
            pool_b = tmp_path / "pool_b.jsonl"
            pool_b.write_text(
                json.dumps({"id": "b1", "source_text": "Don't give up just yet!", "mode": "standard"}) + "\n"
                + json.dumps({"id": "b2", "source_text": "We have to finish this raid before sunrise!", "mode": "standard"}) + "\n",
                encoding="utf-8",
            )
            merged_out = tmp_path / "merged.jsonl"
            m_args = parser.parse_args(
                ["merge-pools", "--pool", str(out_pool), "--pool", str(pool_b), "--output", str(merged_out), "--seed", "42"]
            )
            m_summary = cmd_merge_pools(m_args)
            self.assertEqual(m_summary["total_merged_lines"], 4)
            self.assertEqual(m_summary["cross_pool_duplicates_dropped"], 1)
            self.assertEqual(m_summary["mode_breakdown"]["standard"], 3)
            self.assertEqual(m_summary["mode_breakdown"]["mature"], 1)


if __name__ == "__main__":
    unittest.main()
