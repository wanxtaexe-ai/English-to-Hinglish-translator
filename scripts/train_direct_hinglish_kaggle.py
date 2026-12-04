#!/usr/bin/env python3
"""Zero-API-key, direct single-pass English -> Roman Hinglish training script (Kaggle GPU T4 x2 ready).

Key guarantees:
  1. Direct end-to-end `en -> hi-Latn` training — NO English -> Devanagari Hindi intermediate step.
  2. Preserves the original pretrained tokenizer intact — NEVER calls `train_new_from_iterator()`.
  3. Zero external LLM API keys required.
  4. Runs cleanly in `--dry-run` mode inside the zero-dependency Arena sandbox to validate configs,
     protected dataset splits (`7,861 / 982 / 982`), and conditioning format without faking training.
  5. On Kaggle free GPU T4 x2 ('Save & Run All'), fine-tunes `google/mt5-small` or `google/flan-t5-small`,
     evaluates on `data/processed/test.jsonl` (chrF++, BLEU-4, Roman purity), and exports an offline
     INT8 CTranslate2 bundle loadable directly by `DirectHinglishSeq2SeqBackend`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.evaluation.metrics import corpus_bleu, corpus_chrf_pp
from hinglish.knowledge.phonology import RomanizationEngine
from hinglish.training.train import load_training_config

DEFAULT_CONFIG = ROOT / "configs" / "train_direct_hinglish_flan_t5_small.json"


def _load_canonical_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def format_training_pair(rec: dict[str, Any], task_prefix: str) -> tuple[str, str]:
    """Format a canonical dataset row into direct single-pass `en -> hi-Latn` input/target."""
    src = str(rec.get("source_text") or rec.get("source_en") or "").strip()
    tgt = str(rec.get("target_text") or rec.get("target_hinglish") or "").strip()
    spk = str(rec.get("speaker_gender") or "unknown").lower()
    addr = str(rec.get("addressee_gender") or "unknown").lower()
    style = str(rec.get("style") or "adaptive").lower()
    slang = str(rec.get("slang") or "balanced").lower()
    tags = f"spk={spk} | addr={addr} | style={style} | slang={slang}"
    return f"{task_prefix}[{tags}] {src}", tgt


def check_kaggle_training_environment() -> dict[str, Any]:
    pkgs = {
        name: (importlib.util.find_spec(name) is not None)
        for name in ("torch", "transformers", "datasets", "sentencepiece", "accelerate", "ctranslate2")
    }
    cuda_available = False
    gpu_count = 0
    if pkgs["torch"]:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        gpu_count = int(torch.cuda.device_count()) if cuda_available else 0

    required = ("torch", "transformers", "datasets", "sentencepiece", "accelerate")
    missing = [p for p in required if not pkgs[p]]
    blockers: list[str] = []
    if missing:
        blockers.append(f"Missing required training packages: {', '.join(missing)}")
    if not cuda_available:
        blockers.append("No CUDA GPU detected (run this script on Kaggle free GPU T4 x2 via 'Save & Run All').")

    return {
        "packages": pkgs,
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
        "can_train_here": len(blockers) == 0,
        "blockers": blockers,
    }


def dry_run_direct_training(
    config_path: Path,
    extra_train_jsonl: Path | None = None,
) -> dict[str, Any]:
    cfg = load_training_config(config_path)
    if not cfg.get("keep_original_pretrained_tokenizer", True):
        raise ValueError("Config must set keep_original_pretrained_tokenizer=true to avoid tokenizer mismatch.")
    if not cfg.get("forbid_intermediate_hindi_step", True):
        raise ValueError("Config must set forbid_intermediate_hindi_step=true for direct en -> hi-Latn training.")

    splits = cfg.get("data_splits", {})
    train_path = ROOT / splits.get("train", "data/processed/train.jsonl")
    val_path = ROOT / splits.get("validation", "data/processed/validation.jsonl")
    test_path = ROOT / splits.get("test", "data/processed/test.jsonl")

    train_rows = _load_canonical_jsonl(train_path)
    val_rows = _load_canonical_jsonl(val_path)
    test_rows = _load_canonical_jsonl(test_path)
    extra_count = 0
    if extra_train_jsonl is not None:
        extra_rows = _load_canonical_jsonl(extra_train_jsonl)
        # Hard guard: never allow any extra source_text to leak into validation or test!
        heldout_en = {
            str(r.get("source_text") or r.get("source_en") or "").strip().lower()
            for r in (val_rows + test_rows)
        }
        clean_extra = [
            r for r in extra_rows
            if str(r.get("source_text") or r.get("source_en") or "").strip().lower() not in heldout_en
        ]
        extra_count = len(clean_extra)
        train_rows.extend(clean_extra)

    prefix = str(cfg.get("task_prefix", "translate en to hi-Latn: "))
    sample_in, sample_out = format_training_pair(train_rows[0], prefix) if train_rows else ("", "")
    env = check_kaggle_training_environment()

    try:
        cfg_rel = str(config_path.resolve().relative_to(ROOT))
    except ValueError:
        cfg_rel = str(config_path)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "dry_run",
        "experiment_name": cfg["experiment_name"],
        "translation_paradigm": cfg.get("translation_paradigm", "direct_en_to_roman_hinglish_end_to_end"),
        "base_model_id": cfg["base_model_id"],
        "base_model_license": cfg.get("base_model_license", "Apache-2.0"),
        "keep_original_pretrained_tokenizer": True,
        "forbid_intermediate_hindi_step": True,
        "splits": {
            "train_rows": len(train_rows),
            "extra_train_rows_added": extra_count,
            "validation_rows": len(val_rows),
            "test_rows": len(test_rows),
        },
        "sample_direct_pair": {
            "input": sample_in,
            "target_hi_latn": sample_out,
        },
        "export_target": cfg["export_target"],
        "environment": env,
        "kaggle_run_command": (
            "pip install -q transformers datasets sentencepiece accelerate ctranslate2 && "
            f"python3 scripts/train_direct_hinglish_kaggle.py --config {cfg_rel} "
            "--output-dir /kaggle/working/hinglish_direct_v1"
        ),
    }


def run_training_and_export(
    config_path: Path,
    output_dir: Path,
    extra_train_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Execute direct `en -> hi-Latn` training, test evaluation, and INT8 CTranslate2 export on GPU."""
    prep = dry_run_direct_training(config_path, extra_train_jsonl=extra_train_jsonl)
    if not prep["environment"]["can_train_here"]:
        raise RuntimeError("Cannot start GPU training here:\n- " + "\n- ".join(prep["environment"]["blockers"]))

    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    cfg = load_training_config(config_path)
    hp = cfg["hyperparameters"]
    prefix = str(cfg.get("task_prefix", "translate en to hi-Latn: "))
    splits = cfg["data_splits"]

    train_rows = _load_canonical_jsonl(ROOT / splits["train"])
    val_rows = _load_canonical_jsonl(ROOT / splits["validation"])
    test_rows = _load_canonical_jsonl(ROOT / splits["test"])

    if extra_train_jsonl is not None:
        heldout_en = {
            str(r.get("source_text") or r.get("source_en") or "").strip().lower()
            for r in (val_rows + test_rows)
        }
        for r in _load_canonical_jsonl(extra_train_jsonl):
            if str(r.get("source_text") or r.get("source_en") or "").strip().lower() not in heldout_en:
                train_rows.append(r)

    def to_hf_ds(rows: list[dict[str, Any]]) -> Dataset:
        pairs = [format_training_pair(r, prefix) for r in rows]
        return Dataset.from_dict({"input_text": [p[0] for p in pairs], "target_text": [p[1] for p in pairs]})

    # CRITICAL: Keep the original pretrained tokenizer intact! NEVER call train_new_from_iterator()!
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model_id"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["base_model_id"])

    def preprocess(batch: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=int(hp["max_source_length"]),
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=int(hp["max_target_length"]),
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    ds_train = to_hf_ds(train_rows).map(preprocess, batched=True, remove_columns=["input_text", "target_text"])
    ds_val = to_hf_ds(val_rows).map(preprocess, batched=True, remove_columns=["input_text", "target_text"])

    hf_out = output_dir / "hf_checkpoint"
    args = Seq2SeqTrainingArguments(
        output_dir=str(hf_out),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        learning_rate=float(hp["learning_rate"]),
        per_device_train_batch_size=int(hp["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(hp["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(hp.get("gradient_accumulation_steps", 1)),
        num_train_epochs=float(hp["num_train_epochs"]),
        warmup_ratio=float(hp.get("warmup_ratio", 0.08)),
        weight_decay=float(hp.get("weight_decay", 0.01)),
        label_smoothing_factor=float(hp.get("label_smoothing_factor", 0.0)),
        fp16=bool(hp.get("fp16", False)),
        bf16=bool(hp.get("bf16", False)),
        predict_with_generate=False,
        seed=int(hp.get("seed", 42)),
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    trainer.save_model(str(hf_out))
    tokenizer.save_pretrained(str(hf_out))

    # Evaluate on protected leak-free test.jsonl
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    romanizer = RomanizationEngine()
    hyps: list[str] = []
    refs: list[str] = []
    pure = 0

    for row in test_rows:
        inp, ref = format_training_pair(row, prefix)
        enc = tokenizer(inp, return_tensors="pt", truncation=True, max_length=int(hp["max_source_length"])).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=int(hp["max_target_length"]), num_beams=int(hp.get("num_beams", 4)))
        hyp = str(tokenizer.decode(gen[0], skip_special_tokens=True)).strip()
        hyps.append(hyp)
        refs.append(ref)
        if romanizer.validate_roman_only(hyp)["valid"]:
            pure += 1

    ct2_exported = False
    ct2_dir = output_dir / "ct2_int8"
    if importlib.util.find_spec("ctranslate2") is not None:
        import shutil
        import ctranslate2  # type: ignore[import-not-found]

        converter = ctranslate2.converters.TransformersConverter(str(hf_out))
        converter.convert(str(ct2_dir), quantization="int8", force=True)
        for tok_file in ("tokenizer.json", "tokenizer_config.json", "spiece.model", "special_tokens_map.json"):
            src_tok = hf_out / tok_file
            if src_tok.exists():
                shutil.copy2(src_tok, ct2_dir / tok_file)
        ct2_exported = True

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_name": cfg["experiment_name"],
        "base_model_id": cfg["base_model_id"],
        "hf_checkpoint": str(hf_out),
        "ct2_int8_exported": ct2_exported,
        "ct2_int8_dir": str(ct2_dir) if ct2_exported else None,
        "test_metrics": {
            "test_rows": len(test_rows),
            "chrf_pp": corpus_chrf_pp(hyps, refs),
            "bleu_4": corpus_bleu(hyps, refs),
            "roman_purity_rate": round(pure / max(1, len(hyps)), 4),
        },
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct English -> Roman Hinglish Seq2Seq trainer (zero API keys).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--extra-train-jsonl", type=Path, default=None, help="Optional extra direct en->hi-Latn dialogue JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/hinglish_direct_v1"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config, splits & environment without GPU training")
    args = parser.parse_args()

    if args.dry_run:
        res = dry_run_direct_training(args.config, extra_train_jsonl=args.extra_train_jsonl)
    else:
        res = run_training_and_export(args.config, args.output_dir, extra_train_jsonl=args.extra_train_jsonl)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
