#!/usr/bin/env python3
"""Direct English -> Roman Hinglish (en -> hi-Latn) NLLB-200-600M Fine-Tuning & INT8 Export.

Trains `facebook/nllb-200-distilled-600M` in ONE direct pass (`eng_Latn` -> Roman Hinglish)
with ZERO Devanagari intermediate step and ZERO external API keys.

Supports:
- Protected repo splits (`data/processed/{train,validation,test}.jsonl`) — NEVER modified.
- Scaling up to 300k+ lines via `--extra-train-jsonl` (local/Drive) and/or
  `--hf-dataset-repo <user/private-dataset>` (Hugging Face Hub), with automatic
  zero-leakage filtering against `validation.jsonl` and `test.jsonl`.
- T4-safe FP16 + gradient checkpointing (`15-16 GB` VRAM).
- Full `test.jsonl` evaluation (`chrF++`, `BLEU-4`, Roman `script_purity_rate`).
- Automatic offline INT8 CTranslate2 export (`ct2_int8/`, ~620 MB) + manifest for
  `DirectHinglishSeq2SeqBackend`.
- Optional push of trained model + `ct2_int8/` directly to Hugging Face Hub
  (`--hf-push-model-repo <user/hinglish-nllb-600m-direct>`).

Dry-run locally (no GPU or ML libraries needed):
    python3 scripts/train_nllb_direct_hinglish.py --config configs/train_direct_hinglish_nllb_600m.json --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.deduplicate import canonical_key_text
from hinglish.data.schema import iter_canonical_jsonl
from hinglish.evaluation.metrics import corpus_bleu, corpus_chrf_pp, script_purity_rate

DEFAULT_CONFIG = ROOT / "configs" / "train_direct_hinglish_nllb_600m.json"


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("translation_paradigm") != "direct_en_to_roman_hinglish_end_to_end":
        raise ValueError("Config must set translation_paradigm='direct_en_to_roman_hinglish_end_to_end'.")
    if not cfg.get("forbid_intermediate_hindi_step", False):
        raise ValueError("Config must forbid intermediate Devanagari Hindi translation.")
    if not cfg.get("keep_original_pretrained_tokenizer", False):
        raise ValueError("Config must keep original pretrained NLLB tokenizer intact.")
    if cfg.get("architecture_family") != "nllb":
        raise ValueError("This script requires architecture_family='nllb'.")
    return cfg


def probe_runtime() -> dict[str, Any]:
    packages = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("torch", "transformers", "datasets", "sentencepiece", "accelerate", "ctranslate2", "huggingface_hub")
    }
    cuda_available = False
    gpu_names: list[str] = []
    if packages["torch"]:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "packages": packages,
        "cuda_available": cuda_available,
        "gpu_names": gpu_names,
        "can_train_here": bool(
            cuda_available
            and packages["torch"]
            and packages["transformers"]
            and packages["datasets"]
            and packages["sentencepiece"]
        ),
    }


def _extract_mode_tag(raw_or_tags: Any, default: str = "standard") -> str:
    if isinstance(raw_or_tags, str) and raw_or_tags.strip():
        return raw_or_tags.strip().lower()
    if isinstance(raw_or_tags, (list, tuple)):
        for tag in raw_or_tags:
            s = str(tag or "").strip().lower()
            if s.startswith("mode:") and len(s) > 5:
                return s.split(":", 1)[1].strip()
    return default


def format_nllb_context_input(
    source_text: str,
    context_before: list[str] | None = None,
    *,
    mode: str = "standard",
    drop_context: bool = False,
) -> str:
    """Format NLLB direct input with adaptive mode tag + optional scene/sarcasm context."""
    src = source_text.strip()
    mode_tag = (mode or "standard").strip().lower()
    ctx = [c.strip() for c in (context_before or []) if c and c.strip()][-2:]
    if ctx and not drop_context:
        ctx_str = " | ".join(ctx)[-220:]
        return f"[mode={mode_tag}] [ctx] {ctx_str} || [src] {src}"
    return f"[mode={mode_tag}] [src] {src}"


def load_direct_nllb_pairs(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    *,
    extra_train_paths: list[Path] | None = None,
    hf_dataset_repo: str | None = None,
    hf_dataset_file: str = "distilled_train.jsonl",
    context_dropout_mod: int = 10,
    context_dropout_threshold: int = 3,
) -> dict[str, list[dict[str, str]]]:
    """Load protected splits + optional extra JSONL/HF distilled pairs with zero leakage.

    Uses `[ctx] <prev 1-2 lines> || [src] <current line>` on ~70% of context-bearing rows
    and `[src] <current line>` on standalone rows + 30% context-dropout rows so one NLLB-600M
    model excels at BOTH context-aware movie/anime subtitles AND single standalone lines.
    """
    val_rows = [
        {
            "source_text": format_nllb_context_input(r.source_text, r.provenance.context_before),
            "target_text": r.target_text.strip(),
            "raw_source_text": r.source_text.strip(),
        }
        for r in iter_canonical_jsonl(val_path)
    ]
    test_rows = [
        {
            "source_text": format_nllb_context_input(r.source_text, r.provenance.context_before),
            "target_text": r.target_text.strip(),
            "raw_source_text": r.source_text.strip(),
        }
        for r in iter_canonical_jsonl(test_path)
    ]
    heldout_keys = {
        canonical_key_text(r["raw_source_text"])
        for r in (*val_rows, *test_rows)
        if r["raw_source_text"]
    }

    train_rows: list[dict[str, str]] = []
    seen_train_pairs: set[tuple[str, str]] = set()
    context_used_count = 0

    def _add_pair(
        src: str,
        tgt: str,
        context_before: list[str] | None = None,
        mode: str = "standard",
    ) -> bool:
        nonlocal context_used_count
        s = src.strip()
        t = tgt.strip()
        if not s or not t:
            return False
        skey = canonical_key_text(s)
        if skey in heldout_keys:
            return False
        pkey = (skey, canonical_key_text(t))
        if pkey in seen_train_pairs:
            return False
        seen_train_pairs.add(pkey)
        # Deterministic 30% context dropout so standalone sentences stay sharp too
        drop_ctx = (len(train_rows) % max(1, context_dropout_mod)) < context_dropout_threshold
        formatted_src = format_nllb_context_input(s, context_before, mode=mode, drop_context=drop_ctx)
        if " [ctx] " in formatted_src:
            context_used_count += 1
        train_rows.append({"source_text": formatted_src, "target_text": t})
        return True

    for r in iter_canonical_jsonl(train_path):
        mode_tag = _extract_mode_tag(r.provenance.category_tags, default="standard")
        _add_pair(r.source_text, r.target_text, r.provenance.context_before, mode=mode_tag)

    extra_paths = list(extra_train_paths or [])
    if hf_dataset_repo:
        from huggingface_hub import hf_hub_download  # type: ignore

        downloaded = Path(
            hf_hub_download(
                repo_id=hf_dataset_repo,
                filename=hf_dataset_file,
                repo_type="dataset",
                token=os.environ.get("HF_TOKEN") or True,
            )
        )
        extra_paths.append(downloaded)

    for extra_path in extra_paths:
        if not extra_path.exists():
            continue
        with extra_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                src = str(raw.get("source_text") or "")
                tgt = str(raw.get("target_text") or "")
                if script_purity_rate([tgt]) < 1.0:
                    continue
                prov = raw.get("provenance") or {}
                ctx_before = prov.get("context_before") or raw.get("context_before") or []
                mode_tag = _extract_mode_tag(raw.get("mode") or prov.get("category_tags"), default="standard")
                _add_pair(src, tgt, list(ctx_before), mode=mode_tag)

    return {
        "train": train_rows,
        "validation": val_rows,
        "test": test_rows,
        "context_conditioned_train_rows": context_used_count,
    }


def dry_run_nllb_training(
    config_path: Path,
    extra_train_paths: list[Path] | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    splits = load_direct_nllb_pairs(
        ROOT / data_cfg["train_path"],
        ROOT / data_cfg["validation_path"],
        ROOT / data_cfg["test_path"],
        extra_train_paths=extra_train_paths,
    )
    env = probe_runtime()
    sample = splits["train"][0] if splits["train"] else {"source_text": "", "target_text": ""}
    rel_cfg = str(config_path.resolve().relative_to(ROOT)) if config_path.resolve().is_relative_to(ROOT) else str(config_path)
    return {
        "mode": "dry_run",
        "config_path": rel_cfg,
        "experiment_name": cfg["experiment_name"],
        "architecture_family": cfg["architecture_family"],
        "translation_paradigm": cfg["translation_paradigm"],
        "forbid_intermediate_hindi_step": cfg["forbid_intermediate_hindi_step"],
        "keep_original_pretrained_tokenizer": cfg["keep_original_pretrained_tokenizer"],
        "base_model_id": cfg["base_model_id"],
        "base_model_license": cfg["base_model_license"],
        "source_lang_code": cfg["source_lang_code"],
        "decoder_trigger_lang_code": cfg["decoder_trigger_lang_code"],
        "splits": {
            "train_rows": len(splits["train"]),
            "context_conditioned_train_rows": splits["context_conditioned_train_rows"],
            "validation_rows": len(splits["validation"]),
            "test_rows": len(splits["test"]),
        },
        "context_mode": "ctx_mode_src_v1",
        "sample_direct_pair": sample,
        "environment": env,
    }


def train_nllb_direct(
    config_path: Path,
    output_dir: Path,
    *,
    extra_train_paths: list[Path] | None = None,
    hf_dataset_repo: str | None = None,
    hf_dataset_file: str = "distilled_train.jsonl",
    hf_push_model_repo: str | None = None,
    hf_private: bool = True,
    max_steps: int = -1,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    env = probe_runtime()
    if not env["can_train_here"]:
        raise RuntimeError(
            "GPU + ML libraries (torch, transformers, datasets, sentencepiece) are required to train NLLB-600M. "
            "Run on Google Colab (T4 GPU) or Kaggle Notebooks (GPU T4 x2), or pass --dry-run locally."
        )

    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]
    src_lang = str(cfg["source_lang_code"])
    dec_trigger = str(cfg["decoder_trigger_lang_code"])
    base_model_id = str(cfg["base_model_id"])

    splits = load_direct_nllb_pairs(
        ROOT / data_cfg["train_path"],
        ROOT / data_cfg["validation_path"],
        ROOT / data_cfg["test_path"],
        extra_train_paths=extra_train_paths,
        hf_dataset_repo=hf_dataset_repo,
        hf_dataset_file=hf_dataset_file,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, src_lang=src_lang, tgt_lang=dec_trigger)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_id)
    if tr_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    forced_bos_id = tokenizer.convert_tokens_to_ids(dec_trigger)
    model.config.forced_bos_token_id = forced_bos_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_bos_token_id = forced_bos_id

    max_src = int(tr_cfg["max_source_length"])
    max_tgt = int(tr_cfg["max_target_length"])

    def preprocess(batch: dict[str, list[str]]) -> dict[str, Any]:
        tokenizer.src_lang = src_lang
        model_inputs = tokenizer(batch["source_text"], max_length=max_src, truncation=True)
        labels = tokenizer(text_target=batch["target_text"], max_length=max_tgt, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = Dataset.from_list(splits["train"]).map(preprocess, batched=True, remove_columns=["source_text", "target_text"])
    val_ds = Dataset.from_list(
        [{"source_text": r["source_text"], "target_text": r["target_text"]} for r in splits["validation"]]
    ).map(preprocess, batched=True, remove_columns=["source_text", "target_text"])

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "hf_checkpoint"
    ct2_dir = output_dir / "ct2_int8"

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "runs"),
        num_train_epochs=float(tr_cfg["num_train_epochs"]),
        max_steps=max_steps,
        per_device_train_batch_size=int(tr_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(tr_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(tr_cfg["gradient_accumulation_steps"]),
        learning_rate=float(tr_cfg["learning_rate"]),
        warmup_ratio=float(tr_cfg["warmup_ratio"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        lr_scheduler_type=str(tr_cfg.get("lr_scheduler_type", "cosine")),
        fp16=bool(tr_cfg.get("fp16", True)),
        bf16=bool(tr_cfg.get("bf16", False)),
        gradient_checkpointing=bool(tr_cfg.get("gradient_checkpointing", True)),
        eval_strategy="steps",
        eval_steps=int(tr_cfg.get("eval_steps", 1000)),
        save_strategy="steps",
        save_steps=int(tr_cfg.get("save_steps", 1000)),
        save_total_limit=int(tr_cfg.get("save_total_limit", 2)),
        load_best_model_at_end=True,
        predict_with_generate=False,
        logging_steps=100,
        seed=int(tr_cfg.get("seed", 42)),
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    )

    trainer.train()
    model.config.use_cache = True
    trainer.save_model(str(hf_dir))
    tokenizer.save_pretrained(str(hf_dir))

    # Evaluate on held-out protected test.jsonl
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    hyps: list[str] = []
    refs = [row["target_text"] for row in splits["test"]]
    test_sources = [row["source_text"] for row in splits["test"]]
    batch_sz = int(tr_cfg["per_device_eval_batch_size"])
    for idx in range(0, len(test_sources), batch_sz):
        batch_src = test_sources[idx : idx + batch_sz]
        tokenizer.src_lang = src_lang
        enc = tokenizer(batch_src, return_tensors="pt", padding=True, truncation=True, max_length=max_src).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=int(tr_cfg.get("generation_max_length", 192)),
                num_beams=int(tr_cfg.get("generation_num_beams", 4)),
            )
        hyps.extend(tokenizer.batch_decode(out, skip_special_tokens=True))

    test_metrics = {
        "test_rows": len(refs),
        "bleu_4": round(corpus_bleu(hyps, refs), 4),
        "chrf_pp": round(corpus_chrf_pp(hyps, refs), 4),
        "roman_script_purity": round(script_purity_rate(hyps), 4),
    }

    manifest = {
        "architecture_family": "nllb",
        "context_mode": "ctx_mode_src_v1",
        "supported_modes": ["standard", "mature", "nsfw"],
        "translation_paradigm": "direct_en_to_roman_hinglish_end_to_end",
        "forbid_intermediate_hindi_step": True,
        "base_model_id": base_model_id,
        "source_lang_code": src_lang,
        "decoder_trigger_lang_code": dec_trigger,
        "train_rows_used": len(splits["train"]),
        "test_metrics": test_metrics,
    }
    (hf_dir / "direct_model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Export offline INT8 CTranslate2 bundle (~620 MB)
    ct2_exported = False
    if cfg.get("offline_export", {}).get("export_ctranslate2_int8", True):
        quant = str(cfg["offline_export"].get("quantization", "int8"))
        cmd = [
            "ct2-transformers-converter",
            "--model",
            str(hf_dir),
            "--output_dir",
            str(ct2_dir),
            "--quantization",
            quant,
            "--copy_files",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "direct_model_manifest.json",
            "--force",
        ]
        res = subprocess.run(cmd, check=False)
        ct2_exported = res.returncode == 0 and (ct2_dir / "model.bin").exists()

    # Optional upload to Hugging Face Hub (supports 50GB+ files, unlike GitHub's 100MB limit)
    hf_pushed_url: str | None = None
    if hf_push_model_repo:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=os.environ.get("HF_TOKEN") or True)
        api.create_repo(repo_id=hf_push_model_repo, repo_type="model", private=hf_private, exist_ok=True)
        api.upload_folder(
            folder_path=str(hf_dir),
            repo_id=hf_push_model_repo,
            repo_type="model",
            path_in_repo="hf_checkpoint",
        )
        if ct2_exported:
            api.upload_folder(
                folder_path=str(ct2_dir),
                repo_id=hf_push_model_repo,
                repo_type="model",
                path_in_repo="ct2_int8",
            )
        hf_pushed_url = f"https://huggingface.co/{hf_push_model_repo}"

    report = {
        "mode": "train_completed",
        "experiment_name": cfg["experiment_name"],
        "base_model_id": base_model_id,
        "train_rows_used": len(splits["train"]),
        "test_metrics": test_metrics,
        "hf_checkpoint_dir": str(hf_dir),
        "ct2_int8_exported": ct2_exported,
        "ct2_int8_dir": str(ct2_dir) if ct2_exported else None,
        "hf_pushed_url": hf_pushed_url,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Direct en -> hi-Latn NLLB-600M fine-tuning & INT8 CTranslate2 export.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default="./hinglish_nllb_600m_direct")
    parser.add_argument("--extra-train-jsonl", action="append", default=[], help="Extra distilled direct en->hi-Latn JSONL file(s).")
    parser.add_argument("--hf-dataset-repo", default=None, help="Optional HF Dataset repo (e.g. username/hinglish-300k-direct) to pull distilled_train.jsonl.")
    parser.add_argument("--hf-dataset-file", default="distilled_train.jsonl")
    parser.add_argument("--hf-push-model-repo", default=None, help="Optional HF Model repo (e.g. username/hinglish-nllb-600m-direct) to upload checkpoint + ct2_int8.")
    parser.add_argument("--public-hf-model", action="store_true", help="Make pushed HF model repo public (default: private).")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    extra_paths = [Path(p) for p in args.extra_train_jsonl]
    if args.dry_run:
        res = dry_run_nllb_training(cfg_path, extra_train_paths=extra_paths)
    else:
        res = train_nllb_direct(
            cfg_path,
            Path(args.output_dir),
            extra_train_paths=extra_paths,
            hf_dataset_repo=args.hf_dataset_repo,
            hf_dataset_file=args.hf_dataset_file,
            hf_push_model_repo=args.hf_push_model_repo,
            hf_private=not args.public_hf_model,
            max_steps=args.max_steps,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
