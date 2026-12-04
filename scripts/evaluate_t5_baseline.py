#!/usr/bin/env python3
"""Reproducible evaluation & TranslationBackend adapter for T5/Seq2Seq baselines (e.g., findnitai/t5-hinglish-translator).

Designed to run in two modes:
1. --dry-run (works in zero-dependency/offline sandbox): verifies test set integrity,
   checks local ML dependencies/GPU/network blockers honestly, and prints exact execution plan.
2. Full evaluation (on external CPU/GPU machine with torch + transformers + sentencepiece + HF access):
   loads the checkpoint, evaluates on data/processed/test.jsonl AND the 9 uncontaminated contrastive
   subtitle probes, computes chrF++, BLEU-4, Romanization purity, and flags upstream train-test overlap.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.domain.models import (
    CompressedContextPacket,
    EngineCapabilities,
    EngineStatus,
    GenderConditioning,
    StyleConfig,
)
from hinglish.engine.base import ModelBackend
from hinglish.evaluation.metrics import corpus_bleu, corpus_chrf_pp
from hinglish.knowledge.phonology import RomanizationEngine

DEFAULT_MODEL_ID = "findnitai/t5-hinglish-translator"
DEFAULT_PREFIX = "Translate English to Hinglish : "
DEFAULT_TEST_FILE = Path("data/processed/test.jsonl")

# Uncontaminated conversational/subtitle probes absent from Hinglish-TOP voice commands
CONTRASTIVE_SUBTITLE_PROBES: list[dict[str, str]] = [
    {"id": "probe_01", "source_en": "Don't mess with me.", "note": "Hostile vs playful vs flirty"},
    {"id": "probe_02", "source_en": "You're crazy.", "note": "Playful admiration vs angry disbelief vs affection"},
    {"id": "probe_03", "source_en": "I missed you.", "note": "Romantic reunion vs friend vs grief"},
    {"id": "probe_04", "source_en": "That's hot.", "note": "Temperature vs spicy food vs attraction"},
    {"id": "probe_05", "source_en": "Get out.", "note": "Furious expulsion vs disbelief vs urgent danger"},
    {"id": "probe_06", "source_en": "Shut up.", "note": "Playful banter vs hostile command"},
    {"id": "probe_07", "source_en": "You're killing me.", "note": "Comedy vs emotional pain vs combat"},
    {"id": "probe_08", "source_en": "Fine.", "note": "Genuine agreement vs passive-aggressive hurt"},
    {"id": "probe_09", "source_en": "Whatever.", "note": "Casual indifference vs dismissive anger"},
    {"id": "probe_10", "source_en": "I am really tired today, let's talk tomorrow.", "note": "Gender-sensitive 1sg verb"},
]


class T5Seq2SeqBackend(ModelBackend):
    """Thin ModelBackend adapter wrapping a Hugging Face T5/Seq2Seq checkpoint.

    WARNING: Single-sentence checkpoints like findnitai/t5-hinglish-translator ignore
    context/gender/pragmatic conditioning and should only be used for diagnostic comparison.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        prefix: str = DEFAULT_PREFIX,
        device: str = "auto",
        max_new_tokens: int = 96,
        num_beams: int = 4,
    ) -> None:
        self.model_id = model_id
        self.prefix = prefix
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self._device_pref = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    @property
    def is_available(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def status(self) -> EngineStatus:
        return EngineStatus(
            available=self.is_available,
            status_code="ready" if self.is_available else "model_unavailable",
            message=(
                "Diagnostic single-sentence T5 Seq2Seq backend loaded (ignores context/gender/pragmatics)."
                if self.is_available
                else "T5Seq2SeqBackend weights are not loaded in this runtime."
            ),
            capabilities=EngineCapabilities(
                supports_translation=self.is_available,
                supports_batch=False,
                supports_alternatives=self.is_available,
                supports_context_conditioning=False,
                supports_gender_conditioning=False,
                model_name=self.model_id,
                backend_type="hf_seq2seq_diagnostic",
            ),
        )

    def load(self) -> None:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]

        if self._device_pref == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self._device_pref

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id).to(self._device)
        self._model.eval()

    def translate_text(self, source_en: str, num_return_sequences: int = 1) -> list[str]:
        if not self.is_available:
            raise RuntimeError("Model not loaded; call load() first.")
        import torch  # type: ignore[import-not-found]

        prompt = f"{self.prefix}{source_en.strip()}"
        encoded = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        encoded = {k: v.to(self._device) for k, v in encoded.items()}
        beams = max(self.num_beams, num_return_sequences)
        with torch.no_grad():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                num_beams=beams,
                num_return_sequences=num_return_sequences,
                early_stopping=True,
            )
        return [
            str(self._tokenizer.decode(seq, skip_special_tokens=True)).strip()
            for seq in generated
        ]

    def generate(
        self,
        source_text: str,
        context_packet: CompressedContextPacket,
        gender_conditioning: GenderConditioning,
        style: StyleConfig,
        num_alternatives: int = 1,
    ) -> list[str]:
        # Diagnostic single-sentence adapter: ignores context/gender/style because T5 baseline was not conditioned on them
        return self.translate_text(source_text, num_return_sequences=max(1, num_alternatives))


def check_runtime_readiness(model_id: str) -> dict[str, Any]:
    """Inspect packages, GPU availability, and Hugging Face reachability without bypassing egress."""
    pkgs = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("torch", "transformers", "sentencepiece")
    }
    cuda_available = False
    if pkgs["torch"]:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())

    hf_reachable = False
    hf_error: str | None = None
    check_url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    try:
        with urllib.request.urlopen(check_url, timeout=5) as resp:
            hf_reachable = resp.status == 200
    except Exception as exc:
        hf_error = f"{type(exc).__name__}: {exc}"

    blockers: list[str] = []
    for pkg, ok in pkgs.items():
        if not ok:
            blockers.append(f"Missing Python package: {pkg}")
    if not hf_reachable:
        blockers.append(f"Cannot reach Hugging Face Hub ({check_url}): {hf_error}")

    return {
        "packages": pkgs,
        "cuda_available": cuda_available,
        "hf_reachable": hf_reachable,
        "hf_error": hf_error,
        "can_execute_here": len(blockers) == 0,
        "blockers": blockers,
    }


def load_test_records(test_file: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with test_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def run_evaluation(
    model_id: str,
    test_file: Path,
    prefix: str = DEFAULT_PREFIX,
    limit: int | None = None,
    device: str = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    if not test_file.exists():
        raise FileNotFoundError(f"Protected test split not found: {test_file}")

    records = load_test_records(test_file, limit=limit)
    env = check_runtime_readiness(model_id)

    contamination_warning = None
    if "findnitai/t5-hinglish-translator" in model_id:
        contamination_warning = (
            "CONTAMINATED_BY_UPSTREAM_TRAIN_OVERLAP: findnitai/t5-hinglish-translator was fine-tuned on "
            "findnitai/english-to-hinglish, which embeds Hinglish-TOP Human + 170K Synthetic rows overlapping "
            "data/processed/test.jsonl. Treat test.jsonl scores as non-independent; inspect contrastive_probes "
            "and external conversational benchmarks (e.g., IN22-Conv) for uncontaminated quality."
        )

    base_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "prefix": prefix,
        "test_file": str(test_file),
        "test_records_loaded": len(records),
        "contrastive_probes_count": len(CONTRASTIVE_SUBTITLE_PROBES),
        "environment": env,
        "contamination_warning": contamination_warning,
    }

    if dry_run or not env["can_execute_here"]:
        base_report["status"] = "dry_run_only" if dry_run else "blocked_in_current_environment"
        base_report["metrics"] = None
        base_report["reproducible_command"] = (
            "pip install torch transformers sentencepiece && "
            f"python3 scripts/evaluate_t5_baseline.py --model-id {model_id} "
            f"--test-file {test_file} --output data/manifests/t5_baseline_eval.json"
        )
        return base_report

    backend = T5Seq2SeqBackend(model_id=model_id, prefix=prefix, device=device)
    backend.load()
    romanizer = RomanizationEngine()

    hyps: list[str] = []
    refs: list[str] = []
    roman_pure_count = 0
    exact_copy_count = 0
    empty_count = 0
    samples: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        src = str(rec.get("source_text") or rec.get("source_en") or "").strip()
        ref = str(rec.get("target_text") or rec.get("target_hinglish") or "").strip()
        hyp = backend.translate_text(src)[0]
        hyps.append(hyp)
        refs.append(ref)

        purity = romanizer.validate_roman_only(hyp)
        if purity["valid"]:
            roman_pure_count += 1
        if not hyp:
            empty_count += 1
        if hyp.lower() == src.lower():
            exact_copy_count += 1

        if idx < 15:
            samples.append(
                {
                    "id": rec.get("id") or f"row_{idx}",
                    "source_en": src,
                    "reference_hinglish": ref,
                    "hypothesis": hyp,
                    "roman_pure": purity["valid"],
                }
            )

    probe_outputs: list[dict[str, Any]] = []
    for probe in CONTRASTIVE_SUBTITLE_PROBES:
        hyp = backend.translate_text(probe["source_en"])[0]
        purity = romanizer.validate_roman_only(hyp)
        probe_outputs.append(
            {
                "id": probe["id"],
                "source_en": probe["source_en"],
                "hypothesis": hyp,
                "roman_pure": purity["valid"],
                "note": probe["note"],
            }
        )

    n = max(1, len(hyps))
    base_report["status"] = "evaluated"
    base_report["metrics"] = {
        "chrf_pp": corpus_chrf_pp(hyps, refs),
        "bleu_4": corpus_bleu(hyps, refs),
        "roman_purity_rate": round(roman_pure_count / n, 4),
        "source_copy_rate": round(exact_copy_count / n, 4),
        "empty_output_rate": round(empty_count / n, 4),
        "is_contaminated_split": contamination_warning is not None,
    }
    base_report["sample_predictions"] = samples
    base_report["contrastive_probe_predictions"] = probe_outputs
    return base_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face T5/Seq2Seq Hinglish baseline.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--limit", type=int, default=None, help="Optional max test rows for quick smoke test")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true", help="Validate files and report blockers without loading weights")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    report = run_evaluation(
        model_id=args.model_id,
        test_file=args.test_file,
        prefix=args.prefix,
        limit=args.limit,
        device=args.device,
        dry_run=args.dry_run,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
