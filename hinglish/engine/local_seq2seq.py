"""Offline, zero-API-key direct English -> Roman Hinglish Seq2Seq ModelBackend.

Loads our own trained direct `en -> hi-Latn` checkpoint (NO Devanagari Hindi intermediate step,
NO external API calls). Supports two lightweight local runtimes automatically:
  1. `ctranslate2` INT8 quantized directory (`model.bin` + tokenizer) — lightspeed CPU/mobile runtime.
  2. Standard Hugging Face `transformers` Seq2Seq directory (`config.json` + weights + tokenizer).

Stays 100% stdlib-safe at import time so zero-dependency environments keep working cleanly.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from hinglish.domain.models import (
    CompressedContextPacket,
    EngineCapabilities,
    EngineStatus,
    GenderConditioning,
    StyleConfig,
)
from hinglish.engine.base import ModelBackend, format_model_input


def format_direct_seq2seq_input(
    source_text: str,
    context_packet: CompressedContextPacket,
    gender_conditioning: GenderConditioning,
    style: StyleConfig,
    *,
    task_prefix: str = "translate en to hi-Latn: ",
    include_compact_tags: bool = True,
) -> str:
    """Build compact single-pass direct `en -> hi-Latn` conditioning input for T5/mT5."""
    if not include_compact_tags:
        return f"{task_prefix}{source_text.strip()}"

    tags = [
        f"spk={gender_conditioning.speaker_gender.value}",
        f"addr={gender_conditioning.addressee_gender.value}",
        f"style={style.style.value}",
        f"slang={style.slang.value}",
    ]
    if context_packet.hierarchy_summaries:
        summary_str = " / ".join(
            f"{k}: {v}" for k, v in context_packet.hierarchy_summaries.items() if v
        ).strip()[:120]
        if summary_str:
            tags.append(f"ctx={summary_str}")
    tag_header = " | ".join(tags)
    return f"{task_prefix}[{tag_header}] {source_text.strip()}"


class DirectHinglishSeq2SeqBackend(ModelBackend):
    """Offline direct English -> Roman Hinglish neural backend (CTranslate2 INT8 or PyTorch)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        task_prefix: str = "translate en to hi-Latn: ",
        device: str = "auto",
        num_beams: int = 4,
        max_new_tokens: int = 128,
        include_compact_tags: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.task_prefix = task_prefix
        self._device_pref = device
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.include_compact_tags = include_compact_tags

        self._runtime: str = "unloaded"
        self._translator: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._runtime in {"ctranslate2", "transformers"}

    def _detect_artifact_format(self) -> str:
        if not self.model_dir.exists():
            return "missing"
        if (self.model_dir / "model.bin").exists():
            return "ctranslate2"
        if (self.model_dir / "config.json").exists():
            return "transformers"
        return "invalid"

    def load(self) -> bool:
        """Attempt to load local offline weights without any network access."""
        fmt = self._detect_artifact_format()
        if fmt == "missing":
            self._load_error = f"Offline model directory not found: {self.model_dir}"
            return False
        if fmt == "invalid":
            self._load_error = f"Directory lacks CTranslate2 model.bin or HF config.json: {self.model_dir}"
            return False

        if fmt == "ctranslate2":
            if importlib.util.find_spec("ctranslate2") is None or importlib.util.find_spec("transformers") is None:
                self._load_error = "CTranslate2 INT8 weights found, but `ctranslate2` or `transformers` is not installed."
                return False
            import ctranslate2  # type: ignore[import-not-found]
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            ct2_device = "cuda" if (self._device_pref == "cuda") else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self._translator = ctranslate2.Translator(str(self.model_dir), device=ct2_device, compute_type="int8")
            self._device = ct2_device
            self._runtime = "ctranslate2"
            self._load_error = None
            return True

        # Standard PyTorch / Transformers local directory
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
            self._load_error = "HF Seq2Seq weights found, but `torch` or `transformers` is not installed."
            return False
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]

        self._device = "cuda" if (self._device_pref == "auto" and torch.cuda.is_available()) else (
            self._device_pref if self._device_pref in {"cpu", "cuda"} else "cpu"
        )
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir), local_files_only=True).to(self._device)
        self._model.eval()
        self._runtime = "transformers"
        self._load_error = None
        return True

    def status(self) -> EngineStatus:
        fmt = self._detect_artifact_format()
        if self.is_loaded:
            return EngineStatus(
                available=True,
                status_code="ready",
                message=f"Offline direct English -> Roman Hinglish model loaded ({self._runtime}, device={self._device}).",
                capabilities=EngineCapabilities(
                    supports_translation=True,
                    supports_batch=True,
                    supports_alternatives=True,
                    supports_context_conditioning=self.include_compact_tags,
                    supports_gender_conditioning=self.include_compact_tags,
                    model_name=self.model_dir.name,
                    backend_type=f"direct_hinglish_{self._runtime}",
                ),
            )
        reason = self._load_error or f"Model not loaded yet (artifact_format={fmt}, path={self.model_dir})."
        return EngineStatus(
            available=False,
            status_code="model_unavailable",
            message=reason,
            capabilities=EngineCapabilities(
                supports_translation=False,
                supports_batch=False,
                supports_alternatives=False,
                supports_context_conditioning=True,
                supports_gender_conditioning=True,
                model_name=self.model_dir.name,
                backend_type="direct_hinglish_unloaded",
            ),
        )

    def generate(
        self,
        source_text: str,
        context_packet: CompressedContextPacket,
        gender_conditioning: GenderConditioning,
        style: StyleConfig,
        num_alternatives: int = 1,
    ) -> list[str]:
        if not self.is_loaded:
            raise RuntimeError(self.status().detail)

        prompt = format_direct_seq2seq_input(
            source_text,
            context_packet,
            gender_conditioning,
            style,
            task_prefix=self.task_prefix,
            include_compact_tags=self.include_compact_tags,
        )
        n_alt = max(1, num_alternatives)
        beams = max(self.num_beams, n_alt)

        if self._runtime == "ctranslate2":
            tokens = self._tokenizer.convert_ids_to_tokens(self._tokenizer.encode(prompt))
            results = self._translator.translate_batch(
                [tokens],
                beam_size=beams,
                num_hypotheses=n_alt,
                max_decoding_length=self.max_new_tokens,
            )
            out: list[str] = []
            for hyp_tokens in results[0].hypotheses:
                ids = self._tokenizer.convert_tokens_to_ids(hyp_tokens)
                out.append(str(self._tokenizer.decode(ids, skip_special_tokens=True)).strip())
            return out

        import torch  # type: ignore[import-not-found]

        encoded = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        encoded = {k: v.to(self._device) for k, v in encoded.items()}
        with torch.no_grad():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                num_beams=beams,
                num_return_sequences=n_alt,
                early_stopping=True,
            )
        return [str(self._tokenizer.decode(seq, skip_special_tokens=True)).strip() for seq in generated]


# Keep helper imported cleanly for external callers inspecting full conditioning
__all__ = ["DirectHinglishSeq2SeqBackend", "format_direct_seq2seq_input", "format_model_input"]
