# English → Roman Hinglish Translator

A specialized, lightweight, mobile-first software foundation for an **English → Roman Hinglish** translation engine with **6-level hierarchical context memory** and **evidence-based grammatical gender support**.

> **Current Honest Status:** The neural translation model has **not** been trained yet because GPU compute and Hugging Face model access are not available in the current development environment. This repository does **not** fake AI translation and does **not** wrap Google Translate, DeepL, or MT Kit. All foundation subsystems (hierarchical memory, gender detection & grammar auditing, streaming subtitles, dataset pipeline, evaluation suite, training dry-run scaffold, and mobile-first PWA) are fully implemented, runnable, and tested.

## What Works Today

- **Model-Independent Translation Pipeline (`hinglish/engine/`)**: Clean `ModelBackend` interface so future quantized local/server models (CTranslate2, ONNX, llama.cpp, PyTorch) plug in without touching UI, storage, gender, or context code.
- **6-Level Hierarchical Context & Memory Compression (`hinglish/context/`, `hinglish/storage/`)**:
  1. Immediate dialogue window
  2. Scene context
  3. Episode context
  4. Movie context
  5. Series-level context
  6. Conversation-level context
  Backed by SQLite + FTS5 with strict per-request character/token budget caps so a full series is never loaded into a model request.
- **Grammatical Gender Detection & Grammar Auditing (`hinglish/gender/`)**:
  - Tracks **speaker** and **addressee** grammatical gender separately, plus third-person references.
  - Supports `male`, `female`, `unknown`, and `ambiguous` states.
  - Never blindly guesses from character names alone; supports authoritative user overrides locked in context.
  - Audits Roman Hinglish verb/participle agreement (`gaya hoon` vs `gayi hoon`, `raha tha` vs `rahi thi`, `kar dunga` vs `kar dungi`).
- **Streaming Subtitle Processor (`hinglish/subtitles/`)**: Constant-memory generator parser for `.srt` and `.vtt` files with speaker extraction, dual-speaker cues, and scene-break detection.
- **Dataset Pipeline & Evaluation Suite (`hinglish/data/`, `hinglish/evaluation/`)**: Schema validation, Roman script purity (zero Devanagari leakage), deduplication, leak-free grouped train/val/test splitting, pure-Python **chrF++**, **BLEU**, script purity, English retention, and gender agreement metrics.
- **Future GPU Training Scaffold (`hinglish/training/`, `configs/`)**: Validated JSON configs for LoRA causal LM and Seq2Seq NMT fine-tuning plus runnable `--dry-run` checks.
- **Mobile-First PWA (`hinglish/web/`)**: Vanilla HTML/CSS/ES-Module Progressive Web App with zero frontend framework bloat and zero runtime Python third-party dependencies.

## Quick Start (Zero External Dependencies)

Requires **Python 3.11+** only.

```bash
# 1. Run the full automated test suite
python -m unittest discover -s tests -v

# 2. Start the lightweight mobile-first PWA & API server
python -m hinglish serve --host 0.0.0.0 --port 8080

# 3. Validate a future training configuration (dry-run, no GPU required)
python -m hinglish dry-run-train --config configs/train_lora_qwen.json
```

For testing on an Android phone on the same Wi-Fi network, open `http://<your-computer-lan-ip>:8080` in Chrome/Firefox and optionally use **Add to Home Screen** to install the PWA.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Modular system design, mobile-efficiency choices, hierarchical memory, and gender architecture.
- [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md) — Evidence-backed license, schema, quality, and overlap audit of public Hinglish datasets.
- [`docs/DATASET_SCHEMA.md`](docs/DATASET_SCHEMA.md) — Canonical `en → hi-Latn` JSONL dataset format and provenance rules.
- [`docs/DATASET_QUALITY.md`](docs/DATASET_QUALITY.md) — Quarantine, cleaning, synthetic QC, and leak-free splitting policy.
- [`docs/DATA_SPEC.md`](docs/DATA_SPEC.md) — Training/evaluation metric reference.
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) — Honest summary of what is ready vs. what awaits GPU compute and training data.

## Reproducible Dataset Pipeline (`scripts/`)

```bash
python scripts/inspect_datasets.py --check-network
python scripts/import_datasets.py --dataset hinglish_top_human
python scripts/normalize.py --input data/processed/imported_hinglish_top_human.jsonl --output data/processed/normalized_hinglish_top_human.jsonl --report data/manifests/normalize_report.json
python scripts/deduplicate.py --input data/processed/normalized_hinglish_top_human.jsonl --output data/processed/dedup_hinglish_top_human.jsonl --quarantine data/rejected/deduplicate_quarantined.jsonl --report data/manifests/deduplicate_report.json
python scripts/validate.py --input data/processed/dedup_hinglish_top_human.jsonl --output data/processed/validated_hinglish_top_human.jsonl --quarantine data/rejected/validate_quarantined.jsonl --report data/manifests/validation_report.json
python scripts/generate_synthetic.py --output data/synthetic/synthetic_v1.jsonl --quarantine data/rejected/synthetic_qc_quarantined.jsonl --report data/manifests/synthetic_report.json
python scripts/split_dataset.py --input data/processed/validated_hinglish_top_human.jsonl data/synthetic/synthetic_v1.jsonl --out-dir data/processed --val-ratio 0.1 --test-ratio 0.1 --seed 42 --report data/manifests/split_report.json
python scripts/dataset_report.py --data-root data --json-out data/manifests/dataset_report.json --md-out data/manifests/dataset_report.md
```
