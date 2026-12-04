# Neural Translation Training Readiness Report (with 5-Resource Addendum Audit)

**Date:** 2026-12-04  
**Branch:** `arena/5718fcfd-english-to-hinglish-translator`  
**Audit Standard:** Direct primary-source inspection of repository source files, dataset rows/schemas, model configs/tokenizers, and licenses. No declared aggregate license is trusted without upstream verification; no protected split (`7,861 / 982 / 982 = 9,825`) is modified.

---

## 1. Current Project Neural Training Readiness Baseline

| Component | Verified Status | Evidence |
|---|---|---|
| **Protected Parallel Dataset** | Ready (domain-limited to voice queries + 28 conversational seeds) | `data/processed/train.jsonl` (`7,861`), `validation.jsonl` (`982`), `test.jsonl` (`982`) = **`9,825`** unique usable rows (`9,797` `hinglish_top_human` + `28` `project_synthetic_v1`); `0` exact/group/near-dup leakage. |
| **Linguistic & Pragmatic Conditioning Layer** | Ready (`12/12` audit, `57/57` deterministic benchmark) | `data/hinglish_knowledge.sqlite3` (`784.0 KB`), `LinguisticTranslationPlanner`, `GenderResolver`, `ContextManager`, and `TranslationPipeline.format_model_input()`. |
| **Training Scaffolds & Configs** | Validated dry-run | `hinglish/training/train.py`, `configs/train_lora_qwen.json`, `configs/train_seq2seq_nllb.json`. |
| **Neural Weights & Compute in Sandbox** | **Blocked in current sandbox** | `0` CUDA GPU, `torch` / `transformers` / `sentencepiece` not installed, outbound `huggingface.co` blocked by sandbox egress allowlist (`github.com`, `api.github.com`, `codeload.github.com`, `pypi.org` allowed). |
| **Real-World Translation Quality** | **`NOT EVALUATED`** | `UnconfiguredNeuralBackend` (`model_available=False`, `translation=None`). |

---

## 2. Addendum Audit: Five Newly Discovered Hinglish Resources

### A. `Tahahaque/English-to-Hinglish`
- **Primary URL:** https://github.com/Tahahaque/English-to-Hinglish
- **Files Inspected Directly:** `hinglish.py` (`4,457` bytes), `README.md` (`1,784` bytes), `Output` (`355` bytes).
- **Findings:**
  1. **Architecture & Config:** Fine-tunes `t5-small` (`T5ForConditionalGeneration`, ~60M params) via Hugging Face `Seq2SeqTrainer`. `per_device_train_batch_size=32`, `num_train_epochs=1`, `max_source_length=128`, `max_target_length=128`, `padding="max_length"`, `default_data_collator`, `source_prefix="Translate English to Hinglish : "`. Note: `trainer_args_in` omits `output_dir`, which breaks `HfArgumentParser(Seq2SeqTrainingArguments)` on modern `transformers` unless supplied.
  2. **CRITICAL Tokenizer Bug:** Loads `AutoTokenizer.from_pretrained("t5-small", use_fast=True)` and then calls `tokenizer.train_new_from_iterator(tokenizer_training_data, 32128)` on `findnitai/english-to-hinglish` **without reinitializing or aligning the pretrained `t5-small` embedding matrix**. This scrambles every token ID against pretrained `t5-small` weights, destroying English/multilingual pretraining.
  3. **Training Data & Preprocessing:** Loads `findnitai/english-to-hinglish` twice — once via `datasets.load_dataset('findnitai/english-to-hinglish')` for tokenizer retraining, then again via Google Colab `files.upload()` (`hinglish_upload_v1.json`) for training. Maps `source_prefix + en` → `hi_ng`, masking `pad_token_id` to `-100`.
  4. **Train/Validation Strategy:** **No validation split and no evaluation metrics** (`# 'do_valid' : False`, `eval_dataset` omitted, trained on 100% of `train` for 1 epoch).
  5. **Checkpoint Handling:** Single final `trainer.save_model()` call; `train(resume_from_checkpoint=None)`; does not persist the retrained tokenizer (`# tokenizer.save_pretrained(...)` is commented out!), which breaks reloadability if run as written.
  6. **Inference Implementation & Bugs:** Uses `model.generate(input_ids)` with default `max_new_tokens=20`, no beam search, and a **mismatched inference prefix** (`"translate English to Hinglish:"` lowercase / no leading space before colon vs. training `"Translate English to Hinglish : "`). Second inference block forgets `.to(device)`. Actual committed `Output` file shows severe repetition/degradation:
     - `"So even if it's a big video, I will clearly mention all the products"` → `"So even mai products sabhi the products mai clearly mention a big video, mai, mai"`
     - `"I was waiting for my bag"` → `"mere bag mai waiting for my bag"`
  7. **Dependencies:** Google Colab (`google.colab.files`), `transformers`, `datasets`, `accelerate==0.20.3`, `torch`.
  8. **License Status:** **`NO LICENSE` (All Rights Reserved by default)** — GitHub API returns `license: null`, no `LICENSE` file in repo.
- **Adaptation Verdict:** **Do not copy any code** (unlicensed + buggy). The only high-level pattern worth noting (already standard Hugging Face `Seq2SeqTrainer` documentation, not unique to this repo) is prefix-conditioned Seq2Seq training with `-100` pad masking — and our audit explicitly warns **never** to call `train_new_from_iterator()` on top of pretrained T5/mT5/NLLB weights without resizing/retraining embeddings.
- **Disposition:** **`REJECT`** (code & recipe).

---

### B. `harshbafnaa/english-to-hinglish-translator`
- **Primary URL:** https://github.com/harshbafnaa/english-to-hinglish-translator
- **Files Inspected Directly:** `app.py` (`1,631` bytes), `model.py` (`4,447` bytes), `hinglish_to_english.json` (`3,598` bytes, `116` entries), `README.md` (`5,669` bytes).
- **Findings:**
  1. **Not genuine English → Roman Hinglish translation:** `app.py` calls Python `translate.Translator(to_lang="hi")` (an external free web API wrapper around **MyMemory** translation service — hard external network dependency!) to produce **Devanagari Hindi**, then runs naive exact whitespace token substitution (`words[i] in hinglish_to_english`) to swap a few Devanagari words back to English!
  2. **Output Script:** **Predominantly Devanagari Hindi** mixed with sporadic Latin English nouns — directly violating our mandatory **Roman-only (`hi-Latn`)** output purity requirement!
  3. **Dictionary (`hinglish_to_english.json`) Value:** Contains only **116** flat Devanagari→English pairs (`model.py` is not an ML model at all — it merely runs `json.dump()` to generate `hinglish_to_english.json`, with duplicate keys like `"रेडियो"` and `"पासपोर्ट"`!). Worse, multi-word keys like `"हवाई अड्डा"`, `"पुलिस स्थानक"`, `"सुबह का नाश्ता"`, `"आइस क्रीम"` **can never match** because `app.py` splits on single spaces (`text.split()`), and it blindly maps everyday Hindi words (`"चाय"→"tea"`, `"किताब"→"book"`, `"पानी"→"water"`, `"रोटी"→"bread"`, `"पैसा"→"money"`) to English, destroying natural Hinglish. Our existing `KnowledgeStore` (`132` curated polysemous lexical entries, `167` word senses, explicit `keep_english_preferred` flags, `28` Romanization variants) is vastly superior.
  4. **Advantage over our architecture:** **Zero.**
  5. **License Status:** **`NO LICENSE` (All Rights Reserved by default)** — GitHub API returns `license: null`, no `LICENSE` file in repo.
- **Disposition:** **`REJECT`**.

---

### C. `google-research-datasets/Hinglish-TOP-Dataset`
- **Primary URL:** https://github.com/google-research-datasets/Hinglish-TOP-Dataset (Paper: `arXiv:2211.07514`)
- **Files Inspected Directly:** `LICENSE.md`, `README.md`, all 3 `Dataset/Human Annotated Data/*.tsv` files (already locally stored in `data/raw/hinglish_top_human/`), and `Dataset/Synthetically Generated Data/train.tsv` (inspected in memory via `codeload.github.com` without saving or importing).
- **Verified Splits & Schema:**
  - **Human Annotated Data** (`5` columns: `en_query`, `cs_query`, `en_parse`, `cs_parse`, `domain`):
    - `train.tsv`: **`2,993`** rows
    - `validation.tsv`: **`1,390`** rows
    - `test.tsv`: **`6,513`** rows
    - **Total raw human:** **`10,896`** rows across **8 voice-assistant domains** (`alarm`: 1,988, `weather`: 1,805, `navigation`: 1,583, `reminder`: 1,536, `timer`: 1,186, `music`: 1,175, `messaging`: 867, `event`: 756).
  - **Synthetically Generated Data (CST5)** (`Dataset/Synthetically Generated Data/train.tsv`):
    - **Actual columns (4, not 5 as README claims):** `['en_query', 'cs_query', 'en_parses', 'cs_parses']` (`domain` column absent).
    - **Exact row count:** **`170,083`** rows (`48.9 MB`).
- **License & Attribution:** **`Apache-2.0`** (verified verbatim in `LICENSE.md`). Requires retaining Apache-2.0 license copy and attribution notices (`Google Research / Hinglish-TOP`, `arXiv:2211.07514`).
- **Exact Overlap with Our Protected `9,825`-Row Dataset:**
  - **Human splits (`10,896` raw):** **100% ALREADY IMPORTED** into our dataset! Our `9,797` `hinglish_top_human` rows (`7,839` train / `982` validation / `976` test) are the cleaned, deduplicated projection of all `10,896` human rows (`1,099` quarantined as exact/near duplicates or quality failures). Re-importing Human data would produce **0 new unique records**.
  - **CRITICAL Leakage Finding on Synthetic (`170,083` rows):** Direct `en_query` intersection against our protected held-out splits reveals **`921` exact / `1,621` normalized overlaps with `validation.jsonl` (`982` rows)** and **`835` exact / `1,771` normalized overlaps with `test.jsonl` (`982` rows)**! (CST5 generated multiple synthetic Hinglish outputs for English TOPv2 queries that also appear in the human splits!)
- **Task Suitability:** Primarily a **single-turn task-oriented voice-assistant semantic parsing** dataset (`en_parse`/`cs_parse` intent-slot trees). While the `en_query → cs_query` Roman Hinglish pairs are clean and Apache-2.0, they lack dialogue continuity, character gender conditioning, idioms, sarcasm, and subtitle emotion.
- **Disposition:**
  - **Human splits:** **`REUSE` (already cleanly imported & split as `9,797` unique rows; do NOT re-import).**
  - **CST5 Synthetic (`170,083` rows):** **`REFERENCE ONLY / OPTIONAL AUXILIARY ONLY WITH STRICT LEAKAGE EXCLUSION`** — never mix without hard `en_query` + normalized deduplication against `validation.jsonl` and `test.jsonl`, and cap synthetic weight so voice-assistant commands do not drown out conversational dialogue.

---

### D. `findnitai/english-to-hinglish`
- **Primary URL:** https://huggingface.co/datasets/findnitai/english-to-hinglish
- **Artifacts Inspected Directly:** `README.md`, `datasets-server` schema/info API, file tree (`hinglish_upload_v1.json`, `27.1 MB`), and sampled rows across offsets `0`, `8050`, `9945`, `10890`, `11000`, `11400`, `12500`, `14500`, `15000`, `30000`, `100000`, `180000`, `180900`, `181100`, `181500`, `183000`, `185000`, `189085` (`189,102` total rows, single `train` split only; YAML erroneously tags `size_categories: 10K<n<100K`).
- **Source Label Representation:** Only a **binary integer** `translation.source` (`1` = claimed "Human Annotated", `0` = "Synthetically Generated"). **No per-row upstream dataset name (`Hinglish-TOP` vs. `CMU DoG` vs. `HinGE` vs. `PHINC`) is stored!**
- **Verified Block Composition & Human vs. Synthetic Distribution:**
  1. **Rows `0 .. ~8,050` (`source: 1`):** **CMU Hinglish DoG** (movie chat). Direct inspection proves heavy mechanical/literal Hindi transliteration noise despite `source: 1`: e.g., `"rotten tomatoes score"` → `"sada hua tomatoes score"`, `"Wonder woman"` → `"aashchary hai ki mahila"`, `"La La land"` → `"la la bhoomi"`, `"Jaws"` → `"jabade"`, ALL-CAPS blocks, and Devanagari danda leakage (`"NAHIN ABHEE TAK NAHIN।"`).
  2. **Rows `~8,050 .. ~9,944` (`source: 1`):** **HinGE** (`1,976` IITB rows — formal government, Quran/Tanzil, GNOME desktop UI strings, plus misaligned pairs such as row `8061`).
  3. **Rows `~9,945 .. ~11,010+` (`source: 1`):** **Hinglish-TOP Human** (`train.tsv` subset, voice-assistant commands).
  4. **Rows `~11,400 .. ~181,100+` (`source: 0`):** **Hinglish-TOP CST5 Synthetic** (`~170,083` rows — **~89.9% of the entire `189,102`-row dataset is synthetic voice-assistant commands!**).
  5. **Rows `~181,500 .. 189,101` (`source: 1`):** **PHINC** (social-media tweets originally annotated **`hi-Latn → en`** and **reversed** into `en → hi_ng`, retaining Twitter URLs, hashtags, mojibake `Â â€¦`, replacement characters ``, and severely misaligned rows like row `181503`: `en: ") :d"`).
- **License Audit — Why `Apache-2.0` Does NOT Clear Upstream Rights:**
  - Declares `license: apache-2.0`, **which legally conflicts with its aggregated upstream components:**
    - **Hinglish-TOP:** `Apache-2.0` (compatible).
    - **PHINC:** `CC-BY-4.0` (requires attribution; reverse-direction social media tweets).
    - **CMU Hinglish DoG (`festvox/cmu_hinglish_dog`):** `CC-BY-SA-3.0` + `GFDL` (copyleft ShareAlike — incompatible with re-licensing under `Apache-2.0`).
    - **HinGE (`LingoIITGN/HinGE`):** Upstream source sentences come verbatim from **IITB Parallel Corpus (`CC-BY-NC-4.0`, NonCommercial)** without sub-corpus provenance — incompatible with `Apache-2.0` commercial redistribution!
- **Overlap with Our Protected Splits:** **Heavy unseparated overlap** — embeds Hinglish-TOP Human + Hinglish-TOP Synthetic (`170,083` rows, which overlap `921`/`835` exact and `1,621`/`1,771` normalized queries with our `validation.jsonl` and `test.jsonl`).
- **Disposition:** **`REJECT`** (for training and evaluation — license-conflicting, unattributed mixed bundle, ~90% synthetic voice commands, noisy/reversed tweets, mechanical transliterations, and direct held-out split contamination).

---

### E. `findnitai/t5-hinglish-translator`
- **Primary URL:** https://huggingface.co/findnitai/t5-hinglish-translator
- **Artifacts Inspected Directly:** `README.md`, `config.json`, `tokenizer_config.json`, `generation_config.json`, `tokenizer.json` (header & `added_tokens`), and file tree.
- **Verified Artifacts & Architecture:**
  - Weights & tokenizer **are publicly present** on Hugging Face: `pytorch_model.bin` (`242 MB`, float32 pickle, `T5ForConditionalGeneration`: `d_model=512`, `d_ff=2048`, `6` enc / `6` dec layers, `8` heads, `vocab_size=32128`), `tokenizer.json` (`2.39 MB`), `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json`.
  - Declared model card license: `apache-2.0` (base `t5-small` is Apache-2.0, **but fine-tuned directly on the license-conflicting `findnitai/english-to-hinglish` dataset**).
  - Hyperparameters: `lr=5e-5`, `train_batch_size=64`, `eval_batch_size=8`, `num_epochs=3`, `seed=42`, Adam, linear schedule. Reported training **`Loss: 2.71`** (high for a 3-epoch seq2seq model on repetitive voice commands!).
- **CRITICAL Forensic Discovery in `tokenizer.json`:**
  - `tokenizer.json` assigns `<extra_id_99>`..`<extra_id_0>` to IDs `3..102` (instead of standard `t5-small` IDs `32000..32099`) and hard-bakes `"padding": {"strategy": {"Fixed": 128}}` + `"truncation": {"max_length": 128}`.
  - This proves `findnitai/t5-hinglish-translator` suffered the **exact same `train_new_from_iterator()` tokenizer-embedding mismatch bug** seen in `Tahahaque/hinglish.py`, explaining its high `2.71` loss and degraded outputs!
- **Hardware, Backend Integration & Contamination Analysis:**
  - **Runtime feasibility:** At `60M` params (`242 MB` FP32 / `~60–80 MB` INT8 ONNX), `t5-small` architecture easily runs on free CPU or Colab T4 GPU and can wrap cleanly behind our `TranslationBackend` interface (implemented in `scripts/evaluate_t5_baseline.py`).
  - **Why it CANNOT be trusted on our protected evaluation set (`test.jsonl`):** Because it was fine-tuned on `findnitai/english-to-hinglish` (which includes Hinglish-TOP Human + 170K Hinglish-TOP Synthetic), **any evaluation score on `data/processed/test.jsonl` is contaminated by train-test leakage**! Moreover, it has **zero context, gender, register, or pragmatic conditioning** (takes only `"Translate English to Hinglish : <single sentence>"`) and suffers from the scrambled tokenizer alignment + `128`-token fixed padding.
  - **Sandbox Execution Blocker (Honest Disclosure):** Cannot download or execute weights inside the current sandbox because (1) `huggingface.co` is blocked by sandbox outbound egress policy, and (2) `torch`, `transformers`, and `sentencepiece` are not installed (0 GPU, 3.7 GiB RAM). Reproducible external evaluation script provided at **`scripts/evaluate_t5_baseline.py`** (verified locally with `--dry-run`).
- **Disposition:** **`EVALUATE (DIAGNOSTIC BASELINE ONLY ON EXTERNAL MACHINE — DO NOT ADOPT AS PRODUCTION MODEL)`**.

---

## 3. Comparative Summary Table (All 5 Resources)

| Resource | Actual Purpose | Architecture or Dataset Type | Data Size | License Status | Source Overlap | Roman Hinglish Suitability | Context-Awareness Capability | Technical Reuse Value | Recommended Disposition |
|---|---|---|---|---|---|---|---|---|---|
| **1. `Tahahaque/English-to-Hinglish`** | Student Colab script fine-tuning `t5-small` on `findnitai` | Seq2Seq training script (`T5-Small`, 60M) | N/A (loads `findnitai`, `189k`) | **No License** (All Rights Reserved) | Indirectly uses `findnitai` (contains Hinglish-TOP) | Poor (scrambled tokenizer embeddings, prefix mismatch, broken `Output` samples) | None (single sentence, no context/gender/pragmatics) | **Very Low** (anti-pattern reference only: warns against `train_new_from_iterator` on pretrained T5) | **Reject** |
| **2. `harshbafnaa/english-to-hinglish-translator`** | Streamlit demo calling MyMemory En→Hi API + 116-word lookup | External MT API (`translate`) + Devanagari token replacer | `116`-entry flat JSON dict | **No License** (All Rights Reserved) | None | **Unsuitable** (outputs Devanagari Hindi, breaks multi-word keys, overwrites natural Hindi words) | None | **None** (strictly inferior to our existing stdlib `KnowledgeStore` & planner) | **Reject** |
| **3. `google-research-datasets/Hinglish-TOP-Dataset`** | Code-switched voice-assistant semantic parsing + `en → hi-Latn` queries | Parallel TSV corpus (Human + CST5 Synthetic) | Human: `10,896` (`2,993`/`1,390`/`6,513`); Synthetic: `170,083` | **Verified `Apache-2.0`** (`LICENSE.md` inspected) | **100% of Human already in our `9,797` rows**; Synthetic overlaps `921`/`835` exact (`1,621`/`1,771` norm) with our val/test! | Good Roman Hinglish syntax, **but single-turn voice-command domain only** | None (single-turn queries; no dialogue/gender/emotion) | **High (Human already reused)**; Synthetic **Reference Only** unless strictly leak-filtered & down-weighted | **Reuse (Human already imported) / Reference Only (Synthetic)** |
| **4. `findnitai/english-to-hinglish`** | Aggregated public `en → hi-Latn` dataset dump on HF | Single-split JSON/Parquet (`189,102` rows; binary `source` 0/1) | `189,102` rows (`~170k` synthetic + `~19k` mixed human) | **CONFLICT:** Declares `Apache-2.0` over `CC-BY-SA-3.0`/`GFDL` (CMU DoG), `CC-BY-NC-4.0` (HinGE/IITB), `CC-BY-4.0` (PHINC) | **Heavy overlap** with our `9,825` rows (embeds Hinglish-TOP Human + 170K Synthetic) | **Low–Mixed** (~90% voice commands, literal MT transliterations, reversed noisy tweets, ALL-CAPS, Devanagari `।` leaks) | None (flattened single sentences, conversation/source metadata stripped) | **Low** (useful only as a negative benchmark of what NOT to aggregate) | **Reject** |
| **5. `findnitai/t5-hinglish-translator`** | Public `t5-small` checkpoint fine-tuned on `findnitai` | `T5ForConditionalGeneration` (60M params, `242 MB` FP32) | Fine-tuned on `189,102` rows (3 epochs, loss `2.71`) | Card says `Apache-2.0`, **but trained on license-conflicting `findnitai` data** | **Contaminated** on our `test.jsonl` (trained on Hinglish-TOP) | **Low** (retrained tokenizer scrambled pretrained T5 IDs; fixed `128`-len padding; voice-command bias) | None (prefix-only single sentence, ignores `[CONTEXT]`/`[GENDER]`/`[PRAGMATICS]`) | **Low–Moderate as diagnostic baseline only** (easy CPU/GPU check via `scripts/evaluate_t5_baseline.py`) | **Evaluate (diagnostic baseline only; do not adopt)** |

---

## 4. Recommended Practical, Legally Clean, Lightweight First Neural Baseline

Do **not** adopt `findnitai/t5-hinglish-translator` or train on `findnitai/english-to-hinglish`. Instead, follow a clean, legally sound, lightweight two-stage path on external free/low-cost GPU (e.g., Colab T4 / Kaggle P100):

1. **Diagnostic Reference Check (Optional, 5 minutes on external CPU/GPU):**
   - Run `python3 scripts/evaluate_t5_baseline.py --model-id findnitai/t5-hinglish-translator --test-file data/processed/test.jsonl --output data/manifests/t5_baseline_eval.json` on an external machine with internet access to establish a concrete lower-bound baseline on our **uncontaminated 9-phrase contrastive subtitle probes** (while flagging any `test.jsonl` score as `CONTAMINATED_BY_UPSTREAM_TRAIN_OVERLAP`).
2. **Recommended Clean Lightweight First Model We Train Ourselves:**
   - **Base Model:** **`google/mt5-small`** (`300M`, `Apache-2.0`, multilingual tokenizer that natively understands both English and Indic/Romanized subwords **WITHOUT ever calling `train_new_from_iterator()`!**) or **`facebook/nllb-200-distilled-600M`** (`CC-BY-NC-4.0` research only — check license if commercial!) or **`Qwen/Qwen2.5-1.5B-Instruct` + QLoRA** (`Apache-2.0`, already configured in `configs/train_lora_qwen.json`, quantizable to ~1 GB 4-bit GGUF for phone-friendly local inference).
   - **For strictest commercial-safe + lightest CPU/phone footprint:** **`google/mt5-small` (`Apache-2.0`, ~300M params → ~180 MB INT8 ONNX)** OR **`google/flan-t5-base` (`Apache-2.0`, 250M)** trained with the **original unmodified pretrained tokenizer** on:
     1. Our clean protected `data/processed/train.jsonl` (`7,861` rows, `Apache-2.0`),
     2. Conditioned on our compact `[CONTEXT]` / `[GENDER]` / `[PRAGMATICS]` / `[LINGUISTIC_PLAN]` prefix emitted by `TranslationPipeline.format_model_input()`,
     3. Augmented in an external GPU environment ONLY with cleanly licensed, deduplicated, leak-checked conversational corpora (`ai4bharat_in22_conv` for held-out conversational eval, `google_dakshina_hi` for spelling grounding, and carefully audited conversational/subtitle synthetic data with provenance separation).
   - **Mandatory Training Safeguards (learned directly from auditing `Tahahaque` & `findnitai`):**
     - **NEVER** retrain the tokenizer on top of pretrained weights (`train_new_from_iterator` breaks pretrained embeddings).
     - Keep identical prompt prefix between training and inference.
     - Always evaluate on our leak-free `data/processed/validation.jsonl` (`982`) with `chrF++`, `BLEU-4`, `RomanizationEngine.validate_roman_only()`, and `GenderGrammarAnalyzer`, plus human review on held-out conversational dialogue.

---

## 5. Verified Execution Capabilities & Android-Only Reality Check (Samsung A32 4G, $0 Budget)

### 5.1 Empirically Verified Sandbox Capabilities & Exact Limitations
Direct inspection of our Arena Agent Mode execution environment (`2026-12-04`) confirmed:

| Dimension | Verified State | Practical Consequence |
|---|---|---|
| **CPU / RAM / Swap** | `2 vCPU` (Intel Xeon 2.60 GHz), **`3.74 GiB` available RAM**, **`0` swap** | Great for Python 3.11 stdlib, SQLite FTS5, subtitle batching, prompt conditioning, QA & evaluation. Too small for neural fine-tuning or LLM inference. |
| **GPU** | **None** (`nvidia-smi: None`, `/dev/nvidia*: []`) | Zero GPU acceleration inside Arena Agent Mode. |
| **Disk & Persistence** | `20.64 GB` local free disk, **but turn-end snapshot cap is ~128 MB** and `.venv`/`.cache`/`dist`/`build` are excluded from snapshots | Cannot persist PyTorch installs (~200+ MB) or neural checkpoints (>128 MB) inside the sandbox. |
| **Installed ML Packages** | `torch`, `transformers`, `datasets`, `sentencepiece`, `accelerate`, `peft`, `onnxruntime`, `ctranslate2`, `llama_cpp`, `numpy`, `requests` are **all NOT installed** | Zero local neural runtime installed; installing CPU PyTorch from PyPI still cannot fetch weights because Hugging Face is egress-blocked. |
| **Outbound Network Egress (Directly Tested)** | **REACHABLE (HTTP 200):** `github.com`, `api.github.com`, `codeload.github.com`, `pypi.org`.<br>**HARD-BLOCKED (TLS EOF):** `colab.research.google.com`, `kaggle.com`, `api.kaggle.com`, `huggingface.co`, `generativelanguage.googleapis.com`, `api.groq.com`, `openrouter.ai`. | **Arena Agent Mode CANNOT directly operate Google Colab, Kaggle, Hugging Face downloads, or free LLM APIs.** Only the user's phone/browser (or a cloud notebook the user launches) can reach those endpoints. |

### 5.2 Honest Comparison of Practical Options for an Android-Only ($0 Budget) Anime Subtitle Translator

| Option | Cost / Card | Works from Samsung A32 4G? | Anime Context, Gender & Pragmatics Quality | Exact Real-World Limits (Verified Nov–Dec 2026) | Verdict for Right Now |
|---|---|---|---|---|---|
| **1. Free Hosted LLM Inference (Google AI Studio / Gemini, Groq, OpenRouter) + Our Local Prep & QA Pipeline** | **$0** (no credit card) | **Yes — easiest on Android** (browser copy/paste in Google AI Studio OR Python script in Termux / Kaggle CPU) | **High** — obeys our `[CONTEXT]`, locked speaker genders, 7-axis pragmatics, and Roman-only rules immediately on **batched** subtitle cues | **Google AI Studio / Gemini Free:** `gemini-3.5-flash-lite`/`3.1-flash-lite` (~15 RPM / ~500 RPD), Flash (~5 RPM / ~20 RPD; live limits in AI Studio console). **Groq Free:** 10 RPM / 100 RPD & 200K TPD (effective 14 Dec 2026; `qwen/qwen3.8-27b`, `gpt-oss-120b`). **OpenRouter `:free`:** 20 RPM / 50 RPD (counted per request, not per token). **A full 400-cue anime episode batched at 25 cues/request takes only ~16 requests!** | **BEST IMMEDIATE WORKFLOW (Phase A)** |
| **2. Manual Kaggle Notebooks Training from Android Chrome** | **$0** (free phone verification required) | **Yes (moderately)** — Kaggle's **"Save & Run All"** runs headless in the cloud even when you lock your Samsung A32 4G (unlike Colab, which drops when Android suspends Chrome tabs!) | **Currently domain-limited** — our 9,825 clean rows are 99.7% voice-assistant commands (`Hinglish-TOP`), NOT anime dialogue; training now without anime dialogue data yields robotic anime subs | **Kaggle Free:** ~30 GPU hrs/week (`GPU T4 x2`, 2×16 GB VRAM; P100 retired 15 Sep 2026), 12-hour max session, 20 GB saved disk. **Google Colab Free:** unpublished dynamic T4 limits, idle disconnects kill mobile sessions. | **BEST PHASE B WORKFLOW** (once we accumulate 500–2,000 reviewed anime dialogue lines via Phase A!) |
| **3. Existing Compact Pretrained Models (`findnitai/t5-hinglish-translator`, local Android weights)** | **$0** | Technically runnable on Kaggle CPU/GPU, **poor on Samsung A32 4G** (Helio G80, 4–8 GB RAM) | **Poor** — `findnitai/t5-hinglish-translator` has scrambled tokenizer IDs (`Loss: 2.71`), zero context/gender awareness, and voice-command bias; un-finetuned `mt5-small` does not output Hinglish | Cannot run 7B+ LLMs locally on Helio G80; compact T5 checkpoints lack multi-turn anime dialogue capability | **Do NOT use as primary translator** |
| **4. CPU-Only Development Inside Arena Agent Mode** | **$0** | **Yes** — 100% automated here and pushed to GitHub | Builds deterministic conditioning, `.srt`/`.vtt` batching, Roman purity enforcement, gender grammar auditing, dataset curation & tests — **cannot generate neural translations itself** | 2 vCPU / 3.74 GiB RAM / no GPU / no external LLM or HF egress | **ESSENTIAL BACKBONE** (pairs directly with Option 1 & later Option 2) |

### 5.3 Recommended Concrete Zero-Laptop, $0 Workflow (Two-Phase)

1. **Phase A (Start Today — Real Anime Subtitles + Clean Gold Data Accumulation, $0, Android Only):**
   - **Arena Agent Mode (here):** Run `scripts/anime_subtitle_workflow.py prepare` on any anime `.srt`/`.vtt` episode to split it into ~14–18 compact **25-cue prompt batches** enriched with locked character genders, episode continuity context, and 7-axis pragmatic hints.
   - **You on Samsung A32 4G (Android Chrome — zero coding, zero credit card):** Open **Google AI Studio (`aistudio.google.com`)** in Chrome (or run a free Gemini/Groq API script via Termux/Kaggle), feed each 25-cue batch (`batch_01_prompt.txt` ...), and save the returned JSON array.
   - **Arena Agent Mode (here):** Run `scripts/anime_subtitle_workflow.py assemble` to enforce **100% Roman-only script purity**, audit **Hindi/Hinglish gender agreement** for every locked character, verify cue alignment, build the player-ready `.srt`, and save reviewed pairs into a clean anime dialogue gold dataset.
2. **Phase B (Later — Free Custom Model Training on Kaggle T4 x2 from Android):**
   - Once Phase A + human review accumulates **500–2,000+ real anime dialogue pairs** (plus external licensed `ai4bharat_in22_conv` / `google_dakshina_hi` imported directly inside Kaggle), we push a single clean training script to GitHub; you open Kaggle in Chrome on your Samsung A32 4G, clone our repo, select **`GPU T4 x2`**, tap **`Save & Run All`**, lock your phone, and Kaggle trains and saves a compact LoRA/mT5 checkpoint within its free 30 GPU hrs/week quota.

