# English → Roman Hinglish Dataset Audit Report

**Audit Date:** 2026-12-04 (Addendum completed with file-level primary-source verification)  
**Auditor Environment:** Arena Debian 12 sandbox (`github.com`, `api.github.com`, `codeload.github.com`, `pypi.org` reachable from shell; `huggingface.co`, `statmt.org`, `drive.google.com`, `zenodo.org`, `data.mendeley.com`, `aclanthology.org`, `arxiv.org`, `ritual.uh.edu` blocked from shell egress and inspected directly via primary-source file/API fetch).

> **Policy:** No dataset is marked `APPROVED` without verified license evidence and actual file-level inspection. Declared aggregator or derivative licenses (e.g., `Apache-2.0` on `findnitai`, or `CC-BY-4.0` on `HinGE` over `CC-BY-NC-4.0` IITB sources) do **not** automatically clear upstream copyleft, non-commercial, or unverified rights.

---

## Master Summary Table

| Dataset / Resource | Primary URL | Verified License & Conflicts | Direction & Script | File-Level Verified Rows & Splits | Human vs. Algorithm vs. LLM | Sandbox Shell Download | Audit Status |
|---|---|---|---|---|---|---|---|
| **A. `findnitai/english-to-hinglish`** | https://huggingface.co/datasets/findnitai/english-to-hinglish | **CONFLICT:** Declares `Apache-2.0`, but aggregates `CC-BY-SA-3.0`, `GFDL`, `CC-BY-4.0`, and IITB `CC-BY-NC-4.0` | Mixed (`en → hi-Latn` + reversed PHINC `hi-Latn → en`); Roman + Devanagari danda (`।`) leaks | `189,102` rows (`train` only, `27.1 MB` Parquet) | Unreliable `source` flag (`source: 1` contains severe MT errors) | No (`huggingface.co` blocked) | **REJECTED** |
| **B. CMU Hinglish DoG (`festvox/cmu_hinglish_dog`)** | https://huggingface.co/datasets/festvox/cmu_hinglish_dog | Card YAML: `CC-BY-SA-3.0`, `GFDL` (card body `[More Information Needed]`; English GitHub repo has no `LICENSE`) | `en ↔ hi-Latn` (multi-turn movie chat); Roman Hinglish | `9,962` rows (`8,060` train / `942` val / `960` test; `1.04 MB` download / `3.91 MB` Parquet) | Crowdsourced human translations (with noisy/MT-like rows & `519` exact train duplicates) | No (`huggingface.co` blocked; GitHub repo is English-only) | **APPROVED_WITH_RESTRICTIONS** |
| **C. WMT 2022 MixMT** | https://www.statmt.org/wmt22/code-mixed-translation-task.html | **No standalone commercial license**; inherits HinGE (IITB `CC-BY-NC-4.0` conflict) & PHINC (`CC-BY-4.0`) | Subtask 1 (M2CM): `(en + hi-Deva) → hi-Latn`; Subtask 2 (CM2M): `hi-Latn → en` | Subtask 1 train/val = HinGE (~2k); Subtask 2 train = PHINC (`13,738`); Hidden eval = `500` val + `1,500` test per subtask (4 CSVs on Drive) | Organizer files separate human pickles vs. WAC/PAC CSVs; participant augmentations are strictly separate external resources | No (Drive / Zenodo / statmt blocked) | **RESEARCH_ONLY** |
| **D1. CALCS 2021 / LinCE (`eng-hinglish`)** | https://arxiv.org/abs/2202.09625 & https://code-switching.github.io/2021 | **Research Only** (LinCE portal terms); wraps CMU Hinglish DoG | `en → hi-Latn`; Roman Hinglish | `9,962` rows (`8,060` train / `942`–`960` dev/test — note Table 1 swaps 960/942 vs. CMU DoG & `2021.calcs-1.6`) | **100% identical to CMU Hinglish DoG** (stripped of `docIdx`/`uid`/`utcTimestamp` metadata) | No (`ritual.uh.edu` unreachable) | **RESEARCH_ONLY** |
| **D2. HinGE (`LingoIITGN/HinGE`)** | https://huggingface.co/datasets/LingoIITGN/HinGE | **UNRESOLVED CONFLICT:** HF card declares `CC-BY-4.0`, but source sentences come verbatim from IITB Parallel Corpus (`CC-BY-NC-4.0`) without sub-corpus provenance | `(en + hi-Deva) → hi-Latn`; Roman Hinglish target + Devanagari Hindi source | `1,976` rows in `HinGE.csv` (`1.59 MB`, 9 cols, `train` only) → `4,803` human refs + `3,952` rule-based WAC/PAC outputs | Cleanly separated: `Human-generated Hinglish` (list of 2–8 human refs) vs. `WAC` & `PAC` (rule-based algorithmic, rated 1–10) | No (`huggingface.co` blocked) | **RESEARCH_ONLY** |
| **E. PHINC (`LingoIITGN/PHINC`)** | https://huggingface.co/datasets/LingoIITGN/PHINC & https://zenodo.org/records/3605597 | **`CC-BY-4.0`** (verified on HF card; Twitter/X social media PII/noise caveats) | **`hi-Latn → en`** (REVERSE of target direction!) | `13,738` rows in `PHINC.csv` (`2.13 MB`, 2 cols; Zenodo `md5:8d423e1a34abf6a936c79fe7aa0727d6`) | Human-authored Hinglish tweets + human English translations (54 annotators; noisy) | No (`huggingface.co` & Zenodo blocked) | **APPROVED_WITH_RESTRICTIONS** (Analysis ONLY — never reverse for training) |
| **F. Google Research `Hinglish-TOP-Dataset`** | https://github.com/google-research-datasets/Hinglish-TOP-Dataset | **`Apache-2.0`** (verified directly in `LICENSE.md`) | `en → hi-Latn`; Roman Hinglish | Human: **`10,896` raw rows** (`train`/`val`/`test` TSVs, `3.15 MB`) → **`9,797` clean unique**; Synthetic CST5: ~`170k` (`48.9 MB`, separate file) | Strictly separated by directory (`Human Annotated Data/` vs. `Synthetically Generated Data/`) | **Yes** (`github.com` reachable — imported & verified!) | **APPROVED_WITH_RESTRICTIONS** (Task-oriented voice-assistant domain) |
| **G. `lingo-iitgn/COMI-LINGUA`** | https://github.com/lingo-iitgn/COMI-LINGUA | **DISCREPANCY:** GitHub/badge says `CC-BY-SA-4.0`; README says `CC-BY-4.0` | News Devanagari+English → English / formal Romanized Hindi | `181,463` rows across 6 tasks (`MT_train.csv` `61 MB`, `MT_test.csv` `11.6 MB`) | LLM-generated (`Llama 3.3 70B`) + manually refined | Yes (`github.com`, excluded) | **UNVERIFIED** |
| **H. Mendeley Hinglish Language Corpus v3** | https://data.mendeley.com/datasets/vdtcp2yt9n/3 | `CC-BY-4.0` (Mendeley page) | **Unpaired, unaligned** noisy text (NO aligned `en → hi-Latn` pairs; includes `508 KB` Bhojpuri file) | 8 `.txt` files (`1.4 MB` zip / `~5.48 MB` uncompressed; `~1.84 MB` verbatim duplicate files) | **Unlabeled mix** of ChatGPT/Gemini/Claude/Groq/DeepSeek LLM outputs & claimed manual text (zero separation) | No (`data.mendeley.com` blocked; all 8 files fetched & inspected) | **REJECTED** |
| **I. Jawahar et al. (`2021.calcs-1.6`)** | https://aclanthology.org/2021.calcs-1.6/ | Research paper (ACL Anthology; no standalone dataset release) | Synthetic code-mixing method (CMDR) from 17.2M OPUS En–Hi bitext | Method paper; evaluated on CALCS 2021 (`8,060`/`942`/`960`, deduplicated to `7,541` train) | Algorithmic n-gram swapping via word2vec (best variant outputs Devanagari, not Roman!) | N/A (paper audited) | **RESEARCH_REFERENCE_ONLY** (Method NOT suitable for natural Roman Hinglish) |

---

## Addendum Shortlist Deep-Dive: File-Level Primary-Source Verification

### 1. HinGE (`LingoIITGN/HinGE`) — Resolving the `CC-BY-4.0` vs. IITB `CC-BY-NC-4.0` Conflict

**Primary Sources Inspected Directly**
- HF file tree: `https://huggingface.co/datasets/LingoIITGN/HinGE/tree/main`
- HF card: `https://huggingface.co/datasets/LingoIITGN/HinGE/raw/main/README.md`
- HF metadata API: `https://datasets-server.huggingface.co/info?dataset=LingoIITGN/HinGE`
- Actual CSV payload: `https://huggingface.co/datasets/LingoIITGN/HinGE/resolve/main/HinGE.csv`
- Paper: `https://aclanthology.org/2021.eval4nlp-1.20.pdf` (Srivastava & Singh, Eval4NLP 2021)
- Upstream IITB official portal & HF card: `https://www.cfilt.iitb.ac.in/iitb_parallel/` and `https://huggingface.co/datasets/cfilt/iitb-english-hindi/raw/main/README.md`

**Actual File-Level Evidence**
- **Exact downloadable file:** `HinGE.csv` — `1,591,630` bytes (`1.59 MB`), single split `train`, **`1,976` rows** (`num_examples: 1976` verified via Hugging Face datasets-server API; paper text mentions `1,978` in Sec. 2 and `1,976` in Table 1; the actual file contains `1,976` rows).
- **Exact 9 columns (verified from CSV header):**
  1. `English` (`string`) — English source sentence from IITB Parallel Corpus
  2. `Hindi` (`string`) — Parallel Devanagari Hindi sentence from IITB Parallel Corpus
  3. `Human-generated Hinglish` (`string` containing a Python-stringified list of 2–8 human Hinglish references per row, totaling `4,803` human Hinglish sentences across `1,976` pairs)
  4. `WAC` (`string`) — Word-Aligned Code-mixing algorithmic output (`1,976` sentences)
  5. `WAC rating1` (`int64`, 1–10)
  6. `WAC rating2` (`int64`, 1–10)
  7. `PAC` (`string`) — Phrase-Aligned Code-mixing algorithmic output (`1,976` sentences)
  8. `PAC rating1` (`int64`, 1–10)
  9. `PAC rating2` (`int64`, 1–10)
- **Human vs. Algorithmic vs. LLM Breakdown:**
  - **Human-generated:** `4,803` Roman Hinglish sentences (5 annotators, ≥2 unique references per pair; annotators were explicitly restricted to reusing words from the parallel En/Hi source sentences).
  - **Algorithm-generated:** `3,952` sentences (`1,976` WAC + `1,976` PAC) using Embedded-Matrix substitution with a 152,821-entry dictionary (CFILT + jankaribook + GIZA++ + VecMap + YAKE + Indic transliteration). The authors explicitly state in Sec. 3 that **noise in WAC/PAC is intentional** to benchmark metrics across low- and high-quality outputs (verified directly in CSV rows: e.g., `"server se kanekt kar raha hai , wait intjar karen"` [rated 5, 5], `"file phir lod karne men remote"` [rated 5, 6]).
  - **LLM-generated:** `0`.
- **Actual Domain Observed in `HinGE.csv`:** Formal legislative/government documents (`"It was presented to the Legislative Council in 1856..."`, `"In the year 1985-86, the erstwhile Ministry of Welfare was bifurcated..."`), GNOME/KDE desktop UI strings (`"Connecting to the server, please wait..."`, `"The game has no solution. Undo or start again."`, `"Failed to load remote file."`), veterinary/agricultural bulletins (`"cessation of rumination , and drop in milk yield"`), and Tanzil/judicial/encyclopedic text. **Not conversational movie/anime/subtitle dialogue.**

**Resolution of the License Discrepancy (`CC BY 4.0` vs. `CC BY-NC 4.0`)**
1. `LingoIITGN/HinGE/raw/main/README.md` declares `license: cc-by-4.0` and simultaneously admits: *"English, Hindi: The parallel source sentences from the IITB English-Hindi parallel corpus."*
2. Primary-source inspection of **both** `https://www.cfilt.iitb.ac.in/iitb_parallel/` and `https://huggingface.co/datasets/cfilt/iitb-english-hindi/raw/main/README.md` proves verbatim:
   > *"This work is licensed under a Creative Commons Attribution-NonCommercial 4.0 International License (`CC BY-NC 4.0`). The corpora we compiled from other sources are available under their respective licenses."*
3. Furthermore, IITB Parallel Corpus compiles **20 distinct upstream sub-corpora** (GNOME, KDE4, Tanzil, Tatoeba, OpenSubs2013, HindEnCorp, WordNet, Mahashabdkosh, TED talks, Judicial I/II, 4 sets of Indian Government websites, Wiki Headlines, and Gyaan-Nidhi book translations). **`HinGE.csv` does not retain IITB sub-corpus source IDs**, nor does it publish any written commercial relicensing waiver from CFILT / IIT Bombay.
4. **Unresolved Rights Verdict:** Under Creative Commons licensing law, a downstream derivative (`HinGE`) cannot strip a NonCommercial (`NC`) restriction from verbatim copied upstream works (`English`/`Hindi` source sentences from IITB) without upstream permission or proving each sampled sentence originated from a permissively licensed IITB sub-corpus. Therefore, `CC-BY-4.0` on Hugging Face is **only legally clear for the newly authored annotations**, leaving an **unresolved commercial rights conflict** on the parallel source sentences.

**Overlap, Suitability & Import Decision**
- **Overlap:** `0%` overlap with `hinglish_top_human` (voice queries) or `festvox/cmu_hinglish_dog` (movie chat); **100% overlap** with WMT 2022 MixMT Subtask-1 training/validation files and ingested inside `findnitai/english-to-hinglish`.
- **Suitability:** Suitable ONLY for **academic/research multi-reference evaluation methodology** (specifically the human-generated multi-reference column; never train on intentionally noisy WAC/PAC columns). Unsuitable for commercial training or conversational subtitle style.
- **Decision:** **`RESEARCH_ONLY`** — **DO NOT import into approved training data.**

---

### 2. CALCS 2021 (`arXiv:2202.09625`) — Verification Against CMU Hinglish DoG

**Primary Sources Inspected Directly**
- Overview paper: `https://arxiv.org/pdf/2202.09625.pdf` (Chen, Aguilar, Srinivasan, Diab & Solorio, 2022)
- Winning team paper: `https://aclanthology.org/2021.calcs-1.6.pdf` (Jawahar et al., CALCS 2021)
- CMU Hinglish DoG HF metadata & rows: `https://datasets-server.huggingface.co/info?dataset=festvox/cmu_hinglish_dog` and `.../first-rows?dataset=festvox/cmu_hinglish_dog&config=default&split=train`

**Verification of 100% Identity with CMU Hinglish DoG**
- `arXiv:2202.09625` Section 4.1 explicitly confirms verbatim:
  > *"The CMU Document Grounded Conversations Dataset (Zhou et al., 2018) contains a set of conversations between users, with each conversation being grounded in a Wikipedia article about a particular movie. A subset of this dataset is translated into Hinglish (code-switched Hindi-English) and is available as the CMU Hinglish Document Grounded Conversations Dataset (Gupta et al., 2019). The English sentences from the former dataset and their corresponding Hinglish translations make up the parallel corpus used for our current task... We use the same train/dev/test splits as originally created by Zhou et al. (2018)."*
- **Exact split-size comparison:**
  - `festvox/cmu_hinglish_dog` (verified from HF Parquet metadata): **`train = 8,060`**, **`validation = 942`**, **`test = 960`** (total = **`9,962`**).
  - `2021.calcs-1.6` (Jawahar et al., Sec. 3, using the official CALCS files): **`train = 8,060`**, **`validation = 942`**, **`test = 960`** (total = **`9,962`**).
  - `arXiv:2202.09625` Table 1: reports `Train = 8,060`, `Dev = 960`, `Test = 942` (total = **`9,962`** — a minor table column swap between 942 and 960; the underlying dataset is identical).
- **Internal duplicate discovery:** Jawahar et al. (`2021.calcs-1.6`, Sec. 5.1 & Footnote 5) report that exact source+target deduplication of the `8,060` training rows yields `7,000 + 541 = 7,541` unique pairs — proving **`519` exact duplicate rows inside CMU Hinglish DoG's training split alone** (e.g., `"hi" → "hi"`, `"yes" → "han"`, `"it is" → "it is"`, verified directly in `festvox/cmu_hinglish_dog` rows 0, 6, 7!).
- **Metadata loss in CALCS 2021:** CALCS 2021 flattens the dataset to single-reference `en → hi-Latn` lines (with newlines/tabs and usernames removed), **discarding** `docIdx`, `wikiDocumentIdx`, `uid`, `user2_id`, `utcTimestamp`, and `rating` that `festvox/cmu_hinglish_dog` retains for multi-turn conversation grouping!
- **Overlap & Import Decision:** **100% duplicate overlap with CMU Hinglish DoG (`0` new unique rows)**, distributed under stricter LinCE **Research-Only** portal terms.
- **Decision:** **`RESEARCH_ONLY`** — **DO NOT import / NEVER double-count with CMU Hinglish DoG.** If CMU Hinglish DoG is later acquired externally under `CC-BY-SA-3.0` compliance, always import `festvox/cmu_hinglish_dog` directly to retain conversation `docIdx` grouping and avoid leak-prone flat lines.

---

### 3. WMT 2022 MixMT (`statmt.org/wmt22/code-mixed-translation-task.html`)

**Primary Sources Inspected Directly**
- Task page: `https://www.statmt.org/wmt22/code-mixed-translation-task.html`
- Findings paper: `https://www.statmt.org/wmt22/pdf/2022.wmt-1.74.pdf` (Srivastava & Singh, WMT 2022)
- Actual Google Drive organizer files fetched directly:
  - Subtask-1 Human Train (`1-4zFyGA7K3c4P_y_f2mVpI8cGX5ZQXyJ`)
  - Subtask-1 Human Val (`1-6A8npkSKYvGG258L4R7VQkS9X1tvAYh`)
  - Subtask-1 Synthetic Train (`1Ufq6MVt4wo2DLI-zjlf6aLHL-kbBMmus`)
  - Subtask-1 Synthetic Val (`18n7TrnGQFsqDmG15zn-WQpWh5mjR0KDu`)
  - Hidden Eval Folder (`https://bit.ly/3UZLdFm` → `https://drive.google.com/drive/folders/1bdNArKeZOuoCyistDMpCo1jtNRllEu5q`)

**Actual File-Level Evidence (Organizer Files vs. Participant Augmentations)**

1. **Original WMT 2022 Organizer Training & Validation Files:**
   - **Subtask 1 (M2CM — Monolingual `En + Hi-Deva` → `hi-Latn`):**
     - **Human Train & Val (`1-4zFyGA...`, `1-6A8npk...`):** Stored as **raw Python protocol-3 pickle dicts** (`dict[english_sentence, list[hinglish_sentences]]`) — NOT CSVs! (Security warning: never unpickle untrusted files without inspection.) Inspection of keys confirms **100% overlap with HinGE / HinglishEval** (verbatim IITB sentences from GNOME/KDE UI, Tanzil Quran, TED Talks, Judicial/Constitution, Mahashabdkosh).
     - **Synthetic Train (`1Ufq6MVt...`):** CSV with 5 columns: `English,Hindi,Hinglish,Average rating,Disagreement` — verbatim HinGE WAC/PAC outputs. Actual file inspection revealed **Devanagari digits/letters leaked into Roman Hinglish** (`"tumhen २०११ ka ted prize mil gaya hai"`, `"jab aap ऑnlain ho dhanyvad!"`), **CJK mojibake in source** (`"other bank葉he Annihilation of self"`), and broken word-swaps (`"aapki refuse ko dekhne ke lie unhen permission mat den"`).
     - **Synthetic Val (`18n7TrnG...`):** CSV with 3 columns: `English,Hindi,Hinglish` (broken WAC/PAC outputs such as `"store se ek persona ko failed to remove s"`).
   - **Subtask 2 (CM2M — `hi-Latn` → `En`):**
     - Training file is **100% PHINC** (`13,738` pairs, Zenodo record `3605597`) — reverse direction!
   - **Original Hidden Evaluation Folder (`1bdNArKeZOuoCyistDMpCo1jtNRllEu5q`):** Verified exact 5 files on Google Drive:
     - `M2CM_val.csv` (`139 KB`, `500` samples) — Subtask 1 validation (`En` + `Hi-Deva` sources → `hi-Latn` target)
     - `M2CM_test.csv` (`424 KB`, `1,500` samples) — Subtask 1 test (`En` + `Hi-Deva` sources → `hi-Latn` target)
     - `CM2M_val.csv` (`108 KB`, `500` samples) — Subtask 2 validation (`hi-Latn` → `En`)
     - `CM2M_test.csv` (`317 KB`, `1,500` samples) — Subtask 2 test (`hi-Latn` → `En`)
     - `WMT_2022_report _MixMT.pdf` (`117 KB`)
   - **Source-Language Distinction Rule (Subtask 1):** Subtask-1 provides **both** English (`en`) and Devanagari Hindi (`hi-Deva`) source sentences. For our strictly `en → hi-Latn` objective, **only the `English` source column** may ever be projected as input (never concatenate or feed `Hindi` Devanagari as a source feature, because our inference engine receives English-only text/subtitles).

2. **Participant-Generated & External Augmented Datasets (Strictly Separate from Original WMT Data):**
   Per `2022.wmt-1.74.pdf` Section 3 & Table 4, **6 of 7 teams** were unconstrained on M2CM and generated external/synthetic corpora that are **NOT** part of official WMT 2022 MixMT:
   - **CNLP-NITS-PP:** Samanantar + transliterated word-aligned synthetic pairs
   - **DC:** IIT-B parallel corpus + Matrix Language Theory synthetic pairs
   - **Gui:** IIT-B + Dakshina vocab reduction; Salesken.AI OPUS-MT on Samanantar
   - **MUCS:** Samanantar + transliteration synthetic data
   - **NICT:** Samanantar + min-max word alignment synthetic data
   - **SIT-NMT:** Kaggle Hi-En, MUSE, CMU DoG, CALCS'21, WMT'14, MTNT, plus **Tatoeba & Sentiment140 back-translated using Google Translate** (incompatible with our project's strict no-Google-Translate policy!)
   - **UEDIN:** Samanantar back-translation + aligned augmentation

**License, Overlap & Import Decision**
- **License:** No standalone commercial license on the task page or Google Drive folder; training splits inherit HinGE (IITB `CC-BY-NC-4.0` conflict) and PHINC (`CC-BY-4.0`).
- **Overlap:** Subtask-1 train/val = **100% HinGE** (`0` new training rows); Subtask-2 train = **100% PHINC** (`0` new rows); only `M2CM_val.csv` (`500`) + `M2CM_test.csv` (`1,500`) are distinct hidden eval files.
- **Suitability:** **Benchmark evaluation reference only** (`M2CM_val`/`M2CM_test` English-source projection, strictly outside training, and only for non-commercial research evaluation unless formally licensed).
- **Decision:** **`RESEARCH_ONLY`** — **DO NOT import into approved training data.**

---

### 4. Mendeley Hinglish Language Corpus v3 (`10.17632/vdtcp2yt9n.3`)

**Primary Sources Inspected Directly**
- Dataset landing page: `https://data.mendeley.com/datasets/vdtcp2yt9n/3` (Published 24 June 2024, Version 3, Contributor: Puneet Arora, License: `CC BY 4.0`)
- **All 8 actual downloadable `.txt` files fetched and inspected directly** from Mendeley's public S3 endpoints!

**Actual File-Level Evidence (All 8 Files Inspected)**

| File Name | Size | Script / Language Found | Structural & Quality Defects Observed Directly in File |
|---|---:|---|---|
| `Bhojpuri + English Sentences` | `508 KB` | Romanized Hindi news + Python tuples + **Bhojpuri** | Starts with a Romanized Hindi political news snippet (Chandrababu Naidu / Modi), followed by raw Python tuple syntax `("Love", "Pyaar"), ...`, followed by **Bhojpuri** (`"Ka haal ba?"`, `"Hum thik bani"`, `"Tohaar naam ka ha?"`) — **wrong language!** |
| `Dataset1.txt.txt` | `420 KB` | Mixed Roman Hinglish + pure English essays + Markdown | Unpaired LLM essays with literal prompt artifact `"(999 words)"` inside sentences, Markdown bold keyword stuffing (`**dukhi**`, `**dismal**`, `**sigh**`, `**forlorn**`), prompt headers (`"Keywords: Why nuclear weapons bring peace..."`), hallucinated words (`"gayihi"`, `"ekdum hi nimhans ho gaya tha"`). |
| `Hinglish_data3.txt` | `422 KB` | Same as `Dataset1.txt.txt` | **Near-identical duplicate of `Dataset1.txt.txt`** (identical opening paragraphs, identical 54 chunks, same `(999 words)` & `**bold**` artifacts). |
| `Hinglish_Data4.txt` | `371 KB` | **Mixed Roman + Devanagari** + asterisks + parenthetical glosses | Severe LLM corruption: `Yudh (war) ki chaaon (shadow) mein zindagi (life) mushkil (difficult) ho jati hai* (jati hai)`, mixed Devanagari (`होती`, `का`, `आसान`, `dostों`, `लाते`, `फैलती है`, `खुद`, `घटनाओं`), followed by unaligned English summaries. |
| `Hinglish_data5.txt` | `724 KB` | Roman Hinglish + Markdown + prompt leakage | Literal LLM meta-text (`"Here's a 666-word multi-user debate in Hinglish, incorporating the given purpose, topics, and keywords:"`), forced unnatural bold keyword stuffing (`**badtameez** yudh`, `**dhinchak** life`, `**mauj-mastii**`). |
| `Hinglish_data6.txt` | `193 KB` | **Mixed Roman + Devanagari** + raw LLM prompts + glosses | Contains **verbatim prompt instructions dumped into the data** (`"Write in (999 words) Hinglish based on the following purpose, topics and keywords... Purpose of Composition : [...]"`), Devanagari (`Yeh कैसी Trendy Jhagda?`), inline English glosses in parentheses. |
| `HinglishData7.txt` | `1.42 MB` | **Mixed Roman + Devanagari + Perso-Arabic/Urdu** + glosses | Starts with truncated line `"Duniya Dil Ki Zameen Hai: A Vi"`; mixes **Devanagari** (`जगह`, `होता है`, `कहानी`, `नहीं है`, `ला सकती है`), **Perso-Arabic/Urdu** (`پیچھے`), Indonesian/Malay hallucination (`"anugerah"`), and parenthetical word glosses (`Vishwas (trust)`, `respect (respect)`, `suffering (suffering)`). |
| `Hinglish_Dataset5.txt` | `1.42 MB` | Same as `HinglishData7.txt` | **100% verbatim duplicate of `HinglishData7.txt`** (identical byte size `1.42 MB`, identical 182 chunks, identical truncated first line!). |

**Critical Findings**
1. **NO aligned English → Hinglish sentence pairs:** The dataset is an unpaired dump of LLM-generated essays/debates plus a malformed Bhojpuri/Hindi Python tuple file.
2. **Zero Human vs. LLM Separation:** Despite the title (*"A Blend of Synthetically Generated and Manually Written Sentences"*), **no file, column, or metadata separates manually written text from ChatGPT/Gemini/Claude/Groq/DeepSeek LLM outputs**; in practice, inspected files are overwhelmingly uncleaned LLM prompt dumps.
3. **Severe Script, Language & Duplicate Pollution:** ~`1.84 MB` of the ~`5.48 MB` uncompressed files are verbatim duplicate files; texts mix Roman, Devanagari, and Urdu scripts plus Bhojpuri, raw prompts, markdown syntax, and unnatural parenthetical glosses.
4. **Suitability:** **Unsuitable for training, validation, testing, AND unsuitable even as unpaired Hinglish style data** — training a style model or lexicon on this corpus would inject prompt artifacts, Devanagari/Urdu script contamination, unnatural English-essay phrasing, and hallucinated vocabulary.
- **Decision:** **`REJECTED`** — **DO NOT import.**

---

### 5. PHINC (`LingoIITGN/PHINC` / Zenodo `3605597`)

**Primary Sources Inspected Directly**
- HF file tree & metadata API: `https://huggingface.co/datasets/LingoIITGN/PHINC/tree/main` and `https://datasets-server.huggingface.co/info?dataset=LingoIITGN/PHINC`
- Actual CSV payload: `https://huggingface.co/datasets/LingoIITGN/PHINC/resolve/main/PHINC.csv`
- Official Zenodo archive: `https://zenodo.org/records/3605597`

**Actual File-Level Evidence**
- **Exact downloadable files:**
  - Hugging Face: `PHINC.csv` (`2,125,039` bytes / `2.13 MB`), single split `train`, **`13,738` rows**.
  - Zenodo (`v1`, Jan 12, 2020): `English-Hindi code-mixed parallel corpus.csv` (`2.1 MB`, `md5:8d423e1a34abf6a936c79fe7aa0727d6`).
- **Exact 2 columns (verified from CSV header):** `Sentence` (Roman Hinglish source tweet), `English_Translation` (human English translation).
- **Direction & Provenance:** Strictly **`hi-Latn → en`** (human-authored Hinglish social media tweets translated into English by 54 human annotators; `0` synthetic/LLM rows).
- **Defects Verified Directly in `PHINC.csv` Rows 1–50:**
  - Pure English tweets with no Hindi (`@someUSER i'm in hawaii at the moment...`).
  - UTF-8 mojibake (`â€”`, `wâ€¦ise`).
  - Mangled `@mentions` and URLs in English translations (`@LoKarDi_RT` → `@Lokardi_ rat`, `@GhantaGuy` → `@Gantagay`, `@aanchalator` → `@Chonchlor`, `bhaiyapic.twitter.com/FvLEv3onxZ` → `Twitter.com/ Favlave 3xx`).
  - Missing/corrupted translation row (`@mamtan14 didi abhi apni me time hai ,)`).
  - Unnatural/broken English targets (`"didnt he saw your pic"`, `"he would had a breakup once again"`), plus profane/political tweets.
- **Critical Rule:** **NEVER reverse PHINC (`hi-Latn → en` → `en → hi-Latn`) and label it as human-authored English-to-Hinglish training data.** Reversing noisy, ungrammatical English translations into inputs paired with Twitter-slang targets corrupts both source distribution and provenance honesty.
- **Overlap:** `0%` overlap with `hinglish_top_human` or CMU Hinglish DoG; **100% overlap** with WMT 2022 MixMT Subtask 2 and ingested (reversed!) inside `findnitai/english-to-hinglish`.
- **Suitability:** **Style/lexicon/code-switching pattern analysis ONLY** (after stripping `@handles`, URLs, mojibake, and profanity). Not approved for `en → hi-Latn` supervised training, validation, or testing.
- **Decision:** **`APPROVED_WITH_RESTRICTIONS`** (`import_allowed_by_default=False`).

---

### 6. Synthetic Code-Mixing Research (`aclanthology.org/2021.calcs-1.6/`)

**Primary Source Inspected Directly**
- Full paper read completely (all 6 chunks): `https://aclanthology.org/2021.calcs-1.6.pdf` — *Exploring Text-to-Text Transformers for English to Hinglish Machine Translation with Synthetic Code-Mixing* (Ganesh Jawahar, El Moatez Billah Nagoudi, Muhammad Abdul-Mageed & Laks V.S. Lakshmanan, UBC, CALCS 2021).

**Method Audited (CMDR — Code-Mixing from Distributed Representations)**
1. Requires a massive parallel English–Hindi bitext (`17.2M` OPUS En–Hi bitexts, Hindi in native Devanagari script).
2. Builds `cumulative-ngrams(n, x_i, y_i)` per bitext pair, shuffles English and Hindi n-grams into synthetic bag-of-ngrams sequences, and trains `word2vec` to induce cross-lingual n-gram embeddings.
3. Replaces `num-substitutions ∈ {1, 2, 3}` English n-grams in an English sentence with their nearest Hindi n-gram neighbor from word2vec, optionally romanizing each replaced n-gram in isolation with Aksharamukha.
4. Uses **2-stage curriculum learning** on mT5: Stage 1 pre-finetune on synthetic data (max 5 epochs) → Stage 2 fine-tune on gold Hinglish data (max 50 epochs), reaching `12.67` BLEU (#1 on CALCS 2021).

**Suitability & Reproducibility Evaluation for Our Project**
- **Why we DO NOT implement a separate CMDR synthetic generator right now:**
  1. **Best-performing variant outputs Devanagari, not Roman Hinglish:** Table 4 of the paper proves `CMDR-trigram (native Devanagari)` scored `12.67` BLEU, while every Romanized variant **consistently degraded** (`12.25` → `12.08` → `12.05`). The authors explicitly note in Sec. 5.3 & Sec. 6 that context-free word/n-gram Romanization is noisy and error-prone.
  2. **Violates Hindi-matrix (SOV) conversational grammar:** CMDR replaces 1–3 English n-grams inside English SVO sentence structure (lexical swapping). That directly contradicts our project's core requirement: natural Hinglish uses Hindi grammar/syntax (SOV) with natural English vocabulary, NOT random English-to-Hindi word swapping.
  3. **Known grammatical gender errors:** Even after Stage-2 fine-tuning on gold data, the authors' manual inspection (Sec. 5.4, Table 3) found **24% grammatical errors** (specifically Hindi grammatical gender like `ka` vs. `ki`) and **12% semantic errors**.
  4. **Resource & licensing constraints:** Faithful reproduction requires `17.2M` OPUS En–Hi bitexts + `word2vec` training + Aksharamukha + GPU mT5 curriculum training (infeasible in a 3.7 GB RAM, zero-GPU, stdlib-only sandbox, and OPUS sub-corpora carry mixed licenses).
- **Valuable Lessons Adopted for Future GPU Training (Without Implementing CMDR):**
  1. **2-Stage Curriculum Learning:** Pre-finetune on synthetic/noisy data first, then fine-tune exclusively on clean human-reviewed gold data (`data/gold/`).
  2. **Avoid Mixing Multiple Noisy Synthetic Generators:** Table 4 proves naive combination degrades performance (`CMDR-unigram (roman) + PHINC` dropped to `11.58` BLEU; `ECT + CMDR` dropped to `12.27` BLEU). Keep `data/processed/`, `data/synthetic/`, and `data/gold/` strictly separated!

---

## Cross-Dataset Overlap & Deduplication Matrix

| Dataset | Hinglish-TOP (Human) | CMU Hinglish DoG | CALCS 2021 | HinGE | WMT22 MixMT | PHINC | `findnitai` | Mendeley v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hinglish-TOP (Human)** (`10,896` raw / `9,797` clean) | `1,085` internal exact/near dups removed | `0%` (disjoint domains) | `0%` | `0%` | `0%` | `0%` | Ingested (Source #1) | `0%` |
| **CMU Hinglish DoG** (`9,962` raw) | `0%` | `519` internal exact train dups (`2021.calcs-1.6` fn. 5) | **100% identical** | `0%` | `0%` (used by team SIT-NMT only) | `0%` | Ingested (Source #2) | `0%` |
| **CALCS 2021** (`9,962` raw) | `0%` | **100% identical** | — | `0%` | `0%` | `0%` | Via CMU DoG | `0%` |
| **HinGE** (`1,976` pairs) | `0%` | `0%` | `0%` | — | **100% of Subtask-1 train/val** | `0%` | Ingested (Source #3) | `0%` |
| **WMT22 MixMT** | `0%` | `0%` | `0%` | **100% of S1 train/val** | Only `M2CM_val/test` (`2,000`) distinct | **100% of S2 train** | Via HinGE & PHINC | `0%` |
| **PHINC** (`13,738` tweets) | `0%` | `0%` | `0%` | `0%` | **100% of S2 train** | — | Ingested reversed (Source #4) | `0%` |
| **Mendeley v3** (8 `.txt` files) | `0%` | `0%` | `0%` | `0%` | `0%` | `0%` | `0%` | `~1.84 MB` internal duplicate files |

---

## Previously Audited Datasets (Preserved Summary)

### Dataset A: `findnitai/english-to-hinglish` — **`REJECTED`**
- `189,102` rows (`train` only, `27.1 MB` Parquet), single struct `translation: {en, hi_ng, source}`.
- Declares `Apache-2.0` without clearing upstream `CC-BY-SA-3.0`/`GFDL` (CMU DoG), `CC-BY-NC-4.0` (IITB via HinGE), or reverse direction (PHINC).
- Verified `source: 1` rows contain severe literal MT/transliteration errors (`"rotten tomatoes"` → `"sada hua tomatoes"`, `"Wonder woman"` → `"aashchary hai ki mahila"`, `"Jaws"` → `"jabade"`), Devanagari danda (`।`), and ALL-CAPS.

### Dataset B: CMU Hinglish DoG (`festvox/cmu_hinglish_dog`) — **`APPROVED_WITH_RESTRICTIONS`**
- `9,962` rows (`8,060` train / `942` val / `960` test) with rich multi-turn movie chat metadata (`docIdx`, `wikiDocumentIdx`, `uid`, `utcTimestamp`, `rating`).
- First-rows verification confirms conversational Roman Hinglish (e.g., `"what moviie did you see"` → `"tumne konsi movie dekhi"`), alongside short untranslated turns (`"hi" → "hi"`, `"it is" → "it is"`) and `519` internal exact train duplicates.
- **Restrictions:** Must be downloaded outside sandbox (`huggingface.co` blocked), legally reviewed for `CC-BY-SA-3.0`/`GFDL` ShareAlike obligations, and cleaned/deduplicated via our pipeline (never combined with CALCS 2021).

### Dataset F: Google Research `Hinglish-TOP-Dataset` — **`APPROVED_WITH_RESTRICTIONS`** (Imported & Verified!)
- Verified `Apache-2.0` directly in `LICENSE.md`; downloaded via GitHub sparse checkout (`Human Annotated Data/` only: `3,168,361` bytes).
- **Measured pipeline results (`data/manifests/dataset_report.json`):**
  - Raw imported: `10,896` rows (`train`/`validation`/`test` TSVs)
  - Normalized: `4,309` rows repaired for tokenized punctuation spacing
  - Deduplicated: `1,037` exact duplicates + `48` near-duplicates quarantined (`9,811` kept)
  - Validated: **`9,797` clean unique human-authored rows** accepted (`14` quarantined: `11` excessive ALL-CAPS, `2` long identical untranslated copies, `1` UTF-8 mojibake)
- **Restriction:** Voice-assistant query domain (`context_type="query"`), not movie/anime conversational dialogue.

### Dataset G: `lingo-iitgn/COMI-LINGUA` — **`UNVERIFIED`**
- License conflict (`CC-BY-SA-4.0` GitHub/badge vs. `CC-BY-4.0` README) plus formal news-register LLM-assisted text (`Llama 3.3 70B` + manual edits). Excluded.

---

## Final Shortlist Acquisition Verdict & Next Steps Toward 100,000 Examples

1. **Immediate approved usable corpus on disk (verified, zero overlap, zero leakage):**
   - `hinglish_top_human`: **`9,797`** human-authored rows (`Apache-2.0`, voice-assistant queries)
   - `project_synthetic_v1`: **`28`** controlled synthetic dialogue/subtitle QC rows (`project-internal-synthetic`)
   - **Total unique usable rows today:** **`9,825`** (`7,861` train / `982` val / `982` test; `0` exact/group/near-duplicate leaks).
2. **Additional approved external source ready for offline import once acquired outside sandbox:**
   - `festvox/cmu_hinglish_dog`: `9,962` raw rows (~`8,500–9,000` estimated unique after removing `519+` exact duplicates and noisy turns), subject to `CC-BY-SA-3.0` ShareAlike compliance.
3. **Zero usable training rows added by the 6 addendum shortlist items** (because CALCS 2021 is a 100% duplicate of CMU DoG, HinGE & WMT22 MixMT inherit an unresolved IITB `CC-BY-NC-4.0` conflict, PHINC is reverse-direction only, Mendeley v3 is corrupted unpaired LLM/Bhojpuri dumps, and `2021.calcs-1.6` is a research paper whose lexical-swapping method is unsuitable for Roman SOV Hinglish).
4. **Strategic conclusion for reaching 100,000 conversational/subtitle examples:** Publicly available, license-clean, conversational `en → hi-Latn` parallel datasets max out at ~`18k–19k` unique rows total (`Hinglish-TOP` human + `CMU Hinglish DoG`). Reaching 100,000 high-quality conversational/subtitle/anime examples will require **purpose-built curation** (licensed/public-domain English subtitle/dialogue sources translated via high-quality human annotation + carefully QC-gated synthetic pipelines kept strictly separated from human gold data, followed by 2-stage curriculum fine-tuning).

---

## Exact Reproduction Commands

```bash
# 1. Inspect full audited dataset registry (all 10 entries including Mendeley v3)
python scripts/inspect_datasets.py --check-network

# 2. Verify license & quality gates block restricted / rejected datasets (each exits with code 2)
python scripts/import_datasets.py --dataset findnitai_english_to_hinglish
python scripts/import_datasets.py --dataset mendeley_hinglish_v3
python scripts/import_datasets.py --dataset hinge
python scripts/import_datasets.py --dataset calcs2021_lince
python scripts/import_datasets.py --dataset wmt22_mixmt
python scripts/import_datasets.py --dataset phinc

# 3. Reproduce verified approved dataset pipeline (Hinglish-TOP Human + controlled synthetic v1)
python scripts/import_datasets.py --dataset hinglish_top_human
python scripts/normalize.py --input data/processed/imported_hinglish_top_human.jsonl --output data/processed/normalized_hinglish_top_human.jsonl --report data/manifests/normalize_report.json
python scripts/deduplicate.py --input data/processed/normalized_hinglish_top_human.jsonl --output data/processed/dedup_hinglish_top_human.jsonl --quarantine data/rejected/deduplicate_quarantined.jsonl --report data/manifests/deduplicate_report.json
python scripts/validate.py --input data/processed/dedup_hinglish_top_human.jsonl --output data/processed/validated_hinglish_top_human.jsonl --quarantine data/rejected/validate_quarantined.jsonl --report data/manifests/validation_report.json
python scripts/generate_synthetic.py --output data/synthetic/synthetic_v1.jsonl --quarantine data/rejected/synthetic_qc_quarantined.jsonl --report data/manifests/synthetic_report.json
python scripts/split_dataset.py --input data/processed/validated_hinglish_top_human.jsonl data/synthetic/synthetic_v1.jsonl --out-dir data/processed --val-ratio 0.1 --test-ratio 0.1 --seed 42 --report data/manifests/split_report.json
python scripts/dataset_report.py --data-root data --json-out data/manifests/dataset_report.json --md-out data/manifests/dataset_report.md

# 4. Offline import of CMU Hinglish DoG (only after downloading externally & confirming CC-BY-SA-3.0 compliance)
# python scripts/import_datasets.py --dataset cmu_hinglish_dog --local-dir /path/to/cmu_hinglish_dog_json

# 5. Run full automated test suite
python -m unittest discover -s tests -v
```
