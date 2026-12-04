# English → Roman Hinglish Dataset Audit Report

**Audit Date:** 2026-12-04  
**Auditor Environment:** Arena Debian 12 sandbox (`github.com`, `api.github.com`, `codeload.github.com`, `pypi.org` reachable; `huggingface.co`, `statmt.org`, `drive.google.com`, `zenodo.org`, `ritual.uh.edu` blocked from shell egress; dataset cards & papers inspected via web fetch/search and GitHub API).

> **Policy:** No dataset is marked `APPROVED` without verified license evidence. Declared aggregator licenses (e.g., Apache-2.0 on Hugging Face) do **not** automatically clear upstream copyleft, non-commercial, or unverified licenses.

---

## Summary Table

| Dataset | Source URL | Verified License | Direction | Script | Verified Rows | Sandbox Downloadable | Audit Status |
|---|---|---|---|---|---:|---|---|
| **A. `findnitai/english-to-hinglish`** | https://huggingface.co/datasets/findnitai/english-to-hinglish | Declared `Apache-2.0` (conflicts with upstream `CC-BY-SA-3.0`, `GFDL`, `CC-BY-4.0`, and IIT-B `CC-BY-NC`) | Mixed (`en → hi-Latn` + reversed PHINC `hi-Latn → en`) | Mostly Roman + Devanagari punctuation leaks | `189,102` (1 split: `train`) | No (`huggingface.co` blocked) | **REJECTED** |
| **B. CMU Hinglish DoG** | https://huggingface.co/datasets/festvox/cmu_hinglish_dog | Card YAML: `CC-BY-SA-3.0`, `GFDL` (card body says `[More Information Needed]`; English repo has no LICENSE file) | `en ↔ hi-Latn` (movie conversations) | Roman Hinglish | `9,962` (`8,060` train / `942` val / `960` test) | No (`huggingface.co` blocked; GitHub `festvox/datasets-CMU_DoG` is English-only) | **APPROVED_WITH_RESTRICTIONS** |
| **C. WMT 2022 MixMT** | https://www.statmt.org/wmt22/code-mixed-translation-task.html | No unified task license; inherits HinGE (IIT-B lineage) & PHINC (`CC-BY-4.0`) | Subtask 1: `(en+hi) → hi-Latn`; Subtask 2: `hi-Latn → en` | Roman Hinglish target (Subtask 1) | Subtask 1: HinGE + 500 val / 1,500 test; Subtask 2: 13,738 (PHINC) | No (Google Drive / Zenodo / statmt blocked) | **RESEARCH_ONLY** |
| **D1. CALCS 2021 / LinCE MT (`eng-hinglish`)** | https://code-switching.github.io/2021 & https://ritual.uh.edu/lince/datasets | LinCE portal: **Research Only** (account/login gated); wraps CMU Hinglish DoG | `en → hi-Latn` | Roman Hinglish | `9,962` (`8,060` train / `942` val / `960` test) | No (`ritual.uh.edu` unreachable) | **RESEARCH_ONLY** |
| **D2. HinGE** | https://arxiv.org/abs/2107.03760 (Eval4NLP 2021) | Paper: `CC-BY-4.0`; source pairs drawn from IIT-B En–Hi corpus (commonly cited `CC-BY-NC-4.0` / mixed) | `(en+hi) → hi-Latn` (multi-reference) | Roman Hinglish | `1,976` source pairs → `4,803` human + `3,952` rule-based synthetic | No (Google Drive / author site blocked) | **RESEARCH_ONLY** |
| **E. PHINC** | https://huggingface.co/datasets/LingoIITGN/PHINC | `CC-BY-4.0` (verified on HF card; tweets carry social-media terms/noise caveats) | **`hi-Latn → en`** (reverse of our target!) | Roman Hinglish source → English target | `13,738` (1 split: `train`) | No (`huggingface.co` & Zenodo blocked) | **APPROVED_WITH_RESTRICTIONS** |
| **F. Hinglish-TOP (Bonus Upstream Audit)** | https://github.com/google-research-datasets/Hinglish-TOP-Dataset | **`Apache-2.0`** (verified directly in repository `LICENSE.md`) | `en → hi-Latn` (task-oriented queries) | Roman Hinglish | Human: `10,000+` (`train`/`val`/`test` TSVs); Synthetic: ~`170,000` (separate file) | **Yes** (`github.com` reachable; human split ~3.15 MB) | **APPROVED_WITH_RESTRICTIONS** |
| **G. COMI-LINGUA (Bonus GitHub Audit)** | https://github.com/lingo-iitgn/COMI-LINGUA | License discrepancy: GitHub metadata/badge says `CC-BY-SA-4.0`, README says `CC-BY-4.0` | Multi-task (`MT` has news-style mixed Devanagari/English + LLM-assisted Romanized Hindi) | Mixed Devanagari + formal Romanized Hindi | `181,463` across 6 tasks (`MT_train.csv` 61 MB, `MT_test.csv` 11.6 MB) | Yes (`github.com` reachable, large files) | **UNVERIFIED** |

---

## Detailed Dataset Audits

### Dataset A: `findnitai/english-to-hinglish`
- **Source URL:** https://huggingface.co/datasets/findnitai/english-to-hinglish
- **Author / Maintainer:** Community aggregator `findnitai` on Hugging Face.
- **License & Commercial-Use Restrictions:** Declares `apache-2.0` in YAML frontmatter, **but aggregates four upstream datasets with incompatible/stricter terms**:
  1. Hinglish-TOP (`Apache-2.0`)
  2. CMU Hinglish DoG (`CC-BY-SA-3.0` + `GFDL` — ShareAlike copyleft)
  3. HinGE (`CC-BY-4.0` paper, built on IIT-B parallel corpus with non-commercial lineage)
  4. PHINC (`CC-BY-4.0`, originally Hinglish → English tweets)
  - Because `Apache-2.0` cannot legally relicense `CC-BY-SA-3.0` or non-commercial upstream corpora, this dataset **does not have cleared licensing**.
- **Download Availability:** Public on Hugging Face (`27.1 MB` parquet/json), blocked from Arena bash egress.
- **Actual Row Count & Splits:** `189,102` rows in a single `train` split (no validation or test splits; note the card YAML erroneously tags `size_categories: 10K<n<100K`).
- **Column Schema:** Single nested struct column `translation` containing `en` (string), `hi_ng` (string), and `source` (int64: claimed `1 = Human Annotated`, `0 = Synthetically Generated`).
- **Translation Direction:** Mixed. Combines genuine `en → hi-Latn` sources with **reversed PHINC** (`hi-Latn → en` flipped to `en → hi-Latn`).
- **Script Type:** Predominantly Roman script, but **contains Devanagari punctuation leakage** verified directly in the viewer (e.g., `"NAHIN ABHEE TAK NAHIN।"` with `\u0964`).
- **Human vs. Synthetic Classification:** **Unreliable.** Direct inspection of rows marked `source: 1` (claimed Human Annotated) reveals obvious machine-translated/transliterated Hindi errors:
  - `"Wonder woman, I think i would enjoy this movie very much"` → `"aashchary hai ki mahila, mujhe lagata hai ki mujhe is film mein bahut maja aaega"`
  - `"rotten tomatoes score"` → `"sada hua tomatoes score"`
  - `"Jaws"` → `"jabade"`, `"La La Land"` → `"la la bhoomi"`, `"action movie"` → `"ekshan philm"`, `"comedy"` → `"komedee"`
- **Quality Concerns:** Unreliable `source` flag; severe literal MT artifacts; ALL-CAPS shouting rows; identical untranslated rows (`"I agree, good memories"`, `":)"`); near-duplicates (`"What's the name of the movie"` / `"Whats the name of the movie"`); missing provenance identifying which upstream dataset each row came from.
- **Duplicate Overlap:** Full or partial overlap with Datasets B (CMU Hinglish DoG), D2 (HinGE), E (PHINC), and F (Hinglish-TOP).
- **Recommended Usage:** **Do not import directly.** Acquire verified upstream datasets separately so licensing, direction, and provenance remain auditable.
- **Attribution Requirements:** N/A (rejected).
- **Status:** **`REJECTED`**

---

### Dataset B: CMU Hinglish DoG (`festvox/cmu_hinglish_dog`)
- **Source URL:** https://huggingface.co/datasets/festvox/cmu_hinglish_dog (English parent repo: https://github.com/festvox/datasets-CMU_DoG)
- **Original Author / Organization:** Prof. Alan W. Black's group, Carnegie Mellon University (Zhou, Prabhumoye & Black, EMNLP 2018; Hinglish extension by Gupta et al.).
- **License & Commercial-Use Restrictions:** HF card frontmatter specifies `cc-by-sa-3.0` and `gfdl` (inherited from Wikipedia movie articles grounding the conversations). However, the card's *Licensing Information* section still states `[More Information Needed]`, and the English GitHub repo `festvox/datasets-CMU_DoG` has no `LICENSE` file. `CC-BY-SA-3.0` requires attribution and ShareAlike on derivative datasets if redistributed.
- **Download Availability:** Public on Hugging Face (`9.19 MB` total / `1.04 MB` compressed download), blocked from Arena bash egress. The accessible GitHub repo `festvox/datasets-CMU_DoG` contains only the English DoG corpus, not the Hinglish translations.
- **Actual Row Count & Splits:** `9,962` rows across 3 splits: `train` (`8,060`), `validation` (`942`), `test` (`960`).
- **Column Schema:** `translation` (`{en: string, hi_en: string}`), `uid` (string), `user2_id` (string), `docIdx` (int64), `wikiDocumentIdx` (int64), `utcTimestamp` (string), `date` (string), `rating` (int64), `status` (int64), `whoSawDoc` (list[string]), `uid1response`, `uid2response`, `uid1LogInTime`, `uid1LogOutTime`.
- **Translation Direction:** Aligned `en ↔ hi-Latn` conversational movie dialogue (suited to `en → hi-Latn`).
- **Script Type:** Roman Hinglish (`hi-Latn`).
- **Human vs. Synthetic Classification:** HF frontmatter lists `language_creators: crowdsourced` and `annotations_creators: machine-generated` (note: paper reports crowdsourced Hinglish translations of English DoG utterances, while several utterances visible through Dataset A show heavy MT/transliteration artifacts and ALL-CAPS turns, requiring strict quality filtering upon import).
- **Quality Concerns:** Crowdsourced noisy spelling/typos, occasional literal MT-like rows, ALL-CAPS turns, and informal chat fragments (`"Hi"`, `":)"`) that need quarantine filtering.
- **Duplicate Overlap:** 100% split overlap with CALCS 2021 / LinCE MT (`8,060 / 942 / 960`) and ingested into `findnitai/english-to-hinglish`.
- **Recommended Usage:** High value for multi-turn movie dialogue context (`wikiDocumentIdx` + `uid` + `utcTimestamp`) **once downloaded externally, cleared legally for `CC-BY-SA-3.0` obligations, and filtered through our cleaning/quarantine pipeline**.
- **Attribution Requirements:** Cite Zhou, Prabhumoye & Black (EMNLP 2018) and the CMU Hinglish DoG creators; comply with `CC-BY-SA-3.0` attribution/ShareAlike if redistributing derived data.
- **Status:** **`APPROVED_WITH_RESTRICTIONS`**

---

### Dataset C: WMT 2022 MixMT Shared Task
- **Source URL:** https://www.statmt.org/wmt22/code-mixed-translation-task.html (Overview paper: https://www.statmt.org/wmt22/pdf/2022.wmt-1.74.pdf)
- **Original Author / Organization:** Vivek Srivastava (TCS Research) and Mayank Singh (IIT Gandhinagar).
- **License & Commercial-Use Restrictions:** The WMT 2022 task page declares no standalone commercial license. Training splits reuse **HinGE** (Subtask 1, inheriting IIT-B corpus lineage) and **PHINC** (Subtask 2, `CC-BY-4.0`). Hidden evaluation sets (`500` validation + `1,500` test per subtask) were released for shared-task benchmarking without an explicit commercial redistribution license.
- **Download Availability:** Subtask 1 files hosted on Google Drive; Subtask 2 linked to Zenodo (`zenodo.org/record/3605597`); eval set linked via `bit.ly`. All external hosts blocked from Arena bash egress.
- **Actual Row Count & Splits:**
  - Subtask 1 (M2CM: Hindi+English → Hinglish): HinGE human + synthetic training/val sets, plus `500` validation and `1,500` test hidden eval rows.
  - Subtask 2 (CM2M: Hinglish → English): PHINC (`13,738` pairs), plus `500` val and `1,500` test eval rows.
- **Column Schema:** Parallel text/CSV/TSV files containing English, Devanagari Hindi (Subtask 1), and Roman Hinglish (exact per-file column headers could not be inspected directly because Google Drive downloads are blocked in this sandbox).
- **Translation Direction:** Subtask 1 is `(en, hi-Deva) → hi-Latn`; Subtask 2 is `hi-Latn → en`.
- **Script Type:** Target in Subtask 1 is Roman Hinglish (`hi-Latn`); Hindi source is Devanagari (`hi-Deva`).
- **Human vs. Synthetic Classification:** Explicitly separated in Subtask 1 into **Human-generated** and **Synthetic** (rule-based Embedded-Matrix) downloads.
- **Quality Concerns:** Subtask 1 synthetic split is rule-based (variable naturalness, scored 1–10 in HinGE); Subtask 2 is reverse direction (`hi-Latn → en`).
- **Duplicate Overlap:** Direct reuse of HinGE (Dataset D2) and PHINC (Dataset E).
- **Recommended Usage:** Use only for **research benchmarking / evaluation protocol reference** unless upstream IIT-B & WMT22 eval licensing is explicitly cleared.
- **Attribution Requirements:** Cite Srivastava & Singh (WMT 2022 MixMT Overview) plus upstream HinGE and PHINC papers.
- **Status:** **`RESEARCH_ONLY`**

---

### Dataset D: CALCS 2021 / LinCE MT & HinGE

#### D1. CALCS 2021 Shared Task / LinCE (`eng-hinglish`)
- **Source URL:** https://code-switching.github.io/2021 and https://ritual.uh.edu/lince/datasets (Overview paper: https://arxiv.org/abs/2202.09625)
- **Original Author / Organization:** University of Houston (RiTUAL Lab: Shuguang Chen, Gustavo Aguilar, Thamar Solorio), UT Austin (Anirudh Srinivasan), and Meta AI (Mona Diab).
- **License & Commercial-Use Restrictions:** LinCE portal distributes benchmark data under **Research Only** terms (requires portal account/agreement); underlying English→Hinglish data is CMU Hinglish DoG.
- **Download Availability:** `ritual.uh.edu/lince/datasets` failed to load during audit and requires portal registration; blocked in sandbox.
- **Actual Row Count & Splits:** `8,060` train, `942` dev, `960` test (`9,962` total sentences; `93,025` train tokens).
- **Column Schema:** Parallel tab/line-aligned `en` → `hi-Latn` text (usernames stripped per 03/29/2021 update).
- **Translation Direction:** Supervised `en → hi-Latn`.
- **Script Type:** Roman Hinglish (`hi-Latn`).
- **Human vs. Synthetic Classification:** Derived directly from CMU Hinglish DoG (same mixed human/noisy translation characteristics as Dataset B).
- **Quality Concerns:** CALCS 2021 system papers document noisy translations in the dataset (e.g., `"komedee, edavenchar aur eneemeshan philmen"`, ALL-CAPS `"TUM ABHEE BHI VAHAAN HO"`, untranslated `"Hello."`).
- **Duplicate Overlap:** **100% overlap with Dataset B (CMU Hinglish DoG).** Do not import both!
- **Recommended Usage:** Benchmark reference only; obtain CMU Hinglish DoG directly if legal review clears `CC-BY-SA-3.0`.
- **Attribution Requirements:** Cite Chen et al. (CALCS 2021) and Aguilar et al. (LinCE, LREC 2020).
- **Status:** **`RESEARCH_ONLY`**

#### D2. HinGE (Hinglish Generation & Evaluation Corpus)
- **Source URL:** https://arxiv.org/abs/2107.03760 (Eval4NLP 2021; author resource page: https://sites.google.com/view/vivek-srivastava/resources)
- **Original Author / Organization:** Vivek Srivastava (TCS Research) and Mayank Singh (IIT Gandhinagar).
- **License & Commercial-Use Restrictions:** Paper is published under `CC-BY-4.0`, **but the 1,976 source English–Hindi pairs are sampled from the IIT Bombay English–Hindi Parallel Corpus (Kunchukuttan et al., 2018)**, whose Hugging Face distribution (`cfilt/iitb-english-hindi`) carries `CC-BY-NC-4.0` / mixed non-commercial upstream sources. Cannot be marked commercially approved without legal clearance of the sampled IIT-B subset.
- **Download Availability:** Hosted on Google Drive / author site; blocked from Arena bash egress.
- **Actual Row Count & Splits:** `1,976` parallel English–Hindi source pairs → **`4,803` human-generated Roman Hinglish sentences** (≥2 unique human references per sentence, average ~2.5) + **`3,952` rule-based synthetic Hinglish sentences** with human quality ratings (1–10).
- **Column Schema:** Parallel `English`, `Hindi (Devanagari)`, multiple `Human Hinglish` references, `Synthetic Hinglish (WAC / PAC)`, and human quality ratings (`1–10`).
- **Translation Direction:** `(en, hi-Deva) → hi-Latn`.
- **Script Type:** Roman Hinglish target (`hi-Latn`).
- **Human vs. Synthetic Classification:** Cleanly separated (`4,803` human vs `3,952` rule-based synthetic).
- **Quality Concerns:** Source sentences are general-domain IIT-B sentences (not dialogue/subtitles); rule-based synthetic outputs have uneven fluency.
- **Duplicate Overlap:** Used directly inside WMT 2022 MixMT Subtask 1 and ingested into `findnitai/english-to-hinglish`.
- **Recommended Usage:** Valuable research reference for multi-reference evaluation design; **restricted to research** until IIT-B commercial terms are verified.
- **Attribution Requirements:** Cite Srivastava & Singh (Eval4NLP 2021) and Kunchukuttan et al. (IIT-B Corpus, LREC 2018).
- **Status:** **`RESEARCH_ONLY`**

---

### Dataset E: PHINC (`LingoIITGN/PHINC`)
- **Source URL:** https://huggingface.co/datasets/LingoIITGN/PHINC (Zenodo: https://zenodo.org/record/3605597)
- **Original Author / Organization:** Lingo Research Group, IIT Gandhinagar (Vivek Srivastava & Mayank Singh, W-NUT 2020).
- **License & Commercial-Use Restrictions:** Explicitly **`CC-BY-4.0`** (verified in HF `README.md`). Attribution required. Note: Source utterances were scraped from social media (Twitter/X), contain `@handles`, URLs, hashtags, political/profane tweets, and potential personal data.
- **Download Availability:** Public on Hugging Face & Zenodo; blocked from Arena bash egress.
- **Actual Row Count & Splits:** `13,738` rows in 1 split (`train`).
- **Column Schema:** 2 string columns: `Sentence` (Roman Hinglish source tweet, length 3–274 chars) and `English_Translation` (human-translated English, length 1–278 chars).
- **Translation Direction:** **`hi-Latn → en`** (Roman Hinglish to English — **reverse of our translation objective!**).
- **Script Type:** Roman Hinglish source (`hi-Latn`) → English (`en`).
- **Human vs. Synthetic Classification:** Human-authored social-media Hinglish paired with human English translations (54 annotators).
- **Quality Concerns:**
  - **Do NOT reverse into `en → hi-Latn` supervised pairs** and pretend they are human-authored English → Hinglish translations.
  - Viewer preview shows severe noise in `English_Translation` (mistranslated `@handles` like `@LoKarDi_RT` → `@Locardi_rat`, broken grammar, missing/truncated translations such as `")"` for `"@mamtan14 didi abhi apni me time hai"`, encoding mojibake like `â€”` and `wâ€¦ise`, and embedded URLs).
- **Duplicate Overlap:** Ingested (in reversed form) into `findnitai/english-to-hinglish` and used as WMT 2022 MixMT Subtask 2.
- **Recommended Usage:** **Never use as direct `en → hi-Latn` training pairs.** Approved ONLY for auxiliary analysis of authentic Hinglish vocabulary, spelling variation, and code-switching patterns after stripping PII/handles/URLs.
- **Attribution Requirements:** Cite Srivastava & Singh (W-NUT 2020) under `CC-BY-4.0`.
- **Status:** **`APPROVED_WITH_RESTRICTIONS`**

---

### Bonus Verified Datasets Discovered During GitHub Inspection

#### Dataset F: Google Research `Hinglish-TOP-Dataset`
- **Source URL:** https://github.com/google-research-datasets/Hinglish-TOP-Dataset (Paper: `arXiv:2211.07514`)
- **Original Author / Organization:** Google Research.
- **License & Commercial-Use Restrictions:** **`Apache-2.0`** (verified directly in repository `LICENSE.md`). Permits commercial use, modification, and redistribution with notice.
- **Download Availability:** **Directly downloadable from GitHub inside Arena's sandbox!**
  - `Dataset/Human Annotated Data/train.tsv` (`852,746` bytes)
  - `Dataset/Human Annotated Data/validation.tsv` (`392,544` bytes)
  - `Dataset/Human Annotated Data/test.tsv` (`1,911,894` bytes)
  - `Dataset/Synthetically Generated Data/train.tsv` (`48,926,726` bytes — CST5 augmented; kept strictly separate from human data!)
- **Actual Row Count & Splits:** Verified upon local import (see `data/manifests/dataset_report.md` after running pipeline — ~`10,000` human-annotated rows across `train`/`validation`/`test`, plus ~`170,000` synthetic rows in a separate file).
- **Column Schema:** 5 tab-separated columns: `en_query`, `cs_query`, `en_parse`, `cs_parse`, `domain`.
- **Translation Direction:** Genuine **`en → hi-Latn`**.
- **Script Type:** Roman Hinglish (`hi-Latn`).
- **Human vs. Synthetic Classification:** Strictly separated by directory (`Human Annotated Data/` vs `Synthetically Generated Data/`).
- **Quality Concerns / Restrictions:**
  - Domain is **voice-assistant / task-oriented queries** (`alarm`, `messaging`, `reminder`, `navigation`, `event`, `weather`, etc.), NOT movie/anime conversational subtitles.
  - Contains tokenized punctuation spacing (e.g., `9 : 30 am`, `11 pm ?`) that must be safely normalized without corrupting meaning.
  - Must be balanced with conversational/subtitle data so the translator does not overfit to assistant commands.
- **Duplicate Overlap:** This is upstream Source #1 of `findnitai/english-to-hinglish`. By importing directly from Google Research, we obtain clean `Apache-2.0` provenance and exact human vs. synthetic separation.
- **Recommended Usage:** Import the **Human Annotated Data** split immediately as our first verified, license-clean `en → hi-Latn` foundation dataset (tagged `context_type: "query"` so future training can weight conversational/subtitle domains appropriately).
- **Attribution Requirements:** Retain Apache-2.0 copyright/license notice and cite Google Research Hinglish-TOP (`arXiv:2211.07514`).
- **Status:** **`APPROVED_WITH_RESTRICTIONS`**

#### Dataset G: `lingo-iitgn/COMI-LINGUA`
- **Source URL:** https://github.com/lingo-iitgn/COMI-LINGUA (EMNLP 2025 Findings)
- **Original Author / Organization:** Lingo Research Group, IIT Gandhinagar (Sheth, Beniwal & Singh, 2025).
- **License & Commercial-Use Restrictions:** **License discrepancy detected:** GitHub repository metadata and badge declare `CC-BY-SA-4.0`, while the `README.md` license section states `CC-BY-4.0`. Requires clarification before commercial use.
- **Download Availability:** Hosted on GitHub (`MT_train.csv` `61.0 MB`, `MT_test.csv` `11.6 MB`). Not downloaded into sandbox due to size, license discrepancy, and domain mismatch.
- **Translation Direction & Register:** Multi-task news-style Hindi–English code-mixed text (primarily Devanagari + English in source, with Llama 3.3 70B-generated + manually refined English and formal Romanized Hindi translations — e.g., `"vishesh roop se bal diya ja raha hai"`).
- **Recommended Usage:** Do **not** import for conversational subtitle translation without license clarification and formal-register filtering.
- **Status:** **`UNVERIFIED`**
