# Dataset Quality, Cleaning, Quarantine & Splitting Policy

## Core Objective

We are building a **natural, conversational English → Roman Hinglish subtitle translator**, NOT a literal Hindi transliterator.

Good Roman Hinglish:
- Uses Latin script (`hi-Latn`) exclusively—zero Devanagari letters or punctuation (`।`).
- Preserves English words that naturally stay English in Hinglish (*meeting, alarm, deadline, message, beautiful, comic con, weekend*).
- Uses natural Hindi syntax, verbs, and grammatical gender agreement (*"Tum bahut beautiful lag rahi ho"*, *"Mere se panga mat lena"*).
- Preserves speaker intent, emotion, sarcasm, humor, punctuation, and dialogue continuity.

---

## Quarantine Policy (No Silent Deletion)

Questionable records are **never silently deleted**. Every stage writes quarantined rows to `data/rejected/` as JSONL objects containing:
- the original record,
- `quarantine_stage` (`normalize`, `deduplicate`, `validate`, `synthetic_qc`),
- `rejection_reasons` (list of machine-readable codes), and
- `warnings` (non-fatal flags preserved for human review).

### Validation Checks (`hinglish/data/validate.py`)

| Check | Behavior | Rationale |
|---|---|---|
| 1. Missing/empty source or target | **Quarantine** (`empty_source`, `empty_target`) | Unusable training pairs. |
| 2. Unexpected Devanagari / Indic script | **Quarantine** (`devanagari_in_target`, `non_latin_indic_in_target`) | Catches both Devanagari text and stray danda punctuation (`।`, `\u0964`). |
| 3. Incorrect translation direction | **Quarantine** (`reversed_direction_suspected`) | Flags rows where `source_text` has strong Roman Hindi markers and `target_text` looks purely English. |
| 4. Malformed / corrupted encoding | **Quarantine** (`mojibake_detected`, `control_chars`, `excessive_all_caps`, `broken_markup`) | Catches UTF-8 mojibake (`â€”`, `Ã`), HTML artifacts, and shouting lines. |
| 5. Exact duplicates | **Quarantine** (`exact_duplicate`) | Preserves first canonical occurrence (prioritizing higher-trust provenance), quarantines duplicates with reference to kept `id`. |
| 6. Near-duplicates | **Quarantine or Cluster** (`near_duplicate`) | Uses normalized token-shingle SimHash + Jaccard verification (threshold ≥ `0.85`). Within training import, near-duplicates with identical/near-identical source are quarantined; during splitting, remaining near-duplicate clusters are locked into the same split. |
| 7. Suspiciously identical source & target | **Nuanced Quarantine** (`identical_long_source_target`) | Short naturally-unchanged expressions (≤ 3 words such as `"OK"`, `"Really?"`, `"Sorry"`, `"Thank you"`, `"No way!"`) are **allowed**; long multi-word exact copies (> 3 words) are quarantined for review. |
| 8. English-only target | **Nuanced Check** (`english_only_long_target`) | We do **NOT** require every Hinglish sentence to contain Hindi words. Short natural English expressions pass cleanly; long (> 5 words) targets with zero Roman-Hindi function/content markers are flagged/quarantined as likely untranslated English. |
| 9. Forced / literal transliterated Hindi | **Warning / Quarantine** (`mt_transliteration_artifact`, `over_sanskritized_hindi`) | Flags known MT-transliteration tells (`gunavatta`, `aavashyakata`, `shailee`, `ekshan philm`, `komedee`, `sada hua`, `bhoomi` for movie titles) and unnatural forced Hindi. |
| 10. Extreme length ratio | **Quarantine** (`extreme_length_ratio`) | Flags target/source ratios outside `[0.25, 4.0]` (for utterances > 15 chars) that signal truncation or hallucination. |
| 11. Punctuation & dialogue formatting | **Preserve** | Normalization repairs tokenized spacing (`9 : 30 am` → `9:30 am`, `pm ?` → `pm?`) while preserving speaker prefixes, dashes, quotes, and ellipses. |
| 12. License gate | **Hard Gate** | Datasets with `REJECTED` or `UNVERIFIED` status are blocked from training import unless explicitly overridden for isolated audit inspection. |

---

## Synthetic Data Quality Gate

Synthetic data (`data/synthetic/`) is strictly isolated with `source_type = "synthetic"` and `provenance.origin_stage = "generated"`.
Every synthetic record must pass:
1. All 12 core validation checks above,
2. Gender grammatical agreement check (`GenderGrammarAnalyzer.audit_agreement`) when `speaker_gender` is labeled `male` or `female`,
3. Naturalness & anti-literal checks (rejecting mechanical word-substitution patterns, hallucinated extra clauses, or missing English retention terms).

---

## Splitting & Leakage Prevention (`hinglish/data/splitter.py`)

1. **Deterministic grouped splitting**: Records are grouped by `provenance.group_id` (episode / conversation / source document) **and** connected components of normalized source-text near-duplicates so no related dialogue turns or near-identical phrasings ever straddle `train`, `validation`, and `test`.
2. **Exact & near-duplicate cross-split audit**: After splitting, `verify_split_integrity()` verifies:
   - `0` exact normalized `source_text` overlaps across splits,
   - `0` shared `group_id` values across splits,
   - `0` near-duplicate source overlaps (Jaccard ≥ `0.85`) across splits.
3. **Current limitations of splitting**:
   - Single-turn datasets without conversation IDs (such as `Hinglish-TOP`) are grouped by normalized semantic skeleton / domain cluster to reduce template leakage, though semantically distinct queries in the same assistant domain (`alarm`, `weather`) may appear across splits.
   - Multi-turn subtitle datasets (once acquired) must always assign a shared `group_id` per episode/movie so full scenes remain intact inside one split.

---

## Stage Targets vs. Honest Current Counts

Our long-term planning target is **100,000 usable examples** across:
- `20,000` properly licensed aligned existing examples
- `40,000` controlled synthetic examples
- `20,000` subtitle/dialogue-focused examples
- `10,000` human-reviewed high-quality examples
- `10,000` difficult linguistic edge cases

These are **targets only**. Every report in `data/manifests/` prints **actual measured counts** separated by provenance (`raw`, `unique`, `license_approved`, `cleaned`, `synthetic`, `human_authored`, `human_reviewed`, `gold_standard`, `rejected`) and never inflates or fabricates numbers.
