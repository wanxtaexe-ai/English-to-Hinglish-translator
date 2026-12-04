# Hinglish Linguistic & Contextual Knowledge Base — Coverage & Provenance Report

- **Generated (UTC):** `2026-12-04T21:39:12.985140+00:00`
- **Database:** `data/hinglish_knowledge.sqlite3`
- **Integrity & Governance Audit:** `PASS` (`12/12` checks passed)

## 1. Resource Family Counts (Exact SQLite Row Counts)

| Table | Row Count |
|---|---:|
| `provenance_sources` | 7 |
| `semantic_domains` | 54 |
| `concepts` | 180 |
| `lexical_entries` | 132 |
| `word_senses` | 167 |
| `sense_translations` | 167 |
| `lexical_relations` | 18 |
| `morphology_rules` | 11 |
| `verb_constructions` | 13 |
| `grammar_rules` | 11 |
| `phonology_units` | 26 |
| `romanization_variants` | 28 |
| `expressions` | 52 |
| `expression_ladders` | 8 |
| `world_entities` | 14 |
| `world_relations` | 10 |
| `emotions` | 21 |
| `intentions` | 39 |
| `events` | 10 |
| `environments` | 21 |
| `situations` | 10 |
| `relationship_rules` | 11 |
| `contextual_examples` | 27 |
| `contrastive_examples` | 13 |

## 2. Multilingual Lexicon Separation

| Language Identity | Entries |
|---|---:|
| `en` | 43 |
| `hi` | 48 |
| `ur` | 41 |

## 3. Contextual Examples — Provenance & Review Matrix

| Source Type | Governance Status | Review Status | Count |
|---|---|---|---:|
| `project_authored` | `accepted` | `auto_validated` | 18 |
| `synthetic` | `accepted` | `unreviewed` | 8 |
| `synthetic` | `quarantined` | `unreviewed` | 1 |

## 4. Expressions by Profanity Severity (Levels 0–5)

| Profanity Level | Expression Count |
|---|---:|
| Level 0 | 40 |
| Level 1 | 1 |
| Level 2 | 5 |
| Level 3 | 2 |
| Level 4 | 3 |
| Level 5 | 1 |

## 5. Contrastive Negative Examples (11 Error Classes)

| Error Class | Count |
|---|---:|
| `context_mismatch` | 1 |
| `excessive_profanity` | 1 |
| `grammar_error` | 2 |
| `inappropriate_register` | 1 |
| `insufficient_intensity` | 1 |
| `semantic_error` | 2 |
| `unnatural_code_switching` | 1 |
| `wrong_character_voice` | 1 |
| `wrong_gender_agreement` | 1 |
| `wrong_intention` | 1 |
| `wrong_tone` | 1 |

## 6. Provenance & Governance Registry

| Source ID | Origin Type | License | Commercial Allowed | Review Status | Permitted Use |
|---|---|---|---|---|---|
| `prov_ai4bharat_bpcc_h_daily` | `licensed_external` | `CC-BY-4.0` | `True` | `unreviewed` | Category 2 English->Hindi everyday source material for controlled synthesis (strictly excl |
| `prov_ai4bharat_in22_conv` | `licensed_external` | `CC-BY-4.0` | `True` | `unreviewed` | Strictly held-out conversational evaluation benchmark (1,503 multi-turn sentences). |
| `prov_google_dakshina_hi` | `licensed_external` | `CC-BY-SA-4.0` | `True` | `unreviewed` | Category 3 Romanization and spelling-variant calibration only (10,000 sentences + attested |
| `prov_hinglish_top_human` | `licensed_external` | `Apache-2.0` | `True` | `auto_validated` | Approved training corpus (9,797 cleaned unique rows on disk; task-oriented domain). |
| `prov_opus_tatoeba_en_hi` | `licensed_external` | `CC-BY-2.0-FR` | `True` | `unreviewed` | Category 2 English->Hindi source material for controlled Hinglish synthesis (11,201 pairs  |
| `prov_project_linguistics_v1` | `project_authored` | `Apache-2.0 (project-authored)` | `True` | `auto_validated` | Full commercial and research use across linguistic analysis, planning, evaluation, and tra |
| `prov_project_pilot_synthetic_v1` | `controlled_synthetic` | `project-internal-synthetic` | `True` | `unreviewed` | Small-scale controlled synthetic pilot and evaluation analysis only; strictly segregated f |

## 7. Honest Gaps & Remaining Scale-Up Work

- Open-vocabulary lexical scale: Core curated multilingual lexicon demonstrates polysemy, Hindi/Urdu separation, and keep_english behavior, but needs bulk import of approved open datasets (OPUS Tatoeba en-hi, AI4Bharat BPCC-H-Daily, Google Dakshina Hindi Romanization lexicon) from an environment with external HF/OPUS egress.
- Human native-speaker review: Curated foundation examples are 'auto_validated' and pilot synthetic examples are 'unreviewed' (gold=False). Human bilingual review is still required before assigning human_reviewed or gold status.
- Neural MT backend: TranslationPipeline integrates the complete linguistic planner and prompt conditioning, while UnconfiguredNeuralBackend honestly reports available=False until a local/remote model checkpoint is trained or configured.
- Regional dialects & niche technical domains: Foundational Hindi-Urdu urban Hinglish is covered; regional sub-dialects (Bhojpuri/Punjabi/Dakhini-tinged Hinglish) and specialized legal/medical jargon remain light and extensible.
