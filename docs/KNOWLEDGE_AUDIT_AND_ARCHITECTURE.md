# Repository Audit & Multilingual Linguistic Knowledge Architecture

**Date:** 2026-12-04  
**Repository:** `wanxtaexe-ai/English-to-Hinglish-translator`  
**Branch:** `arena/5718fcfd-english-to-hinglish-translator` (branched from `357ba79` on `main`; baseline head `fac781c`)  
**Verified Environment:** Debian 12 Linux x86_64, Python `3.11.2`, SQLite `3.40.1` (`FTS5=True`, `JSON1=True`), `2` vCPUs, `3.75 GiB` available RAM (`4.03 GiB` total), `19.22 GB` free disk, `0` GPUs. Outbound bash network restricted to `github.com`, `api.github.com`, `codeload.github.com`, `pypi.org`, `files.pythonhosted.org`, `registry.npmjs.org` (`huggingface.co`, `object.pouta.csc.fi`, `storage.googleapis.com` blocked from sandbox bash).

---

## 1. Verified Repository Audit (Phase 1)

Every historical project claim was re-verified directly against on-disk files, manifests, code, and test execution:

### 1.1 Existing Implementation
- **Core package (`hinglish/`, Python 3.11 stdlib-only):**
  - `hinglish/domain/models.py`: Typed dataclasses (`GenderState`, `GenderSource`, `ContextLevel`, `StyleMode`, `SlangLevel`, `StyleConfig`, `CharacterProfile`, `Relationship`, `GlossaryEntry`, `RecurringExpression`, `ContextNode`, `DialogueTurn`, `CompressedContextPacket`, `TranslationRequest`, `TranslationResponse`).
  - `hinglish/storage/sqlite_store.py`: Persistent WAL-mode SQLite + FTS5 memory store (`~2 MB` page cache cap) for hierarchical context nodes, dialogue turns, character profiles, gender evidence log, relationships, glossaries, and recurring callbacks.
  - `hinglish/context/{manager,compressor}.py`: 6-level hierarchical memory (`immediate`, `scene`, `episode`, `movie`, `series`, `conversation`) with strict character-budget compression (`2,400` chars default).
  - `hinglish/gender/{resolver,grammar}.py`: Evidence-based speaker/addressee/third-person grammatical gender inference with manual override locks, `unknown`/`ambiguous` preservation, conditioning hint generation, and Roman Hinglish first-person agreement auditing.
  - `hinglish/engine/{base,unavailable}.py`: Pluggable `ModelBackend` interface, `TranslationPipeline`, compact `format_model_input()`, and honest `UnconfiguredNeuralBackend` (never fabricates translations).
  - `hinglish/subtitles/processor.py`: Streaming `O(1)`-RAM SRT/VTT parser with speaker parsing and scene-break detection.
  - `hinglish/data/*` + `scripts/*.py` (8 CLIs): License-gated, resumable canonical JSONL dataset pipeline (inspect, import, normalize, exact + near-duplicate Jaccard prefix-filtering, 12-check validator, controlled synthetic template pilot, zero-leakage grouped splitting, reproducible reporting).
  - `hinglish/evaluation/metrics.py` & `hinglish/training/train.py` + `configs/train_{lora_qwen,seq2seq_nllb}.json`: Evaluation metrics suite and future GPU training scaffolds.
  - `hinglish/web/{server.py,static/*}`: Zero-framework stdlib HTTP server + mobile-first PWA (`Translate`, `Context & Cast`, `Subtitles`).

### 1.2 Existing Knowledge Resources
- Only per-scope user-supplied `GlossaryEntry` and `RecurringExpression` tables plus regex gender cues and a tiny 28-row synthetic template list existed previously.
- **No** multilingual English/Hindi/Urdu lexical database, sense graph, morphology/verb paradigm engine, phonology/Romanization system, idiom/expression base, world/event/environment/situation ontology, multi-axis emotion/intention/profanity pragmatics engine, or contrastive example store existed prior to this mission.

### 1.3 Existing Datasets (Verified Against Disk — 100% Match)
| Metric | Historical Audit Claim | Verified On Disk (2026-12-04) | Match |
|---|---:|---:|---|
| Raw imported rows (`hinglish_top_human`) | `10,896` | `10,896` | Exact |
| Unique usable rows | `9,825` | `9,825` (`7,861` train + `982` val + `982` test) | Exact |
| Human-authored rows (`hinglish_top_human`, Apache-2.0) | `9,797` | `9,797` | Exact |
| Project-generated synthetic rows (`synthetic_v1.jsonl`) | `28` | `28` | Exact |
| Human-reviewed rows | `0` | `0` | Exact |
| Gold-standard rows | `0` | `0` | Exact |
| Quarantined/rejected rows | `1,099` | `1,099` (`1,085` dedup + `14` validate) | Exact |

**Preservation Guarantee:** All `9,825` rows in `data/processed/{train,validation,test}.jsonl`, `data/synthetic/synthetic_v1.jsonl`, `data/rejected/*`, and all existing manifests in `data/manifests/{dataset_report,deduplicate_report,import_hinglish_top_human,normalize_report,split_report,synthetic_report,validation_report}.*` remain **untouched and immutable**.

### 1.4 Existing Schemas & Audits
- `hinglish/data/schema.py`: `CanonicalRecord`, `Provenance`, `DatasetMetadata`, and `DATASET_REGISTRY` (`10` entries).
- `docs/DATASET_AUDIT.md` (including primary-source Addendum) and `docs/NEXT_DATA_SOURCES.md` (23 additional audited sources across 6 non-overlapping categories).

### 1.5 Existing Tests
- `13` test suites in `tests/` (`39/39` passing in `1.60s`).

### 1.6 Missing Capabilities Identified
1. **Separate English, Hindi (Devanagari + Roman), and Urdu (Perso-Arabic + Roman) lexical identities** with origin vs present-day usage separation and explicit shared Hindi–Urdu tagging.
2. **Word-sense disambiguation** (one word → multiple independent sense IDs with independent grammar, domains, examples, and translations).
3. **Multi-level language & code-mix identification** (character/script, word, phrase, sentence, dialogue — never collapsing mixed text into one language).
4. **Structured Hindi/Urdu/English morphology, verb foundation (light verbs, compound verbs, causatives, imperatives, honorifics, ergative `ne`), and executable grammar rules** with conditions and counterexamples.
5. **Phonology, pronunciation, and variant-aware Romanization engine** (vowel length, aspiration, retroflex/dental, Perso-Arabic sounds, nasalization, normalization, strict Roman-only output enforcement).
6. **Expression, idiom, phrasal verb, proverb, and collocation knowledge base** distinguishing literal meaning from functional Hinglish equivalence.
7. **Independent 7-axis pragmatic & register intelligence** separating `emotional_intensity`, `aggression`, `profanity_level`, `offensive_potential`, `sexual_explicitness`, `social_register`, and `directness`, plus multi-label simultaneous intentions, 20 calibrated emotions, profanity sub-classifications (including separate identity-slur harm metadata), multi-level expression ladders, and dedicated romance/intimacy/adult categories.
8. **Semantic world knowledge graph** connecting entities, objects, body parts, properties, actions, events, physical/social/psychological environments, and interpersonal situations independently.
9. **Multi-level context-labelled translation records (one-to-many)** and **contrastive negative examples** across 11 explicit error classes.
10. **Engine integration, reproducible coverage & provenance auditing, and a 13-suite linguistic & contextual benchmark**.

### 1.7 Potential Architectural Conflicts & Resolution
- **Conflict 1 — Existing SQLite schema & API contract:** Modifying existing `TranslationResponse` required keys or `SQLiteMemoryStore` tables could break the `39` existing tests or existing persisted `hinglish_memory.sqlite3` files.
  - **Resolution:** Keep `SQLiteMemoryStore` tables 100% backward-compatible; build the new connected knowledge graph in a dedicated `hinglish/knowledge/` package backed by its own normalized SQLite file (`data/hinglish_knowledge.sqlite3`, or `:memory:` in tests), and add `linguistic_analysis` and optional advanced style parameters as **backward-compatible additive fields** on `TranslationRequest` / `TranslationResponse` / `StyleConfig`.
- **Conflict 2 — Honesty vs Engine Integration:** Integrating linguistic planning must NEVER pretend that deterministic knowledge planning is a trained neural translation model.
  - **Resolution:** `UnconfiguredNeuralBackend` remains `available=False` (`status="model_unavailable"`, `translation=None`) while `TranslationPipeline` runs the full linguistic, sense, pragmatic, grammatical, and code-switching analysis pipeline, returns structured `linguistic_analysis` + context-matched reference candidates, and injects all structured linguistic constraints into `model_input_preview` for any future neural backend.
- **Conflict 3 — Data Provenance & Rejected Sources:** Never re-import rejected/NC/research-only sources (`PHINC`, `HinGE`, `IITB`, `WMT22`, `OpenSubtitles`, `GupShup`, `BaatCheet-Corpus`, etc.).
  - **Resolution:** Keep `DATASET_REGISTRY` strictly gated, add the 4 newly audited clean candidates (`opus_tatoeba_en_hi`, `ai4bharat_bpcc_h_daily`, `ai4bharat_in22_conv`, `google_dakshina_hi`) with explicit restriction/evaluation-only flags, and tag every project-authored or generated linguistic/pilot record with immutable provenance (`source_type`, `license`, `review_status`, `gold=False`).

---

## 2. Connected 14-Family Knowledge System Architecture (`hinglish/knowledge/`)

All 14 knowledge families (A–N) are linked by deterministic string identifiers inside one normalized SQLite database (`PRAGMA foreign_keys = ON`, WAL mode, `~2 MB` page cache, FTS5 indexes) so the system scales smoothly on Android/low-RAM hardware without microservices or vector databases:

```
                   ┌───────────────────────────┐
                   │   N. provenance_sources    │
                   └─────────────┬─────────────┘
                                 │ source_id
 ┌───────────────────┐   ┌───────▼───────────┐   ┌──────────────────────────┐
 │ G. semantic_domains│◄──┤   B. concepts     │──►│ G. world_entities &      │
 │   (hierarchical)  │   └───────┬───────────┘   │    world_relations       │
 └───────────────────┘           │ concept_id    └──────────────────────────┘
                                 ▼
 ┌───────────────────┐   ┌───────────────────┐   ┌──────────────────────────┐
 │ A. lexical_entries│◄──┤  B. word_senses   │──►│ A/B. sense_translations  │
 │  (en | hi | ur)   │   │ (1 word -> N ids) │   │ (one-to-many + keep_en)  │
 └─────────┬─────────┘   └─────────┬─────────┘   └──────────────────────────┘
           │                       │
     ┌─────┴───────────────┬───────┴─────────────────────────┐
     ▼                     ▼                                 ▼
┌────────────────┐  ┌─────────────────────┐      ┌──────────────────────────┐
│ C. morphology_ │  │ D. phonology_units  │      │ E/F. expressions &       │
│  rules, verb_  │  │  & romanization_    │      │  profanity_profiles &    │
│  constructions,│  │  variants           │      │  expression_ladders      │
│  grammar_rules │  └─────────────────────┘      └──────────────────────────┘
└────────────────┘
                                 │
 ┌───────────────────────────────┼──────────────────────────────────────────┐
 ▼                               ▼                                          ▼
┌──────────────────────┐ ┌─────────────────────────┐ ┌────────────────────────┐
│ H. emotions (0-5) &  │ │ I. events, environments │ │ J/K. character_voice_  │
│  intentions (multi)  │ │  (phys/soc/psych),      │ │  archetypes &          │
│  & 7-axis pragmatics │ │  situations             │ │  relationship_rules    │
└──────────────────────┘ └─────────────────────────┘ └────────────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   ┌──────────────────────────┐         ┌──────────────────────────┐
   │ L. contextual_examples   │         │ M. contrastive_examples  │
   │ (9 granularities, 1->N)  │         │ (11 explicit error types)│
   └──────────────────────────┘         └──────────────────────────┘
```

### 2.1 Stable Identifier Conventions
- Provenance: `prov_<slug>` (e.g., `prov_project_linguistics_v1`, `prov_hinglish_top_human`)
- Semantic Domains: `dom_<major>` / `dom_<major>_<sub1>` (hierarchical via `parent_id`)
- Concepts: `concept_<slug>`
- Lexical Entries: `lex_<lang>_<slug>` where `<lang> ∈ {en, hi, ur}` (shared Hindi–Urdu entries retain explicit `language_id` + `is_shared_hi_ur=1` + `usage_languages=["hi","ur"]` without erasing distinctions)
- Word Senses: `sense_<lang>_<word>_<n>` (e.g., `sense_en_light_1` .. `sense_en_light_5`)
- Morphology / Verb / Grammar: `morph_<slug>`, `verb_<slug>`, `gram_<slug>`
- Phonology / Romanization: `phon_<slug>`, `rom_<slug>`
- Expressions / Profanity: `expr_<slug>`, `prof_<slug>`, `ladder_<slug>`
- World Entities / Events / Environments / Situations: `ent_<slug>`, `evt_<slug>`, `env_<type>_<slug>`, `sit_<slug>`
- Emotions / Intentions / Voice / Relationships: `emo_<slug>`, `int_<slug>`, `voice_<slug>`, `rel_<slug>`
- Contextual & Contrastive Examples: `ctxex_<level>_<slug>`, `contra_<error_type>_<slug>`

### 2.2 Continuous Expansion Design
- Every taxonomy table (`semantic_domains`, `lexical_entries`, `word_senses`, `events`, `environments`, `situations`, `intentions`, `emotions`, `expressions`, `contextual_examples`, `contrastive_examples`) uses open text categories + `metadata_json` extension columns + `version` & `source_id` foreign keys.
- Adding a new domain (e.g., `cybersecurity`, `ayurveda`, `cricket_commentary`), regional dialect (`bambaiya`, `dakhini`, `lucknowi`), or register requires only `INSERT`/`UPSERT` rows inside a transaction — zero schema redesign or data migration.
