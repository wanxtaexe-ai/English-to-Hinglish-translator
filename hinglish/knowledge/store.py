"""Connected SQLite + FTS5 relational store for all 14 linguistic & contextual knowledge families."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from hinglish.knowledge.schema import KNOWLEDGE_SCHEMA_VERSION

_FTS_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jdump(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False)


def _jload(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class KnowledgeStore:
    """Normalized, lightweight SQLite knowledge graph connecting families A-N.

    Designed for low-RAM mobile/Android and CPU-only environments:
    - WAL mode + ~2 MB page cache cap
    - Explicit foreign keys and indexes across all 14 families
    - FTS5 full-text indexes for fast lexical, sense, expression, and example lookup
    - Open-ended extension via metadata_json and hierarchical taxonomies
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._init_schema()

    def _configure(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode = WAL;")
                cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA cache_size = -2000;")
            cur.execute("PRAGMA temp_store = MEMORY;")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                -- Metadata & Versioning
                CREATE TABLE IF NOT EXISTS kb_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                -- N. Provenance, Licensing & Quality Sources
                CREATE TABLE IF NOT EXISTS provenance_sources (
                    source_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    publisher TEXT NOT NULL,
                    version TEXT NOT NULL,
                    license TEXT NOT NULL,
                    commercial_allowed INTEGER NOT NULL DEFAULT 0,
                    origin_type TEXT NOT NULL,
                    languages_json TEXT NOT NULL DEFAULT '[]',
                    scripts_json TEXT NOT NULL DEFAULT '[]',
                    permitted_use TEXT NOT NULL,
                    restrictions TEXT NOT NULL DEFAULT '',
                    quality_notes TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    review_status TEXT NOT NULL DEFAULT 'unreviewed',
                    created_at TEXT NOT NULL
                );

                -- G. Extensible Semantic Domains (Hierarchical)
                CREATE TABLE IF NOT EXISTS semantic_domains (
                    domain_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    parent_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    description TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_domains_parent ON semantic_domains(parent_id);

                -- B. Language-Independent Concepts
                CREATE TABLE IF NOT EXISTS concepts (
                    concept_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    domain_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    concept_type TEXT NOT NULL DEFAULT 'general',
                    description TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_concepts_domain ON concepts(domain_id);

                -- A. Multilingual Lexical Entries (English, Hindi, Urdu distinct identities)
                CREATE TABLE IF NOT EXISTS lexical_entries (
                    lex_id TEXT PRIMARY KEY,
                    preferred_form TEXT NOT NULL,
                    alt_forms_json TEXT NOT NULL DEFAULT '[]',
                    language_id TEXT NOT NULL,              -- en | hi | ur
                    historical_origin TEXT,                 -- e.g. Sanskrit, Persian, Arabic, Old English, Prakrit, unknown
                    usage_languages_json TEXT NOT NULL DEFAULT '[]', -- e.g. ["hi","ur","hi-Latn"]
                    borrowing_source TEXT,
                    is_shared_hi_ur INTEGER NOT NULL DEFAULT 0,
                    script TEXT NOT NULL,                   -- Latn | Deva | Arab | hi-roman | ur-roman
                    native_script_form TEXT,                -- Devanagari or Perso-Arabic reference
                    romanization TEXT,                      -- Preferred Roman form
                    pronunciation TEXT,                     -- IPA / syllable guide
                    pos TEXT NOT NULL,
                    grammatical_gender TEXT,                -- masculine | feminine | invariant | null
                    number_info TEXT,
                    person_info TEXT,
                    countability TEXT,
                    transitivity TEXT,
                    verb_class TEXT,
                    auxiliary_compatibility_json TEXT NOT NULL DEFAULT '[]',
                    inflection_pattern TEXT,
                    formality TEXT DEFAULT 'neutral',
                    register TEXT DEFAULT 'conversational',
                    region TEXT,
                    is_colloquial INTEGER NOT NULL DEFAULT 0,
                    is_slang INTEGER NOT NULL DEFAULT 0,
                    vulgarity_level INTEGER NOT NULL DEFAULT 0,
                    explicitness_level INTEGER NOT NULL DEFAULT 0,
                    conversational_frequency TEXT,
                    domain_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    keep_english_preferred INTEGER NOT NULL DEFAULT 0,
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    confidence REAL NOT NULL DEFAULT 0.85,
                    governance_status TEXT NOT NULL DEFAULT 'accepted',
                    review_status TEXT NOT NULL DEFAULT 'auto_validated',
                    version TEXT NOT NULL DEFAULT '1.0.0',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_lex_form_lang ON lexical_entries(preferred_form COLLATE NOCASE, language_id);
                CREATE INDEX IF NOT EXISTS idx_lex_roman ON lexical_entries(romanization COLLATE NOCASE);
                CREATE INDEX IF NOT EXISTS idx_lex_lang_pos ON lexical_entries(language_id, pos);
                CREATE INDEX IF NOT EXISTS idx_lex_domain ON lexical_entries(domain_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS lexical_entries_fts USING fts5(
                    lex_id UNINDEXED,
                    preferred_form,
                    alt_forms,
                    romanization,
                    native_script_form,
                    pos
                );

                -- B. Word Senses (Multiple independent senses per lexical entry)
                CREATE TABLE IF NOT EXISTS word_senses (
                    sense_id TEXT PRIMARY KEY,
                    lex_id TEXT NOT NULL REFERENCES lexical_entries(lex_id) ON DELETE CASCADE,
                    sense_number INTEGER NOT NULL DEFAULT 1,
                    concept_id TEXT REFERENCES concepts(concept_id) ON DELETE SET NULL,
                    domain_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    definition TEXT NOT NULL,
                    literal_meaning TEXT,
                    figurative_meaning TEXT,
                    pos_override TEXT,
                    contextual_cues_json TEXT NOT NULL DEFAULT '[]',
                    contextual_restrictions TEXT,
                    register TEXT DEFAULT 'conversational',
                    tone_associations_json TEXT NOT NULL DEFAULT '[]',
                    intensity_associations_json TEXT NOT NULL DEFAULT '[]',
                    cultural_notes TEXT,
                    ambiguity_notes TEXT,
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    confidence REAL NOT NULL DEFAULT 0.85,
                    review_status TEXT NOT NULL DEFAULT 'auto_validated',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_senses_lex ON word_senses(lex_id);
                CREATE INDEX IF NOT EXISTS idx_senses_concept ON word_senses(concept_id);

                -- A/B. Sense-Level Multilingual Equivalents & Hinglish Realizations (One-to-Many)
                CREATE TABLE IF NOT EXISTS sense_translations (
                    trans_id TEXT PRIMARY KEY,
                    sense_id TEXT NOT NULL REFERENCES word_senses(sense_id) ON DELETE CASCADE,
                    english_equiv TEXT,
                    hindi_deva TEXT,
                    urdu_arab TEXT,
                    roman_hindi TEXT,
                    roman_urdu TEXT,
                    hinglish_realization TEXT NOT NULL,
                    alternatives_json TEXT NOT NULL DEFAULT '[]',
                    keep_english INTEGER NOT NULL DEFAULT 0,
                    register TEXT DEFAULT 'conversational',
                    context_condition TEXT DEFAULT 'general',
                    grammar_notes TEXT,
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    confidence REAL NOT NULL DEFAULT 0.85
                );
                CREATE INDEX IF NOT EXISTS idx_sense_trans_sense ON sense_translations(sense_id);

                -- A/B. Cross-Lexical & Semantic Relations
                CREATE TABLE IF NOT EXISTS lexical_relations (
                    rel_id TEXT PRIMARY KEY,
                    from_id TEXT NOT NULL,      -- lex_id or sense_id
                    to_id TEXT NOT NULL,        -- lex_id or sense_id
                    relation_type TEXT NOT NULL,-- synonym | near_synonym | antonym | borrowed_from | shared_hi_ur | register_variant | collocation | derivation
                    notes TEXT DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_lex_rel_from ON lexical_relations(from_id);
                CREATE INDEX IF NOT EXISTS idx_lex_rel_to ON lexical_relations(to_id);

                -- C. Morphology Rules
                CREATE TABLE IF NOT EXISTS morphology_rules (
                    morph_id TEXT PRIMARY KEY,
                    language_id TEXT NOT NULL,
                    category TEXT NOT NULL,     -- inflection | derivation | gender | number | oblique | causative | reduplication | compound | loanword | exception
                    pattern_name TEXT NOT NULL,
                    rule_description TEXT NOT NULL,
                    conditions_json TEXT NOT NULL DEFAULT '{}',
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    exceptions_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_morph_lang_cat ON morphology_rules(language_id, category);

                -- C. Verb Foundation & Polysemous Verb Constructions
                CREATE TABLE IF NOT EXISTS verb_constructions (
                    verb_id TEXT PRIMARY KEY,
                    language_id TEXT NOT NULL,
                    root_form TEXT NOT NULL,
                    infinitive TEXT,
                    native_script TEXT,
                    verb_type TEXT NOT NULL,    -- root | auxiliary | transitive | intransitive | ditransitive | compound | light_verb | causative | reflexive | polysemous_en
                    transitivity TEXT,
                    ergative_ne INTEGER NOT NULL DEFAULT 0,
                    forms_json TEXT NOT NULL DEFAULT '{}',       -- habitual, progressive, perfective, future, imperative_tu/tum/aap, causative
                    constructions_json TEXT NOT NULL DEFAULT '[]', -- sense-specific English->Hinglish frames (e.g., "get" senses)
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT DEFAULT '',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_verb_root ON verb_constructions(root_form COLLATE NOCASE, language_id);

                -- C. Grammar Rules (Executable/Queryable with Conditions & Counterexamples)
                CREATE TABLE IF NOT EXISTS grammar_rules (
                    gram_id TEXT PRIMARY KEY,
                    language_scope TEXT NOT NULL, -- hi | ur | hi_ur | hi-Latn | en_to_hi-Latn
                    category TEXT NOT NULL,       -- word_order | gender_agreement | number_agreement | person_agreement | tense_aspect | modality | negation | questions | imperatives | honorifics | postpositions | conditionals | ellipsis | emphasis | exception
                    title TEXT NOT NULL,
                    rule_spec TEXT NOT NULL,
                    conditions_json TEXT NOT NULL DEFAULT '[]',
                    constraints_json TEXT NOT NULL DEFAULT '[]',
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    counterexamples_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_gram_cat ON grammar_rules(category);

                -- D. Phonology & Pronunciation Units (Hindi, Urdu, English)
                CREATE TABLE IF NOT EXISTS phonology_units (
                    phon_id TEXT PRIMARY KEY,
                    language_id TEXT NOT NULL,
                    category TEXT NOT NULL,     -- vowel | long_vowel | diphthong | aspirated | unaspirated | retroflex | dental | nasal | nasalization | perso_arabic | cluster | english_adaptation
                    symbol TEXT NOT NULL,
                    native_chars_json TEXT NOT NULL DEFAULT '[]',
                    ipa TEXT NOT NULL,
                    preferred_roman TEXT NOT NULL,
                    variant_romans_json TEXT NOT NULL DEFAULT '[]',
                    articulatory_notes TEXT NOT NULL,
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_phon_lang_cat ON phonology_units(language_id, category);

                -- D. Romanization Canonical Forms & Variants
                CREATE TABLE IF NOT EXISTS romanization_variants (
                    rom_id TEXT PRIMARY KEY,
                    canonical_roman TEXT NOT NULL,
                    variants_json TEXT NOT NULL DEFAULT '[]',
                    hindi_deva TEXT,
                    urdu_arab TEXT,
                    language_scope TEXT NOT NULL DEFAULT 'hi_ur',
                    pronunciation_notes TEXT DEFAULT '',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_rom_canon ON romanization_variants(canonical_roman COLLATE NOCASE);

                -- E & F. Expressions, Idioms, Phrasal Verbs, Slang, Romance/Intimacy & Vulgar Expressions
                CREATE TABLE IF NOT EXISTS expressions (
                    expr_id TEXT PRIMARY KEY,
                    expression_text TEXT NOT NULL,
                    language_id TEXT NOT NULL,      -- en | hi | ur | hi-Latn
                    expr_type TEXT NOT NULL,        -- idiom | proverb | phrasal_verb | collocation | fixed_expression | slang_phrase | interjection | filler | discourse_marker | sarcasm | teasing | flirting | threat | warning | reassurance | apology | compliment | insult | romance | sensual | explicit_adult | euphemism | double_meaning
                    literal_meaning TEXT,
                    functional_meaning TEXT NOT NULL,
                    hinglish_equivalents_json TEXT NOT NULL DEFAULT '[]',
                    keep_english_ok INTEGER NOT NULL DEFAULT 0,
                    fitting_situations_json TEXT NOT NULL DEFAULT '[]',
                    registers_json TEXT NOT NULL DEFAULT '[]',
                    intentions_json TEXT NOT NULL DEFAULT '[]',
                    emotions_json TEXT NOT NULL DEFAULT '[]',
                    emotional_intensity INTEGER NOT NULL DEFAULT 0,
                    aggression INTEGER NOT NULL DEFAULT 0,
                    profanity_level INTEGER NOT NULL DEFAULT 0,
                    offensive_potential INTEGER NOT NULL DEFAULT 0,
                    sexual_explicitness INTEGER NOT NULL DEFAULT 0,
                    directness TEXT DEFAULT 'neutral',
                    profanity_category TEXT DEFAULT 'none',
                    context_functions_json TEXT NOT NULL DEFAULT '[]', -- e.g. joking vs insult vs surprise
                    slur_harm_metadata_json TEXT NOT NULL DEFAULT '{}',
                    domain_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    review_status TEXT NOT NULL DEFAULT 'auto_validated',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_expr_text ON expressions(expression_text COLLATE NOCASE);
                CREATE INDEX IF NOT EXISTS idx_expr_type ON expressions(expr_type);
                CREATE INDEX IF NOT EXISTS idx_expr_prof ON expressions(profanity_level);

                CREATE VIRTUAL TABLE IF NOT EXISTS expressions_fts USING fts5(
                    expr_id UNINDEXED,
                    expression_text,
                    functional_meaning,
                    hinglish_equivalents
                );

                -- F. Multi-Level Expression Ladders (Clean -> Mild -> Moderate Slang -> Strong -> Extreme)
                CREATE TABLE IF NOT EXISTS expression_ladders (
                    ladder_id TEXT PRIMARY KEY,
                    communicative_function TEXT NOT NULL,
                    source_english_cue TEXT NOT NULL,
                    level_0_clean TEXT NOT NULL,
                    level_1_mild_informal TEXT NOT NULL,
                    level_2_moderate_slang TEXT NOT NULL,
                    level_3_strong_profane TEXT,
                    level_4_harsh_explicit TEXT,
                    level_5_extreme_taboo TEXT,
                    context_notes TEXT DEFAULT '',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                -- G. Semantic World Knowledge Graph (Entities, Objects, Body Parts, Actions, Properties)
                CREATE TABLE IF NOT EXISTS world_entities (
                    entity_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,      -- object | person | animal | body_part | material | location | action | property | state | abstract
                    domain_id TEXT REFERENCES semantic_domains(domain_id) ON DELETE SET NULL,
                    concept_id TEXT REFERENCES concepts(concept_id) ON DELETE SET NULL,
                    properties_json TEXT NOT NULL DEFAULT '[]',
                    materials_json TEXT NOT NULL DEFAULT '[]',
                    afforded_actions_json TEXT NOT NULL DEFAULT '[]',
                    possible_events_json TEXT NOT NULL DEFAULT '[]',
                    descriptors_json TEXT NOT NULL DEFAULT '[]',
                    hinglish_terms_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_world_ent_type ON world_entities(entity_type);

                CREATE TABLE IF NOT EXISTS world_relations (
                    wrel_id TEXT PRIMARY KEY,
                    subject_entity_id TEXT NOT NULL REFERENCES world_entities(entity_id) ON DELETE CASCADE,
                    predicate TEXT NOT NULL,        -- made_of | part_of | has_property | performs | affected_by | causes | located_in | associated_with | opposes
                    object_value TEXT NOT NULL,
                    object_entity_id TEXT REFERENCES world_entities(entity_id) ON DELETE SET NULL,
                    notes TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_world_rel_subj ON world_relations(subject_entity_id);

                -- H. Calibrated Emotions (0-5 Scales) & Speech Intentions
                CREATE TABLE IF NOT EXISTS emotions (
                    emotion_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    family TEXT NOT NULL,
                    scale_json TEXT NOT NULL DEFAULT '{}', -- {"0": "...", ..., "5": "..."}
                    hinglish_cues_json TEXT NOT NULL DEFAULT '[]',
                    english_cues_json TEXT NOT NULL DEFAULT '[]',
                    escalation_path_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                CREATE TABLE IF NOT EXISTS intentions (
                    intention_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    family TEXT NOT NULL,           -- informational | interactive | persuasive | emotional | conflict | playful | cognitive
                    description TEXT NOT NULL,
                    english_cues_json TEXT NOT NULL DEFAULT '[]',
                    hinglish_strategies_json TEXT NOT NULL DEFAULT '[]',
                    compatible_co_intentions_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                -- I. Independent Events, Environments & Situations
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    participants_json TEXT NOT NULL DEFAULT '[]',
                    typical_locations_json TEXT NOT NULL DEFAULT '[]',
                    starting_conditions TEXT DEFAULT '',
                    actions_json TEXT NOT NULL DEFAULT '[]',
                    consequences_json TEXT NOT NULL DEFAULT '[]',
                    typical_reactions_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                CREATE TABLE IF NOT EXISTS environments (
                    env_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    env_type TEXT NOT NULL,         -- physical | social | psychological
                    description TEXT NOT NULL,
                    register_bias TEXT DEFAULT 'conversational',
                    cues_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );
                CREATE INDEX IF NOT EXISTS idx_env_type ON environments(env_type);

                CREATE TABLE IF NOT EXISTS situations (
                    situation_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL,
                    compatible_events_json TEXT NOT NULL DEFAULT '[]',
                    compatible_envs_json TEXT NOT NULL DEFAULT '[]',
                    typical_intentions_json TEXT NOT NULL DEFAULT '[]',
                    typical_emotions_json TEXT NOT NULL DEFAULT '[]',
                    register_guidance TEXT DEFAULT '',
                    cues_json TEXT NOT NULL DEFAULT '[]',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                -- J. Character Voice Archetypes & Relationship Rules
                CREATE TABLE IF NOT EXISTS relationship_rules (
                    rel_rule_id TEXT PRIMARY KEY,
                    relation_type TEXT NOT NULL UNIQUE,
                    familiarity TEXT NOT NULL,      -- low | medium | high | intimate
                    hierarchy TEXT NOT NULL,        -- peer | elder_to_younger | younger_to_elder | authority_to_subordinate | subordinate_to_authority | hostile
                    default_pronoun TEXT NOT NULL,  -- tu | tum | aap
                    address_terms_json TEXT NOT NULL DEFAULT '[]',
                    register_bias TEXT NOT NULL,
                    slang_tolerance TEXT NOT NULL,
                    profanity_tolerance INTEGER NOT NULL DEFAULT 0,
                    notes TEXT DEFAULT '',
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id)
                );

                -- L. Context-Labelled Translation Examples (9 granularities, One-to-Many)
                CREATE TABLE IF NOT EXISTS contextual_examples (
                    example_id TEXT PRIMARY KEY,
                    granularity TEXT NOT NULL,      -- word | sense | phrase | idiom | sentence | dialogue | scene | character | episode
                    source_english TEXT NOT NULL,
                    source_language TEXT NOT NULL DEFAULT 'en',
                    linked_sense_ids_json TEXT NOT NULL DEFAULT '[]',
                    linked_expr_ids_json TEXT NOT NULL DEFAULT '[]',
                    context_description TEXT,
                    intended_meaning TEXT,
                    intentions_json TEXT NOT NULL DEFAULT '[]',
                    emotions_json TEXT NOT NULL DEFAULT '[]',
                    tone TEXT,
                    emotional_intensity INTEGER,
                    aggression INTEGER,
                    profanity_level INTEGER,
                    offensive_potential INTEGER,
                    sexual_explicitness INTEGER,
                    environment_id TEXT REFERENCES environments(env_id) ON DELETE SET NULL,
                    event_id TEXT REFERENCES events(event_id) ON DELETE SET NULL,
                    situation_id TEXT REFERENCES situations(situation_id) ON DELETE SET NULL,
                    relationship_type TEXT,
                    speaker_gender TEXT,            -- male | female | unknown | null (NEVER fabricated)
                    addressee_gender TEXT,
                    grammatical_constraints_json TEXT NOT NULL DEFAULT '[]',
                    code_switching_decision TEXT,
                    hinglish_primary TEXT NOT NULL,
                    hinglish_alternatives_json TEXT NOT NULL DEFAULT '[]',
                    keep_english INTEGER NOT NULL DEFAULT 0,
                    explanation TEXT DEFAULT '',
                    source_type TEXT NOT NULL,      -- human | synthetic | project_authored
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    governance_status TEXT NOT NULL DEFAULT 'accepted',
                    review_status TEXT NOT NULL DEFAULT 'auto_validated',
                    confidence REAL NOT NULL DEFAULT 0.85,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_ctxex_gran ON contextual_examples(granularity);
                CREATE INDEX IF NOT EXISTS idx_ctxex_gov ON contextual_examples(governance_status);

                CREATE VIRTUAL TABLE IF NOT EXISTS contextual_examples_fts USING fts5(
                    example_id UNINDEXED,
                    source_english,
                    context_description,
                    hinglish_primary,
                    explanation
                );

                -- M. Contrastive Negative Examples (11 explicit error classes)
                CREATE TABLE IF NOT EXISTS contrastive_examples (
                    contrast_id TEXT PRIMARY KEY,
                    source_english TEXT NOT NULL,
                    context_summary TEXT NOT NULL,
                    good_hinglish TEXT NOT NULL,
                    valid_alternatives_json TEXT NOT NULL DEFAULT '[]',
                    bad_hinglish TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    why_unsuitable TEXT NOT NULL,
                    is_objective_error INTEGER NOT NULL DEFAULT 1,
                    source_id TEXT NOT NULL REFERENCES provenance_sources(source_id),
                    review_status TEXT NOT NULL DEFAULT 'auto_validated'
                );
                CREATE INDEX IF NOT EXISTS idx_contra_err ON contrastive_examples(error_type);
                """
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)",
                ("schema_version", KNOWLEDGE_SCHEMA_VERSION),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Generic Transactional Upsert Helpers
    # ------------------------------------------------------------------
    def upsert_provenance(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO provenance_sources (
                    source_id, name, publisher, version, license, commercial_allowed,
                    origin_type, languages_json, scripts_json, permitted_use,
                    restrictions, quality_notes, url, review_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["source_id"],
                    rec["name"],
                    rec["publisher"],
                    rec["version"],
                    rec["license"],
                    1 if rec.get("commercial_allowed", True) else 0,
                    rec["origin_type"],
                    _jdump(rec.get("languages", [])),
                    _jdump(rec.get("scripts", [])),
                    rec["permitted_use"],
                    rec.get("restrictions", ""),
                    rec.get("quality_notes", ""),
                    rec.get("url", ""),
                    rec.get("review_status", "auto_validated"),
                    rec.get("created_at", _utc_now()),
                ),
            )
            self._conn.commit()

    def upsert_domain(self, domain_id: str, name: str, parent_id: str | None = None, description: str = "", metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO semantic_domains(domain_id, name, parent_id, description, metadata_json) VALUES (?, ?, ?, ?, ?)",
                (domain_id, name, parent_id, description, _jdump(metadata or {})),
            )

    def upsert_concept(self, concept_id: str, label: str, domain_id: str | None = None, concept_type: str = "general", description: str = "", metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO concepts(concept_id, label, domain_id, concept_type, description, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                (concept_id, label, domain_id, concept_type, description, _jdump(metadata or {})),
            )

    def upsert_lexical_entry(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO lexical_entries (
                    lex_id, preferred_form, alt_forms_json, language_id, historical_origin,
                    usage_languages_json, borrowing_source, is_shared_hi_ur, script,
                    native_script_form, romanization, pronunciation, pos, grammatical_gender,
                    number_info, person_info, countability, transitivity, verb_class,
                    auxiliary_compatibility_json, inflection_pattern, formality, register,
                    region, is_colloquial, is_slang, vulgarity_level, explicitness_level,
                    conversational_frequency, domain_id, keep_english_preferred, source_id,
                    confidence, governance_status, review_status, version, metadata_json, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    entry["lex_id"],
                    entry["preferred_form"],
                    _jdump(entry.get("alt_forms", [])),
                    entry["language_id"],
                    entry.get("historical_origin"),
                    _jdump(entry.get("usage_languages", [entry["language_id"]])),
                    entry.get("borrowing_source"),
                    1 if entry.get("is_shared_hi_ur") else 0,
                    entry["script"],
                    entry.get("native_script_form"),
                    entry.get("romanization"),
                    entry.get("pronunciation"),
                    entry["pos"],
                    entry.get("grammatical_gender"),
                    entry.get("number_info"),
                    entry.get("person_info"),
                    entry.get("countability"),
                    entry.get("transitivity"),
                    entry.get("verb_class"),
                    _jdump(entry.get("auxiliary_compatibility", [])),
                    entry.get("inflection_pattern"),
                    entry.get("formality", "neutral"),
                    entry.get("register", "conversational"),
                    entry.get("region"),
                    1 if entry.get("is_colloquial") else 0,
                    1 if entry.get("is_slang") else 0,
                    int(entry.get("vulgarity_level", 0)),
                    int(entry.get("explicitness_level", 0)),
                    entry.get("conversational_frequency"),
                    entry.get("domain_id"),
                    1 if entry.get("keep_english_preferred") else 0,
                    entry["source_id"],
                    float(entry.get("confidence", 0.85)),
                    entry.get("governance_status", "accepted"),
                    entry.get("review_status", "auto_validated"),
                    entry.get("version", KNOWLEDGE_SCHEMA_VERSION),
                    _jdump(entry.get("metadata", {})),
                    entry.get("updated_at", _utc_now()),
                ),
            )
            self._conn.execute("DELETE FROM lexical_entries_fts WHERE lex_id = ?", (entry["lex_id"],))
            self._conn.execute(
                "INSERT INTO lexical_entries_fts(lex_id, preferred_form, alt_forms, romanization, native_script_form, pos) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry["lex_id"],
                    entry["preferred_form"],
                    " ".join(entry.get("alt_forms", [])),
                    entry.get("romanization") or "",
                    entry.get("native_script_form") or "",
                    entry["pos"],
                ),
            )

    def upsert_sense(self, sense: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO word_senses (
                    sense_id, lex_id, sense_number, concept_id, domain_id, definition,
                    literal_meaning, figurative_meaning, pos_override, contextual_cues_json,
                    contextual_restrictions, register, tone_associations_json,
                    intensity_associations_json, cultural_notes, ambiguity_notes,
                    source_id, confidence, review_status, metadata_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sense["sense_id"],
                    sense["lex_id"],
                    int(sense.get("sense_number", 1)),
                    sense.get("concept_id"),
                    sense.get("domain_id"),
                    sense["definition"],
                    sense.get("literal_meaning"),
                    sense.get("figurative_meaning"),
                    sense.get("pos_override"),
                    _jdump(sense.get("contextual_cues", [])),
                    sense.get("contextual_restrictions"),
                    sense.get("register", "conversational"),
                    _jdump(sense.get("tone_associations", [])),
                    _jdump(sense.get("intensity_associations", [])),
                    sense.get("cultural_notes"),
                    sense.get("ambiguity_notes"),
                    sense["source_id"],
                    float(sense.get("confidence", 0.85)),
                    sense.get("review_status", "auto_validated"),
                    _jdump(sense.get("metadata", {})),
                ),
            )

    def upsert_sense_translation(self, trans: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sense_translations (
                    trans_id, sense_id, english_equiv, hindi_deva, urdu_arab,
                    roman_hindi, roman_urdu, hinglish_realization, alternatives_json,
                    keep_english, register, context_condition, grammar_notes,
                    source_id, confidence
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    trans["trans_id"],
                    trans["sense_id"],
                    trans.get("english_equiv"),
                    trans.get("hindi_deva"),
                    trans.get("urdu_arab"),
                    trans.get("roman_hindi"),
                    trans.get("roman_urdu"),
                    trans["hinglish_realization"],
                    _jdump(trans.get("alternatives", [])),
                    1 if trans.get("keep_english") else 0,
                    trans.get("register", "conversational"),
                    trans.get("context_condition", "general"),
                    trans.get("grammar_notes"),
                    trans["source_id"],
                    float(trans.get("confidence", 0.85)),
                ),
            )

    def upsert_lexical_relation(self, rel_id: str, from_id: str, to_id: str, relation_type: str, notes: str = "", metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO lexical_relations(rel_id, from_id, to_id, relation_type, notes, metadata_json) VALUES (?,?,?,?,?,?)",
                (rel_id, from_id, to_id, relation_type, notes, _jdump(metadata or {})),
            )

    def upsert_expression(self, expr: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO expressions (
                    expr_id, expression_text, language_id, expr_type, literal_meaning,
                    functional_meaning, hinglish_equivalents_json, keep_english_ok,
                    fitting_situations_json, registers_json, intentions_json, emotions_json,
                    emotional_intensity, aggression, profanity_level, offensive_potential,
                    sexual_explicitness, directness, profanity_category,
                    context_functions_json, slur_harm_metadata_json, domain_id,
                    source_id, review_status, metadata_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    expr["expr_id"],
                    expr["expression_text"],
                    expr["language_id"],
                    expr["expr_type"],
                    expr.get("literal_meaning"),
                    expr["functional_meaning"],
                    _jdump(expr.get("hinglish_equivalents", [])),
                    1 if expr.get("keep_english_ok") else 0,
                    _jdump(expr.get("fitting_situations", [])),
                    _jdump(expr.get("registers", ["conversational"])),
                    _jdump(expr.get("intentions", [])),
                    _jdump(expr.get("emotions", [])),
                    int(expr.get("emotional_intensity", 0)),
                    int(expr.get("aggression", 0)),
                    int(expr.get("profanity_level", 0)),
                    int(expr.get("offensive_potential", 0)),
                    int(expr.get("sexual_explicitness", 0)),
                    expr.get("directness", "neutral"),
                    expr.get("profanity_category", "none"),
                    _jdump(expr.get("context_functions", [])),
                    _jdump(expr.get("slur_harm_metadata", {})),
                    expr.get("domain_id"),
                    expr["source_id"],
                    expr.get("review_status", "auto_validated"),
                    _jdump(expr.get("metadata", {})),
                ),
            )
            self._conn.execute("DELETE FROM expressions_fts WHERE expr_id = ?", (expr["expr_id"],))
            self._conn.execute(
                "INSERT INTO expressions_fts(expr_id, expression_text, functional_meaning, hinglish_equivalents) VALUES (?,?,?,?)",
                (
                    expr["expr_id"],
                    expr["expression_text"],
                    expr["functional_meaning"],
                    " ".join(expr.get("hinglish_equivalents", [])),
                ),
            )

    def upsert_contextual_example(self, ex: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO contextual_examples (
                    example_id, granularity, source_english, source_language,
                    linked_sense_ids_json, linked_expr_ids_json, context_description,
                    intended_meaning, intentions_json, emotions_json, tone,
                    emotional_intensity, aggression, profanity_level, offensive_potential,
                    sexual_explicitness, environment_id, event_id, situation_id,
                    relationship_type, speaker_gender, addressee_gender,
                    grammatical_constraints_json, code_switching_decision,
                    hinglish_primary, hinglish_alternatives_json, keep_english,
                    explanation, source_type, source_id, governance_status,
                    review_status, confidence, metadata_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    ex["example_id"],
                    ex["granularity"],
                    ex["source_english"],
                    ex.get("source_language", "en"),
                    _jdump(ex.get("linked_sense_ids", [])),
                    _jdump(ex.get("linked_expr_ids", [])),
                    ex.get("context_description"),
                    ex.get("intended_meaning"),
                    _jdump(ex.get("intentions", [])),
                    _jdump(ex.get("emotions", [])),
                    ex.get("tone"),
                    ex.get("emotional_intensity"),
                    ex.get("aggression"),
                    ex.get("profanity_level"),
                    ex.get("offensive_potential"),
                    ex.get("sexual_explicitness"),
                    ex.get("environment_id"),
                    ex.get("event_id"),
                    ex.get("situation_id"),
                    ex.get("relationship_type"),
                    ex.get("speaker_gender"),
                    ex.get("addressee_gender"),
                    _jdump(ex.get("grammatical_constraints", [])),
                    ex.get("code_switching_decision"),
                    ex["hinglish_primary"],
                    _jdump(ex.get("hinglish_alternatives", [])),
                    1 if ex.get("keep_english") else 0,
                    ex.get("explanation", ""),
                    ex.get("source_type", "project_authored"),
                    ex["source_id"],
                    ex.get("governance_status", "accepted"),
                    ex.get("review_status", "auto_validated"),
                    float(ex.get("confidence", 0.85)),
                    _jdump(ex.get("metadata", {})),
                ),
            )
            self._conn.execute("DELETE FROM contextual_examples_fts WHERE example_id = ?", (ex["example_id"],))
            self._conn.execute(
                "INSERT INTO contextual_examples_fts(example_id, source_english, context_description, hinglish_primary, explanation) VALUES (?,?,?,?,?)",
                (
                    ex["example_id"],
                    ex["source_english"],
                    ex.get("context_description") or "",
                    ex["hinglish_primary"],
                    ex.get("explanation") or "",
                ),
            )

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    # ------------------------------------------------------------------
    # Retrieval & Inspection Queries
    # ------------------------------------------------------------------
    def lookup_word(self, query: str, language_id: str | None = None) -> list[dict[str, Any]]:
        """Look up lexical entries (by preferred form, romanization, alt forms, or native script) with all senses & translations."""
        q = query.strip()
        if not q:
            return []
        q_lower = q.lower()
        with self._lock:
            params: list[Any] = [q_lower, q_lower, q, f'%"{q_lower}"%']
            lang_clause = ""
            if language_id:
                lang_clause = " AND language_id = ?"
                params.append(language_id)
            rows = self._conn.execute(
                f"""
                SELECT DISTINCT l.* FROM lexical_entries l
                LEFT JOIN word_senses ws ON ws.lex_id = l.lex_id
                LEFT JOIN sense_translations st ON st.sense_id = ws.sense_id
                WHERE (
                    LOWER(l.preferred_form) = ?
                    OR LOWER(COALESCE(l.romanization, '')) = ?
                    OR COALESCE(l.native_script_form, '') = ?
                    OR REPLACE(COALESCE(l.native_script_form, ''), '़', '') = ?
                    OR REPLACE(COALESCE(st.hindi_deva, ''), '़', '') = ?
                    OR COALESCE(st.urdu_arab, '') = ?
                    OR LOWER(l.alt_forms_json) LIKE ?
                )
                {lang_clause.replace('language_id', 'l.language_id')}
                ORDER BY l.confidence DESC, l.lex_id ASC
                """,
                [q_lower, q_lower, q, q.replace("\u093c", ""), q.replace("\u093c", ""), q, f'%"{q_lower}"%'] + ([language_id] if language_id else []),
            ).fetchall()
            return [self._hydrate_lexical_entry(r) for r in rows]

    def _hydrate_lexical_entry(self, row: sqlite3.Row) -> dict[str, Any]:
        entry = {
            "lex_id": row["lex_id"],
            "preferred_form": row["preferred_form"],
            "alt_forms": _jload(row["alt_forms_json"], []),
            "language_id": row["language_id"],
            "historical_origin": row["historical_origin"],
            "usage_languages": _jload(row["usage_languages_json"], []),
            "borrowing_source": row["borrowing_source"],
            "is_shared_hi_ur": bool(row["is_shared_hi_ur"]),
            "script": row["script"],
            "native_script_form": row["native_script_form"],
            "romanization": row["romanization"],
            "pronunciation": row["pronunciation"],
            "pos": row["pos"],
            "grammatical_gender": row["grammatical_gender"],
            "number_info": row["number_info"],
            "person_info": row["person_info"],
            "countability": row["countability"],
            "transitivity": row["transitivity"],
            "verb_class": row["verb_class"],
            "auxiliary_compatibility": _jload(row["auxiliary_compatibility_json"], []),
            "inflection_pattern": row["inflection_pattern"],
            "formality": row["formality"],
            "register": row["register"],
            "region": row["region"],
            "is_colloquial": bool(row["is_colloquial"]),
            "is_slang": bool(row["is_slang"]),
            "vulgarity_level": row["vulgarity_level"],
            "explicitness_level": row["explicitness_level"],
            "conversational_frequency": row["conversational_frequency"],
            "domain_id": row["domain_id"],
            "keep_english_preferred": bool(row["keep_english_preferred"]),
            "source_id": row["source_id"],
            "confidence": row["confidence"],
            "governance_status": row["governance_status"],
            "review_status": row["review_status"],
            "version": row["version"],
            "metadata": _jload(row["metadata_json"], {}),
        }
        senses = []
        for sr in self._conn.execute(
            "SELECT * FROM word_senses WHERE lex_id = ? ORDER BY sense_number ASC",
            (row["lex_id"],),
        ).fetchall():
            trans_list = []
            for tr in self._conn.execute(
                "SELECT * FROM sense_translations WHERE sense_id = ? ORDER BY confidence DESC",
                (sr["sense_id"],),
            ).fetchall():
                trans_list.append(
                    {
                        "trans_id": tr["trans_id"],
                        "english_equiv": tr["english_equiv"],
                        "hindi_deva": tr["hindi_deva"],
                        "urdu_arab": tr["urdu_arab"],
                        "roman_hindi": tr["roman_hindi"],
                        "roman_urdu": tr["roman_urdu"],
                        "hinglish_realization": tr["hinglish_realization"],
                        "alternatives": _jload(tr["alternatives_json"], []),
                        "keep_english": bool(tr["keep_english"]),
                        "register": tr["register"],
                        "context_condition": tr["context_condition"],
                        "grammar_notes": tr["grammar_notes"],
                        "confidence": tr["confidence"],
                    }
                )
            senses.append(
                {
                    "sense_id": sr["sense_id"],
                    "sense_number": sr["sense_number"],
                    "concept_id": sr["concept_id"],
                    "domain_id": sr["domain_id"],
                    "definition": sr["definition"],
                    "literal_meaning": sr["literal_meaning"],
                    "figurative_meaning": sr["figurative_meaning"],
                    "pos_override": sr["pos_override"],
                    "contextual_cues": _jload(sr["contextual_cues_json"], []),
                    "contextual_restrictions": sr["contextual_restrictions"],
                    "register": sr["register"],
                    "tone_associations": _jload(sr["tone_associations_json"], []),
                    "intensity_associations": _jload(sr["intensity_associations_json"], []),
                    "cultural_notes": sr["cultural_notes"],
                    "ambiguity_notes": sr["ambiguity_notes"],
                    "translations": trans_list,
                }
            )
        entry["senses"] = senses
        rels = [
            {
                "rel_id": rr["rel_id"],
                "from_id": rr["from_id"],
                "to_id": rr["to_id"],
                "relation_type": rr["relation_type"],
                "notes": rr["notes"],
            }
            for rr in self._conn.execute(
                "SELECT * FROM lexical_relations WHERE from_id = ? OR to_id = ?",
                (row["lex_id"], row["lex_id"]),
            ).fetchall()
        ]
        entry["relations"] = rels
        return entry

    def match_expressions(self, text: str, limit: int = 10) -> list[dict[str, Any]]:
        """Find expressions/idioms/phrases appearing in `text` (longest-phrase first)."""
        lowered = " " + re.sub(r"\s+", " ", text.lower()).strip() + " "
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM expressions ORDER BY LENGTH(expression_text) DESC"
            ).fetchall()
        matched: list[dict[str, Any]] = []
        for r in rows:
            expr_txt = r["expression_text"].lower().strip()
            if not expr_txt:
                continue
            pat = r"(?<!\w)" + re.escape(expr_txt) + r"(?!\w)"
            if re.search(pat, lowered):
                matched.append(
                    {
                        "expr_id": r["expr_id"],
                        "expression_text": r["expression_text"],
                        "language_id": r["language_id"],
                        "expr_type": r["expr_type"],
                        "literal_meaning": r["literal_meaning"],
                        "functional_meaning": r["functional_meaning"],
                        "hinglish_equivalents": _jload(r["hinglish_equivalents_json"], []),
                        "keep_english_ok": bool(r["keep_english_ok"]),
                        "fitting_situations": _jload(r["fitting_situations_json"], []),
                        "registers": _jload(r["registers_json"], []),
                        "intentions": _jload(r["intentions_json"], []),
                        "emotions": _jload(r["emotions_json"], []),
                        "emotional_intensity": r["emotional_intensity"],
                        "aggression": r["aggression"],
                        "profanity_level": r["profanity_level"],
                        "offensive_potential": r["offensive_potential"],
                        "sexual_explicitness": r["sexual_explicitness"],
                        "directness": r["directness"],
                        "profanity_category": r["profanity_category"],
                        "context_functions": _jload(r["context_functions_json"], []),
                        "slur_harm_metadata": _jload(r["slur_harm_metadata_json"], {}),
                        "domain_id": r["domain_id"],
                    }
                )
                if len(matched) >= limit:
                    break
        return matched

    def search_contextual_examples(self, query: str, limit: int = 5, situation_id: str | None = None) -> list[dict[str, Any]]:
        """Retrieve relevant context-labelled examples via FTS5 + optional situation boost."""
        tokens = [t for t in _FTS_CLEAN_RE.split(query.lower()) if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:10])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.* FROM contextual_examples_fts f
                JOIN contextual_examples c ON c.example_id = f.example_id
                WHERE contextual_examples_fts MATCH ? AND c.governance_status = 'accepted'
                ORDER BY CASE WHEN c.situation_id = ? THEN 0 ELSE 1 END, bm25(contextual_examples_fts)
                LIMIT ?
                """,
                (fts_query, situation_id or "", limit),
            ).fetchall()
        return [self._row_to_example(r) for r in rows]

    def _row_to_example(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "example_id": r["example_id"],
            "granularity": r["granularity"],
            "source_english": r["source_english"],
            "source_language": r["source_language"],
            "linked_sense_ids": _jload(r["linked_sense_ids_json"], []),
            "linked_expr_ids": _jload(r["linked_expr_ids_json"], []),
            "context_description": r["context_description"],
            "intended_meaning": r["intended_meaning"],
            "intentions": _jload(r["intentions_json"], []),
            "emotions": _jload(r["emotions_json"], []),
            "tone": r["tone"],
            "emotional_intensity": r["emotional_intensity"],
            "aggression": r["aggression"],
            "profanity_level": r["profanity_level"],
            "offensive_potential": r["offensive_potential"],
            "sexual_explicitness": r["sexual_explicitness"],
            "environment_id": r["environment_id"],
            "event_id": r["event_id"],
            "situation_id": r["situation_id"],
            "relationship_type": r["relationship_type"],
            "speaker_gender": r["speaker_gender"],
            "addressee_gender": r["addressee_gender"],
            "grammatical_constraints": _jload(r["grammatical_constraints_json"], []),
            "code_switching_decision": r["code_switching_decision"],
            "hinglish_primary": r["hinglish_primary"],
            "hinglish_alternatives": _jload(r["hinglish_alternatives_json"], []),
            "keep_english": bool(r["keep_english"]),
            "explanation": r["explanation"],
            "source_type": r["source_type"],
            "source_id": r["source_id"],
            "governance_status": r["governance_status"],
            "review_status": r["review_status"],
            "confidence": r["confidence"],
        }

    def table_counts(self) -> dict[str, int]:
        tables = [
            "provenance_sources",
            "semantic_domains",
            "concepts",
            "lexical_entries",
            "word_senses",
            "sense_translations",
            "lexical_relations",
            "morphology_rules",
            "verb_constructions",
            "grammar_rules",
            "phonology_units",
            "romanization_variants",
            "expressions",
            "expression_ladders",
            "world_entities",
            "world_relations",
            "emotions",
            "intentions",
            "events",
            "environments",
            "situations",
            "relationship_rules",
            "contextual_examples",
            "contrastive_examples",
        ]
        out: dict[str, int] = {}
        with self._lock:
            for tbl in tables:
                out[tbl] = int(self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return out

    def query_all(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        with self._lock:
            self._conn.execute(sql, tuple(params))

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM kb_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)", (key, str(value)))
            self._conn.commit()

    def summary_counts(self) -> dict[str, int]:
        return self.table_counts()
