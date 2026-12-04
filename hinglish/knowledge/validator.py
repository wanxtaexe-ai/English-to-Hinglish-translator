"""Governance, provenance, script-purity, license, and anti-fabrication validator for the Knowledge System."""

from __future__ import annotations

import json
import re
from typing import Any

from hinglish.knowledge.phonology import RomanizationEngine
from hinglish.knowledge.store import KnowledgeStore

_MOJIBAKE_RE = re.compile(r"Ã.|â€|\ufffd|\x00")
_VALID_GOVERNANCE = frozenset({"accepted", "quarantined", "rejected", "unverified", "evaluation_only"})
_VALID_REVIEW = frozenset({"unreviewed", "auto_validated", "human_reviewed"})
_VALID_GRANULARITIES = frozenset({"word", "sense", "phrase", "idiom", "sentence", "dialogue", "scene", "character", "episode"})
_VALID_LANG_IDS = frozenset({"en", "hi", "ur", "hi_ur_shared", "ambiguous", "other"})
_REJECTED_SOURCE_SLUGS = frozenset({
    "phinc", "hinge", "wmt22_mixmt", "gupshup", "opensubtitles", "indicdialogue",
    "l3cube_hingcorpus", "baatcheet_corpus", "comi_lingua", "dstc2_hinglish",
    "mendeley_v3", "ted2020", "opus_qed", "hinglish_dump", "icfd_31k",
})


class KnowledgeValidator:
    """Runs integrity, linguistic, provenance, license, and anti-fabrication checks across all 14 knowledge families."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store
        self.romanizer = RomanizationEngine(store)

    def validate_contextual_candidate(self, record: dict[str, Any]) -> tuple[bool, list[str]]:
        """Validate a single contextual translation example candidate before insertion or acceptance."""
        issues: list[str] = []
        src = str(record.get("source_english", "")).strip()
        tgt = str(record.get("hinglish_primary", "")).strip()
        if not src:
            issues.append("missing_source_english")
        if not tgt:
            issues.append("missing_hinglish_primary")
        if _MOJIBAKE_RE.search(src) or _MOJIBAKE_RE.search(tgt):
            issues.append("encoding_mojibake_detected")

        # Strict Roman-only check on primary + all alternatives
        if tgt:
            rcheck = self.romanizer.validate_roman_only(tgt)
            if not rcheck["valid"]:
                issues.append(f"non_roman_target:{','.join(rcheck['violations'])}")
        for alt in record.get("hinglish_alternatives", []):
            acheck = self.romanizer.validate_roman_only(str(alt))
            if not acheck["valid"]:
                issues.append(f"non_roman_alternative:{','.join(acheck['violations'])}")

        # Granularity check
        if record.get("granularity") not in _VALID_GRANULARITIES:
            issues.append(f"invalid_granularity:{record.get('granularity')}")

        # Pragmatic 0-5 bounds check
        for axis in ("emotional_intensity", "aggression", "profanity_level", "offensive_potential", "sexual_explicitness"):
            v = int(record.get(axis, 0))
            if v < 0 or v > 5:
                issues.append(f"axis_out_of_bounds:{axis}={v}")

        # Provenance & anti-misclassification rules
        src_type = str(record.get("source_type", "")).strip()
        review_status = str(record.get("review_status", "unreviewed")).strip()
        is_gold = bool(record.get("is_gold", False))
        if not src_type:
            issues.append("missing_source_type")
        if src_type == "synthetic" and review_status == "human_reviewed":
            issues.append("synthetic_cannot_be_auto_marked_human_reviewed")
        if src_type == "synthetic" and is_gold:
            issues.append("synthetic_cannot_be_gold")
        if review_status not in _VALID_REVIEW:
            issues.append(f"invalid_review_status:{review_status}")

        gov = str(record.get("governance_status", "accepted")).strip()
        if gov not in _VALID_GOVERNANCE:
            issues.append(f"invalid_governance_status:{gov}")

        # Anti-fabrication: gender fields must be None or valid enum
        for gfield in ("speaker_gender", "addressee_gender"):
            gv = record.get(gfield)
            if gv is not None and gv not in ("male", "female", "neutral", "ambiguous", "unknown"):
                issues.append(f"invalid_{gfield}:{gv}")

        # Blocked upstream source guard
        sid = str(record.get("source_id", "")).lower()
        for bad in _REJECTED_SOURCE_SLUGS:
            if bad in sid:
                issues.append(f"blocked_source_detected:{bad}")

        return (len(issues) == 0, issues)

    def audit_database(self) -> dict[str, Any]:
        """Run full-database audit across provenance, lexicon, expressions, contextual & contrastive tables."""
        checks: dict[str, dict[str, Any]] = {}

        # 1. Provenance & license audit (no rejected datasets accepted for commercial training)
        prov_rows = self.store.query_all("SELECT * FROM provenance_sources")
        bad_prov = [
            r["source_id"] for r in prov_rows
            if r["commercial_allowed"] and any(b in r["source_id"].lower() for b in _REJECTED_SOURCE_SLUGS)
        ]
        eval_in_train = [
            r["source_id"] for r in prov_rows
            if "evaluation" in str(r["permitted_use"]).lower()
            and "never" in str(r["restrictions"]).lower()
            and "training" in str(r["permitted_use"]).lower()
            and "not" not in str(r["permitted_use"]).lower()
        ]
        checks["provenance_license_gate"] = {
            "passed": len(bad_prov) == 0 and len(eval_in_train) == 0,
            "total_sources": len(prov_rows),
            "blocked_accepted": bad_prov,
            "eval_only_leaked_to_training": eval_in_train,
        }

        # 2. Multilingual separation check (Hindi, Urdu, English, and shared Hindi-Urdu all distinct)
        lang_counts = {
            r["language_id"]: r["cnt"]
            for r in self.store.query_all("SELECT language_id, COUNT(*) AS cnt FROM lexical_entries GROUP BY language_id")
        }
        shared_cnt = int(
            self.store.query_all("SELECT COUNT(*) AS cnt FROM lexical_entries WHERE is_shared_hi_ur = 1")[0]["cnt"]
        )
        invalid_langs = [k for k in lang_counts if k not in _VALID_LANG_IDS]
        checks["multilingual_separation"] = {
            "passed": (
                len(invalid_langs) == 0
                and lang_counts.get("en", 0) > 0
                and lang_counts.get("hi", 0) > 0
                and lang_counts.get("ur", 0) > 0
                and shared_cnt > 0
            ),
            "language_counts": lang_counts,
            "shared_hi_ur_entries": shared_cnt,
            "invalid_languages": invalid_langs,
        }

        # 3. Polysemy check (multi-sense words genuinely have >1 distinct sense)
        poly_rows = self.store.query_all(
            """
            SELECT l.preferred_form, COUNT(s.sense_id) AS sense_cnt
            FROM lexical_entries l
            JOIN word_senses s ON s.lex_id = l.lex_id
            GROUP BY l.lex_id
            HAVING sense_cnt >= 3
            """
        )
        checks["polysemy_coverage"] = {
            "passed": len(poly_rows) >= 8,
            "polysemous_entries_with_3plus_senses": len(poly_rows),
            "examples": [f"{r['preferred_form']}({r['sense_cnt']})" for r in poly_rows[:12]],
        }

        # 4. Romanization purity on all sense_translations, contextual_examples, and contrastive_examples
        non_roman_violations: list[str] = []
        for r in self.store.query_all("SELECT trans_id, hinglish_realization FROM sense_translations"):
            if not self.romanizer.validate_roman_only(r["hinglish_realization"])["valid"]:
                non_roman_violations.append(f"sense_translations:{r['trans_id']}")
        for r in self.store.query_all("SELECT example_id, hinglish_primary, hinglish_alternatives_json FROM contextual_examples WHERE governance_status != 'quarantined'"):
            if not self.romanizer.validate_roman_only(r["hinglish_primary"])["valid"]:
                non_roman_violations.append(f"contextual_examples:{r['example_id']}")
            for alt in json.loads(r["hinglish_alternatives_json"] or "[]"):
                if not self.romanizer.validate_roman_only(str(alt))["valid"]:
                    non_roman_violations.append(f"contextual_examples_alt:{r['example_id']}")
        for r in self.store.query_all("SELECT contrast_id, good_hinglish FROM contrastive_examples"):
            if not self.romanizer.validate_roman_only(r["good_hinglish"])["valid"]:
                non_roman_violations.append(f"contrastive_examples:{r['contrast_id']}")
        checks["romanization_script_purity"] = {
            "passed": len(non_roman_violations) == 0,
            "violations": non_roman_violations,
        }

        # 5. Pragmatic axis separation check (verify non-hostile high-profanity AND high-intensity zero-profanity exist!)
        playful_prof = self.store.query_all(
            "SELECT expr_id FROM expressions WHERE profanity_level >= 3 AND aggression = 0"
        )
        intense_clean = self.store.query_all(
            "SELECT example_id FROM contextual_examples WHERE emotional_intensity >= 4 AND profanity_level = 0"
        )
        slur_sep = self.store.query_all(
            "SELECT expr_id FROM expressions WHERE profanity_category = 'identity_targeted_slur'"
        )
        checks["pragmatic_axis_independence"] = {
            "passed": len(playful_prof) > 0 and len(intense_clean) > 0 and len(slur_sep) > 0,
            "high_profanity_zero_aggression_count": len(playful_prof),
            "high_intensity_zero_profanity_count": len(intense_clean),
            "dedicated_slur_classification_count": len(slur_sep),
        }

        # 6. Synthetic & Gold honesty check (no synthetic row marked human_reviewed or gold)
        syn_rows = self.store.query_all(
            "SELECT example_id, review_status, metadata_json FROM contextual_examples WHERE source_type = 'synthetic'"
        )
        bad_syn = [
            r["example_id"]
            for r in syn_rows
            if r["review_status"] == "human_reviewed" or bool(json.loads(r["metadata_json"] or "{}").get("is_gold"))
        ]
        checks["synthetic_provenance_honesty"] = {
            "passed": len(bad_syn) == 0,
            "synthetic_total": len(syn_rows),
            "misclassified_synthetic_rows": bad_syn,
        }

        # 7. Contrastive error-class completeness check (all 11 classes covered)
        c_types = {
            r["error_type"]
            for r in self.store.query_all("SELECT DISTINCT error_type FROM contrastive_examples")
        }
        expected_11 = {
            "semantic_error", "grammar_error", "context_mismatch", "wrong_tone",
            "wrong_intention", "excessive_profanity", "insufficient_intensity",
            "wrong_gender_agreement", "unnatural_code_switching",
            "inappropriate_register", "wrong_character_voice",
        }
        missing_11 = sorted(expected_11 - c_types)
        checks["contrastive_error_class_coverage"] = {
            "passed": len(missing_11) == 0,
            "covered_count": len(c_types),
            "missing_classes": missing_11,
        }

        # 8. Contextual granularity completeness check (all 9 granularities)
        g_types = {
            r["granularity"]
            for r in self.store.query_all("SELECT DISTINCT granularity FROM contextual_examples WHERE governance_status = 'accepted'")
        }
        missing_g = sorted(_VALID_GRANULARITIES - g_types)
        checks["contextual_granularity_coverage"] = {
            "passed": len(missing_g) == 0,
            "covered_count": len(g_types),
            "missing_granularities": missing_g,
        }

        # 9. Foreign key integrity check
        fk_errors = self.store.query_all("PRAGMA foreign_key_check")
        checks["sqlite_foreign_key_integrity"] = {
            "passed": len(fk_errors) == 0,
            "violation_count": len(fk_errors),
        }

        # 10. FTS5 index synchronization check
        fts_mismatches: list[str] = []
        for base, fts in (
            ("lexical_entries", "lexical_entries_fts"),
            ("expressions", "expressions_fts"),
            ("contextual_examples", "contextual_examples_fts"),
        ):
            cb = int(self.store.query_all(f"SELECT COUNT(*) AS c FROM {base}")[0]["c"])
            cf = int(self.store.query_all(f"SELECT COUNT(*) AS c FROM {fts}")[0]["c"])
            if cb != cf:
                fts_mismatches.append(f"{base}({cb})!={fts}({cf})")
        checks["fts5_index_sync"] = {
            "passed": len(fts_mismatches) == 0,
            "mismatches": fts_mismatches,
        }

        # 11. Graph connectedness check (no orphan concepts, no senseles lexemes, no unlinked world entities)
        orphan_concepts = int(self.store.query_all("""
            SELECT COUNT(*) AS c FROM concepts c
            LEFT JOIN word_senses s ON s.concept_id = c.concept_id
            LEFT JOIN world_entities w ON w.concept_id = c.concept_id
            WHERE s.sense_id IS NULL AND w.entity_id IS NULL
        """)[0]["c"])
        lex_no_sense = int(self.store.query_all("""
            SELECT COUNT(*) AS c FROM lexical_entries l
            LEFT JOIN word_senses s ON s.lex_id = l.lex_id
            WHERE s.sense_id IS NULL
        """)[0]["c"])
        sense_no_trans = int(self.store.query_all("""
            SELECT COUNT(*) AS c FROM word_senses s
            LEFT JOIN sense_translations t ON t.sense_id = s.sense_id
            WHERE t.trans_id IS NULL
        """)[0]["c"])
        world_no_concept = int(self.store.query_all("SELECT COUNT(*) AS c FROM world_entities WHERE concept_id IS NULL")[0]["c"])
        checks["graph_connectedness"] = {
            "passed": (orphan_concepts == 0 and lex_no_sense == 0 and sense_no_trans == 0 and world_no_concept == 0),
            "orphan_concepts": orphan_concepts,
            "lexemes_without_senses": lex_no_sense,
            "senses_without_translations": sense_no_trans,
            "world_entities_without_concept": world_no_concept,
        }

        # 12. JSON cross-reference integrity (linked sense_ids, expr_ids, situations, emotions, intentions)
        valid_senses = {r["sense_id"] for r in self.store.query_all("SELECT sense_id FROM word_senses")}
        valid_exprs = {r["expr_id"] for r in self.store.query_all("SELECT expr_id FROM expressions")}
        valid_sits = {r["situation_id"] for r in self.store.query_all("SELECT situation_id FROM situations")}
        valid_ints = {r["name"] for r in self.store.query_all("SELECT name FROM intentions")}
        valid_emos = {r["name"] for r in self.store.query_all("SELECT name FROM emotions")}
        dangling: list[str] = []
        for r in self.store.query_all("SELECT example_id, linked_sense_ids_json, linked_expr_ids_json, intentions_json, emotions_json FROM contextual_examples"):
            for sid in json.loads(r["linked_sense_ids_json"] or "[]"):
                if sid not in valid_senses:
                    dangling.append(f"ctx:{r['example_id']}->sense:{sid}")
            for eid in json.loads(r["linked_expr_ids_json"] or "[]"):
                if eid not in valid_exprs:
                    dangling.append(f"ctx:{r['example_id']}->expr:{eid}")
            for it in json.loads(r["intentions_json"] or "[]"):
                if it not in valid_ints:
                    dangling.append(f"ctx:{r['example_id']}->int:{it}")
            for em in json.loads(r["emotions_json"] or "[]"):
                if em not in valid_emos:
                    dangling.append(f"ctx:{r['example_id']}->emo:{em}")
        for r in self.store.query_all("SELECT expr_id, fitting_situations_json, intentions_json, emotions_json FROM expressions"):
            for sid in json.loads(r["fitting_situations_json"] or "[]"):
                if sid not in valid_sits:
                    dangling.append(f"expr:{r['expr_id']}->sit:{sid}")
            for it in json.loads(r["intentions_json"] or "[]"):
                if it not in valid_ints:
                    dangling.append(f"expr:{r['expr_id']}->int:{it}")
            for em in json.loads(r["emotions_json"] or "[]"):
                if em not in valid_emos:
                    dangling.append(f"expr:{r['expr_id']}->emo:{em}")
        checks["json_cross_reference_integrity"] = {
            "passed": len(dangling) == 0,
            "dangling_references": dangling[:20],
        }

        all_passed = all(c["passed"] for c in checks.values())
        return {
            "all_passed": all_passed,
            "checks_passed": sum(1 for c in checks.values() if c["passed"]),
            "checks_total": len(checks),
            "checks": checks,
        }
