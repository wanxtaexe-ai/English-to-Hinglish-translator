"""End-to-end logical linguistic & contextual analysis planner integrated into TranslationPipeline."""

from __future__ import annotations

from typing import Any

from hinglish.domain.models import CompressedContextPacket, GenderConditioning, StyleConfig
from hinglish.knowledge.lang_id import MultiLevelLanguageIdentifier
from hinglish.knowledge.morphology import MorphologyEngine
from hinglish.knowledge.phonology import RomanizationEngine
from hinglish.knowledge.pragmatics import PragmaticAnalyzer
from hinglish.knowledge.schema import CertaintyState
from hinglish.knowledge.store import KnowledgeStore


class LinguisticTranslationPlanner:
    """Executes the full logical pipeline from Section 23 using connected SQLite knowledge resources.

    Stages:
      1. Multi-level language & code-mix identification (char/word/phrase/sentence/dialogue)
      2. Source understanding & word-sense disambiguation
      3. Phrase & idiom interpretation (literal vs functional equivalence)
      4. Context analysis (physical/social/psychological environments & situations; never fabricates unknown)
      5. Speech intention, emotion, intensity, aggression, profanity & register analysis (7 independent axes)
      6. Character voice & relationship conditioning
      7. Grammatical planning (SOV, gender agreement, honorifics tu/tum/aap, ergative ne, negation)
      8. Code-switching & English retention decisions
      9. Context-matched candidate retrieval & multi-level register ladder calibration
     10. Romanization & script-purity validation helpers
    """

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store
        self.lang_id = MultiLevelLanguageIdentifier(store)
        self.romanizer = RomanizationEngine(store)
        self.morphology = MorphologyEngine(store)
        self.pragmatics = PragmaticAnalyzer(store)

    def analyze(
        self,
        source_text: str,
        context_packet: CompressedContextPacket | None = None,
        gender_conditioning: GenderConditioning | None = None,
        style: StyleConfig | None = None,
        emotion_hint: str = "",
        situation_hint: str | None = None,
        environment_hint: str | None = None,
        profanity_mode: str = "preserve",
        intensity_preference: str = "preserve",
        register_override: str = "auto",
    ) -> dict[str, Any]:
        """Run the full connected linguistic & contextual pipeline and return a structured plan."""
        # Collect real (non-fabricated) surrounding context strings
        ctx_parts: list[str] = []
        relationship_type: str | None = None
        character_voice: dict[str, Any] | None = None

        if context_packet is not None:
            ctx_parts.extend(context_packet.hierarchy_summaries.values())
            for t in context_packet.immediate_turns[-4:]:
                ctx_parts.append(str(t.get("source_text", "")))
            if context_packet.relevant_relationships:
                relationship_type = context_packet.relevant_relationships[0].get("relation_type")
            if context_packet.active_characters:
                c0 = context_packet.active_characters[0]
                character_voice = {
                    "name": c0.get("name"),
                    "grammatical_gender": c0.get("grammatical_gender"),
                    "personality": c0.get("personality") or None,
                    "speech_style": c0.get("speech_style") or None,
                    "certainty": CertaintyState.KNOWN.value if (c0.get("personality") or c0.get("speech_style")) else CertaintyState.UNKNOWN.value,
                }
        context_text = " ".join(p for p in ctx_parts if p)

        # Stage 1: Multi-level Language & Code-Mix ID
        lang_analysis = self.lang_id.analyze_sentence(source_text)
        token_langs = {
            t["token"].lower(): t["lang"]
            for t in lang_analysis.get("tokens", [])
        }

        # Stage 2: Word-Sense Disambiguation (using full context + hints + token language ID!)
        full_wsd_context = " ".join(
            p for p in (context_text, emotion_hint, situation_hint or "", environment_hint or "") if p
        )
        disambiguated_senses = self.pragmatics.disambiguate_senses(
            source_text, context_text=full_wsd_context, token_langs=token_langs
        )

        # Stage 3: Phrase & Idiom Interpretation
        matched_expressions = self.store.match_expressions(source_text, limit=8)

        # Stage 4: Independent Environment & Situation Analysis (never fabricates unknown!)
        env_sit = self.pragmatics.detect_environment_and_situation(
            source_text,
            context_text=f"{context_text} {emotion_hint}".strip(),
            explicit_environment=environment_hint,
            explicit_situation=situation_hint,
        )
        situation_id = env_sit["situation"]["value"]
        env_ids = {k: v["value"] for k, v in env_sit["environments"].items()}

        # Stage 5: 7-Axis Pragmatics (Emotions, Intentions, Intensity, Aggression, Profanity, Explicitness, Register)
        prag = self.pragmatics.analyze_pragmatics(
            text=source_text,
            matched_expressions=matched_expressions,
            context_text=context_text,
            emotion_hint=emotion_hint,
            relationship_type=relationship_type,
            situation_id=situation_id,
            disambiguated_senses=disambiguated_senses,
            environment_ids=env_ids,
        )

        # Apply intensity_preference cleanly while keeping source emotional_intensity intact
        target_emotional_intensity = prag.emotional_intensity
        if intensity_preference == "softer":
            target_emotional_intensity = max(0, prag.emotional_intensity - 1)
        elif intensity_preference == "stronger":
            target_emotional_intensity = min(5, prag.emotional_intensity + 1)

        # Honor explicit user register/intensity preferences without erasing detected source pragmatics
        effective_register = prag.social_register
        if register_override and register_override != "auto":
            effective_register = register_override
        elif style and style.style.value != "adaptive":
            effective_register = style.style.value

        # Stage 6: Relationship & Honorific Resolution
        rel_rule = self.pragmatics.lookup_relationship_rule(relationship_type)
        if rel_rule:
            honorific_pronoun = rel_rule["default_pronoun"]
            honorific_certainty = CertaintyState.KNOWN.value
        elif effective_register in ("formal", "polite_formal"):
            honorific_pronoun = "aap"
            honorific_certainty = CertaintyState.INFERRED.value
        elif prag.aggression >= 4:
            honorific_pronoun = "tu"
            honorific_certainty = CertaintyState.INFERRED.value
        else:
            honorific_pronoun = "tum"
            honorific_certainty = CertaintyState.INFERRED.value

        # Stage 7: Grammatical Planning
        speaker_gender = gender_conditioning.speaker_gender.value if gender_conditioning else "unknown"
        addressee_gender = gender_conditioning.addressee_gender.value if gender_conditioning else "unknown"
        grammar_constraints: list[str] = [
            "matrix_word_order=SOV",
            f"honorific_pronoun={honorific_pronoun} ({honorific_certainty})",
            f"speaker_gender={speaker_gender}",
            f"addressee_gender={addressee_gender}",
            "output_script=hi-Latn (strictly Roman Latin only; zero Devanagari or Perso-Arabic)",
        ]
        if speaker_gender in ("unknown", "ambiguous"):
            grammar_constraints.append("gender_policy=avoid_unsupported_gender_assumptions")
        if any(tok in source_text.lower().split() for tok in ("don't", "do", "not", "never", "stop")):
            grammar_constraints.append("negation_rule=use_mat_for_imperative_and_nahi_for_declarative")

        # Verb construction notes (e.g., polysemous 'get', 'make', 'take')
        verb_notes: list[dict[str, Any]] = []
        for tok in ("get", "make", "take"):
            if f" {tok} " in f" {source_text.lower()} " or source_text.lower().startswith(f"{tok} "):
                vc = self.morphology.lookup_verb_constructions(tok)
                if vc:
                    verb_notes.append({"verb": tok, "constructions_available": len(vc[0]["constructions"]), "notes": vc[0]["notes"]})

        # Stage 8: Language Selection & Code-Switching Decisions
        keep_english_terms = [
            s["token"] for s in disambiguated_senses if s.get("keep_english_preferred")
        ]
        if context_packet is not None:
            for g in context_packet.matched_glossary:
                if g.get("keep_english") and g["source_term"] not in keep_english_terms:
                    keep_english_terms.append(g["source_term"])

        lexical_style_bias = "balanced_hi_ur_hinglish"
        if character_voice and character_voice.get("speech_style") and "poetic" in str(character_voice["speech_style"]).lower():
            lexical_style_bias = "urdu_poetic_leaning"
        elif effective_register == "formal":
            lexical_style_bias = "polite_standard_hinglish"
        elif effective_register in ("slang", "slang_colloquial", "casual_playful"):
            lexical_style_bias = "colloquial_urban_hinglish"

        # Stage 9: Reference Candidate Retrieval & Expression Ladder Calibration
        ladders = self.pragmatics.select_ladder_alternatives(
            prag, source_text, profanity_mode=profanity_mode, intensity_preference=intensity_preference
        )
        matched_examples = self.store.search_contextual_examples(
            source_text, limit=3, situation_id=situation_id
        )

        # Stage 10: Construct concise conditioning lines for neural backends
        emo_summary = ",".join(f"{e['emotion']}:{e['intensity']}" for e in prag.emotions) or "none"
        conditioning_lines: list[str] = [
            f"[LANG_PROFILE] profile={lang_analysis['sentence_profile']} matrix={lang_analysis['matrix_language']} cmi={lang_analysis['code_mixing_index']}",
            (
                f"[PRAGMATICS] intentions={','.join(prag.intentions)} "
                f"emotions={emo_summary} "
                f"intensity={prag.emotional_intensity}/5 target_intensity={target_emotional_intensity}/5 "
                f"aggression={prag.aggression}/5 "
                f"profanity={prag.profanity_level}/5 offensive={prag.offensive_potential}/5 "
                f"explicitness={prag.sexual_explicitness}/5 register={effective_register} "
                f"directness={prag.directness} profanity_mode={profanity_mode} intensity_pref={intensity_preference}"
            ),
            f"[GRAMMAR_PLAN] {'; '.join(grammar_constraints)}",
            f"[CODE_SWITCH] bias={lexical_style_bias} keep_english={','.join(keep_english_terms) or 'auto'}",
        ]
        if disambiguated_senses:
            sense_summary = "; ".join(
                f"{s['token']}->{s['selected_sense_id']}({s['certainty']})"
                for s in disambiguated_senses[:5]
            )
            conditioning_lines.append(f"[SENSES] {sense_summary}")
        if matched_expressions:
            expr_summary = "; ".join(
                f"'{e['expression_text']}'->{e['hinglish_equivalents'][0] if e['hinglish_equivalents'] else e['functional_meaning']}"
                for e in matched_expressions[:3]
            )
            conditioning_lines.append(f"[EXPRESSIONS] {expr_summary}")
        if ladders:
            conditioning_lines.append(
                "[LADDER_CALIBRATION] " + "; ".join(
                    f"{ld['communicative_function']}(L{ld['calibrated_level']})='{ld['recommended_realization']}'"
                    for ld in ladders[:2]
                )
            )

        return {
            "pipeline_stages": [
                "language_and_code_mix_id",
                "word_sense_disambiguation",
                "phrase_and_idiom_interpretation",
                "environment_and_situation_analysis",
                "pragmatics_7_axis_analysis",
                "character_and_relationship_analysis",
                "grammatical_planning",
                "code_switching_planning",
                "reference_and_ladder_retrieval",
                "romanization_and_validation_ready",
            ],
            "language_analysis": lang_analysis,
            "disambiguated_senses": disambiguated_senses,
            "matched_expressions": matched_expressions,
            "context_environment": env_sit,
            "pragmatics": prag.to_dict(),
            "effective_controls": {
                "effective_register": effective_register,
                "profanity_mode": profanity_mode,
                "intensity_preference": intensity_preference,
                "target_emotional_intensity": target_emotional_intensity,
                "register_override": register_override,
                "lexical_style_bias": lexical_style_bias,
            },
            "relationship_rule": rel_rule,
            "character_voice": character_voice,
            "grammar_plan": {
                "honorific_pronoun": honorific_pronoun,
                "honorific_certainty": honorific_certainty,
                "constraints": grammar_constraints,
                "verb_notes": verb_notes,
            },
            "code_switching_plan": {
                "keep_english_terms": keep_english_terms,
                "lexical_style_bias": lexical_style_bias,
                "allow_pure_english_or_hindi": True,
            },
            "calibrated_ladders": ladders,
            "retrieved_contextual_examples": matched_examples,
            "prompt_conditioning_lines": conditioning_lines,
        }
