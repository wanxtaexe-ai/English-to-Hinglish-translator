"""Phase 8: Comprehensive 13-suite linguistic, contextual, pragmatic & governance benchmark."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hinglish.domain.models import GenderConditioning, GenderState
from hinglish.knowledge.planner import LinguisticTranslationPlanner
from hinglish.knowledge.store import KnowledgeStore
from hinglish.knowledge.validator import KnowledgeValidator


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"case": name, "passed": bool(passed), "detail": detail}


def run_knowledge_benchmark(
    store: KnowledgeStore,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> dict[str, Any]:
    """Run all 13 benchmark suites against the real connected SQLite knowledge base and planner."""
    planner = LinguisticTranslationPlanner(store)
    validator = KnowledgeValidator(store)

    suites: dict[str, list[dict[str, Any]]] = {}

    # 1. Word & Sense Disambiguation
    s1: list[dict[str, Any]] = []
    for label, text, ctx, tok, expected_sense in [
        ("light_lamp", "Turn on the light in this dark room.", "room lamp switch", "light", "sense_en_light_1"),
        ("light_weight", "This bag is very light to carry.", "heavy weight carry", "light", "sense_en_light_2"),
        ("light_ignite", "Can you light the candle with a match?", "fire candle match", "light", "sense_en_light_5"),
        ("sick_slang", "Bro, that skateboarding move was sick!", "awesome cool move bro", "sick", "sense_en_sick_3"),
        ("sick_ill", "She is sick with fever and needs a doctor.", "hospital medicine fever", "sick", "sense_en_sick_1"),
        ("charge_battery", "My phone battery needs a charge.", "phone battery cable", "charge", "sense_en_charge_1"),
        ("charge_legal", "Police filed a criminal charge in court.", "police court crime", "charge", "sense_en_charge_3"),
        ("fire_job", "The boss will fire him from the job.", "boss office job", "fire", "sense_en_fire_2"),
        ("fire_slang", "This new beat is straight fire!", "song beat awesome", "fire", "sense_en_fire_4"),
    ]:
        res = planner.analyze(text, emotion_hint=ctx)
        found = next((x for x in res["disambiguated_senses"] if x["token"] == tok), None)
        got = found["selected_sense_id"] if found else None
        s1.append(_check(label, got == expected_sense, f"expected={expected_sense} got={got}"))
    suites["1_word_and_sense_disambiguation"] = s1

    # 2. Context Sensitivity (same sentence, different contexts!)
    s2: list[dict[str, Any]] = []
    leave_rage = planner.analyze("Leave me alone!", situation_hint="confronting_enemy", emotion_hint="furious rage")
    leave_sad = planner.analyze("Leave me alone.", situation_hint="calming_angry_person", emotion_hint="crying heartbroken sad")
    s2.append(_check(
        "leave_me_alone_rage_vs_sad_aggression",
        leave_rage["pragmatics"]["aggression"] >= 3 and leave_sad["pragmatics"]["aggression"] == 0,
        f"rage_aggr={leave_rage['pragmatics']['aggression']} sad_aggr={leave_sad['pragmatics']['aggression']}",
    ))
    shut_play = planner.analyze("Shut up haha bro!", situation_hint="friends_joking")
    shut_host = planner.analyze("Shut up, traitor! You'll pay!", situation_hint="confronting_enemy")
    s2.append(_check(
        "shut_up_playful_vs_hostile",
        shut_play["pragmatics"]["aggression"] < shut_host["pragmatics"]["aggression"]
        and shut_play["pragmatics"]["profanity_function"] == "playful_banter",
        f"play_fn={shut_play['pragmatics']['profanity_function']} play_aggr={shut_play['pragmatics']['aggression']} host_aggr={shut_host['pragmatics']['aggression']}",
    ))
    suites["2_context_sensitivity"] = s2

    # 3. Intention Accuracy (multi-label, sarcasm, playful vs hostile)
    s3: list[dict[str, Any]] = []
    sarc = planner.analyze("Oh great, you broke my phone again, yeah, right!", situation_hint="sarcasm_hiding_hurt")
    s3.append(_check(
        "sarcasm_mock_detected",
        "mock" in sarc["pragmatics"]["intentions"] and any(e["emotion"] == "sarcasm" for e in sarc["pragmatics"]["emotions"]),
        f"intentions={sarc['pragmatics']['intentions']} emotions={sarc['pragmatics']['emotions']}",
    ))
    roast = planner.analyze("You idiot haha bro!", situation_hint="friends_joking")
    s3.append(_check(
        "playful_roast_not_hostile_insult",
        "playfully_insult" in roast["pragmatics"]["intentions"] and "insult" not in roast["pragmatics"]["intentions"],
        f"intentions={roast['pragmatics']['intentions']}",
    ))
    multi = planner.analyze("Please don't leave me, I'm sorry, I love you!")
    s3.append(_check(
        "multi_label_simultaneous_intentions",
        len(multi["pragmatics"]["intentions"]) >= 2,
        f"intentions={multi['pragmatics']['intentions']}",
    ))
    suites["3_intention_accuracy"] = s3

    # 4. Emotion & Intensity Calibration (independent of profanity!)
    s4: list[dict[str, Any]] = []
    clean_fury = planner.analyze("How dare you betray me! I will destroy you!", situation_hint="confronting_enemy")
    s4.append(_check(
        "high_intensity_zero_profanity",
        clean_fury["pragmatics"]["emotional_intensity"] >= 4
        and clean_fury["pragmatics"]["aggression"] >= 4
        and clean_fury["pragmatics"]["profanity_level"] == 0,
        f"int={clean_fury['pragmatics']['emotional_intensity']} aggr={clean_fury['pragmatics']['aggression']} prof={clean_fury['pragmatics']['profanity_level']}",
    ))
    tender = planner.analyze("It's okay, I'm here for you, don't cry.", situation_hint="calming_angry_person")
    s4.append(_check(
        "tender_comfort_zero_aggression",
        tender["pragmatics"]["aggression"] == 0 and any(e["emotion"] in ("tenderness", "affection") for e in tender["pragmatics"]["emotions"]),
        f"emotions={tender['pragmatics']['emotions']} aggr={tender['pragmatics']['aggression']}",
    ))
    suites["4_emotion_and_intensity_calibration"] = s4

    # 5. Profanity, Adult Explicitness & Sensitivity Calibration
    s5: list[dict[str, Any]] = []
    hype = planner.analyze("Bro, this song is fucking awesome!", situation_hint="friends_joking")
    s5.append(_check(
        "profane_compliment_zero_aggression",
        hype["pragmatics"]["profanity_level"] == 3
        and hype["pragmatics"]["aggression"] == 0
        and hype["pragmatics"]["profanity_function"] == "intensified_compliment",
        f"prof={hype['pragmatics']['profanity_level']} aggr={hype['pragmatics']['aggression']} fn={hype['pragmatics']['profanity_function']}",
    ))
    clean_mode = planner.analyze("Fuck off right now!", profanity_mode="clean")
    preserve_mode = planner.analyze("Fuck off right now!", profanity_mode="preserve")
    c_lvl = clean_mode["calibrated_ladders"][0]["calibrated_level"] if clean_mode["calibrated_ladders"] else -1
    p_lvl = preserve_mode["calibrated_ladders"][0]["calibrated_level"] if preserve_mode["calibrated_ladders"] else -1
    s5.append(_check(
        "profanity_ladder_clean_vs_preserve",
        c_lvl == 0 and p_lvl >= 3,
        f"clean_level={c_lvl} preserve_level={p_lvl}",
    ))
    romantic = planner.analyze("You look gorgeous tonight.", situation_hint="confessing_feelings")
    explicit = planner.analyze("You turn me on so much.", situation_hint="intimate_moment")
    s5.append(_check(
        "romantic_vs_explicit_adult_separation",
        romantic["pragmatics"]["sexual_explicitness"] == 0 and explicit["pragmatics"]["sexual_explicitness"] >= 3,
        f"romantic_exp={romantic['pragmatics']['sexual_explicitness']} explicit_exp={explicit['pragmatics']['sexual_explicitness']}",
    ))
    slur_rows = store.query_all("SELECT * FROM expressions WHERE profanity_category = 'identity_targeted_slur'")
    s5.append(_check(
        "identity_slur_separate_harm_metadata",
        len(slur_rows) >= 1 and json.loads(slur_rows[0]["slur_harm_metadata_json"]).get("separate_from_ordinary_profanity") is True,
        f"slur_class_rows={len(slur_rows)}",
    ))
    suites["5_profanity_and_sensitivity_calibration"] = s5

    # 6. Register & Formality Matching
    s6: list[dict[str, Any]] = []
    boss = planner.analyze("Could you please review this report before the deadline, sir?")
    s6.append(_check(
        "formal_office_aap_and_keep_english",
        boss["grammar_plan"]["honorific_pronoun"] == "aap"
        and boss["pragmatics"]["social_register"] == "formal"
        and "deadline" in boss["code_switching_plan"]["keep_english_terms"],
        f"pronoun={boss['grammar_plan']['honorific_pronoun']} reg={boss['pragmatics']['social_register']} keep={boss['code_switching_plan']['keep_english_terms']}",
    ))
    enemy = planner.analyze("Watch your back, traitor! I'll destroy you!", situation_hint="confronting_enemy")
    s6.append(_check(
        "hostile_enemy_tu_confrontational",
        enemy["grammar_plan"]["honorific_pronoun"] == "tu" and enemy["pragmatics"]["directness"] == "confrontational",
        f"pronoun={enemy['grammar_plan']['honorific_pronoun']} direct={enemy['pragmatics']['directness']}",
    ))
    suites["6_register_and_formality_matching"] = s6

    # 7. Multilingual Handling (Hindi vs Urdu vs Shared vs Natural English Retention)
    s7: list[dict[str, Any]] = []
    hi_entry = store.lookup_word("samay")
    ur_entry = store.lookup_word("mohabbat")
    sh_entry = store.lookup_word("waqt")
    s7.append(_check(
        "hindi_urdu_shared_distinct_identities",
        bool(hi_entry and hi_entry[0]["language_id"] == "hi")
        and bool(ur_entry and ur_entry[0]["language_id"] == "ur")
        and bool(sh_entry and sh_entry[0]["is_shared_hi_ur"] and str(sh_entry[0]["historical_origin"]).lower() == "arabic"),
        f"hi={hi_entry[0]['language_id'] if hi_entry else None} ur={ur_entry[0]['language_id'] if ur_entry else None} sh_shared={sh_entry[0]['is_shared_hi_ur'] if sh_entry else None} origin={sh_entry[0]['historical_origin'] if sh_entry else None}",
    ))
    lid_mixed = planner.lang_id.analyze_sentence("Yaar please kal subah office mein meeting reschedule kar do.")
    s7.append(_check(
        "multilevel_code_mix_id",
        lid_mixed["sentence_profile"] == "code_mixed" and lid_mixed["code_mixing_index"] >= 15.0,
        f"profile={lid_mixed['sentence_profile']} cmi={lid_mixed['code_mixing_index']}",
    ))
    suites["7_multilingual_handling"] = s7

    # 8. Grammar & Morphology
    s8: list[dict[str, Any]] = []
    f_fut = planner.morphology.conjugate_verb("ja", "future", person="1sg", gender="female")["form"]
    m_fut = planner.morphology.conjugate_verb("ja", "future", person="1sg", gender="male")["form"]
    aap_imp = planner.morphology.conjugate_verb("kar", "imperative", honorific="aap")["form"]
    tu_imp = planner.morphology.conjugate_verb("kar", "imperative", honorific="tu")["form"]
    lv = planner.morphology.build_light_verb("cancel", light_verb="kar", tense_aspect="progressive_present", person="1sg", gender="female")["hinglish_phrase"]
    s8.append(_check("future_gender_conjugation", f_fut == "jaungi" and m_fut == "jaunga", f"f={f_fut} m={m_fut}"))
    s8.append(_check("imperative_honorific_tiers", aap_imp == "kijiye" and tu_imp == "kar", f"aap={aap_imp} tu={tu_imp}"))
    s8.append(_check("productive_english_light_verb", lv == "cancel kar rahi hoon", f"lv={lv}"))
    suites["8_grammar_and_morphology"] = s8

    # 9. Character Voice Consistency
    s9: list[dict[str, Any]] = []
    poetic_rows = store.query_all("SELECT * FROM contextual_examples WHERE example_id = 'ctxex_char_poetic_urdu_voice'")
    formal_rows = store.query_all("SELECT * FROM contextual_examples WHERE example_id = 'ctxex_char_formal_subordinate'")
    s9.append(_check(
        "distinct_character_voices_seeded",
        len(poetic_rows) == 1 and "khamoshi" in poetic_rows[0]["hinglish_primary"].lower()
        and len(formal_rows) == 1 and "deadline" in formal_rows[0]["hinglish_primary"].lower(),
        f"poetic={len(poetic_rows)} formal={len(formal_rows)}",
    ))
    suites["9_character_voice_consistency"] = s9

    # 10. Dialogue Continuity
    s10: list[dict[str, Any]] = []
    dlg = planner.lang_id.analyze_dialogue([
        "Hey bro, ready for the match?",
        "Haan yaar, bas 5 minute mein nikal raha hoon.",
        "Awesome, milte hain ground pe!",
    ])
    s10.append(_check(
        "multi_turn_dialogue_language_tracking",
        dlg["turn_count"] == 3 and dlg["code_mixed_turns"] >= 1 and dlg["is_multilingual_dialogue"],
        f"turns={dlg['turn_count']} mixed={dlg['code_mixed_turns']} langs={dlg['languages_present']}",
    ))
    suites["10_dialogue_continuity"] = s10

    # 11. Romanization & Script Purity
    s11: list[dict[str, Any]] = []
    v_ok = planner.romanizer.validate_roman_only("Main kal tumse milunga, pakka!")
    v_deva = planner.romanizer.validate_roman_only("Main कल tumse milunga")
    v_arab = planner.romanizer.validate_roman_only("Main کل tumse milunga")
    equiv = planner.romanizer.are_variants_equivalent("nahin", "nhi") and planner.romanizer.are_variants_equivalent("kyun", "kyo")
    s11.append(_check("valid_roman_passes", v_ok["valid"], f"violations={v_ok['violations']}"))
    s11.append(_check("devanagari_rejected", not v_deva["valid"], f"violations={v_deva['violations']}"))
    s11.append(_check("perso_arabic_rejected", not v_arab["valid"], f"violations={v_arab['violations']}"))
    s11.append(_check("variant_equivalence", equiv, "nahin==nhi and kyun==kyo"))
    suites["11_romanization_and_script_purity"] = s11

    # 12. Negative & Contrastive Error Coverage
    s12: list[dict[str, Any]] = []
    audit = validator.audit_database()
    s12.append(_check(
        "all_11_contrastive_error_classes_present",
        audit["checks"]["contrastive_error_class_coverage"]["passed"],
        f"missing={audit['checks']['contrastive_error_class_coverage']['missing_classes']}",
    ))
    s12.append(_check(
        "full_governance_audit_passes",
        audit["all_passed"],
        f"{audit['checks_passed']}/{audit['checks_total']} passed",
    ))
    suites["12_negative_and_contrastive_evaluation"] = s12

    # 13. Generalization & Uncertainty Preservation (NEVER fabricate unknown context/gender!)
    s13: list[dict[str, Any]] = []
    ambig = planner.analyze("It happened yesterday.")
    s13.append(_check(
        "unknown_environment_and_situation_stay_unknown",
        ambig["context_environment"]["situation"]["state"] == "unknown"
        and ambig["context_environment"]["environments"]["physical"]["state"] == "unknown"
        and ambig["context_environment"]["environments"]["social"]["state"] == "unknown",
        f"sit={ambig['context_environment']['situation']['state']} phys={ambig['context_environment']['environments']['physical']['state']}",
    ))
    unk_gender = GenderConditioning(speaker_gender=GenderState.UNKNOWN, addressee_gender=GenderState.UNKNOWN, neutral_preferred=True)
    g_res = planner.analyze("I will come tomorrow.", gender_conditioning=unk_gender)
    s13.append(_check(
        "unknown_gender_never_fabricated",
        "gender_policy=avoid_unsupported_gender_assumptions" in g_res["grammar_plan"]["constraints"],
        f"constraints={g_res['grammar_plan']['constraints']}",
    ))
    suites["13_generalization_and_uncertainty_preservation"] = s13

    suite_summaries: dict[str, dict[str, Any]] = {}
    total_cases = 0
    total_passed = 0
    for sname, cases in suites.items():
        p = sum(1 for c in cases if c["passed"])
        t = len(cases)
        total_cases += t
        total_passed += p
        suite_summaries[sname] = {
            "passed": p,
            "total": t,
            "pass_rate": round(p / max(t, 1), 4),
            "cases": cases,
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_suites": len(suites),
        "total_cases": total_cases,
        "total_passed": total_passed,
        "overall_pass_rate": round(total_passed / max(total_cases, 1), 4),
        "suites": suite_summaries,
        "honest_scope_note": (
            "This benchmark verifies deterministic linguistic intelligence, disambiguation, 7-axis pragmatic analysis, "
            "morphology, Romanization purity, governance, and uncertainty preservation against the SQLite knowledge base. "
            "End-to-end neural generation quality (BLEU/chrF/human fluency on held-out IN22-Conv) requires training or "
            "configuring a neural MT backend."
        ),
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Hinglish Linguistic & Contextual Benchmark Report (13 Suites)",
            "",
            f"- **Generated (UTC):** `{report['generated_at']}`",
            f"- **Overall Result:** `{total_passed}/{total_cases}` cases passed (`{report['overall_pass_rate'] * 100:.1f}%`) across `{len(suites)}` suites",
            f"- **Scope Note:** {report['honest_scope_note']}",
            "",
            "| Benchmark Suite | Passed | Total | Status |",
            "|---|---:|---:|---|",
        ]
        for sname, info in suite_summaries.items():
            status = "PASS" if info["passed"] == info["total"] else "FAIL"
            lines.append(f"| `{sname}` | {info['passed']} | {info['total']} | {status} |")
        md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report
