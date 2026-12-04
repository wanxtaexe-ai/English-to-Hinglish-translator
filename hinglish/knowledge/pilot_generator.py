"""Controlled, provenance-tagged small-scale synthetic pilot generator with automatic validation & quarantine."""

from __future__ import annotations

from typing import Any

from hinglish.knowledge.seed_lexicon import PROV_PILOT
from hinglish.knowledge.store import KnowledgeStore
from hinglish.knowledge.validator import KnowledgeValidator


def run_synthetic_pilot(store: KnowledgeStore) -> dict[str, Any]:
    """Generate a bounded compositional pilot batch across situations, genders, registers, and error traps.

    Strict provenance guarantees:
      - source_type = 'synthetic'
      - review_status = 'unreviewed'
      - is_gold = False
      - Invalid candidates are explicitly quarantined (never silently dropped or accepted).
    """
    validator = KnowledgeValidator(store)

    pilot_candidates: list[dict[str, Any]] = [
        {
            "example_id": "syn_pilot_01_gender_f",
            "granularity": "sentence",
            "source_english": "I'm heading home now, call me once you reach.",
            "context_description": "Confirmed female speaker texting a close friend after college",
            "intended_meaning": "Casual departure update with warm concern",
            "intentions": ["inform", "request"],
            "emotions": ["affection"],
            "tone": "casual",
            "emotional_intensity": 1,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "environment_id": "env_phys_school",
            "relationship_type": "close_friends",
            "speaker_gender": "female",
            "addressee_gender": None,
            "grammatical_constraints": ["speaker_gender=female", "verb_ja_rahi_hoon"],
            "code_switching_decision": "Keep 'call'; feminine progressive 'ja rahi hoon'",
            "hinglish_primary": "Main abhi ghar ja rahi hoon, pahunch ke call karna.",
            "hinglish_alternatives": ["Main ghar nikal rahi hoon, pahunchte hi call kar dena."],
            "explanation": "Controlled synthetic pilot example verifying feminine speaker agreement and unknown addressee preservation.",
        },
        {
            "example_id": "syn_pilot_02_gender_m",
            "granularity": "sentence",
            "source_english": "I'm heading home now, call me once you reach.",
            "context_description": "Confirmed male speaker texting a close friend after college",
            "intended_meaning": "Casual departure update with warm concern",
            "intentions": ["inform", "request"],
            "emotions": ["affection"],
            "tone": "casual",
            "emotional_intensity": 1,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "environment_id": "env_phys_school",
            "relationship_type": "close_friends",
            "speaker_gender": "male",
            "addressee_gender": None,
            "grammatical_constraints": ["speaker_gender=male", "verb_ja_raha_hoon"],
            "code_switching_decision": "Keep 'call'; masculine progressive 'ja raha hoon'",
            "hinglish_primary": "Main abhi ghar ja raha hoon, pahunch ke call karna.",
            "hinglish_alternatives": ["Main ghar nikal raha hoon, pahunchte hi call kar dena."],
            "explanation": "Minimal gender-pair contrast against syn_pilot_01_gender_f.",
        },
        {
            "example_id": "syn_pilot_03_gender_unknown",
            "granularity": "sentence",
            "source_english": "Please send the slides before 5 PM.",
            "context_description": "Office chat message; speaker and addressee genders are unknown",
            "intended_meaning": "Polite deadline request",
            "intentions": ["request"],
            "emotions": [],
            "tone": "polite",
            "emotional_intensity": 0,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "environment_id": "env_phys_office",
            "relationship_type": "colleagues",
            "speaker_gender": None,
            "addressee_gender": None,
            "grammatical_constraints": ["gender_neutral_request"],
            "code_switching_decision": "Keep 'slides', '5 PM', 'please'",
            "hinglish_primary": "Please 5 baje se pehle slides bhej dena.",
            "hinglish_alternatives": ["5 PM se pehle slides bhej dijiye please."],
            "explanation": "Explicitly leaves unknown speaker/addressee gender as NULL and uses gender-neutral imperative.",
        },
        {
            "example_id": "syn_pilot_04_formal_boss",
            "granularity": "sentence",
            "source_english": "Could we reschedule the client call to tomorrow morning?",
            "context_description": "Subordinate speaking formally to manager",
            "intended_meaning": "Polite workplace rescheduling request",
            "intentions": ["request"],
            "emotions": [],
            "tone": "formal",
            "emotional_intensity": 0,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "environment_id": "env_phys_office",
            "relationship_type": "subordinate_to_authority",
            "speaker_gender": None,
            "addressee_gender": None,
            "grammatical_constraints": ["honorific=aap"],
            "code_switching_decision": "Retain 'reschedule' and 'client call'",
            "hinglish_primary": "Kya hum client call kal subah ke liye reschedule kar sakte hain?",
            "hinglish_alternatives": ["Sir, kya client call kal subah shift ho sakti hai?"],
            "explanation": "Natural corporate Hinglish avoiding unnatural calques.",
        },
        {
            "example_id": "syn_pilot_05_playful_roast",
            "granularity": "dialogue",
            "source_english": "Shut up man, you're such an idiot haha!",
            "context_description": "Close friends laughing over a silly mistake",
            "intended_meaning": "Affectionate playful banter (NOT hostile abuse)",
            "intentions": ["banter", "playfully_insult", "joke"],
            "emotions": ["happiness"],
            "tone": "playful",
            "emotional_intensity": 2,
            "aggression": 0,
            "profanity_level": 1,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "situation_id": "sit_friends_joking",
            "relationship_type": "close_friends",
            "speaker_gender": None,
            "addressee_gender": "male",
            "hinglish_primary": "Arre chup kar yaar, tu poora pagal hai haha!",
            "hinglish_alternatives": ["Abey bas kar bro, kitna bada cartoon hai tu!"],
            "explanation": "Demonstrates non-hostile banter calibration.",
        },
        {
            "example_id": "syn_pilot_06_charge_battery",
            "granularity": "sense",
            "source_english": "My phone has almost no charge left.",
            "linked_sense_ids": ["sense_en_charge_1"],
            "context_description": "Checking phone battery while commuting",
            "intended_meaning": "Low electrical battery level",
            "intentions": ["inform"],
            "emotions": ["anxiety"],
            "tone": "casual",
            "emotional_intensity": 1,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "keep_english": False,
            "hinglish_primary": "Mere phone mein bilkul battery nahi bachi hai.",
            "hinglish_alternatives": ["Mera phone almost dead hone wala hai, bilkul charge nahi hai."],
            "explanation": "Disambiguates 'charge' (battery) vs legal accusation or price.",
        },
        {
            "example_id": "syn_pilot_07_charge_price",
            "granularity": "sense",
            "source_english": "How much do they charge for express delivery?",
            "linked_sense_ids": ["sense_en_charge_2"],
            "context_description": "Comparing courier rates",
            "intended_meaning": "Asking fee / price",
            "intentions": ["question"],
            "emotions": [],
            "tone": "conversational",
            "emotional_intensity": 0,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "hinglish_primary": "Express delivery ke liye kitna charge karte hain yeh log?",
            "hinglish_alternatives": ["Express delivery ke kitne paise lagte hain?"],
            "explanation": "Disambiguates 'charge' (price/fee sense).",
        },
        {
            "example_id": "syn_pilot_08_consent_intimate",
            "granularity": "sentence",
            "source_english": "Tell me if this isn't okay, we can stop anytime.",
            "linked_expr_ids": ["expr_is_this_okay"],
            "context_description": "Tender private romantic moment checking consent",
            "intended_meaning": "Caring, respectful consent check",
            "intentions": ["reassure", "express_affection"],
            "emotions": ["tenderness", "affection"],
            "tone": "warm",
            "emotional_intensity": 2,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 1,
            "environment_id": "env_phys_bedroom",
            "situation_id": "sit_intimate_moment",
            "relationship_type": "romantic_partners",
            "hinglish_primary": "Agar yeh theek na lage toh bata dena, hum kabhi bhi ruk sakte hain.",
            "hinglish_alternatives": ["Comfortable nahi ho toh bol dena, koi zabardasti nahi hai."],
            "explanation": "Preserves gentle consent semantics in intimate dialogue.",
        },
        # Intentional negative quarantine test case: contains Devanagari script -> MUST be quarantined!
        {
            "example_id": "syn_pilot_09_quarantine_deva_trap",
            "granularity": "sentence",
            "source_english": "Where are you going right now?",
            "context_description": "Automated validation quarantine verification item (contains forbidden Devanagari)",
            "intended_meaning": "Simple question",
            "intentions": ["question"],
            "emotions": [],
            "tone": "casual",
            "emotional_intensity": 0,
            "aggression": 0,
            "profanity_level": 0,
            "offensive_potential": 0,
            "sexual_explicitness": 0,
            "hinglish_primary": "Tum abhi कहाँ ja rahe ho?",
            "hinglish_alternatives": [],
            "explanation": "Intentional script-purity trap: validator MUST quarantine this synthetic candidate.",
        },
    ]

    accepted_ids: list[str] = []
    quarantined_details: list[dict[str, Any]] = []

    for rec in pilot_candidates:
        rec["source_type"] = "synthetic"
        rec["source_id"] = PROV_PILOT
        rec["review_status"] = "unreviewed"
        rec["is_gold"] = False

        ok, issues = validator.validate_contextual_candidate(rec)
        if ok:
            rec["governance_status"] = "accepted"
            accepted_ids.append(rec["example_id"])
        else:
            rec["governance_status"] = "quarantined"
            quarantined_details.append({"example_id": rec["example_id"], "issues": issues})

        store.upsert_contextual_example(rec)

    store.commit()
    return {
        "total_generated": len(pilot_candidates),
        "accepted_count": len(accepted_ids),
        "quarantined_count": len(quarantined_details),
        "accepted_ids": accepted_ids,
        "quarantined": quarantined_details,
        "provenance_policy": {
            "source_type": "synthetic",
            "review_status": "unreviewed",
            "is_gold": False,
        },
    }
