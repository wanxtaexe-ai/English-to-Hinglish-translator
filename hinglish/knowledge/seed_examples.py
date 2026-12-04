"""Phase 6 seed builder: Multi-level context-labelled examples (9 granularities) & contrastive negative examples (11 error classes)."""

from __future__ import annotations

import json

from hinglish.knowledge.seed_lexicon import PROV_LING
from hinglish.knowledge.store import KnowledgeStore


def _j(val: object) -> str:
    return json.dumps(val, ensure_ascii=False)


def seed_contextual_and_contrastive_examples(store: KnowledgeStore) -> None:
    """Seed Families L (multi-level one-to-many contextual examples) and M (11-class contrastive negative examples)."""
    # ------------------------------------------------------------------
    # L. Context-Labelled Translation Examples across ALL 9 Granularities
    #    (word, sense, phrase, idiom, sentence, dialogue, scene, character, episode)
    #    Unknown fields are explicitly None (NEVER fabricated!).
    # ------------------------------------------------------------------
    examples = [
        # 1. WORD & SENSE granularity (same word 'light' -> 5 distinct meanings!)
        {
            "example_id": "ctxex_sense_light_lamp", "granularity": "sense",
            "source_english": "Turn on the light, it's too dark in here.",
            "linked_sense_ids": ["sense_en_light_1"],
            "context_description": "Entering a dark room at night",
            "intended_meaning": "Switch on electric illumination",
            "intentions": ["request"], "emotions": [], "tone": "casual",
            "emotional_intensity": 0, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_phys_home", "speaker_gender": None, "addressee_gender": None,
            "code_switching_decision": "Retain 'light' (natural urban Hinglish) + Hindi imperative 'on kar do'",
            "hinglish_primary": "Light on kar do, yahan bahut andhera hai.",
            "hinglish_alternatives": ["Light jala do, kaafi andhera hai yahan."],
            "explanation": "Urban Indian speakers almost universally say 'light on kar do' rather than formal 'prakash chalu kijiye'.",
        },
        {
            "example_id": "ctxex_sense_light_weight", "granularity": "sense",
            "source_english": "This bag is surprisingly light.",
            "linked_sense_ids": ["sense_en_light_2"],
            "context_description": "Lifting a travel bag",
            "intended_meaning": "Low physical weight",
            "intentions": ["inform"], "emotions": ["happiness"], "tone": "conversational",
            "emotional_intensity": 1, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "speaker_gender": None, "addressee_gender": None,
            "code_switching_decision": "Keep 'bag', translate weight sense 'light' -> 'halka'",
            "hinglish_primary": "Yeh bag toh kaafi halka hai.",
            "hinglish_alternatives": ["Yeh bag umeed se zyada halka hai."],
            "explanation": "Weight sense of 'light' maps to 'halka', NOT 'roshni'.",
        },
        {
            "example_id": "ctxex_sense_light_ignite", "granularity": "sense",
            "source_english": "Can you light the candles before the guests arrive?",
            "linked_sense_ids": ["sense_en_light_5"],
            "context_description": "Preparing home for dinner guests",
            "intended_meaning": "Ignite candles",
            "intentions": ["request"], "emotions": ["excitement"], "tone": "warm",
            "emotional_intensity": 1, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_phys_home", "event_id": "evt_celebration",
            "code_switching_decision": "Verb sense 'light' -> 'jala dena'",
            "hinglish_primary": "Guests ke aane se pehle candles jala doge kya?",
            "hinglish_alternatives": ["Mehmano ke aane se pehle candles jala do na."],
            "explanation": "Ignite sense of 'light' maps to 'jalana'.",
        },
        {
            "example_id": "ctxex_word_keep_english", "granularity": "word",
            "source_english": "Okay, fair enough.",
            "linked_expr_ids": ["expr_fair_enough"],
            "context_description": "Accepting a colleague's reasonable argument",
            "intended_meaning": "Conceding a reasonable point",
            "intentions": ["inform"], "emotions": [], "tone": "neutral",
            "emotional_intensity": 0, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_phys_office", "keep_english": True,
            "code_switching_decision": "Retain English phrase intact — forcing Hindi sounds artificial",
            "hinglish_primary": "Okay, fair enough.",
            "hinglish_alternatives": ["Theek hai, fair enough.", "Haan, baat toh sahi hai."],
            "explanation": "Demonstrates English retention when natural in real Hinglish conversation.",
        },
        # 2. PHRASE & IDIOM granularity
        {
            "example_id": "ctxex_phrase_get_understand", "granularity": "phrase",
            "source_english": "I don't get what you're trying to say.",
            "context_description": "Confusion during a disagreement",
            "intended_meaning": "Failing to understand the listener's point",
            "intentions": ["clarify", "question"], "emotions": ["frustration"], "tone": "direct",
            "emotional_intensity": 2, "aggression": 1, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "code_switching_decision": "Polysemous 'get' (understand sense) -> dative 'mujhe samajh nahi aa raha'",
            "hinglish_primary": "Mujhe samajh nahi aa raha tum kehna kya chahte ho.",
            "hinglish_alternatives": ["Tum kya bolna chah rahe ho, mujhe samajh nahi aaya."],
            "explanation": "Shows dative-subject experiencer construction for 'get' = understand.",
        },
        {
            "example_id": "ctxex_idiom_spill_beans", "granularity": "idiom",
            "source_english": "Come on, spill the beans already!",
            "linked_expr_ids": ["expr_spill_the_beans"],
            "context_description": "Close friend excitedly asking for gossip",
            "intended_meaning": "Tell me the secret right now",
            "intentions": ["tease", "pressure"], "emotions": ["excitement"], "tone": "playful",
            "emotional_intensity": 3, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "situation_id": "sit_friends_joking", "relationship_type": "close_friends",
            "code_switching_decision": "Functional idiom equivalence — NEVER literal 'beans girao'",
            "hinglish_primary": "Chal ab bata bhi de, chhupa kya raha hai!",
            "hinglish_alternatives": ["Arre jaldi sach ugal de yaar!", "Ab suspense mat bana, bata de!"],
            "explanation": "Functional idiomatic translation replacing literal imagery with natural Hinglish energy.",
        },
        # 3. SAME SENTENCE IN DIFFERENT CONTEXTS / INTENTIONS / EMOTIONS!
        {
            "example_id": "ctxex_sent_unbelievable_admire", "granularity": "sentence",
            "source_english": "You're unbelievable.",
            "context_description": "Friend just pulled off an extraordinary win or kind gesture",
            "intended_meaning": "Warm amazement and admiration",
            "intentions": ["show_admiration", "joke"], "emotions": ["happiness", "excitement"], "tone": "warm",
            "emotional_intensity": 3, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "situation_id": "sit_friends_joking", "relationship_type": "close_friends",
            "hinglish_primary": "Yaar tu sach mein kamaal hai!",
            "hinglish_alternatives": ["Bhai, unbelievable hai tu sach mein!", "Hats off yaar, tu gazab hai!"],
            "explanation": "Positive admiration reading of 'You're unbelievable.'",
        },
        {
            "example_id": "ctxex_sent_unbelievable_anger", "granularity": "sentence",
            "source_english": "You're unbelievable.",
            "context_description": "Discovering a friend lied again right after promising not to",
            "intended_meaning": "Disgusted disbelief and anger at someone's audacity",
            "intentions": ["accuse", "express_anger"], "emotions": ["anger", "disgust"], "tone": "confrontational",
            "emotional_intensity": 4, "aggression": 3, "profanity_level": 0, "offensive_potential": 2, "sexual_explicitness": 0,
            "event_id": "evt_betrayal", "situation_id": "sit_confronting_enemy", "relationship_type": "friends",
            "hinglish_primary": "Had hoti hai yaar, tum sach mein nahi sudhroge!",
            "hinglish_alternatives": ["Yakeen nahi hota tum aisa kar sakte ho!", "Kamaal ki besharmi hai tumhari!"],
            "explanation": "Angry betrayal reading — high emotional intensity (4) with ZERO profanity (0)!",
        },
        {
            "example_id": "ctxex_sent_leave_alone_rage", "granularity": "sentence",
            "source_english": "Leave me alone!",
            "context_description": "Furious argument escalating toward loss of composure",
            "intended_meaning": "Hostile demand to get out of my sight immediately",
            "intentions": ["reject", "express_anger"], "emotions": ["anger"], "tone": "hostile",
            "emotional_intensity": 4, "aggression": 4, "profanity_level": 0, "offensive_potential": 2, "sexual_explicitness": 0,
            "event_id": "evt_argument", "relationship_type": "rivals",
            "hinglish_primary": "Akela chhod do mujhe abhi!",
            "hinglish_alternatives": ["Jao yahan se, akela chhod do mujhe!", "Mera peecha chhodo abhi!"],
            "explanation": "Furious command preserving urgency and sharp tone.",
        },
        {
            "example_id": "ctxex_sent_leave_alone_heartbreak", "granularity": "sentence",
            "source_english": "Leave me alone.",
            "context_description": "Quietly crying in a bedroom after devastating news",
            "intended_meaning": "Soft, exhausted plea for solitude while grieving",
            "intentions": ["reject", "express_sadness"], "emotions": ["sadness", "emotional_pain"], "tone": "vulnerable",
            "emotional_intensity": 3, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_phys_bedroom", "event_id": "evt_separation", "speaker_gender": "female",
            "grammatical_constraints": ["speaker_gender=female"],
            "hinglish_primary": "Please, mujhe thodi der akeli chhod do.",
            "hinglish_alternatives": ["Bas thoda waqt akeli rehna chahti hoon, please."],
            "explanation": "Vulnerable heartbroken register + feminine adjective 'akeli' matching known female speaker.",
        },
        {
            "example_id": "ctxex_sent_sick_admire", "granularity": "sentence",
            "source_english": "Bro, that move was sick!",
            "linked_sense_ids": ["sense_en_sick_3"],
            "context_description": "Watching a friend nail an impressive stunt or gaming play",
            "intended_meaning": "Hyped slang praise",
            "intentions": ["show_admiration", "banter"], "emotions": ["excitement", "happiness"], "tone": "hyped",
            "emotional_intensity": 4, "aggression": 0, "profanity_level": 1, "offensive_potential": 0, "sexual_explicitness": 0,
            "situation_id": "sit_friends_joking", "relationship_type": "close_friends",
            "hinglish_primary": "Bhai, woh move ekdam faadu tha!",
            "hinglish_alternatives": ["Bro, kya khatarnak move tha yaar!", "Bhai gazab kar diya!"],
            "explanation": "Slang sense of 'sick' -> 'faadu/khatarnak/gazab', NEVER 'bimaar'.",
        },
        {
            "example_id": "ctxex_sent_profane_compliment", "granularity": "sentence",
            "source_english": "Dude, this track is fucking awesome!",
            "linked_expr_ids": ["expr_fucking_awesome"],
            "context_description": "Close friends listening to a new song and loving it",
            "intended_meaning": "Profane intensifier expressing pure excitement (zero hostility)",
            "intentions": ["show_admiration", "banter"], "emotions": ["excitement", "happiness"], "tone": "playful",
            "emotional_intensity": 4, "aggression": 0, "profanity_level": 3, "offensive_potential": 0, "sexual_explicitness": 0,
            "situation_id": "sit_friends_joking", "relationship_type": "close_friends",
            "hinglish_primary": "Bhai, yeh gaana ekdam faadu hai yaar!",
            "hinglish_alternatives": ["Bro, kya zabardast track hai sach mein!", "Yaar is gaane ne aag laga di!"],
            "explanation": "Proves profanity_level=3 can coexist with aggression=0 and positive emotion.",
        },
        {
            "example_id": "ctxex_sent_romantic_vs_sensual", "granularity": "sentence",
            "source_english": "Don't go... stay with me tonight.",
            "linked_expr_ids": ["expr_stay_tonight"],
            "context_description": "Private late-night bedroom conversation between romantic partners",
            "intended_meaning": "Tender, emotionally intimate and mildly sensual longing",
            "intentions": ["express_affection", "request"], "emotions": ["desire", "tenderness", "affection"], "tone": "intimate",
            "emotional_intensity": 4, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 2,
            "environment_id": "env_phys_bedroom", "situation_id": "sit_intimate_moment", "relationship_type": "romantic_partners",
            "hinglish_primary": "Mat jao na... aaj raat mere paas ruk jao.",
            "hinglish_alternatives": ["Aaj mat jao... yahin mere saath raho na."],
            "explanation": "Preserves intimate warmth and soft 'tum' register without flattening or over-explicit wording.",
        },
        # 4. DIALOGUE, SCENE, CHARACTER & EPISODE granularities
        {
            "example_id": "ctxex_dialogue_sarcasm_hurt", "granularity": "dialogue",
            "source_english": "Oh great, you forgot my birthday again. Classic.",
            "linked_expr_ids": ["expr_oh_great"],
            "context_description": "Previous line: 'Wait, is today something special?' Speaker hides hurt behind biting sarcasm.",
            "intended_meaning": "Concealing deep hurt behind sarcastic resignation",
            "intentions": ["mock", "express_sadness"], "emotions": ["sarcasm", "emotional_pain"], "tone": "sarcastic",
            "emotional_intensity": 3, "aggression": 1, "profanity_level": 0, "offensive_potential": 1, "sexual_explicitness": 0,
            "situation_id": "sit_sarcasm_hiding_hurt", "relationship_type": "romantic_partners",
            "hinglish_primary": "Wah, kamaal hai... mera birthday phir bhool gaye. Expected tha.",
            "hinglish_alternatives": ["Arre wah, phir se birthday bhool gaye. Bilkul tumhare jaisa."],
            "explanation": "Simultaneous sarcasm + emotional_pain; dry cadence preserved.",
        },
        {
            "example_id": "ctxex_scene_battle_confront", "granularity": "scene",
            "source_english": "You crossed the line this time. Draw your sword!",
            "linked_expr_ids": ["expr_cross_the_line"],
            "context_description": "Rainy battlefield confrontation after antagonist injured speaker's ally",
            "intended_meaning": "Furious formal challenge to a decisive duel",
            "intentions": ["accuse", "challenge", "express_anger"], "emotions": ["anger", "confidence"], "tone": "dramatic",
            "emotional_intensity": 5, "aggression": 5, "profanity_level": 0, "offensive_potential": 2, "sexual_explicitness": 0,
            "environment_id": "env_phys_battlefield", "event_id": "evt_fight", "situation_id": "sit_confronting_enemy", "relationship_type": "enemies",
            "hinglish_primary": "Is baar tune saari hadein paar kar di! Apni talwar nikaal!",
            "hinglish_alternatives": ["Ab bahut ho gaya, tune had paar kar di! Talwar utha!"],
            "explanation": "Dramatic anime/action Hindi-Urdu register ('hadein paar', 'talwar', hostile 'tu') with intense rage (5) and zero vulgarity (0).",
        },
        {
            "example_id": "ctxex_char_formal_subordinate", "granularity": "character",
            "source_english": "I'll send the updated report before the deadline, sir.",
            "context_description": "Junior analyst speaking respectfully to senior director in office",
            "intended_meaning": "Polite professional assurance",
            "intentions": ["reassure", "inform"], "emotions": ["confidence"], "tone": "formal",
            "emotional_intensity": 1, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_phys_office", "situation_id": "sit_office_pressure", "relationship_type": "subordinate_to_authority", "speaker_gender": "male",
            "grammatical_constraints": ["honorific=aap", "speaker_gender=male"],
            "hinglish_primary": "Sir, main deadline se pehle updated report bhej dunga.",
            "hinglish_alternatives": ["Ji sir, deadline se pehle aapko updated report mil jayegi."],
            "explanation": "Polite corporate Hinglish keeping 'deadline' and 'updated report' in English.",
        },
        {
            "example_id": "ctxex_char_poetic_urdu_voice", "granularity": "character",
            "source_english": "Even in silence, my heart keeps waiting for you.",
            "context_description": "Poetic, Urdu-leaning romantic character speaking softly in a quiet night scene",
            "intended_meaning": "Lyrical romantic devotion",
            "intentions": ["express_affection"], "emotions": ["affection", "sadness", "tenderness"], "tone": "poetic",
            "emotional_intensity": 4, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "environment_id": "env_soc_romantic", "situation_id": "sit_confessing_feelings", "relationship_type": "romantic_partners",
            "hinglish_primary": "Khamoshi mein bhi yeh dil bas tumhara hi intezaar karta hai.",
            "hinglish_alternatives": ["Is khamoshi mein bhi dil ko bas tumhara intezaar rehta hai."],
            "explanation": "Character voice intentionally draws on Urdu poetic vocabulary ('khamoshi', 'intezaar', 'dil') rather than slang.",
        },
        {
            "example_id": "ctxex_episode_callback_continuity", "granularity": "episode",
            "source_english": "Remember what I promised you in the rain? I never break my word.",
            "context_description": "Episode 12 finale callback to Episode 1 rooftop promise; male protagonist reassuring female partner",
            "intended_meaning": "Callback reaffirming loyalty and emotional continuity",
            "intentions": ["reassure", "express_affection"], "emotions": ["confidence", "tenderness"], "tone": "dramatic",
            "emotional_intensity": 4, "aggression": 0, "profanity_level": 0, "offensive_potential": 0, "sexual_explicitness": 0,
            "event_id": "evt_reunion", "relationship_type": "romantic_partners", "speaker_gender": "male", "addressee_gender": "female",
            "grammatical_constraints": ["speaker_gender=male", "callback_waada"],
            "hinglish_primary": "Yaad hai baarish mein maine kya waada kiya tha? Main apna waada kabhi nahi todta.",
            "hinglish_alternatives": ["Baarish wala waada yaad hai na? Main apni zubaan se kabhi nahi mukarta."],
            "explanation": "Preserves episode callback ('baarish wala waada') and masculine habitual agreement ('todta').",
        },
    ]
    for ex in examples:
        ex.setdefault("source_type", "project_authored")
        ex.setdefault("source_id", PROV_LING)
        ex.setdefault("governance_status", "accepted")
        ex.setdefault("review_status", "auto_validated")
        store.upsert_contextual_example(ex)

    # ------------------------------------------------------------------
    # M. Contrastive Negative Examples (ALL 11 Explicit Error Classes!)
    #    Distinguishes objective errors from valid stylistic alternatives.
    # ------------------------------------------------------------------
    contrastives = [
        ("contra_semantic_light", "This bag is very light.", "Lifting a physical travel bag",
         "Yeh bag bahut halka hai.", ["Yeh bag kaafi light hai."], "Yeh bag bahut roshni hai.",
         "semantic_error", "Selected illumination sense ('roshni') instead of low-weight sense ('halka').", True),
        ("contra_semantic_sick", "Bro, that stunt was sick!", "Praising an awesome stunt with a friend",
         "Bhai, woh stunt ekdam faadu tha!", ["Bro, kya zabardast stunt tha!"], "Bhai, woh stunt bahut bimaar tha!",
         "semantic_error", "Translated slang praise 'sick' literally as medical illness ('bimaar').", True),
        ("contra_grammar_ergative", "Meera bought a new phone.", "Past transitive event with female subject and masculine object 'phone'",
         "Meera ne naya phone kharida.", ["Meera ne ek new phone le liya."], "Meera ne nayi phone kharidi.",
         "grammar_error", "Violated ergative 'ne' rule: verb/adjective must agree with masculine object 'phone', not female subject 'Meera'.", True),
        ("contra_grammar_honorific", "Sir, what are you doing right now?", "Employee speaking politely to senior boss",
         "Sir, aap abhi kya kar rahe hain?", ["Sir, kya aap abhi busy hain?"], "Sir, aap abhi kya kar raha hai?",
         "grammar_error", "Clashing honorific pronoun 'aap' with singular 'tu' verb agreement 'kar raha hai'.", True),
        ("contra_context_leave", "Leave me alone.", "Grieving friend crying softly after heartbreak (non-hostile)",
         "Please, mujhe thodi der akela chhod do.", ["Thoda time akela rehne do na."], "Dafa ho ja yahan se, shakal mat dikha!",
         "context_mismatch", "Turned a vulnerable grief plea into hostile aggression.", True),
        ("contra_tone_sarcasm", "Oh great, you broke my laptop too.", "Biting sarcasm + frustration",
         "Wah, kamaal kar diya, ab mera laptop bhi tod diya.", ["Bas yahi baaki tha, laptop bhi gaya."], "Bahut khushi hui ki tumne mera laptop tod diya!",
         "wrong_tone", "Translated sarcastic 'oh great' as literal joyful happiness.", True),
        ("contra_intention_tease", "You idiot, haha, you forgot your keys again!", "Close friends playfully laughing and teasing",
         "Arre pagal, phir se chaabi bhool gaya haha!", ["Yaar tu bhi na, phir chaabi bhool gaya!"], "Tu ek ghatiya bewakoof insaan hai kyunki tu chaabi bhool gaya.",
         "wrong_intention", "Converted affectionate playful teasing into genuine hostile abuse.", True),
        ("contra_excess_profanity", "I'm really annoyed with this traffic.", "Mild everyday annoyance (profanity_level=0)",
         "Yaar is traffic se bahut irritation ho rahi hai.", ["Traffic ne dimag kharab kar diya yaar."], "Is b******d traffic ki maa ki...",
         "excessive_profanity", "Injected Level 4-5 vulgar abuse into a Level 0 mild annoyance source.", True),
        ("contra_insuff_intensity", "I swear I will destroy everything you love!", "Extreme rage and threat in climax duel (intensity=5, aggression=5)",
         "Kasam khata hoon, jo kuch bhi tujhe pyaara hai sab tabaah kar dunga!", ["Teri poori duniya barbad kar dunga, dekh lena!"], "Mujhe thoda bura laga hai, main tumhe pareshaan kar sakta hoon.",
         "insufficient_intensity", "Sanitized an intensity-5 threat into polite mild annoyance, destroying dramatic stakes.", True),
        ("contra_gender_female", "I will finish this tonight.", "Confirmed female speaker ('Meera')",
         "Main aaj raat yeh khatam kar dungi.", ["Aaj raat tak complete kar dungi."], "Main aaj raat yeh khatam kar dunga.",
         "wrong_gender_agreement", "Used masculine future suffix '-dunga' for a confirmed female speaker.", True),
        ("contra_unnatural_cs", "I think we should cancel the meeting.", "Urban office dialogue",
         "Mujhe lagta hai humein meeting cancel kar deni chahiye.", ["I think humein meeting cancel kar deni chahiye."], "Main think karta hoon ki humko baithak radd karni chahiye.",
         "unnatural_code_switching", "Combined an unnatural verb calque ('think karta hoon') with stiff formal Hindi ('baithak radd').", True),
        ("contra_register_boss", "Could you please review this file, sir?", "Formal subordinate-to-authority office request",
         "Sir, kya aap please yeh file review kar sakte hain?", ["Sir, ek baar yeh file dekh lijiye na."], "Abe boss, yeh file dekh le jaldi.",
         "inappropriate_register", "Used disrespectful street slang ('abe', 'dekh le') in a formal subordinate-to-boss context.", True),
        ("contra_voice_poetic", "Even in silence, my heart waits for you.", "Poetic Urdu-leaning dramatic character",
         "Khamoshi mein bhi mera dil tumhara intezaar karta hai.", ["Is khamoshi mein bhi bas tumhara intezaar hai."], "Bro silence mein bhi dil full wait maar raha hai.",
         "wrong_character_voice", "Replaced lyrical poetic voice with bro-slang ('full wait maar raha hai').", True),
    ]
    for c in contrastives:
        store.execute(
            """
            INSERT OR REPLACE INTO contrastive_examples
            (contrast_id, source_english, context_summary, good_hinglish, valid_alternatives_json, bad_hinglish, error_type, why_unsuitable, is_objective_error, source_id, review_status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (c[0], c[1], c[2], c[3], _j(c[4]), c[5], c[6], c[7], 1 if c[8] else 0, PROV_LING, "auto_validated"),
        )

    store.commit()
