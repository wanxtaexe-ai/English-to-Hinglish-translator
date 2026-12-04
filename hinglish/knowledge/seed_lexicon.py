"""Phase 2 seed builder: Provenance, semantic domains, concepts, and multilingual (En/Hi/Ur) lexicon."""

from __future__ import annotations

from hinglish.knowledge.schema import stable_id
from hinglish.knowledge.store import KnowledgeStore

PROV_LING = "prov_project_linguistics_v1"
PROV_PILOT = "prov_project_pilot_synthetic_v1"


def seed_provenance_and_domains(store: KnowledgeStore) -> None:
    """Seed immutable provenance records and an extensible hierarchical semantic domain taxonomy."""
    sources = [
        {
            "source_id": PROV_LING,
            "name": "Project Multilingual Linguistic Knowledge Base v1",
            "publisher": "English-to-Hinglish-translator project",
            "version": "1.0.0",
            "license": "Apache-2.0 (project-authored)",
            "commercial_allowed": True,
            "origin_type": "project_authored",
            "languages": ["en", "hi", "ur", "hi-Latn"],
            "scripts": ["Latn", "Deva", "Arab", "hi-Latn"],
            "permitted_use": "Full commercial and research use across linguistic analysis, planning, evaluation, and training conditioning.",
            "restrictions": "Auto-validated project-authored linguistic resources; NOT human-reviewed gold until explicitly reviewed by bilingual human annotators.",
            "quality_notes": "Structured, normalized, and validated by automated governance checks.",
            "review_status": "auto_validated",
        },
        {
            "source_id": PROV_PILOT,
            "name": "Project Controlled Compositional Hinglish Pilot v1",
            "publisher": "English-to-Hinglish-translator project",
            "version": "1.0.0",
            "license": "project-internal-synthetic",
            "commercial_allowed": True,
            "origin_type": "controlled_synthetic",
            "languages": ["en", "hi-Latn"],
            "scripts": ["Latn", "hi-Latn"],
            "permitted_use": "Small-scale controlled synthetic pilot and evaluation analysis only; strictly segregated from human-authored data.",
            "restrictions": "Never label as human-authored or human-reviewed gold.",
            "quality_notes": "Generated via compositional linguistic planner and audited by automated QC validator.",
            "review_status": "unreviewed",
        },
        {
            "source_id": "prov_hinglish_top_human",
            "name": "Google Research Hinglish-TOP (Human Annotated Subset)",
            "publisher": "Google Research",
            "version": "2023-github",
            "license": "Apache-2.0",
            "commercial_allowed": True,
            "origin_type": "licensed_external",
            "languages": ["en", "hi-Latn"],
            "scripts": ["Latn", "hi-Latn"],
            "permitted_use": "Approved training corpus (9,797 cleaned unique rows on disk; task-oriented domain).",
            "restrictions": "Task-oriented voice-assistant domain; preserve Apache-2.0 attribution.",
            "url": "https://github.com/google-research-datasets/Hinglish-TOP-Dataset",
            "review_status": "auto_validated",
        },
        {
            "source_id": "prov_opus_tatoeba_en_hi",
            "name": "OPUS Tatoeba English-Hindi (v2026-07-08)",
            "publisher": "Tatoeba / OPUS",
            "version": "v2026-07-08",
            "license": "CC-BY-2.0-FR",
            "commercial_allowed": True,
            "origin_type": "licensed_external",
            "languages": ["en", "hi"],
            "scripts": ["Latn", "Deva"],
            "permitted_use": "Category 2 English->Hindi source material for controlled Hinglish synthesis (11,201 pairs audited; blocked in sandbox bash egress).",
            "restrictions": "Source En->Hi only; requires CC-BY-2.0-FR attribution; download from internet-enabled host.",
            "url": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-hi.txt.zip",
            "review_status": "unreviewed",
        },
        {
            "source_id": "prov_ai4bharat_bpcc_h_daily",
            "name": "AI4Bharat BPCC-H-Daily",
            "publisher": "AI4Bharat",
            "version": "bpcc-seed-v1",
            "license": "CC-BY-4.0",
            "commercial_allowed": True,
            "origin_type": "licensed_external",
            "languages": ["en", "hi"],
            "scripts": ["Latn", "Deva"],
            "permitted_use": "Category 2 English->Hindi everyday source material for controlled synthesis (strictly exclude BPCC-Mined).",
            "restrictions": "Requires Hugging Face download outside blocked sandbox; verify exact hin_Deva row count upon acquisition.",
            "url": "https://huggingface.co/datasets/ai4bharat/BPCC",
            "review_status": "unreviewed",
        },
        {
            "source_id": "prov_ai4bharat_in22_conv",
            "name": "AI4Bharat IN22-Conv",
            "publisher": "AI4Bharat",
            "version": "1.0",
            "license": "CC-BY-4.0",
            "commercial_allowed": True,
            "origin_type": "licensed_external",
            "languages": ["en", "hi"],
            "scripts": ["Latn", "Deva"],
            "permitted_use": "Strictly held-out conversational evaluation benchmark (1,503 multi-turn sentences).",
            "restrictions": "EVALUATION ONLY — NEVER include in model training splits.",
            "url": "https://huggingface.co/datasets/ai4bharat/IN22-Conv",
            "review_status": "unreviewed",
        },
        {
            "source_id": "prov_google_dakshina_hi",
            "name": "Google Research Dakshina v1.0 (Hindi Subset)",
            "publisher": "Google Research",
            "version": "1.0",
            "license": "CC-BY-SA-4.0",
            "commercial_allowed": True,
            "origin_type": "licensed_external",
            "languages": ["hi"],
            "scripts": ["Deva", "hi-roman"],
            "permitted_use": "Category 3 Romanization and spelling-variant calibration only (10,000 sentences + attested lexicon).",
            "restrictions": "Not En->Hinglish parallel data; ShareAlike applies if redistributing derived lexicon.",
            "url": "https://github.com/google-research-datasets/dakshina",
            "review_status": "unreviewed",
        },
    ]
    for src in sources:
        store.upsert_provenance(src)

    # Hierarchical open-ended semantic domains (Section 4.2)
    domains = [
        # Root domains
        ("dom_objects", "Objects and Entities", None, "Physical, digital, natural, and fictional objects and possessions"),
        ("dom_body", "Human Body and Anatomy", None, "External/internal anatomy, physical sensations, appearance, and medical/intimate terms"),
        ("dom_properties", "Physical and Descriptive Properties", None, "Shape, size, color, sound, taste, smell, temperature, quality, and spatial descriptions"),
        ("dom_abstract", "Abstract and Psychological Concepts", None, "Thoughts, beliefs, memories, trust, betrayal, fear, desire, power, identity, and morality"),
        ("dom_social", "Social Life, Relationships and Communication", None, "Family, friendship, romance, hierarchy, dialogue, and everyday social interaction"),
        ("dom_romance_intimacy", "Romance, Attraction, Intimacy and Adult Language", "dom_social", "Affection, flirting, desire, emotional/physical intimacy, sensual and explicit adult registers"),
        ("dom_nature_time", "Nature, Geography, Weather and Time", None, "Natural world, landscapes, climate, seasons, and chronology"),
        ("dom_society", "Society, Work, Education, Politics, Law and Finance", None, "Institutions, professions, governance, justice, business, and religion/culture"),
        ("dom_science_tech", "Science, Mathematics, Medicine and Technology", None, "Scientific inquiry, medical terms, computing, and engineering"),
        ("dom_culture_leisure", "Entertainment, Sports, Cooking, Arts and Travel", None, "Anime, cinema, music, sports, food preparation, and transportation"),
        ("dom_conflict", "Conflict, War, Danger and Action", None, "Arguments, combat, weapons, threats, danger, and survival"),
        ("dom_fiction", "Fantasy, Science Fiction, Mythology and Supernatural", None, "Fictional artifacts, magic, sci-fi technology, myths, and supernatural phenomena"),
        ("dom_pragmatics", "Pragmatics, Discourse, Slang and Expressive Language", None, "Fillers, interjections, discourse markers, sarcasm, teasing, and profanity"),
        # Nested subdomains
        ("dom_obj_household", "Household Objects and Furniture", "dom_objects", "Furniture, rooms, appliances, everyday domestic items"),
        ("dom_obj_clothing", "Clothing and Accessories", "dom_objects", "Garments, footwear, jewelry, wearable items"),
        ("dom_obj_food", "Food, Ingredients and Utensils", "dom_objects", "Meals, spices, drinks, cookware, and tableware"),
        ("dom_obj_tools", "Tools, Equipment and Machines", "dom_objects", "Hand tools, machinery, instruments, and devices"),
        ("dom_obj_vehicles", "Vehicles and Transportation", "dom_objects", "Cars, bikes, trains, planes, ships, and spacecraft"),
        ("dom_obj_electronics", "Electronics and Digital Objects", "dom_objects", "Phones, computers, files, messages, apps, and networks"),
        ("dom_obj_buildings", "Buildings and Rooms", "dom_objects", "Homes, offices, schools, hospitals, rooms, and architecture"),
        ("dom_obj_weapons", "Weapons and Armor", "dom_objects", "Swords, guns, shields, armor, and fictional weaponry"),
        ("dom_obj_materials", "Materials and Substances", "dom_objects", "Metals, wood, glass, liquids, fabric, and chemicals"),
        ("dom_obj_nature", "Natural Objects, Plants and Animals", "dom_objects", "Trees, flowers, animals, stones, water, fire"),
        ("dom_obj_money_docs", "Money, Possessions and Documents", "dom_objects", "Currency, contracts, letters, books, IDs, and property"),
        ("dom_obj_artifacts", "Fictional Artifacts and Supernatural Objects", "dom_objects", "Relics, potions, talismans, energy cores"),
        ("dom_body_face", "Facial Features and Head", "dom_body", "Eyes, eyebrows, lips, mouth, skin, hair, ears, nose"),
        ("dom_body_limbs", "Hands, Arms, Legs and Movement", "dom_body", "Hands, fingers, shoulders, feet, posture, gestures"),
        ("dom_body_internal", "Internal Organs, Muscles and Bones", "dom_body", "Heart, lungs, brain, blood, bones, muscles, nerves"),
        ("dom_body_sensations", "Physical Sensations and Touch", "dom_body", "Pain, warmth, chills, heartbeat, touch, exhaustion"),
        ("dom_body_medical", "Medical and Biological Vocabulary", "dom_body", "Illness, injury, fever, medicine, surgery, biology"),
        ("dom_body_intimate", "Intimate and Adult Anatomical Terminology", "dom_body", "Sensitive anatomical/intimate vocabulary with explicitness metadata"),
        ("dom_prop_appearance", "Color, Brightness, Shape and Size", "dom_properties", "Visual appearance, illumination, dimensions, weight"),
        ("dom_prop_sensory", "Sound, Taste, Smell, Texture and Temperature", "dom_properties", "Auditory, gustatory, olfactory, tactile, thermal properties"),
        ("dom_prop_dynamics", "Speed, Strength, Condition and Quality", "dom_properties", "Velocity, power, freshness, state, spatial direction"),
        ("dom_abs_cognition", "Thoughts, Ideas, Memories and Decisions", "dom_abstract", "Mental models, plans, doubts, beliefs, choices"),
        ("dom_abs_morality", "Trust, Betrayal, Morality and Responsibility", "dom_abstract", "Loyalty, deceit, duty, justice, guilt, honor"),
        ("dom_abs_emotion_states", "Fear, Desire, Obsession, Loneliness and Belonging", "dom_abstract", "Deep psychological states and drives"),
        ("dom_abs_power", "Identity, Freedom, Power and Ambition", "dom_abstract", "Autonomy, authority, ambition, selfhood"),
        ("dom_soc_family", "Family and Kinship", "dom_social", "Parents, siblings, elders, extended family"),
        ("dom_soc_friendship", "Friendship, Rivalry and Community", "dom_social", "Friends, peers, rivals, neighbors, social circles"),
        ("dom_soc_communication", "Speech, Conversation and Media", "dom_social", "Dialogue, texting, arguments, rumors, storytelling"),
        ("dom_nat_weather", "Weather and Atmosphere", "dom_nature_time", "Rain, storms, wind, sunlight, seasons"),
        ("dom_nat_geography", "Geography and Landscapes", "dom_nature_time", "Mountains, oceans, forests, deserts, cities"),
        ("dom_nat_time", "Time and Chronology", "dom_nature_time", "Moments, schedules, past, future, deadlines, eras"),
        ("dom_work", "Work, Professions and Business", "dom_society", "Offices, careers, deadlines, finance, trade"),
        ("dom_education", "Education and Campus Life", "dom_society", "School, college, exams, teachers, study"),
        ("dom_law_politics", "Politics, Law and Justice", "dom_society", "Courts, police, governance, rights, crime"),
        ("dom_religion_culture", "Religion, Festivals and Cultural Practices", "dom_society", "Traditions, ceremonies, beliefs, social customs"),
        ("dom_tech", "Computing, Internet and Gadgets", "dom_science_tech", "Software, networks, AI, apps, engineering"),
        ("dom_entertainment", "Movies, Anime, Music and Games", "dom_culture_leisure", "Episodes, scenes, characters, concerts, gaming"),
        ("dom_sports", "Sports and Competition", "dom_culture_leisure", "Matches, training, victory, defeat, teamwork"),
        ("dom_cooking", "Cooking and Culinary Arts", "dom_culture_leisure", "Recipes, flavors, kitchen actions, street food"),
        ("dom_myth_supernatural", "Mythology, Magic and Supernatural Phenomena", "dom_fiction", "Curses, spirits, prophecies, powers, alternate worlds"),
        ("dom_history_phil", "History and Philosophy", "dom_society", "Eras, empires, ethics, existential thought"),
    ]
    for dom_id, name, parent_id, desc in domains:
        store.upsert_domain(dom_id, name, parent_id=parent_id, description=desc)


def _add_word(
    store: KnowledgeStore,
    *,
    preferred_form: str,
    language_id: str,
    pos: str,
    domain_id: str,
    senses: list[dict],
    script: str = "Latn",
    native_script_form: str | None = None,
    romanization: str | None = None,
    alt_forms: list[str] | None = None,
    historical_origin: str | None = None,
    usage_languages: list[str] | None = None,
    borrowing_source: str | None = None,
    is_shared_hi_ur: bool = False,
    pronunciation: str | None = None,
    grammatical_gender: str | None = None,
    transitivity: str | None = None,
    verb_class: str | None = None,
    auxiliary_compatibility: list[str] | None = None,
    inflection_pattern: str | None = None,
    formality: str = "neutral",
    register: str = "conversational",
    region: str | None = None,
    is_colloquial: bool = False,
    is_slang: bool = False,
    vulgarity_level: int = 0,
    explicitness_level: int = 0,
    conversational_frequency: str | None = "common",
    keep_english_preferred: bool = False,
    lex_id: str | None = None,
) -> str:
    lid = lex_id or stable_id(f"lex_{language_id}", preferred_form, pos)
    store.upsert_lexical_entry(
        {
            "lex_id": lid,
            "preferred_form": preferred_form,
            "alt_forms": alt_forms or [],
            "language_id": language_id,
            "historical_origin": historical_origin,
            "usage_languages": usage_languages or ([language_id, "hi-Latn"] if language_id in ("hi", "ur") else [language_id]),
            "borrowing_source": borrowing_source,
            "is_shared_hi_ur": is_shared_hi_ur,
            "script": script,
            "native_script_form": native_script_form,
            "romanization": romanization or (preferred_form if script in ("Latn", "hi-roman", "ur-roman") else None),
            "pronunciation": pronunciation,
            "pos": pos,
            "grammatical_gender": grammatical_gender,
            "transitivity": transitivity,
            "verb_class": verb_class,
            "auxiliary_compatibility": auxiliary_compatibility or [],
            "inflection_pattern": inflection_pattern,
            "formality": formality,
            "register": register,
            "region": region,
            "is_colloquial": is_colloquial,
            "is_slang": is_slang,
            "vulgarity_level": vulgarity_level,
            "explicitness_level": explicitness_level,
            "conversational_frequency": conversational_frequency,
            "domain_id": domain_id,
            "keep_english_preferred": keep_english_preferred,
            "source_id": PROV_LING,
        }
    )
    for idx, s in enumerate(senses, start=1):
        concept_id = s.get("concept_id") or stable_id("concept", s["concept_label"])
        store.upsert_concept(
            concept_id=concept_id,
            label=s["concept_label"],
            domain_id=s.get("domain_id", domain_id),
            concept_type=s.get("concept_type", "general"),
            description=s["definition"],
        )
        sid = s.get("sense_id") or f"sense_{language_id}_{preferred_form.lower().replace(' ', '_')}_{idx}"
        store.upsert_sense(
            {
                "sense_id": sid,
                "lex_id": lid,
                "sense_number": idx,
                "concept_id": concept_id,
                "domain_id": s.get("domain_id", domain_id),
                "definition": s["definition"],
                "literal_meaning": s.get("literal_meaning"),
                "figurative_meaning": s.get("figurative_meaning"),
                "pos_override": s.get("pos_override"),
                "contextual_cues": s.get("cues", []),
                "contextual_restrictions": s.get("restrictions"),
                "register": s.get("register", register),
                "tone_associations": s.get("tones", []),
                "intensity_associations": s.get("intensities", []),
                "cultural_notes": s.get("cultural_notes"),
                "ambiguity_notes": s.get("ambiguity_notes"),
                "source_id": PROV_LING,
            }
        )
        for tidx, tr in enumerate(s.get("translations", []), start=1):
            store.upsert_sense_translation(
                {
                    "trans_id": f"tr_{sid}_{tidx}",
                    "sense_id": sid,
                    "english_equiv": tr.get("en", preferred_form if language_id == "en" else None),
                    "hindi_deva": tr.get("hi_deva"),
                    "urdu_arab": tr.get("ur_arab"),
                    "roman_hindi": tr.get("hi_rom"),
                    "roman_urdu": tr.get("ur_rom"),
                    "hinglish_realization": tr["hinglish"],
                    "alternatives": tr.get("alts", []),
                    "keep_english": tr.get("keep_en", False),
                    "register": tr.get("register", s.get("register", register)),
                    "context_condition": tr.get("condition", "general"),
                    "grammar_notes": tr.get("grammar_notes"),
                    "source_id": PROV_LING,
                }
            )
    return lid


def seed_multilingual_lexicon(store: KnowledgeStore) -> None:
    """Seed polysemous English, distinct Hindi, distinct Urdu, and shared Hindi-Urdu lexical entries."""
    # =========================================================================
    # 1. POLYSEMOUS ENGLISH WORDS (Multiple independent senses per word!)
    # =========================================================================
    _add_word(
        store,
        preferred_form="light",
        language_id="en",
        pos="noun",
        domain_id="dom_prop_appearance",
        historical_origin="Old English",
        pronunciation="/laɪt/",
        senses=[
            {
                "concept_label": "illumination",
                "domain_id": "dom_prop_appearance",
                "definition": "Visible illumination, lamp, or electricity",
                "cues": ["turn on", "turn off", "bright", "dark", "room", "sun", "lamp", "switch", "glow"],
                "translations": [
                    {"hi_deva": "रोशनी", "ur_arab": "روشنی", "hi_rom": "roshni", "ur_rom": "roshni", "hinglish": "light / roshni", "alts": ["light on kar do", "roshni"], "keep_en": True, "condition": "electric bulb or general illumination"},
                ],
            },
            {
                "concept_label": "low_weight",
                "domain_id": "dom_prop_appearance",
                "pos_override": "adjective",
                "definition": "Of little physical weight; easy to lift",
                "cues": ["bag", "box", "weight", "heavy", "carry", "lift", "feather", "kg"],
                "translations": [
                    {"hi_deva": "हल्का", "ur_arab": "ہلکا", "hi_rom": "halka", "ur_rom": "halka", "hinglish": "halka", "alts": ["halki (fem)", "lightweight"], "grammar_notes": "Inflects: halka (m) / halki (f) / halke (pl)"},
                ],
            },
            {
                "concept_label": "mild_food_or_tone",
                "domain_id": "dom_obj_food",
                "pos_override": "adjective",
                "definition": "Mild, gentle, easy to digest, or not intense",
                "cues": ["dinner", "food", "meal", "snack", "rain", "breeze", "fever", "mood", "color", "shade"],
                "translations": [
                    {"hi_deva": "हल्का-फुल्का", "ur_arab": "ہلکا پھلکا", "hi_rom": "halka-phulka", "ur_rom": "halka-phulka", "hinglish": "light / halka-phulka", "alts": ["halka khana", "light dinner"], "keep_en": True, "condition": "meals, rain, or casual mood"},
                ],
            },
            {
                "concept_label": "small_amount",
                "domain_id": "dom_properties",
                "pos_override": "adjective",
                "definition": "Small in amount, traffic, or workload",
                "cues": ["traffic", "work", "schedule", "crowd", "touch", "slap"],
                "translations": [
                    {"hi_deva": "कम", "ur_arab": "کم", "hi_rom": "kam", "ur_rom": "kam", "hinglish": "kam / halka", "alts": ["thoda", "light traffic"]},
                ],
            },
            {
                "concept_label": "ignite_fire",
                "domain_id": "dom_obj_nature",
                "pos_override": "verb",
                "definition": "To ignite or set aflame (candle, fire, diya, cigarette)",
                "cues": ["candle", "fire", "diya", "match", "stove", "cigarette", "lamp", "torch"],
                "translations": [
                    {"hi_deva": "जलाना", "ur_arab": "جلانا", "hi_rom": "jalana", "ur_rom": "jalana", "hinglish": "jalana / light karna", "alts": ["diya jalao", "candle jala do"]},
                ],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="get",
        language_id="en",
        pos="verb",
        domain_id="dom_abstract",
        historical_origin="Old Norse",
        transitivity="ditransitive",
        pronunciation="/ɡɛt/",
        senses=[
            {
                "concept_label": "receive_obtain",
                "domain_id": "dom_obj_money_docs",
                "definition": "To receive or obtain something",
                "cues": ["message", "call", "gift", "salary", "email", "ticket", "job", "chance", "marks"],
                "translations": [{"hi_deva": "मिलना", "ur_arab": "ملنا", "hi_rom": "milna", "ur_rom": "milna", "hinglish": "milna (dative subject: mujhe mila)", "alts": ["mil gaya", "mila"]}],
            },
            {
                "concept_label": "understand_comprehend",
                "domain_id": "dom_abs_cognition",
                "definition": "To understand or grasp an idea or joke",
                "cues": ["point", "joke", "what i mean", "it", "why", "don't get", "didn't get"],
                "translations": [{"hi_deva": "समझना", "ur_arab": "سمجھنا", "hi_rom": "samajhna", "ur_rom": "samajhna", "hinglish": "samajh aana / samajhna", "alts": ["samajh gaya", "samjha nahi"]}],
            },
            {
                "concept_label": "become_state_change",
                "domain_id": "dom_prop_dynamics",
                "definition": "To transition into a state (angry, tired, late, ready, sick)",
                "cues": ["angry", "mad", "tired", "late", "ready", "dark", "cold", "sick", "bored", "scared", "nervous"],
                "translations": [{"hi_deva": "हो जाना", "ur_arab": "ہو جانا", "hi_rom": "ho jana", "ur_rom": "ho jana", "hinglish": "<state> ho jana", "alts": ["late ho gaya", "gussa aa gaya", "ready ho jao"]}],
            },
            {
                "concept_label": "arrive_reach",
                "domain_id": "dom_obj_vehicles",
                "definition": "To arrive at or reach a destination",
                "cues": ["home", "there", "here", "office", "station", "school", "airport", "back"],
                "translations": [{"hi_deva": "पहुँचना", "ur_arab": "پہنچنا", "hi_rom": "pahunchna", "ur_rom": "pahunchna", "hinglish": "pahunch jana / pahunchna", "alts": ["ghar pahunch gaya", "wahan kaise pahunche"]}],
            },
            {
                "concept_label": "fetch_buy",
                "domain_id": "dom_obj_food",
                "definition": "To fetch, bring, or buy something for someone",
                "cues": ["water", "coffee", "chai", "phone", "groceries", "medicine", "me a", "some"],
                "translations": [{"hi_deva": "लाना / लेना", "ur_arab": "لانا / لینا", "hi_rom": "lana / lena", "ur_rom": "lana / lena", "hinglish": "le aana / lena", "alts": ["paani le aao", "coffee le lete hain"]}],
            },
            {
                "concept_label": "cause_have_done",
                "domain_id": "dom_work",
                "definition": "Causative: arrange for something to be done by another",
                "cues": ["fixed", "repaired", "checked", "done", "cut", "printed", "cleaned"],
                "translations": [{"hi_deva": "करवाना", "ur_arab": "کروانا", "hi_rom": "karwana", "ur_rom": "karwana", "hinglish": "<action> karwana", "alts": ["fix karwa lo", "check karwa lena"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="charge",
        language_id="en",
        pos="noun",
        domain_id="dom_obj_electronics",
        historical_origin="Old French",
        senses=[
            {
                "concept_label": "battery_power",
                "domain_id": "dom_obj_electronics",
                "definition": "Electrical power stored in a device or charging a battery",
                "cues": ["phone", "battery", "laptop", "charger", "plug", "percent", "low"],
                "translations": [{"hinglish": "charge / charge karna", "hi_rom": "charge karna", "keep_en": True, "alts": ["phone charge pe laga do"]}],
            },
            {
                "concept_label": "price_fee",
                "domain_id": "dom_obj_money_docs",
                "definition": "A fee or price demanded for a service",
                "cues": ["extra", "delivery", "fee", "bill", "free", "rupees", "pay", "cost"],
                "translations": [{"hi_deva": "शुल्क / पैसा", "ur_arab": "فیس", "hi_rom": "paisa / charge", "hinglish": "charge / fees", "keep_en": True, "alts": ["kitna charge lagega", "extra paisa"]}],
            },
            {
                "concept_label": "legal_accusation",
                "domain_id": "dom_law_politics",
                "definition": "A formal legal accusation or criminal count",
                "cues": ["murder", "police", "court", "drop the", "arrest", "crime", "guilty"],
                "translations": [{"hi_deva": "आरोप", "ur_arab": "الزام", "hi_rom": "aarop", "ur_rom": "ilzaam", "hinglish": "ilzaam / charge", "alts": ["case", "aarop"]}],
            },
            {
                "concept_label": "rush_attack",
                "domain_id": "dom_conflict",
                "pos_override": "verb",
                "definition": "To rush forward aggressively in battle or conflict",
                "cues": ["enemy", "forward", "battle", "attack", "sword", "frontline", "gate"],
                "translations": [{"hi_deva": "हमला करना", "ur_arab": "حملہ کرنا", "hi_rom": "hamla karna", "ur_rom": "hamla karna", "hinglish": "hamla kar dena / toot padna", "alts": ["aage badh kar attack karna"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="cool",
        language_id="en",
        pos="adjective",
        domain_id="dom_prop_sensory",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "low_temperature",
                "domain_id": "dom_prop_sensory",
                "definition": "Pleasantly cold or chilly in temperature",
                "cues": ["breeze", "weather", "water", "air", "wind", "night", "morning", "drink"],
                "translations": [{"hi_deva": "ठंडा", "ur_arab": "ٹھنڈا", "hi_rom": "thanda", "ur_rom": "thanda", "hinglish": "thanda / thandi", "alts": ["thandi hawa"]}],
            },
            {
                "concept_label": "impressive_stylish",
                "domain_id": "dom_pragmatics",
                "definition": "Impressive, stylish, awesome (colloquial slang)",
                "register": "slang",
                "cues": ["bro", "dude", "look", "move", "jacket", "bike", "awesome", "that's so"],
                "translations": [{"hinglish": "mast / cool / zabardast", "hi_rom": "mast", "ur_rom": "zabardast", "keep_en": True, "alts": ["ekdam solid", "badiya"]}],
            },
            {
                "concept_label": "calm_composed",
                "domain_id": "dom_abs_emotion_states",
                "definition": "Calm, composed, not panicking or losing temper",
                "cues": ["keep your", "stay", "calm", "down", "relax", "temper", "chill"],
                "translations": [{"hi_deva": "शांत", "ur_arab": "پرسکون", "hi_rom": "shaant", "hinglish": "chill / shaant rehna", "alts": ["dimag thanda rakhna", "cool rehna"]}],
            },
            {
                "concept_label": "acceptable_agreed",
                "domain_id": "dom_soc_communication",
                "definition": "Fine, okay, agreeable",
                "cues": ["with me", "we good", "are we", "sounds", "that's"],
                "translations": [{"hinglish": "theek hai / chalega / cool", "hi_rom": "theek hai", "keep_en": True, "alts": ["koi dikkat nahi", "done"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="sick",
        language_id="en",
        pos="adjective",
        domain_id="dom_body_medical",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "physically_ill",
                "domain_id": "dom_body_medical",
                "definition": "Physically unwell, ill, or nauseous",
                "cues": ["fever", "doctor", "medicine", "bed", "flu", "stomach", "feel", "hospital"],
                "translations": [{"hi_deva": "बीमार", "ur_arab": "بیمار", "hi_rom": "bimaar", "ur_rom": "bimaar", "hinglish": "bimaar / tabiyat kharab", "alts": ["tabiyat theek nahi"]}],
            },
            {
                "concept_label": "fed_up_disgusted",
                "domain_id": "dom_abs_emotion_states",
                "definition": "Fed up, exhausted, or disgusted with something",
                "cues": ["of this", "of your", "tired of", "excuses", "lies", "drama", "waiting"],
                "translations": [{"hi_deva": "तंग आना", "ur_arab": "تنگ آنا", "hi_rom": "tang aa gaya", "ur_rom": "tang aa gaya", "hinglish": "tang aa gaya / pak gaya", "alts": ["dimag kharab ho gaya"]}],
            },
            {
                "concept_label": "amazing_slang",
                "domain_id": "dom_pragmatics",
                "register": "slang",
                "definition": "Extraordinarily impressive or badass (slang)",
                "cues": ["move", "trick", "shot", "combo", "beat", "dude", "bro", "woah", "insane"],
                "translations": [{"hinglish": "faadu / crazy / zabardast", "hi_rom": "khatarnak", "ur_rom": "zabardast", "alts": ["ekdam next level", "gazab"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="fire",
        language_id="en",
        pos="noun",
        domain_id="dom_obj_nature",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "flame_combustion",
                "domain_id": "dom_obj_nature",
                "definition": "Actual flames or burning combustion",
                "cues": ["burn", "smoke", "flames", "wood", "kitchen", "forest", "water", "extinguish"],
                "translations": [{"hi_deva": "आग", "ur_arab": "آگ", "hi_rom": "aag", "ur_rom": "aag", "hinglish": "aag", "alts": ["aag lag gayi"]}],
            },
            {
                "concept_label": "dismiss_from_job",
                "domain_id": "dom_work",
                "pos_override": "verb",
                "definition": "To dismiss someone from employment",
                "cues": ["boss", "job", "company", "office", "manager", "employee", "you're fired"],
                "translations": [{"hi_deva": "नौकरी से निकालना", "ur_arab": "نوکری سے نکالنا", "hi_rom": "naukri se nikalna", "hinglish": "fire kar dena / job se nikal dena", "keep_en": True, "alts": ["naukri se nikal diya"]}],
            },
            {
                "concept_label": "shoot_weapon",
                "domain_id": "dom_conflict",
                "pos_override": "verb",
                "definition": "To discharge a weapon or projectile",
                "cues": ["gun", "bullet", "cannon", "shot", "target", "trigger", "weapon"],
                "translations": [{"hi_deva": "गोली चलाना", "ur_arab": "گولی چلانا", "hi_rom": "goli chalana", "hinglish": "fire karna / goli chalana", "keep_en": True, "alts": ["shoot karna"]}],
            },
            {
                "concept_label": "passionate_or_amazing",
                "domain_id": "dom_pragmatics",
                "register": "slang",
                "definition": "Intense passion or slang for something awesome",
                "cues": ["song", "track", "fit", "eyes", "passion", "straight", "pure"],
                "translations": [{"hinglish": "aag / gazab / fire", "hi_rom": "aag laga di", "ur_rom": "junoon", "alts": ["ekdam fire hai", "full aag"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="hot",
        language_id="en",
        pos="adjective",
        domain_id="dom_prop_sensory",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "high_temperature",
                "domain_id": "dom_prop_sensory",
                "definition": "High physical temperature (weather, tea, water)",
                "cues": ["summer", "tea", "chai", "water", "sun", "weather", "outside", "burn"],
                "translations": [{"hi_deva": "गरम", "ur_arab": "گرم", "hi_rom": "garam", "ur_rom": "garam", "hinglish": "garam / garmi", "alts": ["bahut garmi hai"]}],
            },
            {
                "concept_label": "spicy_food",
                "domain_id": "dom_obj_food",
                "definition": "Spicy or pungent taste",
                "cues": ["chili", "pepper", "sauce", "curry", "spicy", "food", "taste"],
                "translations": [{"hi_deva": "तीखा", "ur_arab": "تیکھا", "hi_rom": "teekha", "ur_rom": "teekha", "hinglish": "teekha / spicy", "keep_en": True, "alts": ["bahut teekha"]}],
            },
            {
                "concept_label": "physically_attractive",
                "domain_id": "dom_romance_intimacy",
                "register": "informal",
                "definition": "Sexually or physically very attractive",
                "cues": ["looks", "guy", "girl", "dress", "crush", "date", "flirt", "so hot", "attractive", "gorgeous", "kiss", "intimate", "handsome", "stunning", "romantic"],
                "translations": [{"hinglish": "hot / kaafi attractive", "hi_rom": "hot", "keep_en": True, "alts": ["bahut hot lag rahi hai", "killer look"]}],
            },
            {
                "concept_label": "heated_temper",
                "domain_id": "dom_conflict",
                "definition": "Quick-tempered or heated situation",
                "cues": ["headed", "temper", "argument", "debate", "mess", "water"],
                "translations": [{"hi_deva": "गरम मिज़ाज", "ur_arab": "گرم مزاج", "hi_rom": "garam dimag", "ur_rom": "garam mizaaj", "hinglish": "garam dimag / heated", "alts": ["mahaul garam hai"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="break",
        language_id="en",
        pos="verb",
        domain_id="dom_prop_dynamics",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "shatter_physical",
                "domain_id": "dom_objects",
                "definition": "Physically shatter, snap, or damage an object or bone",
                "cues": ["glass", "phone", "screen", "bone", "door", "window", "plate", "sword"],
                "translations": [{"hi_deva": "तोड़ना / टूटना", "ur_arab": "توڑنا / ٹوٹنا", "hi_rom": "todna / tootna", "ur_rom": "todna / tootna", "hinglish": "todna (tr) / tootna (intr)", "alts": ["toot gaya", "tod diya"]}],
            },
            {
                "concept_label": "pause_rest",
                "domain_id": "dom_work",
                "pos_override": "noun",
                "definition": "A short rest or pause from work/study",
                "cues": ["take a", "need a", "lunch", "coffee", "five minutes", "work", "study"],
                "translations": [{"hinglish": "break / thoda aaram", "hi_rom": "break lena", "keep_en": True, "alts": ["thoda break le lete hain"]}],
            },
            {
                "concept_label": "violate_promise_or_rule",
                "domain_id": "dom_abs_morality",
                "definition": "To violate a promise, trust, rule, or heart",
                "cues": ["promise", "trust", "rule", "law", "heart", "oath", "vow"],
                "translations": [{"hi_deva": "तोड़ना", "ur_arab": "توڑنا", "hi_rom": "todna", "ur_rom": "todna", "hinglish": "todna (waada/dil/rule todna)", "alts": ["dil tod diya", "waada tod diya"]}],
            },
            {
                "concept_label": "end_relationship",
                "domain_id": "dom_romance_intimacy",
                "definition": "To end a romantic relationship (break up)",
                "cues": ["up", "together", "relationship", "ex", "dating", "over"],
                "translations": [{"hinglish": "breakup karna / alag ho jana", "keep_en": True, "alts": ["breakup ho gaya", "rishta khatam kar liya"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="line",
        language_id="en",
        pos="noun",
        domain_id="dom_soc_communication",
        historical_origin="Latin",
        senses=[
            {
                "concept_label": "boundary_limit",
                "domain_id": "dom_abs_morality",
                "definition": "A behavioral boundary or moral limit",
                "cues": ["cross the", "crossed", "out of", "draw the", "limit", "respect"],
                "translations": [{"hi_deva": "हद", "ur_arab": "حد", "hi_rom": "had", "ur_rom": "hadd", "hinglish": "had / line cross karna", "alts": ["had paar kar di", "aukaat mein reh"]}],
            },
            {
                "concept_label": "queue_row",
                "domain_id": "dom_society",
                "definition": "A physical queue of people waiting",
                "cues": ["wait in", "stand in", "long", "queue", "ticket", "counter"],
                "translations": [{"hi_deva": "कतार", "ur_arab": "قطار", "hi_rom": "line", "hinglish": "line", "keep_en": True, "alts": ["lambi line lagi hai"]}],
            },
            {
                "concept_label": "dialogue_script_line",
                "domain_id": "dom_entertainment",
                "definition": "A spoken sentence, script line, or pickup line",
                "cues": ["say that", "dialogue", "pickup", "cheesy", "script", "movie", "actor"],
                "translations": [{"hinglish": "line / dialogue", "keep_en": True, "alts": ["kya cheesy line maari", "yeh dialogue"]}],
            },
            {
                "concept_label": "phone_connection",
                "domain_id": "dom_obj_electronics",
                "definition": "A telephone connection",
                "cues": ["hold the", "busy", "call", "phone", "cut", "drop"],
                "translations": [{"hinglish": "line / call", "keep_en": True, "alts": ["line pe raho", "call hold karo"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="scene",
        language_id="en",
        pos="noun",
        domain_id="dom_entertainment",
        historical_origin="Greek",
        senses=[
            {
                "concept_label": "film_or_anime_scene",
                "domain_id": "dom_entertainment",
                "definition": "A dramatic segment in a movie, show, or anime",
                "cues": ["episode", "movie", "anime", "fight", "ending", "best", "watch"],
                "translations": [{"hinglish": "scene", "keep_en": True, "alts": ["woh scene gazab tha"]}],
            },
            {
                "concept_label": "public_drama_fuss",
                "domain_id": "dom_conflict",
                "definition": "An embarrassing public argument or commotion",
                "cues": ["make a", "create a", "public", "staring", "calm down", "embarrassing"],
                "translations": [{"hi_deva": "तमाशा", "ur_arab": "تماشا", "hi_rom": "tamasha", "ur_rom": "tamasha", "hinglish": "scene create karna / tamasha", "alts": ["tamasha mat banao", "scene mat bana"]}],
            },
            {
                "concept_label": "plan_or_situation_slang",
                "domain_id": "dom_pragmatics",
                "register": "slang",
                "definition": "Indian Hinglish slang for current plan, situation, or vibe ('kya scene hai')",
                "cues": ["tonight", "weekend", "plan", "what's the", "party", "hangout"],
                "translations": [{"hinglish": "kya scene hai / plan", "keep_en": True, "alts": ["aaj ka kya scene hai"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="miss",
        language_id="en",
        pos="verb",
        domain_id="dom_abs_emotion_states",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "long_for_someone",
                "domain_id": "dom_romance_intimacy",
                "definition": "To feel emotional longing for an absent person or place",
                "cues": ["you", "her", "him", "home", "mom", "friends", "so much", "already"],
                "translations": [{"hi_deva": "याद आना", "ur_arab": "یاد آنا", "hi_rom": "yaad aana", "ur_rom": "yaad aana", "hinglish": "miss karna / yaad aana", "alts": ["tumhari bahut yaad aa rahi hai", "miss kar raha hoon"]}],
            },
            {
                "concept_label": "fail_to_catch_or_attend",
                "domain_id": "dom_nat_time",
                "definition": "To fail to catch transport or attend an event",
                "cues": ["train", "bus", "flight", "class", "meeting", "deadline", "call"],
                "translations": [{"hi_deva": "छूटना", "ur_arab": "چھوٹنا", "hi_rom": "chhootna", "hinglish": "miss ho jana / chhoot jana", "alts": ["train chhoot gayi", "meeting miss ho gayi"]}],
            },
            {
                "concept_label": "fail_to_hit_target",
                "domain_id": "dom_conflict",
                "definition": "To fail to strike a physical target or goal",
                "cues": ["shot", "target", "goal", "punch", "arrow", "ball", "aim"],
                "translations": [{"hi_deva": "चूकना", "ur_arab": "چوکنا", "hi_rom": "chookna", "hinglish": "miss kar dena / nishana chookna", "alts": ["shot miss ho gaya"]}],
            },
        ],
    )

    _add_word(
        store,
        preferred_form="drop",
        language_id="en",
        pos="verb",
        domain_id="dom_prop_dynamics",
        historical_origin="Old English",
        senses=[
            {
                "concept_label": "let_fall",
                "domain_id": "dom_objects",
                "definition": "To let an object fall accidentally or intentionally",
                "cues": ["weapon", "gun", "sword", "phone", "glass", "floor", "hand"],
                "translations": [{"hi_deva": "गिराना / छोड़ना", "ur_arab": "گرانا / چھوڑنا", "hi_rom": "girana / chhodna", "hinglish": "gira dena / neeche rakhna", "alts": ["hathiyar neeche rakh do", "phone gir gaya"]}],
            },
            {
                "concept_label": "stop_discussing",
                "domain_id": "dom_soc_communication",
                "definition": "To stop bringing up a topic or argument",
                "cues": ["it", "the topic", "subject", "matter", "please", "just drop"],
                "translations": [{"hi_deva": "छोड़ना", "ur_arab": "چھوڑنا", "hi_rom": "chhodna", "hinglish": "chhod do / baat yahin khatam karo", "alts": ["jaane do yaar", "drop kar is baat ko"]}],
            },
            {
                "concept_label": "give_a_ride",
                "domain_id": "dom_obj_vehicles",
                "definition": "To take someone to a location by vehicle",
                "cues": ["home", "station", "airport", "me off", "you off", "car", "bike"],
                "translations": [{"hinglish": "drop kar dena / chhod dena", "keep_en": True, "alts": ["main tumhe ghar drop kar dunga"]}],
            },
        ],
    )

    # =========================================================================
    # 2. DISTINCT HINDI, DISTINCT URDU, AND SHARED HINDI-URDU LEXICON
    #    (Explicitly preserving origin vs usage and Hindi vs Urdu distinctions!)
    # =========================================================================
    indic_words = [
        # --- Time triad (Urdu vs Hindi vs English-retained) ---
        ("waqt", "ur", "noun", "dom_nat_time", "Arab", "وقت", "waqt", ["wakt", "vakt"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "neutral", "conversational", "Time, era, or right moment (Arabic origin; deeply shared in everyday Hindi, Urdu, and Hinglish)", "time"),
        ("samay", "hi", "noun", "dom_nat_time", "Deva", "समय", "samay", [], "Sanskrit", ["hi", "hi-Latn"], False, "masculine", "formal", "formal", "Time (Sanskrit tatsama; standard/formal Hindi, less common in casual Urdu)", "time"),
        # --- Love / Romance / Intimacy spectrum (distinct registers!) ---
        ("pyaar", "hi", "noun", "dom_romance_intimacy", "Deva", "प्यार", "pyaar", ["pyar"], "Prakrit/Sanskrit", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "conversational", "Affectionate everyday love (romantic or familial)", "love"),
        ("ishq", "ur", "noun", "dom_romance_intimacy", "Arab", "عشق", "ishq", ["ishk"], "Arabic", ["ur", "hi", "hi-Latn"], False, "masculine", "literary", "poetic", "Intense, consuming romantic passion (Arabic/Urdu literary & Bollywood register)", "passionate love"),
        ("mohabbat", "ur", "noun", "dom_romance_intimacy", "Arab", "محبت", "mohabbat", ["muhabbat"], "Arabic", ["ur", "hi", "hi-Latn"], False, "feminine", "literary", "romantic", "Deep, tender emotional love (Arabic origin; warm Urdu & expressive Hindi)", "deep love"),
        ("prem", "hi", "noun", "dom_romance_intimacy", "Deva", "प्रेम", "prem", [], "Sanskrit", ["hi"], False, "masculine", "formal", "literary", "Formal or devotional/literary love (Sanskrit origin; distinctly Hindi)", "love (formal)"),
        ("chahat", "ur", "noun", "dom_romance_intimacy", "Arab", "چاہت", "chahat", ["chaahat"], "Indo-Aryan", ["ur", "hi", "hi-Latn"], True, "feminine", "informal", "romantic", "Longing, romantic desire, or yearning", "desire / longing"),
        ("junoon", "ur", "noun", "dom_abs_emotion_states", "Arab", "جنون", "junoon", ["junun"], "Arabic", ["ur", "hi", "hi-Latn"], False, "masculine", "dramatic", "dramatic", "Obsession, intense passion, or madness of drive", "obsession / passion"),
        ("hasrat", "ur", "noun", "dom_romance_intimacy", "Arab", "حسرت", "hasrat", [], "Arabic", ["ur", "hi-Latn"], False, "feminine", "literary", "poetic", "Unfulfilled longing or wistful desire", "longing"),
        ("nazdeeki", "ur", "noun", "dom_romance_intimacy", "Arab", "نزدیکی", "nazdeeki", ["nazdiki"], "Persian", ["ur", "hi", "hi-Latn"], True, "feminine", "informal", "sensual", "Emotional or physical closeness and intimacy", "closeness / intimacy"),
        ("chumban", "hi", "noun", "dom_romance_intimacy", "Deva", "चुंबन", "chumban", [], "Sanskrit", ["hi"], False, "masculine", "formal", "literary", "Formal/literary Hindi word for a kiss (conversational Hinglish prefers 'kiss')", "kiss (formal)"),
        ("bosa", "ur", "noun", "dom_romance_intimacy", "Arab", "بوسہ", "bosa", [], "Persian", ["ur"], False, "masculine", "literary", "poetic", "Poetic Urdu word for a kiss", "kiss (poetic)"),
        ("hawas", "ur", "noun", "dom_romance_intimacy", "Arab", "ہوس", "hawas", [], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "informal", "explicit", "Lust or raw sexual craving (distinct from romantic love)", "lust"),
        # --- Silence / Calm triad ---
        ("khamosh", "ur", "adjective", "dom_prop_sensory", "Arab", "خاموش", "khamosh", ["khamoosh"], "Persian", ["ur", "hi", "hi-Latn"], False, "invariant", "dramatic", "dramatic", "Silent, hushed, or intensely quiet (Persian origin; Urdu & dramatic Hindi)", "silent"),
        ("shaant", "hi", "adjective", "dom_prop_sensory", "Deva", "शांत", "shaant", ["shant"], "Sanskrit", ["hi", "hi-Latn"], False, "invariant", "formal", "neutral", "Calm, peaceful, tranquil (Sanskrit origin; standard Hindi)", "calm"),
        ("chup", "hi", "adjective", "dom_soc_communication", "Deva", "चुप", "chup", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "invariant", "informal", "conversational", "Quiet, shut up (everyday shared Hindi-Urdu)", "quiet / shut up"),
        # --- Fear / Danger triad ---
        ("dar", "hi", "noun", "dom_abs_emotion_states", "Deva", "डर", "dar", ["darr"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "conversational", "Everyday fear or fright", "fear"),
        ("khauf", "ur", "noun", "dom_abs_emotion_states", "Arab", "خوف", "khauf", ["khouf"], "Arabic", ["ur", "hi", "hi-Latn"], False, "masculine", "dramatic", "dramatic", "Dread, terror, deep fear (Arabic origin; Urdu & intense Hindi)", "dread / terror"),
        ("bhay", "hi", "noun", "dom_abs_emotion_states", "Deva", "भय", "bhay", [], "Sanskrit", ["hi"], False, "masculine", "formal", "formal", "Formal/literary Hindi word for fear", "fear (formal)"),
        # --- Anger triad ---
        ("gussa", "ur", "noun", "dom_abs_emotion_states", "Arab", "غصہ", "gussa", ["ghussa"], "Arabic", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "conversational", "Everyday anger (Arabic origin, completely native to everyday Hindi, Urdu, and Hinglish)", "anger"),
        ("krodh", "hi", "noun", "dom_abs_emotion_states", "Deva", "क्रोध", "krodh", [], "Sanskrit", ["hi"], False, "masculine", "formal", "literary", "Wrath or formal/mythological fury (Sanskrit origin; distinctly Hindi)", "wrath"),
        ("naraaz", "ur", "adjective", "dom_abs_emotion_states", "Arab", "ناراض", "naraaz", ["naraz"], "Persian", ["ur", "hi", "hi-Latn"], True, "invariant", "informal", "conversational", "Upset, displeased, or sulking with someone you care about (softer than rage)", "upset / offended"),
        # --- Trust / Betrayal / Honor / Fate ---
        ("bharosa", "hi", "noun", "dom_abs_morality", "Deva", "भरोसा", "bharosa", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Trust, reliance, faith in someone", "trust"),
        ("yaqeen", "ur", "noun", "dom_abs_morality", "Arab", "یقین", "yaqeen", ["yakeen"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "neutral", "conversational", "Certainty, conviction, belief", "certainty / belief"),
        ("vishwas", "hi", "noun", "dom_abs_morality", "Deva", "विश्वास", "vishwas", ["vishvaas"], "Sanskrit", ["hi", "hi-Latn"], False, "masculine", "formal", "formal", "Formal Hindi trust or faith", "trust (formal)"),
        ("dhoka", "hi", "noun", "dom_abs_morality", "Deva", "धोखा", "dhoka", ["dhokha"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "conversational", "Betrayal, deception, cheating", "betrayal"),
        ("bewafa", "ur", "adjective", "dom_abs_morality", "Arab", "بے وفا", "bewafa", [], "Persian-Arabic", ["ur", "hi", "hi-Latn"], False, "invariant", "dramatic", "poetic", "Unfaithful, disloyal in love or loyalty", "unfaithful"),
        ("izzat", "ur", "noun", "dom_abs_morality", "Arab", "عزت", "izzat", [], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "neutral", "conversational", "Honor, dignity, respect", "respect / honor"),
        ("insaaf", "ur", "noun", "dom_law_politics", "Arab", "انصاف", "insaaf", ["insaf"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "neutral", "conversational", "Justice, fairness", "justice"),
        ("nyay", "hi", "noun", "dom_law_politics", "Deva", "न्याय", "nyay", ["nyaay"], "Sanskrit", ["hi"], False, "masculine", "formal", "formal", "Formal Hindi word for justice", "justice (formal)"),
        ("qismat", "ur", "noun", "dom_abstract", "Arab", "قسمت", "qismat", ["kismat"], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "neutral", "conversational", "Fate, luck, destiny", "destiny / luck"),
        ("waada", "ur", "noun", "dom_abs_morality", "Arab", "وعدہ", "waada", ["wada"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "neutral", "conversational", "Promise, vow", "promise"),
        ("qasam", "ur", "noun", "dom_abs_morality", "Arab", "قسم", "qasam", ["kasam"], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "informal", "conversational", "Oath, swear ('kasam se' = I swear)", "oath / swear"),
        # --- Life / World / Dreams / Soul ---
        ("zindagi", "ur", "noun", "dom_abstract", "Arab", "زندگی", "zindagi", ["jindagi"], "Persian", ["ur", "hi", "hi-Latn"], True, "feminine", "neutral", "conversational", "Life (Persian origin; universal in Hindi, Urdu, and Hinglish)", "life"),
        ("jeevan", "hi", "noun", "dom_abstract", "Deva", "जीवन", "jeevan", ["jivan"], "Sanskrit", ["hi"], False, "masculine", "formal", "formal", "Formal/literary Hindi word for life", "life (formal)"),
        ("duniya", "ur", "noun", "dom_nat_geography", "Arab", "دنیا", "duniya", ["dunya"], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "neutral", "conversational", "World, society", "world"),
        ("khwab", "ur", "noun", "dom_abs_cognition", "Arab", "خواب", "khwab", ["khaab", "khwaab"], "Persian", ["ur", "hi", "hi-Latn"], False, "masculine", "literary", "poetic", "Dream, aspiration (Persian/Urdu poetic tone)", "dream (poetic)"),
        ("sapna", "hi", "noun", "dom_abs_cognition", "Deva", "सपना", "sapna", [], "Sanskrit/Prakrit", ["hi", "hi-Latn"], False, "masculine", "informal", "conversational", "Everyday dream or aspiration", "dream"),
        ("sukoon", "ur", "noun", "dom_abs_emotion_states", "Arab", "سکون", "sukoon", ["sukun"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "informal", "conversational", "Deep peace of mind, relief, tranquility", "peace of mind"),
        ("ehsaas", "ur", "noun", "dom_abs_emotion_states", "Arab", "احساس", "ehsaas", ["ahsaas"], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "neutral", "conversational", "Realization, feeling, emotional awareness", "feeling / realization"),
        # --- People / Relationships ---
        ("dost", "ur", "noun", "dom_soc_friendship", "Arab", "دوست", "dost", [], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Friend (Persian origin; universal everyday Hindi-Urdu)", "friend"),
        ("mitra", "hi", "noun", "dom_soc_friendship", "Deva", "मित्र", "mitra", [], "Sanskrit", ["hi"], False, "masculine", "formal", "formal", "Formal/literary Hindi word for friend", "friend (formal)"),
        ("yaar", "ur", "noun", "dom_soc_friendship", "Arab", "یار", "yaar", ["yar", "yr"], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "colloquial", "Buddy, pal, intimate discourse particle ('arre yaar')", "pal / dude"),
        ("bhai", "hi", "noun", "dom_soc_family", "Deva", "भाई", "bhai", ["bhaiya"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "informal", "colloquial", "Brother or casual peer vocative ('bro')", "brother / bro"),
        ("dushman", "ur", "noun", "dom_conflict", "Arab", "دشمن", "dushman", [], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Enemy, foe, rival", "enemy"),
        ("shatru", "hi", "noun", "dom_conflict", "Deva", "शत्रु", "shatru", [], "Sanskrit", ["hi"], False, "masculine", "formal", "literary", "Formal/mythological Hindi word for enemy", "foe (formal)"),
        # --- Human Body & Anatomy (External, Face, Internal, Sensations) ---
        ("aankh", "hi", "noun", "dom_body_face", "Deva", "आँख", "aankh", ["aankhein", "aankhon"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "feminine", "neutral", "conversational", "Eye (pl. aankhein; oblique pl. aankhon)", "eye"),
        ("hoth", "hi", "noun", "dom_body_face", "Deva", "होंठ", "hoth", ["honth"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Lips", "lips"),
        ("haath", "hi", "noun", "dom_body_limbs", "Deva", "हाथ", "haath", ["hath"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Hand or arm", "hand"),
        ("dil", "ur", "noun", "dom_body_internal", "Arab", "دل", "dil", [], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Heart (both anatomical and emotional seat; Persian origin, universal)", "heart"),
        ("khoon", "ur", "noun", "dom_body_internal", "Arab", "خون", "khoon", ["khun"], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Blood", "blood"),
        ("dard", "ur", "noun", "dom_body_sensations", "Arab", "दर्द", "dard", [], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Physical or emotional pain", "pain"),
        ("aansoo", "hi", "noun", "dom_body_sensations", "Deva", "आँसू", "aansoo", ["aansu"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Tears", "tears"),
        ("dhadkan", "hi", "noun", "dom_body_sensations", "Deva", "धड़कन", "dhadkan", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "feminine", "informal", "romantic", "Heartbeat, pulse (physical or romantic excitement)", "heartbeat"),
        ("jism", "ur", "noun", "dom_body_intimate", "Arab", "جسم", "jism", [], "Arabic", ["ur", "hi", "hi-Latn"], True, "masculine", "informal", "sensual", "Physical body (often used in sensual/dramatic contexts)", "body"),
        ("shareer", "hi", "noun", "dom_body_medical", "Deva", "शरीर", "shareer", ["sharir"], "Sanskrit", ["hi"], False, "masculine", "formal", "neutral", "Anatomical/medical Hindi word for body", "body (anatomical)"),
        ("chhuna", "hi", "verb", "dom_body_sensations", "Deva", "छूना", "chhuna", ["chhoo"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "neutral", "conversational", "To touch physically or emotionally", "touch"),
        # --- Objects, Food, Vehicles, Weapons, Nature, Buildings ---
        ("ghar", "hi", "noun", "dom_obj_buildings", "Deva", "घर", "ghar", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Home, house", "home / house"),
        ("kamra", "ur", "noun", "dom_obj_buildings", "Arab", "کمرہ", "kamra", ["kamre"], "Portuguese/Urdu", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Room (often 'room' kept in English in urban Hinglish)", "room"),
        ("darwaza", "ur", "noun", "dom_obj_household", "Arab", "دروازہ", "darwaza", ["darwaja"], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Door, gate", "door"),
        ("chai", "hi", "noun", "dom_obj_food", "Deva", "चाय", "chai", ["chaay"], "Sinitic/Persian", ["hi", "ur", "hi-Latn"], True, "feminine", "informal", "conversational", "Tea (cultural staple; echo reduplication: chai-wai)", "tea"),
        ("khana", "hi", "noun", "dom_obj_food", "Deva", "खाना", "khana", ["khaana"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Food, meal (also verb: to eat)", "food / eat"),
        ("paani", "hi", "noun", "dom_obj_nature", "Deva", "पानी", "paani", ["pani"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Water", "water"),
        ("gaadi", "hi", "noun", "dom_obj_vehicles", "Deva", "गाड़ी", "gaadi", ["gadi"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "feminine", "neutral", "conversational", "Car, vehicle, train", "car / vehicle"),
        ("talwar", "hi", "noun", "dom_obj_weapons", "Deva", "तलवार", "talwar", ["talwaar"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, "feminine", "neutral", "dramatic", "Sword (common in anime/fantasy/historical dialogue)", "sword"),
        ("bandook", "ur", "noun", "dom_obj_weapons", "Arab", "بندوق", "bandook", ["banduk"], "Arabic/Turkish", ["hi", "ur", "hi-Latn"], True, "feminine", "neutral", "dramatic", "Gun, rifle (urban Hinglish also keeps 'gun')", "gun"),
        ("baarish", "ur", "noun", "dom_nat_weather", "Arab", "بارش", "baarish", ["barish"], "Persian", ["hi", "ur", "hi-Latn"], True, "feminine", "neutral", "conversational", "Rain", "rain"),
        ("aasmaan", "ur", "noun", "dom_nat_geography", "Arab", "آسمان", "aasmaan", ["asman", "aasman"], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Sky, heavens", "sky"),
        ("shakti", "hi", "noun", "dom_myth_supernatural", "Deva", "शक्ति", "shakti", [], "Sanskrit", ["hi", "hi-Latn"], False, "feminine", "dramatic", "dramatic", "Power, mystical/supernatural energy (anime/fantasy)", "power (mystical)"),
        ("taaqat", "ur", "noun", "dom_abs_power", "Arab", "طاقت", "taaqat", ["taqat", "takat"], "Arabic", ["ur", "hi", "hi-Latn"], True, "feminine", "neutral", "conversational", "Strength, power, capability", "strength / power"),
        ("jaadu", "ur", "noun", "dom_myth_supernatural", "Arab", "جادو", "jaadu", ["jadu"], "Persian", ["hi", "ur", "hi-Latn"], True, "masculine", "neutral", "conversational", "Magic, enchantment, charm", "magic"),
        ("shraap", "hi", "noun", "dom_myth_supernatural", "Deva", "श्राप", "shraap", ["shaap"], "Sanskrit", ["hi", "hi-Latn"], False, "masculine", "dramatic", "dramatic", "Curse, hex (mythology/anime/fantasy)", "curse"),
        # --- Polite / Formal / Conversational Discourse, Pronouns, Postpositions, Onomatopoeia ---
        ("shukriya", "ur", "interjection", "dom_soc_communication", "Arab", "شکریہ", "shukriya", [], "Arabic", ["ur", "hi", "hi-Latn"], True, None, "polite", "polite", "Thank you (warm polite Urdu/Hinglish)", "thank you"),
        ("dhanyavaad", "hi", "interjection", "dom_soc_communication", "Deva", "धन्यवाद", "dhanyavaad", ["dhanyawad"], "Sanskrit", ["hi"], False, None, "formal", "formal", "Formal Hindi thank you", "thank you (formal)"),
        ("maaf", "ur", "adjective", "dom_soc_communication", "Arab", "معاف", "maaf", ["maafi"], "Arabic", ["ur", "hi", "hi-Latn"], True, "invariant", "polite", "conversational", "Forgiven ('maaf karo/kijiye' = sorry/forgive me)", "forgive / sorry"),
        ("kshama", "hi", "noun", "dom_soc_communication", "Deva", "क्षमा", "kshama", [], "Sanskrit", ["hi"], False, "feminine", "formal", "formal", "Formal/literary Hindi forgiveness", "forgiveness (formal)"),
        ("tu", "hi", "pronoun", "dom_soc_communication", "Deva", "तू", "tu", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "familiar", "Intimate, close-friend, or disrespectful/angry second-person singular pronoun", "you (intimate/rough)"),
        ("tum", "hi", "pronoun", "dom_soc_communication", "Deva", "तुम", "tum", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "conversational", "Standard informal/friendly second-person pronoun", "you (informal)"),
        ("aap", "hi", "pronoun", "dom_soc_communication", "Deva", "आप", "aap", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "polite", "polite", "Respectful/formal honorific second-person pronoun (plural verb agreement)", "you (respectful)"),
        ("mein", "hi", "postposition", "dom_pragmatics", "Deva", "में", "mein", ["me"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "neutral", "conversational", "Locative postposition 'in / inside' (triggers oblique case)", "in"),
        ("pe", "hi", "postposition", "dom_pragmatics", "Deva", "पे / पर", "pe", ["par"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "conversational", "Colloquial postposition 'on / at' (short form of 'par')", "on / at"),
        ("ne", "hi", "postposition", "dom_pragmatics", "Deva", "ने", "ne", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "neutral", "conversational", "Ergative subject marker for transitive perfective verbs (shifts verb agreement to object)", "(ergative marker)"),
        ("toh", "hi", "particle", "dom_pragmatics", "Deva", "तो", "toh", ["to"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "conversational", "Topic-contrast, conditional ('agar...toh'), or conversational softener particle", "so / as for / then"),
        ("hi", "hi", "particle", "dom_pragmatics", "Deva", "ही", "hi", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "neutral", "conversational", "Exclusive emphasis particle ('only', 'right here', 'very')", "only / indeed"),
        ("bhi", "hi", "particle", "dom_pragmatics", "Deva", "भी", "bhi", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "neutral", "conversational", "Inclusive emphasis particle ('also', 'too', 'even')", "also / even"),
        ("arre", "hi", "interjection", "dom_pragmatics", "Deva", "अरे", "arre", ["are", "arey"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "colloquial", "Versatile exclamation for surprise, reassurance, protest, or warm greeting", "hey / oh / come on"),
        ("dhadaam", "hi", "onomatopoeia", "dom_prop_sensory", "Deva", "धड़ाम", "dhadaam", ["dhadam"], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "conversational", "Onomatopoeia for a loud crash or heavy fall", "crash / thud"),
        ("tip-tip", "hi", "onomatopoeia", "dom_nat_weather", "Deva", "टिप-टिप", "tip-tip", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "poetic", "Onomatopoeia for pitter-patter of rain or dripping water", "pitter-patter"),
        ("dhak-dhak", "hi", "onomatopoeia", "dom_body_sensations", "Deva", "धक-धक", "dhak-dhak", [], "Indo-Aryan", ["hi", "ur", "hi-Latn"], True, None, "informal", "conversational", "Onomatopoeia for pounding heart (nervousness, fear, or excitement)", "thump-thump (heartbeat)"),
    ]

    _SHARED_UR_TO_DEVA = {
        "waqt": "वक़्त",
        "dost": "दोस्त",
        "dushman": "दुश्मन",
        "gussa": "ग़ुस्सा",
        "naraaz": "नाराज़",
        "zindagi": "ज़िंदगी",
        "duniya": "दुनिया",
        "shukriya": "शुक्रिया",
        "maafi": "माफ़ी",
        "yaqeen": "यक़ीन",
        "khabar": "ख़बर",
        "mushkil": "मुश्किल",
        "aasaan": "आसान",
        "khamosh": "ख़ामोश",
        "khauf": "ख़ौफ़",
        "mohabbat": "मोहब्बत",
        "ishq": "इश्क़",
        "dil": "दिल",
        "waada": "वादा",
        "kasam": "क़सम",
        "insaaf": "इंसाफ़",
        "shak": "शक",
        "farq": "फ़र्क़",
        "zaroori": "ज़रूरी",
    }

    for item in indic_words:
        (form, lang, pos, dom, script, native, rom, alts, orig, usage, shared, gender, formal, reg, desc, en_eq) = item
        _add_word(
            store,
            preferred_form=form,
            language_id=lang,
            pos=pos,
            domain_id=dom,
            script=script,
            native_script_form=native,
            romanization=rom,
            alt_forms=alts,
            historical_origin=orig,
            usage_languages=usage,
            is_shared_hi_ur=shared,
            grammatical_gender=gender,
            formality=formal,
            register=reg,
            is_colloquial=(reg in ("colloquial", "slang", "familiar")),
            is_slang=(reg == "slang"),
            explicitness_level=(3 if reg == "explicit" else (2 if reg == "sensual" else 0)),
            senses=[
                {
                    "concept_label": en_eq.split("/")[0].strip(),
                    "definition": desc,
                    "cues": [form, en_eq.split("/")[0].strip()],
                    "translations": [
                        {
                            "en": en_eq,
                            "hi_deva": native if script == "Deva" else _SHARED_UR_TO_DEVA.get(form),
                            "ur_arab": native if script == "Arab" else None,
                            "hi_rom": rom if ("hi" in usage) else None,
                            "ur_rom": rom if ("ur" in usage) else None,
                            "hinglish": rom,
                            "alts": alts[:3],
                            "register": reg,
                        }
                    ],
                }
            ],
        )

    # =========================================================================
    # 3. NATURAL ENGLISH-RETAINED URBAN HINGLISH VOCABULARY (keep_english_preferred=True)
    # =========================================================================
    keep_en_terms = [
        ("meeting", "noun", "dom_work", "Scheduled professional or group gathering", "meeting", ["meeting hai", "meeting cancel ho gayi"]),
        ("deadline", "noun", "dom_work", "Time limit for completing work", "deadline", ["deadline aa rahi hai", "deadline miss ho gayi"]),
        ("office", "noun", "dom_work", "Workplace", "office", ["office ja raha hoon"]),
        ("phone", "noun", "dom_obj_electronics", "Mobile phone or call", "phone", ["phone uthao", "phone charge nahi ho raha"]),
        ("laptop", "noun", "dom_obj_electronics", "Portable computer", "laptop", ["laptop hang ho gaya"]),
        ("wifi", "noun", "dom_tech", "Wireless internet connection", "wifi", ["wifi chal nahi raha"]),
        ("password", "noun", "dom_tech", "Secret authentication key", "password", ["password bhool gaya"]),
        ("message", "noun", "dom_soc_communication", "Text message", "message", ["message kar dena"]),
        ("cancel", "verb", "dom_work", "Call off an appointment or plan", "cancel karna", ["plan cancel ho gaya"]),
        ("plan", "noun", "dom_abs_cognition", "Intention or schedule", "plan", ["kya plan hai"]),
        ("serious", "adjective", "dom_abs_cognition", "Earnest, grave, or not joking", "serious", ["serious mat ho", "are you serious?"]),
        ("sorry", "interjection", "dom_soc_communication", "Apology", "sorry / maaf karna", ["sorry yaar", "dil se sorry"]),
        ("please", "interjection", "dom_soc_communication", "Polite request marker", "please", ["please sun lo"]),
        ("movie", "noun", "dom_entertainment", "Film", "movie", ["movie dekhne chalein?"]),
        ("episode", "noun", "dom_entertainment", "Installment of a series or anime", "episode", ["agla episode kab aayega"]),
        ("ticket", "noun", "dom_obj_money_docs", "Pass for travel or show", "ticket", ["ticket book kar li"]),
        ("traffic", "noun", "dom_obj_vehicles", "Road congestion", "traffic", ["traffic mein phans gaya"]),
        ("hospital", "noun", "dom_body_medical", "Medical treatment facility", "hospital", ["hospital le jao"]),
        ("doctor", "noun", "dom_body_medical", "Physician", "doctor", ["doctor ko dikha do"]),
        ("exam", "noun", "dom_education", "Academic test", "exam", ["exam kaisa gaya"]),
        ("project", "noun", "dom_work", "Structured assignment or initiative", "project", ["project submit karna hai"]),
        ("boss", "noun", "dom_work", "Manager or supervisor", "boss", ["boss gussa ho jayenge"]),
        ("date", "noun", "dom_romance_intimacy", "Romantic outing", "date", ["date pe chalogi?"]),
        ("crush", "noun", "dom_romance_intimacy", "Romantic infatuation", "crush", ["uspe mera crush hai"]),
        ("vibe", "noun", "dom_pragmatics", "Atmosphere or emotional energy (slang)", "vibe", ["yahan ki vibe mast hai"]),
        ("bro", "noun", "dom_soc_friendship", "Casual peer vocative", "bro / bhai", ["chill kar bro"]),
        ("awkward", "adjective", "dom_abs_emotion_states", "Socially uncomfortable", "awkward", ["kaafi awkward ho gaya"]),
        ("tension", "noun", "dom_abs_emotion_states", "Stress or worry (Indian English loanword)", "tension", ["tension mat le"]),
        ("timepass", "noun", "dom_pragmatics", "Casual leisure or killing time (Indian English)", "timepass", ["bas timepass kar raha hoon"]),
        ("adjust", "verb", "dom_soc_communication", "Accommodate or compromise (Indian English)", "adjust karna", ["thoda adjust kar lo"]),
        ("senpai", "noun", "dom_entertainment", "Senior mentor/upperclassman (anime loanword — preserve as-is)", "senpai", ["senpai, ruko!"]),
    ]
    for term, pos, dom, desc, hing, alts in keep_en_terms:
        _add_word(
            store,
            preferred_form=term,
            language_id="en",
            pos=pos,
            domain_id=dom,
            historical_origin="English" if term != "senpai" else "Japanese",
            usage_languages=["en", "hi-Latn"],
            keep_english_preferred=True,
            senses=[
                {
                    "concept_label": term,
                    "definition": desc,
                    "cues": [term],
                    "translations": [
                        {
                            "en": term,
                            "hinglish": hing,
                            "alts": alts,
                            "keep_en": True,
                            "condition": "Natural urban Hinglish retains this English term rather than translating into stiff formal Hindi.",
                        }
                    ],
                }
            ],
        )

    # =========================================================================
    # 4. CROSS-LEXICAL RELATIONS (Distinct Hindi <-> Urdu <-> English Links)
    # =========================================================================
    cross_links = [
        ("rel_waqt_samay", stable_id("lex_ur", "waqt", "noun"), stable_id("lex_hi", "samay", "noun"), "register_variant", "waqt (Arabic/Urdu, universal colloquial) vs samay (Sanskrit/Hindi, formal)"),
        ("rel_ishq_pyaar", stable_id("lex_ur", "ishq", "noun"), stable_id("lex_hi", "pyaar", "noun"), "near_synonym", "ishq (intense poetic Urdu) vs pyaar (everyday shared love)"),
        ("rel_mohabbat_prem", stable_id("lex_ur", "mohabbat", "noun"), stable_id("lex_hi", "prem", "noun"), "register_variant", "mohabbat (warm Urdu/Hinglish) vs prem (formal Sanskritic Hindi)"),
        ("rel_khamosh_shaant", stable_id("lex_ur", "khamosh", "adjective"), stable_id("lex_hi", "shaant", "adjective"), "near_synonym", "khamosh (hushed/dramatic Urdu) vs shaant (calm/peaceful Hindi)"),
        ("rel_khamosh_chup", stable_id("lex_ur", "khamosh", "adjective"), stable_id("lex_hi", "chup", "adjective"), "register_variant", "khamosh (poetic/dramatic) vs chup (colloquial shared)"),
        ("rel_khauf_dar", stable_id("lex_ur", "khauf", "noun"), stable_id("lex_hi", "dar", "noun"), "near_synonym", "khauf (high-intensity dread/Urdu) vs dar (everyday fear)"),
        ("rel_bhay_dar", stable_id("lex_hi", "bhay", "noun"), stable_id("lex_hi", "dar", "noun"), "register_variant", "bhay (formal Sanskritic Hindi) vs dar (everyday)"),
        ("rel_gussa_krodh", stable_id("lex_ur", "gussa", "noun"), stable_id("lex_hi", "krodh", "noun"), "register_variant", "gussa (Arabic origin, everyday shared) vs krodh (Sanskritic wrath)"),
        ("rel_gussa_naraaz", stable_id("lex_ur", "gussa", "noun"), stable_id("lex_ur", "naraaz", "adjective"), "near_synonym", "gussa (anger) vs naraaz (mild upset/displeasure toward someone close)"),
        ("rel_dost_mitra", stable_id("lex_ur", "dost", "noun"), stable_id("lex_hi", "mitra", "noun"), "register_variant", "dost (Persian origin, universal) vs mitra (formal Sanskritic Hindi)"),
        ("rel_dushman_shatru", stable_id("lex_ur", "dushman", "noun"), stable_id("lex_hi", "shatru", "noun"), "register_variant", "dushman (universal everyday) vs shatru (formal/mythological Hindi)"),
        ("rel_zindagi_jeevan", stable_id("lex_ur", "zindagi", "noun"), stable_id("lex_hi", "jeevan", "noun"), "register_variant", "zindagi (Persian origin, universal) vs jeevan (formal Hindi)"),
        ("rel_khwab_sapna", stable_id("lex_ur", "khwab", "noun"), stable_id("lex_hi", "sapna", "noun"), "register_variant", "khwab (poetic Urdu) vs sapna (everyday Hindi)"),
        ("rel_insaaf_nyay", stable_id("lex_ur", "insaaf", "noun"), stable_id("lex_hi", "nyay", "noun"), "register_variant", "insaaf (Urdu/conversational) vs nyay (formal Hindi)"),
        ("rel_shukriya_dhanyavaad", stable_id("lex_ur", "shukriya", "interjection"), stable_id("lex_hi", "dhanyavaad", "interjection"), "register_variant", "shukriya (polite Urdu/Hinglish) vs dhanyavaad (formal Hindi)"),
        ("rel_jism_shareer", stable_id("lex_ur", "jism", "noun"), stable_id("lex_hi", "shareer", "noun"), "register_variant", "jism (sensual/poetic Urdu) vs shareer (anatomical Hindi)"),
        ("rel_bharosa_vishwas", stable_id("lex_hi", "bharosa", "noun"), stable_id("lex_hi", "vishwas", "noun"), "register_variant", "bharosa (conversational shared) vs vishwas (formal Hindi)"),
        ("rel_taaqat_shakti", stable_id("lex_ur", "taaqat", "noun"), stable_id("lex_hi", "shakti", "noun"), "near_synonym", "taaqat (physical/everyday strength) vs shakti (mystical/spiritual power)"),
    ]
    for rid, fid, tid, rtype, note in cross_links:
        store.upsert_lexical_relation(rid, fid, tid, rtype, note)

    store.commit()
