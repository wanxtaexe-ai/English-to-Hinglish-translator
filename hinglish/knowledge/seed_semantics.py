"""Phase 4 seed builder: World knowledge graph, calibrated emotions, intentions, events, environments, situations, and relationships."""

from __future__ import annotations

import json

from hinglish.knowledge.seed_lexicon import PROV_LING
from hinglish.knowledge.store import KnowledgeStore


def _j(val: object) -> str:
    return json.dumps(val, ensure_ascii=False)


def seed_semantics_and_context(store: KnowledgeStore) -> None:
    """Seed Families G (world graph), H (emotions & intentions), I (events/environments/situations), and J (relationships)."""
    # ------------------------------------------------------------------
    # G. Semantic World Knowledge Graph (Entities, Objects, Body Parts, Actions, Properties)
    # ------------------------------------------------------------------
    entities = [
        ("ent_sword", "sword", "object", "dom_obj_weapons", ["sharp", "heavy", "metallic", "deadly"], ["steel", "iron"], ["draw", "swing", "block", "sheathe", "break"], ["duel", "fight", "battle"], ["tez", "bhaari", "chamakti"], ["talwar", "blade", "sword"]),
        ("ent_phone", "phone", "object", "dom_obj_electronics", ["portable", "fragile", "electronic"], ["glass", "metal", "plastic"], ["call", "text", "charge", "drop", "unlock", "ignore"], ["communication", "missed_call"], ["dead", "charged", "silent"], ["phone", "mobile"]),
        ("ent_chai", "chai / tea", "object", "dom_obj_food", ["hot", "aromatic", "comforting", "sweet_or_spiced"], ["water", "milk", "tea_leaves", "ginger"], ["brew", "sip", "pour", "offer", "spill"], ["social_gathering", "morning_routine"], ["garam", "kadak", "meethi"], ["chai", "cutting chai", "tea"]),
        ("ent_door", "door", "object", "dom_obj_household", ["solid", "hinged", "locked_or_open"], ["wood", "metal"], ["open", "close", "slam", "knock", "lock", "kick"], ["arrival", "departure", "argument"], ["band", "khula", "locked"], ["darwaza", "door"]),
        ("ent_eyes", "eyes", "body_part", "dom_body_face", ["expressive", "wet_with_tears", "wide", "narrowed"], ["biological_tissue"], ["look", "stare", "glare", "cry", "wink", "avoid_gaze"], ["confession", "confrontation", "grief"], ["nam", "laal", "chamakti", "khatarnak"], ["aankhein", "nazrein", "eyes"]),
        ("ent_hands", "hands", "body_part", "dom_body_limbs", ["warm", "cold", "trembling", "strong"], ["skin", "bone", "muscle"], ["hold", "touch", "slap", "grab", "push", "caress", "shake"], ["comfort", "fight", "intimacy"], ["thande", "kaanpte", "mazboot"], ["haath", "hands"]),
        ("ent_heart", "heart", "body_part", "dom_body_internal", ["beating", "fragile_metaphor", "heavy", "racing"], ["muscle"], ["beat", "race", "break", "ache", "melt", "trust"], ["confession", "betrayal", "fear"], ["bhaari", "toota", "khush"], ["dil", "dhadkan", "heart"]),
        ("ent_rain", "rain", "location", "dom_nat_weather", ["wet", "cool", "heavy_or_light", "rhythmic"], ["water"], ["fall", "pour", "drench", "stop"], ["storm", "romantic_walk", "traffic_jam"], ["tez", "halki", "thandi"], ["baarish", "rain", "barsaat"]),
        ("ent_promise", "promise", "abstract", "dom_abs_morality", ["binding", "fragile", "sacred"], [], ["make", "keep", "break", "remember"], ["reunion", "betrayal", "confession"], ["pakka", "jhootha", "toota"], ["waada", "promise", "qasam"]),
        ("ent_secret", "secret", "abstract", "dom_abs_cognition", ["hidden", "dangerous", "sensitive"], [], ["keep", "hide", "reveal", "leak", "discover"], ["discovery", "betrayal", "investigation"], ["chhupa", "bada", "khatarnak"], ["raaz", "secret"]),
        ("ent_car", "car", "object", "dom_obj_vehicles", ["fast", "metallic", "enclosed"], ["steel", "glass", "rubber"], ["drive", "park", "crash", "stop", "speed"], ["journey", "accident", "chase"], ["tez", "purani", "nayi"], ["gaadi", "car"]),
        ("ent_money", "money", "object", "dom_obj_money_docs", ["valuable", "scarce", "negotiable"], ["paper", "metal", "digital"], ["earn", "spend", "borrow", "owe", "steal", "save"], ["negotiation", "betrayal", "work"], ["kam", "zyada", "udhaar"], ["paise", "money", "cash"]),
        ("ent_fire_obj", "fire", "object", "dom_obj_nature", ["hot", "bright", "destructive", "warm"], ["plasma", "heat"], ["ignite", "burn", "spread", "extinguish"], ["disaster", "fight", "cooking"], ["tez", "garam", "bhadakti"], ["aag", "fire"]),
        ("ent_relic", "cursed relic", "object", "dom_obj_artifacts", ["glowing", "ancient", "dangerous", "supernatural"], ["unknown_energy", "stone"], ["seal", "awaken", "steal", "destroy"], ["supernatural_awakening", "battle"], ["shraapit", "khatarnak", "purana"], ["relic", "shraapit cheez", "artifact"]),
    ]
    for e in entities:
        cid = f"con_world_{e[0]}"
        store.upsert_concept(
            concept_id=cid,
            label=e[1],
            domain_id=e[3],
            concept_type=e[2],
            description=f"World-knowledge concept for {e[1]} ({e[2]})",
        )
        store.execute(
            """
            INSERT OR REPLACE INTO world_entities
            (entity_id, name, entity_type, domain_id, concept_id, properties_json, materials_json, afforded_actions_json, possible_events_json, descriptors_json, hinglish_terms_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (e[0], e[1], e[2], e[3], cid, _j(e[4]), _j(e[5]), _j(e[6]), _j(e[7]), _j(e[8]), _j(e[9]), PROV_LING),
        )

    world_rels = [
        ("wrel_sword_steel", "ent_sword", "made_of", "steel", None, "Weapons are forged from steel/iron"),
        ("wrel_sword_fight", "ent_sword", "used_in", "combat / duel", None, "Triggers action/dramatic register"),
        ("wrel_eyes_heart", "ent_eyes", "expresses", "emotion / honesty", "ent_heart", "Eyes reveal hidden grief, fear, or affection"),
        ("wrel_hands_touch", "ent_hands", "performs", "comforting or aggressive physical contact", None, "Context decides warmth vs violence"),
        ("wrel_promise_betray", "ent_promise", "affected_by", "betrayal when broken", "ent_heart", "Breaking a promise triggers heartbreak or anger"),
        ("wrel_secret_reveal", "ent_secret", "causes", "shock, distrust, or confrontation when exposed", None, "Key dramatic plot catalyst"),
        ("wrel_rain_mood", "ent_rain", "associated_with", "nostalgia, romance, or traffic frustration", None, "Environment shapes tone"),
        ("wrel_chai_social", "ent_chai", "associated_with", "informal bonding and hospitality", None, "Strong Indian conversational anchor"),
        ("wrel_phone_door", "ent_phone", "enables", "remote dialogue, missed calls, misunderstandings", None, "Modern everyday dialogue anchor"),
        ("wrel_relic_super", "ent_relic", "causes", "supernatural transformation or curse", None, "Fantasy/anime domain anchor"),
    ]
    for wr in world_rels:
        store.execute(
            "INSERT OR REPLACE INTO world_relations(wrel_id, subject_entity_id, predicate, object_value, object_entity_id, notes) VALUES (?,?,?,?,?,?)",
            wr,
        )

    # ------------------------------------------------------------------
    # H1. 20 Calibrated Emotions (Independent 0-5 Intensity Scales!)
    # ------------------------------------------------------------------
    emotions = [
        ("emo_anger", "anger", "hostile",
         {"0": "No noticeable anger", "1": "Slight irritation", "2": "Annoyance / displeasure (naraaz)", "3": "Clear anger (gussa)", "4": "Strong anger / fury", "5": "Extreme rage / loss of composure"},
         ["gussa", "dimag kharab", "had hoti hai", "chup kar", "bhadakna"],
         ["angry", "furious", "pissed", "mad", "rage", "shut up", "enough", "how dare"],
         ["slight_irritation", "annoyance", "clear_anger", "fury", "rage"]),
        ("emo_happiness", "happiness", "positive",
         {"0": "Neutral", "1": "Mildly pleased", "2": "Content / glad", "3": "Clearly happy", "4": "Delighted / overjoyed", "5": "Ecstatic"},
         ["khush", "mast", "maza aa gaya", "dil khush ho gaya"],
         ["happy", "glad", "awesome", "yay", "delighted", "thrilled", "wonderful", "hilarious", "laughing", "smiling"],
         ["pleased", "glad", "happy", "overjoyed"]),
        ("emo_sadness", "sadness", "distress",
         {"0": "Neutral", "1": "Mildly down", "2": "Upset / gloomy", "3": "Clearly sad", "4": "Deep sorrow / heartbreak", "5": "Devastated grief"},
         ["udaas", "dukh", "dil toot gaya", "rona aa raha"],
         ["sad", "heartbroken", "crying", "miserable", "grief", "devastated", "miss you", "missed you"],
         ["down", "upset", "sad", "heartbroken", "grief"]),
        ("emo_fear", "fear", "threat_response",
         {"0": "Calm", "1": "Uneasy", "2": "Nervous / worried", "3": "Scared", "4": "Terrified / panicking", "5": "Paralyzing dread (khauf)"},
         ["dar", "ghabrahat", "khauf", "jaan nikal gayi"],
         ["scared", "afraid", "terrified", "panic", "horror", "please don't", "help me", "danger", "run"],
         ["uneasy", "nervous", "scared", "terrified", "dread"]),
        ("emo_affection", "affection", "relational",
         {"0": "Neutral", "1": "Warm / friendly", "2": "Fond / caring", "3": "Deep affection", "4": "Tender devotion", "5": "Overwhelming love"},
         ["pyaar", "apnapan", "dhyan rakhna", "meri jaan"],
         ["care about you", "love you", "sweet", "dear", "fond", "adore", "warm", "missed you", "miss you"],
         ["warm", "fond", "affectionate", "devoted"]),
        ("emo_attraction", "attraction", "romantic",
         {"0": "None", "1": "Noticing charm", "2": "Flirtatious interest", "3": "Strong crush / pull", "4": "Magnetic infatuation", "5": "Consuming captivation"},
         ["crush", "hot", "khoobsurat", "nazar nahi hat rahi"],
         ["attractive", "gorgeous", "cute", "hot", "handsome", "stunning", "can't stop looking"],
         ["interest", "flirting", "crush", "captivation"]),
        ("emo_desire", "desire", "romantic",
         {"0": "None", "1": "Mild wish", "2": "Clear wanting", "3": "Strong longing (chahat)", "4": "Intense physical/emotional craving", "5": "Unrestrained passion"},
         ["chahat", "tadap", "chahta hoon", "paas aao"],
         ["want you", "need you", "crave", "desire", "touch me", "kiss me"],
         ["wish", "longing", "craving", "passion"]),
        ("emo_frustration", "frustration", "stress",
         {"0": "Calm", "1": "Mildly bothered", "2": "Exasperated", "3": "Fed up (tang)", "4": "At breaking point", "5": "Total meltdown"},
         ["tang aa gaya", "pak gaya", "kya musibat hai", "had hai yaar"],
         ["frustrated", "fed up", "sick of", "ugh", "why won't", "impossible", "again?!", "annoyed", "sigh"],
         ["bothered", "exasperated", "fed_up", "breaking_point"]),
        ("emo_excitement", "excitement", "high_arousal",
         {"0": "Calm", "1": "Interested", "2": "Eager", "3": "Hyped / pumped", "4": "Thrilled", "5": "Explosive euphoria"},
         ["excited", "full josh", "maza aayega", "wait nahi ho raha"],
         ["excited", "can't wait", "pumped", "hyped", "let's go", "finally!"],
         ["interested", "eager", "hyped", "thrilled"]),
        ("emo_disgust", "disgust", "aversion",
         {"0": "Neutral", "1": "Distaste", "2": "Grossed out", "3": "Strong repulsion", "4": "Loathing", "5": "Utter revulsion"},
         ["chhee", "ghin", "behuda", "ghatiya"],
         ["disgusting", "gross", "revolting", "sickening", "pathetic", "vile"],
         ["distaste", "repulsion", "loathing"]),
        ("emo_confidence", "confidence", "assertive",
         {"0": "Unsure", "1": "Quietly steady", "2": "Assured", "3": "Confident", "4": "Bold / commanding", "5": "Unshakeable dominance"},
         ["tension mat le", "ho jayega", "dekh lunga", "bharosa rakh"],
         ["trust me", "i got this", "watch me", "easy", "no doubt", "of course"],
         ["steady", "assured", "bold", "commanding"]),
        ("emo_sarcasm", "sarcasm", "ironic",
         {"0": "Literal", "1": "Dry wit", "2": "Playful irony", "3": "Pointed sarcasm", "4": "Biting mockery", "5": "Venomous derision"},
         ["wah bhai wah", "kya baat hai", "bada aaya", "haan bilkul"],
         ["oh great", "yeah right", "genius", "brilliant job", "sure", "wow unbelievable", "sarcastic", "passive aggressive"],
         ["dry_wit", "irony", "pointed_sarcasm", "biting_mockery"]),
        ("emo_suspicion", "suspicion", "vigilance",
         {"0": "Trusting", "1": "Curious doubt", "2": "Skeptical", "3": "Suspicious (shak)", "4": "Accusatory distrust", "5": "Paranoid conviction"},
         ["shak", "daal mein kuch kaala hai", "sach bata", "chhupa rahe ho"],
         ["suspicious", "hiding something", "don't buy it", "really?", "who was that", "lying"],
         ["skeptical", "suspicious", "accusatory"]),
        ("emo_anxiety", "anxiety", "stress",
         {"0": "Relaxed", "1": "Slightly tense", "2": "Worried", "3": "Anxious / restless", "4": "Spiraling panic", "5": "Overwhelmed dread"},
         ["tension", "bechaini", "kya hoga", "dar lag raha hai"],
         ["worried", "anxious", "nervous", "what if", "freaking out", "stressing"],
         ["tense", "worried", "anxious", "panicking"]),
        ("emo_jealousy", "jealousy", "relational",
         {"0": "None", "1": "Tiny twinge", "2": "Envious / possessive", "3": "Clearly jealous (jalan)", "4": "Bitter possessiveness", "5": "Consuming jealousy"},
         ["jalan", "jal raha hai", "uske saath kyun"],
         ["jealous", "envious", "why were you with", "who is he", "who is she"],
         ["twinge", "envious", "jealous", "possessive"]),
        ("emo_emotional_pain", "emotional_pain", "distress",
         {"0": "None", "1": "Sting", "2": "Hurt feelings", "3": "Deep ache", "4": "Shattering betrayal pain", "5": "Unbearable anguish"},
         ["dil dukha", "chot lagi", "toot gaya", "dard"],
         ["hurt", "betrayed", "stabbed in the back", "broke my heart", "hurts so much"],
         ["sting", "hurt", "deep_ache", "anguish"]),
        ("emo_humiliation", "humiliation", "social_distress",
         {"0": "None", "1": "Mild embarrassment", "2": "Awkward shame", "3": "Public embarrassment (beizzati)", "4": "Severe humiliation", "5": "Crushing disgrace"},
         ["beizzati", "sharm", "muh dikhane layak nahi"],
         ["embarrassed", "humiliated", "ashamed", "laughing at me", "mortified"],
         ["awkward", "embarrassed", "humiliated"]),
        ("emo_desperation", "desperation", "urgency",
         {"0": "Calm", "1": "Hopeful plea", "2": "Urgent appeal", "3": "Desperate need", "4": "Pleading / begging", "5": "Last-resort panic"},
         ["please yaar", "meri aakhiri umeed", "kuch bhi karunga", "bacha lo"],
         ["please i beg you", "desperate", "last chance", "don't leave me", "save me"],
         ["plea", "urgent", "desperate", "begging"]),
        ("emo_tenderness", "tenderness", "warmth",
         {"0": "Neutral", "1": "Gentle", "2": "Soft / soothing", "3": "Deeply tender", "4": "Intimately protective", "5": "Profound emotional softness"},
         ["narmi", "koi baat nahi", "main hoon na", "dheere se"],
         ["it's okay", "i'm here", "gentle", "don't cry", "safe with me", "softly"],
         ["gentle", "soothing", "tender"]),
        ("emo_passion", "passion", "high_arousal",
         {"0": "Neutral", "1": "Engaged", "2": "Enthusiastic", "3": "Fiercely passionate", "4": "Burning intensity (junoon)", "5": "All-consuming fire"},
         ["junoon", "jazba", "poore dil se", "ishq"],
         ["passionate", "with everything i have", "obsessed", "burning", "alive"],
         ["engaged", "fierce", "consuming"]),
        ("emo_contempt", "contempt", "hostile",
         {"0": "Neutral", "1": "Dismissive", "2": "Condescending", "3": "Scornful", "4": "Bitter contempt", "5": "Utter disdain"},
         ["ghatiya", "aukaat", "shakal dekhi hai", "kisi kaam ka nahi"],
         ["pathetic", "worthless", "disgrace", "beneath me", "trash", "loser"],
         ["dismissive", "condescending", "scornful", "disdain"]),
    ]
    for em in emotions:
        store.execute(
            """
            INSERT OR REPLACE INTO emotions
            (emotion_id, name, family, scale_json, hinglish_cues_json, english_cues_json, escalation_path_json, source_id)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (em[0], em[1], em[2], _j(em[3]), _j(em[4]), _j(em[5]), _j(em[6]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # H2. Multi-Family Speech Intentions (Simultaneous Intentions Supported!)
    # ------------------------------------------------------------------
    intentions = [
        # Informational
        ("int_inform", "inform", "informational", "Share factual information or news", ["just letting you know", "fyi", "actually", "here is"], ["state clearly in SOV"], ["reassure", "warn"]),
        ("int_explain", "explain", "informational", "Clarify cause or reasoning", ["because", "the reason", "that's why", "let me explain"], ["use kyunki / dekho"], ["persuade", "defend"]),
        ("int_clarify", "clarify", "informational", "Resolve ambiguity or misunderstanding", ["i meant", "to be clear", "what i'm saying"], ["use mera matlab hai"], ["apologize", "correct"]),
        ("int_correct", "correct", "informational", "Point out an error gently or sharply", ["actually no", "that's wrong", "not like that"], ["use nahi, aisa nahi hai"], ["tease", "inform"]),
        ("int_reveal", "reveal", "informational", "Disclose a secret or hidden truth", ["the truth is", "i have to tell you", "actually i"], ["use sach toh yeh hai"], ["confess", "shock"]),
        # Interactive
        ("int_greet", "greet", "interactive", "Open an interaction", ["hi", "hello", "hey", "good morning", "what's up"], ["hey / namaste / aur bhai kya haal"], ["tease", "flirt"]),
        ("int_thank", "thank", "interactive", "Express gratitude", ["thanks", "thank you", "appreciate it"], ["thanks yaar / shukriya / bahut shukriya"], ["express_affection"]),
        ("int_apologize", "apologize", "interactive", "Express regret or ask forgiveness", ["sorry", "my bad", "forgive me", "i messed up"], ["sorry yaar / maaf kar do / meri galti thi"], ["reassure", "beg"]),
        ("int_invite", "invite", "interactive", "Invite someone to join", ["want to come", "let's go", "join us", "shall we"], ["chalo / chaloge kya"], ["flirt", "encourage"]),
        ("int_reject", "reject", "interactive", "Decline an offer, advance, or request", ["no thanks", "not interested", "leave me alone", "i can't"], ["nahi yaar / rehne do / mera mann nahi"], ["apologize", "warn"]),
        # Persuasive
        ("int_convince", "convince", "persuasive", "Persuade someone to change their mind", ["trust me", "think about it", "come on", "listen to me"], ["ek baar soch toh lo / maan jao na"], ["reassure", "pressure"]),
        ("int_encourage", "encourage", "persuasive", "Boost morale and courage", ["you can do it", "don't give up", "keep going"], ["kar loge tum / haar mat maano"], ["comfort", "express_affection"]),
        ("int_request", "request", "persuasive", "Ask someone to perform an action", ["can you", "could you", "please", "would you"], ["kya tum ... kar sakte ho / please ... kar do"], ["thank", "beg"]),
        ("int_beg", "beg", "persuasive", "Plead desperately", ["i beg you", "please don't", "have mercy", "for god's sake"], ["please yaar / haath jodta hoon / bhagwan ke liye"], ["express_fear", "apologize"]),
        ("int_advise", "advise", "persuasive", "Offer guidance or recommendation", ["you should", "better if", "i suggest", "take my advice"], ["tumhe ... chahiye / meri maano toh"], ["warn", "comfort"]),
        ("int_pressure", "pressure", "persuasive", "Push someone urgently to act or comply", ["hurry up", "do it now", "answer me", "don't waste time"], ["jaldi karo / abhi jawab do"], ["threaten", "convince"]),
        # Emotional
        ("int_express_affection", "express_affection", "emotional", "Show love, care, or warmth", ["love you", "miss you", "care about you", "mean so much"], ["tumse pyaar hai / bahut yaad aati hai"], ["flirt", "comfort", "tease"]),
        ("int_comfort", "comfort", "emotional", "Soothe pain, grief, or distress", ["it's okay", "i'm here", "don't cry", "everything will be fine"], ["koi baat nahi / main hoon na / sab theek ho jayega"], ["reassure", "express_affection"]),
        ("int_reassure", "reassure", "emotional", "Remove worry or doubt", ["don't worry", "no problem", "relax", "i promise"], ["tension mat lo / fikr mat karo / pakka"], ["comfort", "inform"]),
        ("int_express_anger", "express_anger", "emotional", "Vent anger or outrage", ["how dare", "i'm furious", "sick of this", "shut up", "enough"], ["dimag kharab kar diya / had hoti hai / bas karo"], ["accuse", "insult", "threaten", "joke"]),
        ("int_express_sadness", "express_sadness", "emotional", "Voice sorrow, loss, or heartbreak", ["i'm heartbroken", "it hurts", "i miss", "why did you leave"], ["bahut dukh ho raha hai / dil toot gaya"], ["joke", "beg"]),
        ("int_admire", "show_admiration", "emotional", "Praise beauty, skill, or character", ["amazing", "incredible", "unbelievable", "proud of you", "brilliant"], ["kamaal kar diya / zabardast / proud feel ho raha hai"], ["flirt", "thank"]),
        # Conflict-oriented
        ("int_accuse", "accuse", "conflict", "Blame someone for wrongdoing", ["you lied", "it's your fault", "you betrayed", "you did this"], ["tumne jhoot bola / sab tumhari galti hai"], ["express_anger", "challenge"]),
        ("int_challenge", "challenge", "conflict", "Dare or confront someone", ["try me", "say that again", "bring it on", "is that all"], ["himmat hai toh karke dikha / bol ke toh dekh"], ["provoke", "threaten"]),
        ("int_threaten", "threaten", "conflict", "Promise harm or severe consequences", ["you'll regret", "i'll destroy", "watch your back", "don't test me"], ["pachtayega tu / anjaam bura hoga / mujhe mat aazma"], ["warn", "express_anger"]),
        ("int_insult", "insult", "conflict", "Attack someone's worth, intelligence, or dignity", ["idiot", "pathetic", "loser", "useless", "shut up fool"], ["bewakoof / ghatiya / kisi kaam ka nahi"], ["mock", "express_anger", "provoke"]),
        ("int_provoke", "provoke", "conflict", "Deliberately bait an emotional reaction", ["scared?", "what are you gonna do", "cry about it"], ["dar gaya kya? / kya kar lega tu?"], ["mock", "challenge"]),
        ("int_defend", "defend", "conflict", "Protect oneself or another from blame or threat", ["i didn't do it", "back off", "leave her alone", "it wasn't me"], ["maine kuch nahi kiya / door hat / usse door reh"], ["explain", "warn"]),
        ("int_warn", "warn", "conflict", "Alert someone to danger or crossing a line", ["be careful", "don't cross the line", "last warning", "watch out"], ["sambhal ke / aakhiri warning hai / had mein reh"], ["threaten", "advise"]),
        ("int_mock", "mock", "conflict", "Ridicule or belittle sarcastically", ["oh genius", "look at you", "yeah right", "pathetic"], ["wah bade aaye / kya smart bana phir raha hai"], ["insult", "tease", "provoke"]),
        # Playful
        ("int_joke", "joke", "playful", "Make light humor or banter", ["just kidding", "haha", "bro seriously", "no way"], ["mazaak kar raha hoon / arre yaar"], ["tease", "express_anger", "express_sadness"]),
        ("int_tease", "tease", "playful", "Playfully poke fun at someone close", ["look at you blushing", "scaredy cat", "oh really mr"], ["dekh kaise sharma raha hai / bade aaye hero"], ["flirt", "joke", "mock"]),
        ("int_flirt", "flirt", "playful", "Playfully signal romantic or sensual attraction", ["miss me?", "looking good", "come closer", "only for you"], ["itna kyun dekh rahe ho? / sirf tumhare liye"], ["tease", "express_affection"]),
        ("int_banter", "banter", "playful", "Friendly rapid back-and-forth among peers", ["shut up man", "you're crazy", "unbelievable bro"], ["chup kar yaar / tu pagal hai sach mein"], ["joke", "playfully_insult"]),
        ("int_playfully_insult", "playfully_insult", "playful", "Non-hostile friendly roasting among close friends", ["you idiot haha", "dumbass bro", "you're hopeless"], ["saale pagal / gadha hai tu poora"], ["banter", "joke", "express_affection"]),
        # Cognitive
        ("int_question", "question", "cognitive", "Seek information or explanation", ["what", "why", "how", "when", "where", "who"], ["kya / kyun / kaise / kab / kahan"], ["doubt", "accuse"]),
        ("int_doubt", "doubt", "cognitive", "Express skepticism or disbelief", ["are you sure", "i doubt it", "no way", "really?"], ["pakka? / mujhe nahi lagta / sach mein?"], ["question", "mock"]),
        ("int_realize", "realize", "cognitive", "Have a sudden realization", ["wait a second", "oh i see", "now i get it"], ["ek minute... ab samajh aaya!"], ["inform"]),
        ("int_wonder", "wonder", "cognitive", "Speculate aloud", ["i wonder", "what if", "could it be"], ["soch raha hoon / kahin aisa toh nahi"], ["question", "doubt"]),
    ]
    for it in intentions:
        store.execute(
            """
            INSERT OR REPLACE INTO intentions
            (intention_id, name, family, description, english_cues_json, hinglish_strategies_json, compatible_co_intentions_json, source_id)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (it[0], it[1], it[2], it[3], _j(it[4]), _j(it[5]), _j(it[6]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # I1. Independent Event Ontology (What Happens)
    # ------------------------------------------------------------------
    events = [
        ("evt_argument", "argument", "conflict", "Heated verbal disagreement between participants", ["speaker", "opponent"], ["home", "office", "street"], "Unresolved disagreement or perceived slight", ["accuse", "shout", "interrupt", "defend"], ["broken_trust", "walkout", "reconciliation"], ["anger", "frustration", "hurt"]),
        ("evt_confession", "confession", "relational", "Revealing romantic feelings or a hidden truth", ["confessor", "listener"], ["bedroom", "rooftop", "rainy_street", "cafe"], "Built-up emotion or secret", ["hesitate", "admit", "look_in_eyes"], ["acceptance", "rejection", "closeness"], ["vulnerability", "affection", "anxiety"]),
        ("evt_betrayal", "betrayal", "conflict", "Breaking loyalty, trust, or a promise", ["betrayer", "victim"], ["office", "battlefield", "home"], "Existing trust or alliance", ["deceive", "expose", "abandon"], ["vengeance", "heartbreak", "estrangement"], ["emotional_pain", "anger", "disbelief"]),
        ("evt_fight", "fight", "conflict", "Physical confrontation, duel, or battle", ["combatants"], ["battlefield", "street", "arena"], "Hostility or survival threat", ["attack", "dodge", "strike", "shield"], ["injury", "victory", "defeat"], ["fear", "rage", "determination"]),
        ("evt_reunion", "reunion", "relational", "Meeting again after long separation", ["separated_people"], ["station", "home", "street"], "Prior separation", ["recognize", "embrace", "tear_up"], ["renewed_bond", "awkwardness"], ["happiness", "tenderness", "disbelief"]),
        ("evt_celebration", "celebration", "social", "Festival, party, birthday, or victory celebration", ["friends", "family"], ["home", "restaurant", "campus"], "Happy milestone", ["toast", "laugh", "tease", "feast"], ["bonding", "joy"], ["happiness", "excitement"]),
        ("evt_accident", "accident", "crisis", "Sudden unintended injury or crash", ["victim", "witness"], ["street", "hospital", "home"], "Sudden hazard", ["cry_out", "call_help", "rush"], ["hospitalization", "shock"], ["fear", "anxiety", "desperation"]),
        ("evt_discovery", "discovery", "cognitive", "Uncovering a crucial clue, secret, or revelation", ["investigator", "witness"], ["laboratory", "office", "ruins"], "Hidden evidence", ["inspect", "realize", "exclaim"], ["plot_twist", "confrontation"], ["excitement", "suspicion", "shock"]),
        ("evt_separation", "separation", "relational", "Goodbye, breakup, or painful departure", ["departing_pair"], ["station", "airport", "home"], "Diverging paths or conflict", ["say_goodbye", "plead", "turn_away"], ["longing", "grief"], ["sadness", "emotional_pain", "tenderness"]),
        ("evt_supernatural", "supernatural_awakening", "fiction", "Activation of magic, curse, or sci-fi anomaly", ["hero", "antagonist"], ["fantasy_realm", "spacecraft", "battlefield"], "Hidden power or artifact", ["channel_power", "warn", "brace"], ["transformation", "battle"], ["fear", "excitement", "awe"]),
    ]
    for ev in events:
        store.execute(
            """
            INSERT OR REPLACE INTO events
            (event_id, name, category, description, participants_json, typical_locations_json, starting_conditions, actions_json, consequences_json, typical_reactions_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (ev[0], ev[1], ev[2], ev[3], _j(ev[4]), _j(ev[5]), ev[6], _j(ev[7]), _j(ev[8]), _j(ev[9]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # I2. Independent Environments (Physical vs Social vs Psychological)
    # ------------------------------------------------------------------
    environments = [
        # Physical
        ("env_phys_home", "home", "physical", "Domestic residence or family living space", "informal", ["home", "house", "kitchen", "living room", "ghar"]),
        ("env_phys_bedroom", "bedroom", "physical", "Private bedroom space (rest, late-night talk, or intimacy)", "intimate", ["bedroom", "bed", "pillow", "late night", "kamra"]),
        ("env_phys_office", "office", "physical", "Workplace or corporate environment", "formal", ["office", "meeting", "boss", "client", "deadline", "desk"]),
        ("env_phys_school", "school_or_campus", "physical", "School, college, or classroom", "casual", ["school", "college", "class", "exam", "professor", "campus"]),
        ("env_phys_hospital", "hospital", "physical", "Medical clinic or hospital ward", "neutral", ["hospital", "doctor", "nurse", "icu", "medicine", "surgery"]),
        ("env_phys_restaurant", "restaurant_or_cafe", "physical", "Dining or coffee hangout space", "conversational", ["restaurant", "cafe", "coffee", "table", "menu", "dinner"]),
        ("env_phys_street", "street_or_market", "physical", "Public road, traffic, or bazaar", "colloquial", ["street", "road", "traffic", "market", "station"]),
        ("env_phys_battlefield", "battlefield", "physical", "Combat zone or arena", "dramatic", ["battlefield", "war", "sword", "enemy", "frontline", "blood"]),
        ("env_phys_fantasy", "fantasy_or_scifi_world", "physical", "Fictional realm, spacecraft, or supernatural site", "dramatic", ["spacecraft", "planet", "kingdom", "portal", "curse", "spell"]),
        # Social
        ("env_soc_friendly", "friendly", "social", "Warm peer-to-peer camaraderie", "casual", ["friends", "bro", "yaar", "hangout", "party"]),
        ("env_soc_hostile", "hostile", "social", "Open enmity or antagonism", "aggressive", ["enemy", "rival", "traitor", "attack", "fight"]),
        ("env_soc_formal", "formal_professional", "social", "Structured professional or public decorum", "formal", ["sir", "madam", "boardroom", "court", "interview"]),
        ("env_soc_family", "family_oriented", "social", "Household kinship with generational norms", "polite_informal", ["mom", "dad", "mummy", "papa", "didi", "bhaiya"]),
        ("env_soc_romantic", "romantic_intimate", "social", "Private romantic or emotionally close setting", "romantic", ["date", "alone together", "kiss", "confess", "partner"]),
        ("env_soc_hierarchical", "hierarchical", "social", "Clear authority gap (boss/employee, teacher/student, commander/soldier)", "polite", ["boss", "sir", "ma'am", "captain", "sensei", "senpai"]),
        # Psychological
        ("env_psy_relaxed", "relaxed", "psychological", "Easygoing, low-stakes mental space", "casual", ["chill", "relax", "weekend", "laughing"]),
        ("env_psy_tense", "tense", "psychological", "High-stakes anxiety or brittle silence", "dramatic", ["tense", "quiet", "careful", "don't move", "staring"]),
        ("env_psy_awkward", "awkward", "psychological", "Socially uncomfortable or embarrassed mood", "informal", ["awkward", "blushing", "uh", "well..."]),
        ("env_psy_comforting", "comforting", "psychological", "Safe, warm, emotionally supportive mood", "warm", ["safe", "it's okay", "i'm here", "cry"]),
        ("env_psy_chaotic", "chaotic", "psychological", "Urgent, noisy, fast-unfolding crisis", "urgent", ["hurry", "run", "chaos", "fire", "now!"]),
        ("env_psy_suspenseful", "suspenseful", "psychological", "Uncertain anticipation before a reveal or threat", "dramatic", ["who's there", "wait", "listen", "something's wrong"]),
    ]
    for env in environments:
        store.execute(
            "INSERT OR REPLACE INTO environments(env_id, name, env_type, description, register_bias, cues_json, source_id) VALUES (?,?,?,?,?,?,?)",
            (env[0], env[1], env[2], env[3], env[4], _j(env[5]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # I3. Independent Interpersonal Situations (Distinct from Location & Event!)
    # ------------------------------------------------------------------
    situations = [
        ("sit_friends_joking", "friends_joking", "Close friends teasing, roasting, or bantering playfully", ["evt_celebration"], ["env_soc_friendly", "env_psy_relaxed"], ["joke", "tease", "banter", "playfully_insult"], ["happiness", "sarcasm"], "Allow casual slang & friendly 'tu/yaar/bhai'; never translate playful banter into hostile abuse.", ["haha", "bro", "kidding", "just joking", "roast"]),
        ("sit_confessing_feelings", "confessing_feelings", "Someone vulnerably admitting romantic feelings", ["evt_confession"], ["env_soc_romantic", "env_psy_tense"], ["express_affection", "reveal"], ["affection", "anxiety", "tenderness"], "Warm, sincere, slightly hesitant Hinglish/Urdu phrasing; avoid coarse slang.", ["love you", "feelings for you", "since the day", "confess"]),
        ("sit_confronting_enemy", "confronting_enemy", "Face-to-face standoff against a rival or enemy", ["evt_fight", "evt_betrayal"], ["env_phys_battlefield", "env_soc_hostile", "env_psy_tense"], ["challenge", "threaten", "accuse"], ["anger", "confidence", "contempt"], "Sharp, punchy, dramatic Hinglish; preserve confrontational force without softening.", ["how dare you", "you'll pay", "end this", "betrayed", "enemy"]),
        ("sit_calming_angry", "calming_angry_person", "Trying to de-escalate someone who is furious or panicking", ["evt_argument"], ["env_psy_tense", "env_psy_comforting"], ["comfort", "reassure", "convince"], ["tenderness", "anxiety"], "Soothing, steady phrasing ('shant ho jao', 'meri baat suno', 'gussa mat karo').", ["calm down", "breathe", "listen to me", "please stop", "it's okay"]),
        ("sit_sarcasm_hiding_hurt", "sarcasm_hiding_hurt", "Using dry humor or sarcasm to mask emotional pain", ["evt_argument", "evt_betrayal"], ["env_psy_tense", "env_psy_awkward"], ["mock", "joke", "express_sadness"], ["sarcasm", "emotional_pain"], "Keep dry ironic edge without turning into cheerful comedy or overt crying.", ["yeah right", "great, just great", "of course you did", "typical"]),
        ("sit_asking_help", "asking_for_help", "Requesting urgent or polite assistance", ["evt_accident"], ["env_soc_formal", "env_soc_friendly"], ["request", "beg"], ["anxiety", "desperation"], "Match urgency and relationship pronoun (tu/tum/aap).", ["help me", "can you help", "need your help", "please"]),
        ("sit_hiding_secret", "hiding_something", "Evading questions or concealing a secret under suspicion", ["evt_discovery"], ["env_psy_suspenseful", "env_psy_awkward"], ["defend", "inform"], ["anxiety", "fear"], "Short, evasive, slightly defensive phrasing.", ["nothing", "why do you ask", "it's complicated", "forget it"]),
        ("sit_intimate_moment", "intimate_moment", "Consensual private romantic or sensual closeness", ["evt_confession"], ["env_phys_bedroom", "env_soc_romantic"], ["flirt", "express_affection"], ["desire", "attraction", "tenderness", "passion"], "Preserve exact explicitness tier (romantic vs sensual vs explicit) — never sanitize or over-explicit.", ["come closer", "kiss", "touch", "stay tonight", "want you"]),
        ("sit_office_pressure", "speaking_under_pressure", "High-stakes professional or deadline conversation", ["evt_argument"], ["env_phys_office", "env_soc_formal", "env_psy_tense"], ["inform", "pressure", "defend"], ["anxiety", "frustration"], "Retain natural corporate English terms (deadline, client, report) with polite/firm Hindi matrix.", ["deadline", "client", "report", "boss", "asap", "presentation"]),
        ("sit_humiliation", "being_humiliated", "Someone mocking or publicly shaming another person", ["evt_argument"], ["env_soc_hostile", "env_psy_awkward"], ["insult", "mock", "defend"], ["humiliation", "anger", "contempt"], "Preserve sharpness of insult and sting of humiliation honestly.", ["laughing at", "pathetic", "embarrassing", "in front of everyone"]),
    ]
    for sit in situations:
        store.execute(
            """
            INSERT OR REPLACE INTO situations
            (situation_id, name, description, compatible_events_json, compatible_envs_json, typical_intentions_json, typical_emotions_json, register_guidance, cues_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (sit[0], sit[1], sit[2], _j(sit[3]), _j(sit[4]), _j(sit[5]), _j(sit[6]), sit[7], _j(sit[8]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # J. Relationship & Character Voice Rules
    # ------------------------------------------------------------------
    rel_rules = [
        ("rel_close_friends", "close_friends", "high", "peer", "tu", ["yaar", "bhai", "bro", "abe"], "casual", "high", 3, "Playful banter and non-hostile cussing common; 'tu/tum' natural."),
        ("rel_friends", "friends", "medium", "peer", "tum", ["yaar", "dost", "bhai"], "conversational", "balanced", 1, "Warm casual Hinglish with 'tum' or friendly 'tu'."),
        ("rel_romantic_partners", "romantic_partners", "intimate", "peer", "tum", ["jaan", "baby", "yaar", "sun"], "romantic", "low", 1, "Warm 'tum' (or intimate 'tu'); preserve tenderness, teasing, or passion."),
        ("rel_family_elder", "younger_to_elder_family", "high", "younger_to_elder", "aap", ["mummy", "papa", "didi", "bhaiya", "ji"], "polite", "low", 0, "Respectful 'aap' + plural verb agreement; zero profanity."),
        ("rel_family_younger", "elder_to_younger_family", "high", "elder_to_younger", "tum", ["beta", "bachhe"], "informal", "low", 0, "Affectionate 'tum/tu' with gentle authority."),
        ("rel_colleagues", "colleagues", "medium", "peer", "tum", ["yaar", "bro"], "conversational", "low", 0, "Natural urban office Hinglish keeping work terms in English."),
        ("rel_subordinate_boss", "subordinate_to_authority", "low", "subordinate_to_authority", "aap", ["sir", "ma'am", "boss"], "formal", "none", 0, "Respectful 'aap' + honorific imperatives ('kijiye', 'bataiye')."),
        ("rel_teacher_student", "student_to_teacher", "low", "younger_to_elder", "aap", ["sir", "ma'am", "sensei"], "polite", "none", 0, "Respectful 'aap'; avoid slang."),
        ("rel_strangers", "strangers", "low", "peer", "aap", ["excuse me", "bhai sahab", "ji"], "polite", "none", 0, "Default polite 'aap' until familiarity is established."),
        ("rel_rivals", "rivals", "medium", "peer", "tum", [], "dramatic", "balanced", 2, "Competitive, sharp edge; 'tum' or challenging 'tu'."),
        ("rel_enemies", "enemies", "low", "hostile", "tu", [], "aggressive", "high", 4, "Disrespectful/confrontational 'tu'; preserve threat and aggression."),
    ]
    for rr in rel_rules:
        store.execute(
            """
            INSERT OR REPLACE INTO relationship_rules
            (rel_rule_id, relation_type, familiarity, hierarchy, default_pronoun, address_terms_json, register_bias, slang_tolerance, profanity_tolerance, notes, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (rr[0], rr[1], rr[2], rr[3], rr[4], _j(rr[5]), rr[6], rr[7], rr[8], rr[9], PROV_LING),
        )

    store.commit()
