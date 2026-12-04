"""Phase 3 seed builder: Morphology, verb constructions, grammar rules, phonology, and Romanization variants."""

from __future__ import annotations

import json

from hinglish.knowledge.seed_lexicon import PROV_LING
from hinglish.knowledge.store import KnowledgeStore


def _j(val: object) -> str:
    return json.dumps(val, ensure_ascii=False)


def seed_linguistics(store: KnowledgeStore) -> None:
    """Seed Families C (morphology, verbs, grammar) and D (phonology, Romanization variants)."""
    # ------------------------------------------------------------------
    # C1. Morphology Rules
    # ------------------------------------------------------------------
    morph_rules = [
        ("morph_adj_a_inflect", "hi", "gender", "Variable -a Adjective Agreement",
         "Adjectives ending in -a inflect for masculine singular (-a), feminine singular/plural (-i), masculine plural (-e), and masculine oblique (-e).",
         {"ending": "-a"}, ["achha ladka", "achhi ladki", "achhe dost", "bade ghar mein"], ["zyada", "zinda", "badhiya (invariant)"]),
        ("morph_noun_oblique", "hi", "oblique", "Postposition-Triggered Oblique Case",
         "Nouns and pronouns shift to oblique form immediately before a postposition (mein, ko, se, pe, ke liye).",
         {"trigger": "following postposition"}, ["ladka -> ladke ne", "kamra -> kamre mein", "main -> mujhko/mujhe", "woh -> usne/usse"], ["invariant masculine consonant stems (ghar mein)"]),
        ("morph_noun_plural", "hi", "number", "Hindi-Urdu Plural Formation",
         "Masculine -a nouns pluralize to -e; feminine -i nouns pluralize to -iyan; feminine consonant nouns pluralize to -ein.",
         {"pos": "noun"}, ["ladka -> ladke", "ladki -> ladkiyan", "baat -> baatein", "aankh -> aankhein"], ["loanwords often keep English -s in Hinglish: meetings, deadlines"]),
        ("morph_verb_causative", "hi", "causative", "Direct (-ana) and Indirect (-wana) Causative Derivation",
         "Root verbs derive direct causatives ('make X happen') via -ana and indirect causatives ('have someone else do X') via -wana.",
         {"pos": "verb"}, ["karna -> karana -> karwana", "samajhna -> samjhana -> samajhwana", "dekhna -> dikhana -> dikhwana"], ["stem vowel shortening: sona -> sulana, khana -> khilana"]),
        ("morph_light_verb_loan", "hi", "loanword", "Productive English Loanword + Light Verb Construction",
         "English verbs/nouns integrate smoothly into Hindi-Urdu syntax using light verbs karna (transitive), hona (intransitive), dena (directed), lena (self-benefactive).",
         {"matrix": "hi_ur"}, ["cancel karna", "check kar lena", "start ho gaya", "ignore mat kar", "message kar dena"], ["avoid unnatural verb calques like 'think karna' or 'wonder karna'"]),
        ("morph_compound_vector", "hi", "compound", "Compound Verb (Main Stem + Vector Verb)",
         "A bare verb stem paired with a vector verb (dena, lena, jana, padna, baithna, uthna) encodes completion, suddenness, or directionality.",
         {"pos": "verb"}, ["bol diya (said outright)", "samajh gaya (grasped)", "ro pada (burst into tears)", "soch baitha (ended up assuming)"], ["compound verbs are usually avoided under negation: 'bol diya' -> 'nahi bola'"]),
        ("morph_echo_redup", "hi", "reduplication", "Echo Reduplication (w- / sh-)",
         "Colloquial Hindi-Urdu generalizes a noun/activity by adding an echo word starting with w- (or sh- if base starts with w/v).",
         {"register": "colloquial"}, ["chai-wai", "khana-wana", "kaam-waam", "party-warty", "waqt-shaqt"], ["avoid in formal prose"]),
        ("morph_distributive_redup", "hi", "reduplication", "Distributive & Continuous Reduplication",
         "Repeating an adverb, adjective, or participle expresses gradual progression, distribution, or intensity.",
         {"pos": "adverb/participle"}, ["dheere-dheere (gradually)", "chalte-chalte (while walking)", "ek-ek karke (one by one)", "garam-garam (piping hot)"], []),
        ("morph_ur_persian_prefix", "ur", "derivation", "Urdu/Persian Negation & Quality Affixes (be-, na-, -daar, -i)",
         "Productive Persian/Urdu affixes used across Urdu and expressive Hinglish.",
         {"origin": "Persian/Urdu"}, ["be-wafa (unfaithful)", "be-sharam (shameless)", "na-mumkin (impossible)", "samajh-daar (sensible)", "khamosh-i (silence)"], []),
        ("morph_hi_deriv_suffix", "hi", "derivation", "Hindi Abstract Noun Suffixes (-pan, -ta, -hat)",
         "Productive Hindi suffixes forming abstract states and qualities.",
         {"origin": "Indo-Aryan"}, ["pagal-pan (madness)", "bach-pan (childhood)", "ghabra-hat (nervousness)", "muskura-hat (smile)"], []),
        ("morph_en_plural_hinglish", "en", "loanword", "English Plural Retention vs Oblique Borrowing",
         "In Hinglish, English nouns often retain English -s plural ('meetings', 'friends') or take Hindi plural oblique ('friends ne', 'movies mein').",
         {"script": "hi-Latn"}, ["sab friends aa gaye", "kal do meetings hain", "dono phones band hain"], []),
    ]
    for r in morph_rules:
        store.execute(
            """
            INSERT OR REPLACE INTO morphology_rules
            (morph_id, language_id, category, pattern_name, rule_description, conditions_json, examples_json, exceptions_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (r[0], r[1], r[2], r[3], r[4], _j(r[5]), _j(r[6]), _j(r[7]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # C2. Verb Foundation & Polysemous Verb Constructions
    # ------------------------------------------------------------------
    verbs = [
        ("verb_hi_karna", "hi", "kar", "karna", "करना", "light_verb", "transitive", True,
         {"habitual": "karta/karti/karte", "progressive": "kar raha/rahi/rahe", "perfective": "kiya/ki/kiye", "future": "karunga/karungi/karega/karegi", "imperative": {"tu": "kar", "tum": "karo", "aap": "kijiye"}, "causative": "karana/karwana"},
         [{"frame": "<EN_verb/noun> + karna", "examples": ["check karna", "cancel karna", "help karna", "ignore karna"]}],
         ["Maine kaam kar diya.", "Aap tension mat kijiye.", "Main abhi check kar rahi hoon."],
         "Primary transitive light verb of Hinglish; triggers ergative 'ne' in perfective."),
        ("verb_hi_hona", "hi", "ho", "hona", "होना", "auxiliary", "intransitive", False,
         {"present_copula": "hoon/hai/ho/hain", "past_copula": "tha/thi/the", "perfective": "hua/hui/huye", "future": "hoga/hogi/honge", "imperative": {"tu": "ho", "tum": "ho", "aap": "hoiye"}},
         [{"frame": "<state/EN_adj> + hona", "examples": ["late hona", "ready hona", "serious hona", "cancel hona"]}],
         ["Woh ready ho gaya.", "Aaj meeting cancel ho gayi.", "Kya hua?"],
         "Primary copula and intransitive state-change light verb."),
        ("verb_hi_dena", "hi", "de", "dena", "देना", "compound", "ditransitive", True,
         {"perfective": "diya/di/diye", "imperative": {"tu": "de", "tum": "do", "aap": "dijiye"}, "future": "dunga/dungi/dega/degi"},
         [{"frame": "<stem> + dena", "examples": ["bata dena", "bhej dena", "chhod dena", "kar dena"]}],
         ["Mujhe bata dena.", "Usne jawab de diya."],
         "Both main verb 'give' and outward-directed completion vector verb."),
        ("verb_hi_lena", "hi", "le", "lena", "लेना", "compound", "transitive", True,
         {"perfective": "liya/li/liye", "imperative": {"tu": "le", "tum": "lo", "aap": "lijiye"}, "future": "lunga/lungi/lega/legi"},
         [{"frame": "<stem> + lena", "examples": ["soch lena", "samajh lena", "dekh lena", "check kar lena"]}],
         ["Thoda soch lo.", "Maine ticket le li."],
         "Both main verb 'take' and self-directed vector verb."),
        ("verb_hi_jana", "hi", "ja", "jana", "जाना", "compound", "intransitive", False,
         {"perfective": "gaya/gayi/gaye", "imperative": {"tu": "ja", "tum": "jao", "aap": "jaiye"}, "future": "jaunga/jaungi/jayega/jayegi"},
         [{"frame": "<stem> + jana", "examples": ["samajh jana", "bhool jana", "ruk jana", "so jana"]}],
         ["Main ghar ja raha hoon.", "Woh sab bhool gayi."],
         "Main verb 'go' and change-of-state/passive auxiliary."),
        ("verb_hi_aana", "hi", "aa", "aana", "आना", "intransitive", "intransitive", False,
         {"perfective": "aaya/aayi/aaye", "imperative": {"tu": "aa", "tum": "aao", "aap": "aaiye"}, "future": "aaunga/aaungi/aayega/aayegi"},
         [{"frame": "<dative> + <noun> + aana", "examples": ["samajh aana", "yaad aana", "gussa aana", "maza aana"]}],
         ["Mujhe bahut gussa aa raha hai.", "Tumhari yaad aa rahi hai."],
         "Key experiencer construction verb (dative subject + emotion/cognition + aana)."),
        ("verb_hi_lagna", "hi", "lag", "lagna", "लगना", "intransitive", "intransitive", False,
         {"perfective": "laga/lagi/lage", "habitual": "lagta/lagti/lagte"},
         [{"frame": "<dative> + <sensation/opinion> + lagna", "examples": ["bhook lagna", "dar lagna", "bura lagna", "achha lagna", "time lagna"]}],
         ["Mujhe lagta hai woh sach bol raha hai.", "Bura mat manna / bura laga kya?"],
         "Essential experiencer verb for feelings, opinions, impressions, and duration."),
        ("verb_hi_padna", "hi", "pad", "padna", "पड़ना", "modal", "intransitive", False,
         {"habitual": "padta/padti/padte", "perfective": "pada/padi/pade", "future": "padega/padegi"},
         [{"frame": "<dative> + <infinitive> + padna", "examples": ["jana padega (will have to go)", "karna padta hai (have to do)"]}],
         ["Mujhe abhi nikalna padega.", "Use maafi maangni padi."],
         "External obligation modal ('have to') and sudden onset vector verb ('has pada')."),
        ("verb_hi_sakna", "hi", "sak", "sakna", "सकना", "modal", "intransitive", False,
         {"habitual": "sakta/sakti/sakte"},
         [{"frame": "<verb_stem> + sakta/sakti/sakte + hoon/hai/ho", "examples": ["kar sakta hoon", "aa sakti ho", "samajh sakte hain"]}],
         ["Kya aap meri help kar sakte hain?", "Main yeh nahi kar sakti."],
         "Ability/permission modal ('can / could'); attaches directly to bare verb stem."),
        ("verb_hi_chahiye", "hi", "chahiye", "chahiye", "चाहिए", "modal", "intransitive", False,
         {"present": "chahiye", "past": "chahiye tha/thi/the"},
         [{"frame": "<dative> + <noun/infinitive> + chahiye", "examples": ["mujhe chai chahiye", "tumhe aaram karna chahiye"]}],
         ["Tumhe doctor ko dikhana chahiye.", "Mujhe thoda time chahiye."],
         "Need/should modal; takes dative subject (mujhe/tumhe/aapko)."),
        ("verb_en_get", "en", "get", "to get", None, "polysemous_en", "ditransitive", False,
         {"forms": "get/gets/got/gotten/getting"},
         [
             {"sense": "receive", "frame": "get <obj> -> <dative> <obj> milna", "example": "Did you get my message? -> Mera message mila kya?"},
             {"sense": "understand", "frame": "get <idea> -> samajh aana", "example": "I don't get it -> Mujhe samajh nahi aa raha"},
             {"sense": "become", "frame": "get <adj> -> <adj> ho jana", "example": "Don't get angry -> Gussa mat ho"},
             {"sense": "arrive", "frame": "get <place> -> <place> pahunchna", "example": "When will you get home? -> Ghar kab pahunchoge?"},
             {"sense": "fetch_buy", "frame": "get <item> -> <item> le aana / lena", "example": "Get me some water -> Thoda paani le aao"},
             {"sense": "causative", "frame": "get <obj> <V-ed> -> <obj> <V>-wana", "example": "Get the phone fixed -> Phone theek karwa lo"},
         ],
         ["Never translate 'get' with a single word; select construction by sense!"],
         "Multi-construction polysemous English verb."),
        ("verb_en_make", "en", "make", "to make", None, "polysemous_en", "transitive", False,
         {"forms": "make/makes/made/making"},
         [
             {"sense": "create_cook", "frame": "make <obj> -> banana", "example": "Make some tea -> Chai bana do"},
             {"sense": "force_cause", "frame": "make <person> <V> -> <causative> / majboor karna", "example": "Don't make me laugh -> Mujhe hasao mat"},
             {"sense": "decision_plan", "frame": "make a plan/decision -> plan banana / decide karna", "example": "Let's make a plan -> Chalo plan banate hain"},
         ],
         [], "Multi-construction English verb 'make'."),
        ("verb_en_take", "en", "take", "to take", None, "polysemous_en", "transitive", False,
         {"forms": "take/takes/took/taken/taking"},
         [
             {"sense": "grab_receive", "frame": "take <obj> -> lena", "example": "Take this -> Yeh le lo"},
             {"sense": "duration", "frame": "it takes <time> -> <time> lagta hai", "example": "It will take 10 minutes -> 10 minute lagenge"},
             {"sense": "care_rest", "frame": "take care / take a break -> dhyan rakhna / break lena", "example": "Take care -> Apna dhyan rakhna"},
         ],
         [], "Multi-construction English verb 'take'."),
    ]
    for v in verbs:
        store.execute(
            """
            INSERT OR REPLACE INTO verb_constructions
            (verb_id, language_id, root_form, infinitive, native_script, verb_type, transitivity, ergative_ne, forms_json, constructions_json, examples_json, notes, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (v[0], v[1], v[2], v[3], v[4], v[5], v[6], 1 if v[7] else 0, _j(v[8]), _j(v[9]), _j(v[10]), v[11], PROV_LING),
        )

    # ------------------------------------------------------------------
    # C3. Structured Grammar Rules (with Conditions, Constraints, Examples & Counterexamples)
    # ------------------------------------------------------------------
    grammar_rules = [
        ("gram_sov_word_order", "hi-Latn", "word_order", "Hindi-Matrix SOV Word Order in Hinglish",
         "Maintain Subject-Object-Verb (SOV) order in Hindi-matrix Hinglish clauses even when nouns or host verbs remain English.",
         ["matrix_language == 'hi_ur'"], ["verb_final_clause"],
         ["Main kal office ja raha hoon.", "Usne meeting cancel kar di."],
         ["BAD: Main ja raha hoon office kal. (English SVO calque)"]),
        ("gram_ergative_ne", "hi_ur", "gender_agreement", "Ergative 'ne' Object-Agreement Rule",
         "In perfective transitive clauses with 'ne', the verb agrees in gender and number with the unmarked direct OBJECT, not the subject (or defaults to masc. sg. if object has 'ko').",
         ["aspect == 'perfective'", "transitivity == 'transitive'"], ["subject_takes_ne", "verb_agrees_with_object"],
         ["Rohan ne coffee pi. (fem. 'coffee')", "Meera ne phone kharida. (masc. 'phone')", "Usne mujhe dekha. (masc. sg. default because 'mujhe' is marked)"],
         ["BAD: Meera ne phone kharidi. (wrongly agreeing with female subject instead of masc. object 'phone')"]),
        ("gram_speaker_gender_1p", "hi-Latn", "gender_agreement", "First-Person Speaker Gender Agreement",
         "When speaker grammatical gender is known (male/female), habitual, progressive, and future first-person verbs MUST agree with speaker gender; when unknown, prefer unmarked/neutral phrasing or flag uncertainty without inventing gender.",
         ["person == '1sg'"], ["match_speaker_gender_or_neutral"],
         ["Male: Main abhi aa raha hoon.", "Female: Main abhi aa rahi hoon.", "Unknown: Bas pahunchne hi wala/abhi bas 5 minute mein."],
         ["BAD (female speaker): Main kal kar dunga."]),
        ("gram_honorific_tu_tum_aap", "hi_ur", "honorifics", "Three-Tier Honorific Alignment (tu / tum / aap)",
         "Pronouns, possessives, and verb agreement must stay strictly aligned within a clause: tu (hai/tera/kar), tum (ho/tumhara/karo), aap (hain/aapka/kijiye).",
         ["person == '2sg'"], ["pronoun_verb_honorific_lock"],
         ["Tu kahan ja raha hai?", "Tum kahan ja rahe ho?", "Aap kahan ja rahe hain?"],
         ["BAD: Aap kya kar raha hai? (clashing 'aap' with singular 'tu' verb)"]),
        ("gram_negation_choice", "hi_ur", "negation", "Negation Selection: nahi vs mat vs na",
         "Use 'nahi' for declarative/question negation, 'mat' for direct imperatives, and 'na' for subjunctives, conditionals, polite requests, or tag questions.",
         ["negated == True"], ["imperative->mat", "declarative->nahi", "conditional_or_tag->na"],
         ["Main nahi aa raha.", "Tension mat lo.", "Agar woh na aaye toh?", "Theek hai na?"],
         ["BAD: Tension nahi lo. (unnatural imperative negation)"]),
        ("gram_questions_wh_insitu", "hi_ur", "questions", "In-Situ Wh-Questions and Yes/No 'kya'",
         "Wh-words (kya, kyun, kab, kahan, kaun, kaise) typically sit immediately before the verb rather than sentence-initially; yes/no questions place 'kya' at the start or end casually.",
         ["modality == 'question'"], ["wh_preverbal_preferred"],
         ["Tum kab aa rahe ho?", "Yeh tumne kaise kiya?", "Chai piyoge kya?"],
         ["Awkward calque: Kab tum aa rahe ho?"]),
        ("gram_conditionals", "hi_ur", "conditionals", "Agar ... toh Conditional Clauses",
         "Conditional sentences pair optional 'agar' in the condition clause with 'toh' introducing the consequence clause.",
         ["clause_type == 'conditional'"], ["agar_optional_toh_preferred"],
         ["Agar time mila toh milte hain.", "Nahi aaye toh mujhe call kar dena."],
         ["BAD: Agar time mila, milte hain. (missing natural 'toh' link)"]),
        ("gram_postpositions_not_prepositions", "hi-Latn", "postpositions", "Postpositions Follow English Noun Phrases",
         "Hindi postpositions (mein, pe, se, ko, ke liye, ke saath) follow English noun phrases in Hinglish.",
         ["code_switched_np == True"], ["postposition_after_np"],
         ["office mein", "weekend pe", "project ke liye", "boss ke saath"],
         ["BAD: mein office, pe weekend"]),
        ("gram_ellipsis_prodrop", "hi-Latn", "ellipsis", "Conversational Pro-Drop & Subject Ellipsis",
         "In natural spoken Hinglish dialogue, obvious subjects ('main', 'tum') are frequently dropped when recoverable from turn context or verb ending.",
         ["register in ('conversational','casual')"], ["allow_recoverable_prodrop"],
         ["A: Kahan ho? B: Bas ghar pahunch gaya.", "A: Dinner kar liya? B: Haan, kar liya."],
         ["Overly stiff: A: Tum kahan ho? B: Main bas ghar pahunch gaya hoon."]),
        ("gram_emphasis_particles", "hi_ur", "emphasis", "Nuanced Emphasis Particles (hi, bhi, toh)",
         "Use 'hi' for exclusivity/immediacy ('abhi hi'), 'bhi' for inclusion/concession ('main bhi'), and 'toh' for contrast/insistence ('sun toh lo').",
         ["pragmatic_focus == True"], ["particle_immediately_follows_focused_constituent"],
         ["Abhi hi karna padega.", "Sun toh lo meri baat!", "Woh bhi aa rahi hai."],
         ["BAD: Hi abhi karna padega."]),
        ("gram_keep_english_natural", "hi-Latn", "exception", "Natural English Retention & Non-Forced Mixing",
         "Do NOT force Hindi translation of short universal English reactions or domain terms when English is more natural in real Indian dialogue; conversely, do NOT force English words into a naturally pure Roman Hindi line.",
         ["any"], ["no_forced_50_50_mixing"],
         ["Okay, fair enough.", "Kal milte hain.", "Deadline miss ho gayi yaar."],
         ["BAD forced translation: Theek hai, uchit paryaapt. / BAD forced mixing: Kal meet karte hain."]),
    ]
    for g in grammar_rules:
        store.execute(
            """
            INSERT OR REPLACE INTO grammar_rules
            (gram_id, language_scope, category, title, rule_spec, conditions_json, constraints_json, examples_json, counterexamples_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (g[0], g[1], g[2], g[3], g[4], _j(g[5]), _j(g[6]), _j(g[7]), _j(g[8]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # D1. Phonology Units (Hindi, Urdu, English)
    # ------------------------------------------------------------------
    phon_units = [
        ("phon_hi_a_short", "hi", "vowel", "a", ["अ"], "/ə/", "a", ["u"], "Short central schwa; often deleted word-finally in Hindi-Urdu.", ["kam (less)", "ghar (home)"]),
        ("phon_hi_aa_long", "hi", "long_vowel", "aa", ["आ", "ा"], "/ɑː/", "aa", ["a"], "Long open vowel contrasting with short 'a' (kam vs kaam).", ["kaam (work)", "baat (talk)", "pyaar (love)"]),
        ("phon_hi_i_short", "hi", "vowel", "i", ["इ", "ि"], "/ɪ/", "i", [], "Short high front vowel (din = day).", ["din (day)", "dil (heart)"]),
        ("phon_hi_ee_long", "hi", "long_vowel", "ee", ["ई", "ी"], "/iː/", "ee", ["i", "ii"], "Long high front vowel contrasting with short 'i' (din vs deen).", ["theek (fine)", "paani (water)", "neend (sleep)"]),
        ("phon_hi_u_short", "hi", "vowel", "u", ["उ", "ु"], "/ʊ/", "u", [], "Short high back vowel.", ["sun (listen)", "kuch (something)"]),
        ("phon_hi_oo_long", "hi", "long_vowel", "oo", ["ऊ", "ू"], "/uː/", "oo", ["u", "uu"], "Long high back vowel.", ["hoon (am)", "sukoon (peace)", "zaroor (definitely)"]),
        ("phon_hi_ai_diph", "hi", "diphthong", "ai", ["ऐ", "ै"], "/ɛː/", "ai", ["ae", "e"], "Open-mid front vowel/diphthong in 'hai', 'kaise', 'main'.", ["hai", "kaise", "paise"]),
        ("phon_hi_au_diph", "hi", "diphthong", "au", ["औ", "ौ"], "/ɔː/", "au", ["o", "ou"], "Open-mid back vowel/diphthong in 'aur', 'kaun', 'khauf'.", ["aur", "kaun", "mausam"]),
        ("phon_hi_k_kh", "hi", "aspirated", "k / kh", ["क", "ख"], "/k/ vs /kʰ/", "k / kh", [], "Unaspirated vs aspirated velar contrast (kal = tomorrow vs khal = villain/skin).", ["kal vs khana", "kam vs khatam"]),
        ("phon_hi_g_gh", "hi", "aspirated", "g / gh", ["ग", "घ"], "/ɡ/ vs /ɡʱ/", "g / gh", [], "Voiced unaspirated vs breathy-voiced velar contrast.", ["gali (lane) vs ghar (home)"]),
        ("phon_hi_ch_chh", "hi", "aspirated", "ch / chh", ["च", "छ"], "/tʃ/ vs /tʃʰ/", "ch / chh", ["cch"], "Unaspirated vs aspirated palatal affricate contrast.", ["chal (walk) vs chhod (leave)", "achha"]),
        ("phon_hi_t_th_dent", "hi", "dental", "t / th (dental)", ["त", "थ"], "/t̪/ vs /t̪ʰ/", "t / th", [], "Dental stops (tongue against upper teeth); Romanized identically to retroflex in casual Hinglish.", ["tum", "tha", "saath"]),
        ("phon_hi_t_th_retro", "hi", "retroflex", "ṭ / ṭh (retroflex)", ["ट", "ठ"], "/ʈ/ vs /ʈʰ/", "t / th", ["tt"], "Retroflex stops (tongue curled back); crucial for pronunciation even when Romanized as t/th.", ["theek", "thanda", "chhota"]),
        ("phon_hi_d_dh_dent", "hi", "dental", "d / dh (dental)", ["द", "ध"], "/d̪/ vs /d̪ʱ/", "d / dh", [], "Dental voiced stops.", ["dil", "dost", "dhoka"]),
        ("phon_hi_d_dh_retro", "hi", "retroflex", "ḍ / ḍh (retroflex)", ["ड", "ढ", "ड़"], "/ɖ/ /ɽ/", "d / dh / r", ["r"], "Retroflex stops and flap (ड़ -> r/d, e.g. 'bada/bara', 'ladka').", ["dar", "bada", "dhadkan"]),
        ("phon_hi_p_ph", "hi", "aspirated", "p / ph", ["प", "फ"], "/p/ vs /pʰ/", "p / ph", ["f"], "Bilabial stop vs aspirated bilabial (frequently merges with /f/ in urban Hinglish: 'phir/fir').", ["paani", "phir / fir"]),
        ("phon_hi_b_bh", "hi", "aspirated", "b / bh", ["ब", "भ"], "/b/ vs /bʱ/", "b / bh", [], "Voiced vs breathy-voiced bilabial stop contrast.", ["baat vs bhai", "bura vs bharosa"]),
        ("phon_hi_nasal", "hi", "nasalization", "n (nasalization)", ["ँ", "ं"], "/◌̃/", "n", ["m"], "Vowel nasalization (chandrabindu/anusvara) marks plural verbs ('hain') and pronouns ('main', 'hoon').", ["hain (are) vs hai (is)", "main", "aankh"]),
        ("phon_ur_q", "ur", "perso_arabic", "q", ["ق", "क़"], "/q/", "q", ["k"], "Uvular stop in Urdu/Arabic loans; often written 'k' in casual Hinglish ('waqt/wakt', 'qismat/kismat').", ["waqt", "yaqeen", "qismat", "qasam"]),
        ("phon_ur_kh_uvular", "ur", "perso_arabic", "kh (uvular)", ["خ", "ख़"], "/x/", "kh", [], "Voiceless uvular fricative in Urdu ('khamosh', 'khauf', 'khwab', 'khoon').", ["khamosh", "khauf", "khoon"]),
        ("phon_ur_gh_uvular", "ur", "perso_arabic", "gh (uvular)", ["غ", "ग़"], "/ɣ/", "gh", ["g"], "Voiced uvular fricative in Urdu ('gussa/ghussa', 'ghairat', 'galat/ghalat').", ["gussa", "galat", "gham"]),
        ("phon_ur_z", "ur", "perso_arabic", "z", ["ز", "ذ", "ض", "ظ", "ज़"], "/z/", "z", ["j"], "Voiced alveolar fricative; casual Hindi speakers sometimes alternate z/j ('zyada/jyada', 'zaroor/jaroor').", ["zindagi", "zaroori", "naraaz", "izzat"]),
        ("phon_ur_f", "ur", "perso_arabic", "f", ["ف", "फ़"], "/f/", "f", ["ph"], "Labiodental fricative in Urdu & English loans ('farq', 'maaf', 'phone').", ["farq", "maaf", "fursat"]),
        ("phon_en_th_adapt", "en", "english_adaptation", "th -> th/d", [], "/θ/ /ð/", "th", [], "English dental fricatives typically realized as dental aspirated /t̪ʰ/ or voiced dental /d̪/ in Indian English.", ["think", "that", "brother"]),
        ("phon_en_v_w", "en", "english_adaptation", "v / w merger", [], "/ʋ/", "v / w", [], "English /v/ and /w/ often converge to labiodental approximant /ʋ/ in Indian English & Hinglish spelling ('vakt/wakt', 'voh/woh').", ["waqt/vakt", "woh/voh", "vibe"]),
        ("phon_en_rhotic", "en", "english_adaptation", "rhoticity", [], "/r/ /ɾ/", "r", [], "Indian English retains tapped/rhotic 'r' in English words embedded in Hinglish.", ["car", "sir", "partner", "serious"]),
    ]
    for p in phon_units:
        store.execute(
            """
            INSERT OR REPLACE INTO phonology_units
            (phon_id, language_id, category, symbol, native_chars_json, ipa, preferred_roman, variant_romans_json, articulatory_notes, examples_json, source_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (p[0], p[1], p[2], p[3], _j(p[4]), p[5], p[6], _j(p[7]), p[8], _j(p[9]), PROV_LING),
        )

    # ------------------------------------------------------------------
    # D2. Romanization Canonical Forms & Conversational Variants
    # ------------------------------------------------------------------
    rom_variants = [
        ("rom_nahi", "nahi", ["nhi", "nahin", "nahii", "nai"], "नहीं", "نہیں", "hi_ur", "Standard conversational negation"),
        ("rom_hoon", "hoon", ["hun", "hu", "huu"], "हूँ", "ہوں", "hi_ur", "1st-person singular copula"),
        ("rom_bahut", "bahut", ["bohot", "bhot", "bahot", "boht"], "बहुत", "بہت", "hi_ur", "Very / much; 'bohot' reflects colloquial pronunciation"),
        ("rom_achha", "achha", ["accha", "acha", "achaa"], "अच्छा", "اچھا", "hi_ur", "Good / okay / really?"),
        ("rom_theek", "theek", ["thik", "thek"], "ठीक", "ٹھیک", "hi_ur", "Fine / okay (retroflex th + long ee)"),
        ("rom_mujhe", "mujhe", ["muze", "mjhe"], "मुझे", "مجھے", "hi_ur", "To me (dative 1sg)"),
        ("rom_kyunki", "kyunki", ["kyuki", "kyoki", "qki"], "क्योंकि", "کیونکہ", "hi_ur", "Because"),
        ("rom_kyun", "kyun", ["kyu", "kyo"], "क्यों", "کیوں", "hi_ur", "Why"),
        ("rom_kahan", "kahan", ["kaha", "kahaan"], "कहाँ", "کہاں", "hi_ur", "Where"),
        ("rom_woh", "woh", ["wo", "voh", "vo"], "वह / वो", "وہ", "hi_ur", "He / she / that"),
        ("rom_yeh", "yeh", ["ye"], "यह / ये", "یہ", "hi_ur", "This / he / she (proximal)"),
        ("rom_haan", "haan", ["haa", "ha", "haaa"], "हाँ", "ہاں", "hi_ur", "Yes"),
        ("rom_phir", "phir", ["fir", "fr"], "फिर", "پھر", "hi_ur", "Then / again"),
        ("rom_zyada", "zyada", ["jyada", "zada", "zyda"], "ज़्यादा", "زیادہ", "ur_hi", "More / too much (z/j variation)"),
        ("rom_zaroori", "zaroori", ["zaruri", "jaruri", "jaroori"], "ज़रूरी", "ضروری", "ur_hi", "Necessary / important"),
        ("rom_waqt", "waqt", ["wakt", "vakt"], "वक़्त", "وقت", "ur_hi", "Time (q/k and w/v variation)"),
        ("rom_yaqeen", "yaqeen", ["yakeen", "yakin"], "यक़ीन", "یقین", "ur_hi", "Belief / certainty"),
        ("rom_pyaar", "pyaar", ["pyar"], "प्यार", "پیار", "hi_ur", "Love"),
        ("rom_mohabbat", "mohabbat", ["muhabbat"], "मोहब्बत", "محبت", "ur_hi", "Deep love"),
        ("rom_naraaz", "naraaz", ["naraz"], "नाराज़", "ناراض", "ur_hi", "Upset / displeased"),
        ("rom_intezaar", "intezaar", ["intezar", "intazaar"], "इंतज़ार", "انتظار", "ur_hi", "Waiting"),
        ("rom_yaar", "yaar", ["yar", "yr", "yaarr"], "यार", "یار", "hi_ur", "Pal / buddy / filler"),
        ("rom_saath", "saath", ["sath"], "साथ", "ساتھ", "hi_ur", "Together / with"),
        ("rom_jhoot", "jhoot", ["jhooth", "jhuth"], "झूठ", "جھوٹ", "hi_ur", "Lie"),
        ("rom_duniya", "duniya", ["dunya"], "दुनिया", "دنیا", "ur_hi", "World"),
        ("rom_aankh", "aankh", ["ankh"], "आँख", "آنکھ", "hi_ur", "Eye"),
        ("rom_khamosh", "khamosh", ["khamoosh"], "ख़ामोश", "خاموش", "ur_hi", "Silent"),
        ("rom_arre", "arre", ["are", "arey"], "अरे", "ارے", "hi_ur", "Hey / oh exclamation"),
    ]
    for rv in rom_variants:
        store.execute(
            """
            INSERT OR REPLACE INTO romanization_variants
            (rom_id, canonical_roman, variants_json, hindi_deva, urdu_arab, language_scope, pronunciation_notes, source_id)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (rv[0], rv[1], _j(rv[2]), rv[3], rv[4], rv[5], rv[6], PROV_LING),
        )

    store.commit()
