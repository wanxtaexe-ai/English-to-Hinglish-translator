"""Multi-level language and code-mix identification (character, word, phrase, sentence, dialogue)."""

from __future__ import annotations

import re
from typing import Any

from hinglish.knowledge.store import KnowledgeStore

_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[\u0600-\u06FF]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+")

# High-frequency core function/discourse markers used alongside KnowledgeStore lookups
_CORE_EN = frozenset({
    "the", "a", "an", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "not", "no", "yes", "and", "or", "but",
    "if", "then", "than", "that", "this", "these", "those", "i", "you", "he", "she",
    "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "our",
    "their", "in", "on", "at", "to", "for", "from", "with", "about", "into", "of",
    "by", "as", "what", "when", "where", "why", "how", "who", "which", "please",
    "sorry", "thanks", "okay", "ok", "really", "very", "just", "now", "here", "there",
    "right", "wrong", "good", "bad", "light", "get", "got", "make", "take", "give",
    "come", "go", "know", "think", "want", "need", "feel", "love", "hate", "stop",
    "wait", "leave", "stay", "tell", "say", "look", "see", "watch", "listen", "talk",
    "call", "check", "cancel", "meeting", "deadline", "phone", "movie", "plan", "serious",
    "friend", "brother", "sister", "mom", "dad", "boss", "sir", "madam", "guys", "bro",
    "dude", "chill", "cool", "sick", "hot", "tight", "charge", "fire", "break", "drop",
    "line", "scene", "damn", "hell", "shut", "crazy", "stupid", "idiot", "fool",
    "minute", "minutes", "awesome", "ground", "match", "ready", "office", "report",
    "reschedule", "client", "battery", "episode", "series", "season", "text", "message",
    "send", "document", "road", "near", "before", "after", "monday", "tuesday", "friday",
    "tomorrow", "yesterday", "today", "fine", "whatever", "crazy", "mess", "missed",
    "killing", "kill", "out", "away", "alone", "leave",
})

_CORE_HI_UR_SHARED = frozenset({
    "main", "mai", "mein", "me", "tu", "tum", "aap", "woh", "wo", "voh", "vo",
    "yeh", "ye", "hum", "ham", "kya", "kyun", "kyu", "kab", "kahan", "kaha", "kaun",
    "kaise", "kaisa", "kaisi", "hai", "hain", "hoon", "hun", "hu", "ho", "tha", "thi",
    "the", "hoga", "hogi", "honge", "nahi", "nahin", "nhi", "mat", "na", "haan", "haa",
    "ha", "ji", "aur", "ya", "lekin", "par", "magar", "toh", "to", "bhi", "hi", "bas",
    "ab", "abhi", "kal", "aaj", "phir", "fir", "bahut", "bohot", "bhot", "thoda", "thodi",
    "sab", "kuch", "koi", "ek", "do", "teen", "kar", "karo", "karna", "karta", "karti",
    "kiya", "karunga", "karungi", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "ja",
    "jao", "jana", "aa", "aao", "aana", "de", "do", "dena", "le", "lo", "lena", "bol",
    "bolo", "bolna", "sun", "suno", "dekh", "dekho", "baat", "kaam", "ghar", "log",
    "yaar", "bhai", "dost", "dil", "samajh", "pata", "chalo", "chal", "theek", "thik",
    "achha", "accha", "acha", "bura", "sacch", "sach", "jhoot", "jhooth", "mujhe", "muze",
    "tujhe", "tumhe", "tumhein", "aapko", "usko", "use", "unhe", "mera", "meri", "mere",
    "tera", "teri", "tere", "tumhara", "tumhari", "aapka", "aapki", "uska", "uski",
    "ko", "ka", "ki", "ke", "se", "pe", "tak", "liye", "saath", "sath", "paas", "pas",
    "arre", "are", "oye", "abe", "abey", "pagal", "bakwas", "gussa", "pyaar", "pyar",
    "dar", "darr", "chup", "ruk", "ruko", "bata", "batao", "mat", "bilkul", "zaroor",
    "shayad", "kyunki", "kyuki", "agar", "jab", "tab", "pehle", "baad", "zyada", "jyada",
    "kam", "bada", "chhota", "naya", "purana", "sahi", "galat",
    "apna", "apni", "apne", "chahiye", "baar", "chuka", "chuki", "chuke",
    "aaiye", "jaiye", "kijiye", "dijiye", "lijiye", "nibhaiye", "milte", "nikal",
    "pahunch", "rahega", "rahegi", "jayega", "jayegi", "is", "us", "in", "un",
})

_CORE_HI_SPECIFIC = frozenset({
    "samay", "krodh", "prem", "shant", "shanti", "mitra", "vishwas", "prashna",
    "uttar", "adhikar", "kartavya", "kshama", "dhanyavaad", "namaste", "swagat",
    "parivar", "bhavishya", "jeevan", "mrityu", "yudh", "shakti", "gyan", "satya",
    "asatya", "dhyan", "chinta", "bhay", "utsah", "anand", "dukh", "sukh", "sapna",
    "kripaya", "kripya", "avashya", "sambhav", "asambhav", "aadesh", "sankat",
})

_CORE_UR_SPECIFIC = frozenset({
    "waqt", "ishq", "mohabbat", "muhabbat", "khamosh", "khamoshi", "khauf", "shukriya",
    "meharbani", "maafi", "maaf", "lafz", "alfaaz", "ehsaas", "jazbaat", "junoon",
    "sukoon", "tadap", "fursat", "hasrat", "arzu", "arzoo", "tamanna", "intezaar",
    "intezar", "bewafa", "wafa", "dushman", "dushmani", "ilzaam", "insaaf", "zulm",
    "zindagi", "maut", "khwab", "khaab", "haqeeqat", "haqiqat", "khabar", "haal",
    "halat", "halaat", "masla", "mushkil", "aasaan", "naraaz", "naraz", "sharm",
    "izzat", "ghairat", "kismat", "qismat", "taqdeer", "taqdir", "waada", "wada",
    "kasam", "qasam", "duniya", "dunya", "yaqeen", "yakeen", "shak", "shakk",
    "farq", "fark", "zaroori", "zaruri", "mumkin", "namumkin", "hukm", "hukum",
    "aadaab", "adaab", "salam", "salaam", "khuda", "janab", "janaab", "huzoor",
    "badtameez", "behuda", "kamina", "kameena", "harami", "besharam",
})

# Words that legitimately exist in English AND Roman Hindi/Urdu (context-disambiguated!)
_AMBIGUOUS_TOKENS = frozenset({
    "me", "to", "do", "ho", "hi", "no", "so", "in", "is", "us", "he", "the", "are", "her",
    "main", "par", "hum", "bar", "bus", "car", "log", "man", "mat", "sun", "kal",
    "dil", "sir", "ya", "na", "ha", "chal", "kam", "jab", "tab", "pal", "ram", "dam",
})


def classify_char_scripts(text: str) -> dict[str, Any]:
    """Character-level script inventory distinguishing Latin, Devanagari, Perso-Arabic, digits, punctuation."""
    counts = {"Latn": 0, "Deva": 0, "Arab": 0, "digits": 0, "other_alpha": 0}
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            counts["Deva"] += 1
        elif (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
            counts["Arab"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["Latn"] += 1
        elif ch.isdigit():
            counts["digits"] += 1
        elif ch.isalpha():
            counts["other_alpha"] += 1
    active = [k for k in ("Latn", "Deva", "Arab") if counts[k] > 0]
    return {
        "counts": counts,
        "active_scripts": active,
        "is_roman_only": counts["Deva"] == 0 and counts["Arab"] == 0 and counts["other_alpha"] == 0,
        "has_devanagari": counts["Deva"] > 0,
        "has_perso_arabic": counts["Arab"] > 0,
    }


class MultiLevelLanguageIdentifier:
    """Identifies English, Hindi, Urdu, and shared Hindi-Urdu at character, word, phrase, sentence, and dialogue levels."""

    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store
        self._kb_cache: dict[str, set[str]] = {}
        if store is not None:
            self._warm_cache()

    def _warm_cache(self) -> None:
        assert self.store is not None
        rows = self.store.query_all(
            "SELECT preferred_form, romanization, alt_forms_json, language_id, is_shared_hi_ur FROM lexical_entries"
        )
        for r in rows:
            tag = "hi_ur_shared" if r["is_shared_hi_ur"] else r["language_id"]
            forms = [r["preferred_form"]]
            if r["romanization"]:
                forms.append(r["romanization"])
            try:
                import json
                forms.extend(json.loads(r["alt_forms_json"] or "[]"))
            except Exception:
                pass
            for form in forms:
                key = str(form).strip().lower()
                if key and " " not in key:
                    self._kb_cache.setdefault(key, set()).add(tag)

    def _classify_token(self, tok: str) -> dict[str, Any]:
        if tok.isdigit():
            return {"token": tok, "script": "num", "lang": "other", "ambiguous": False}
        if any(0x0900 <= ord(c) <= 0x097F for c in tok):
            return {"token": tok, "script": "Deva", "lang": "hi", "ambiguous": False}
        if any(0x0600 <= ord(c) <= 0x06FF for c in tok):
            return {"token": tok, "script": "Arab", "lang": "ur", "ambiguous": False}

        low = tok.lower()
        kb_tags = self._kb_cache.get(low, set())
        is_en = low in _CORE_EN or "en" in kb_tags
        is_hi = low in _CORE_HI_SPECIFIC or "hi" in kb_tags
        is_ur = low in _CORE_UR_SPECIFIC or "ur" in kb_tags
        is_shared = low in _CORE_HI_UR_SHARED or "hi_ur_shared" in kb_tags or (is_hi and is_ur)

        if low in _AMBIGUOUS_TOKENS:
            return {"token": tok, "script": "Latn", "lang": "ambiguous", "candidates": ["en", "hi_ur_shared"], "ambiguous": True}
        if is_ur and not is_hi and not is_shared and not is_en:
            return {"token": tok, "script": "Latn", "lang": "ur", "ambiguous": False}
        if is_hi and not is_ur and not is_shared and not is_en:
            return {"token": tok, "script": "Latn", "lang": "hi", "ambiguous": False}
        if is_shared and not is_en:
            return {"token": tok, "script": "Latn", "lang": "hi_ur_shared", "ambiguous": False}
        if is_en and not (is_shared or is_hi or is_ur):
            return {"token": tok, "script": "Latn", "lang": "en", "ambiguous": False}
        if is_en and (is_shared or is_hi or is_ur):
            return {"token": tok, "script": "Latn", "lang": "ambiguous", "candidates": ["en", "hi_ur_shared"], "ambiguous": True}
        # Fallback: unknown Latin token (proper noun or OOV English/Indic)
        return {"token": tok, "script": "Latn", "lang": "en_or_ne", "ambiguous": False}

    def analyze_sentence(self, text: str) -> dict[str, Any]:
        """Analyze character scripts, word-level labels, contiguous phrase spans, and sentence-level mix."""
        char_info = classify_char_scripts(text)
        raw_tokens = _TOKEN_RE.findall(text)
        token_info = [self._classify_token(t) for t in raw_tokens]

        # Resolve context-ambiguous tokens (e.g., "the", "me", "to", "main", "do", "is") from neighbors and sentence ratio
        non_ambig_indic = sum(1 for t in token_info if t["lang"] in ("hi", "ur", "hi_ur_shared"))
        non_ambig_en = sum(1 for t in token_info if t["lang"] == "en")
        for idx, t in enumerate(token_info):
            if t["lang"] != "ambiguous":
                continue
            left_lang = token_info[idx - 1]["lang"] if idx > 0 else None
            right_lang = token_info[idx + 1]["lang"] if idx + 1 < len(token_info) else None
            neighbors = {left_lang, right_lang}
            if non_ambig_indic == 0 and non_ambig_en > 0:
                t["lang"] = "en"
            elif non_ambig_en == 0 and non_ambig_indic > 0:
                t["lang"] = "hi_ur_shared"
            elif neighbors & {"hi", "ur", "hi_ur_shared"} and not (neighbors & {"en"}):
                t["lang"] = "hi_ur_shared"
            elif neighbors & {"en"} and not (neighbors & {"hi", "ur", "hi_ur_shared"}):
                t["lang"] = "en"
            else:
                t["lang"] = "hi_ur_shared" if non_ambig_indic > non_ambig_en else "en"

        # Group contiguous words into phrase-level spans
        phrase_spans: list[dict[str, Any]] = []
        for t in token_info:
            lang = t["lang"]
            if phrase_spans and phrase_spans[-1]["lang"] == lang:
                phrase_spans[-1]["tokens"].append(t["token"])
                phrase_spans[-1]["text"] += " " + t["token"]
            else:
                phrase_spans.append({"lang": lang, "tokens": [t["token"]], "text": t["token"]})

        lang_counts: dict[str, int] = {"en": 0, "hi": 0, "ur": 0, "hi_ur_shared": 0, "en_or_ne": 0, "other": 0}
        for t in token_info:
            lang_counts[t["lang"]] = lang_counts.get(t["lang"], 0) + 1

        indic_total = lang_counts["hi"] + lang_counts["ur"] + lang_counts["hi_ur_shared"]
        en_total = lang_counts["en"]
        scored_total = indic_total + en_total

        present_languages: list[str] = []
        if en_total > 0:
            present_languages.append("en")
        if lang_counts["hi"] > 0 or lang_counts["hi_ur_shared"] > 0:
            present_languages.append("hi")
        if lang_counts["ur"] > 0 or lang_counts["hi_ur_shared"] > 0:
            present_languages.append("ur")

        is_code_mixed = en_total > 0 and indic_total > 0
        if is_code_mixed:
            sentence_profile = "code_mixed"
            matrix_language = "hi_ur" if indic_total >= en_total else "en"
        elif indic_total > 0:
            if lang_counts["ur"] > lang_counts["hi"] and lang_counts["ur"] > 0:
                sentence_profile = "urdu_dominant"
                matrix_language = "ur"
            elif lang_counts["hi"] > lang_counts["ur"] and lang_counts["hi"] > 0:
                sentence_profile = "hindi_dominant"
                matrix_language = "hi"
            else:
                sentence_profile = "shared_hi_ur"
                matrix_language = "hi_ur"
        else:
            sentence_profile = "english"
            matrix_language = "en"

        cmi = 0.0
        if scored_total > 0 and is_code_mixed:
            cmi = round(100.0 * (1.0 - max(en_total, indic_total) / scored_total), 1)

        return {
            "character_scripts": char_info,
            "tokens": token_info,
            "phrase_spans": phrase_spans,
            "token_counts": lang_counts,
            "present_languages": present_languages,
            "is_code_mixed": is_code_mixed,
            "sentence_profile": sentence_profile,
            "matrix_language": matrix_language,
            "code_mixing_index": cmi,
        }

    def analyze_dialogue(self, turns: list[str]) -> dict[str, Any]:
        """Whole-dialogue code-mix analysis aggregating turn-level profiles."""
        per_turn = [self.analyze_sentence(t) for t in turns if t.strip()]
        mixed_turns = sum(1 for r in per_turn if r["is_code_mixed"])
        langs_seen: set[str] = set()
        for r in per_turn:
            langs_seen.update(r["present_languages"])
        avg_cmi = round(sum(r["code_mixing_index"] for r in per_turn) / len(per_turn), 1) if per_turn else 0.0
        return {
            "turn_count": len(per_turn),
            "code_mixed_turns": mixed_turns,
            "languages_present": sorted(langs_seen),
            "average_cmi": avg_cmi,
            "is_multilingual_dialogue": len(langs_seen) > 1 or mixed_turns > 0,
            "turns": per_turn,
        }
