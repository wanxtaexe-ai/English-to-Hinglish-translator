"""Hindi, Urdu, and English phonology reference and variant-aware Romanization engine."""

from __future__ import annotations

import re
from typing import Any

from hinglish.knowledge.lang_id import classify_char_scripts
from hinglish.knowledge.store import KnowledgeStore

# Canonical conversational Roman Hinglish normalization table (accepts valid spelling variants)
DEFAULT_VARIANT_MAP: dict[str, str] = {
    "nhi": "nahi",
    "nahin": "nahi",
    "nahii": "nahi",
    "nai": "nahi",
    "h": "hai",
    "h.": "hai.",
    "hainn": "hain",
    "hun": "hoon",
    "hu": "hoon",
    "huu": "hoon",
    "bohot": "bahut",
    "bhot": "bahut",
    "bahot": "bahut",
    "boht": "bahut",
    "accha": "achha",
    "acha": "achha",
    "achaa": "achha",
    "thik": "theek",
    "thek": "theek",
    "muze": "mujhe",
    "mjhe": "mujhe",
    "kyuki": "kyunki",
    "kyoki": "kyunki",
    "qki": "kyunki",
    "kyu": "kyun",
    "kyaa": "kya",
    "kyaaa": "kya",
    "kaha": "kahan",
    "kahaan": "kahan",
    "tumhein": "tumhe",
    "tmhe": "tumhe",
    "tmhara": "tumhara",
    "tmhari": "tumhari",
    "yr": "yaar",
    "yaarr": "yaar",
    "yar": "yaar",
    "bhi": "bhi",
    "bhii": "bhi",
    "fir": "phir",
    "fr": "phir",
    "wo": "woh",
    "voh": "woh",
    "vo": "woh",
    "ye": "yeh",
    "mai": "main",
    "mein": "mein",
    "me": "mein",
    "ha": "haan",
    "haa": "haan",
    "haaa": "haan",
    "pyar": "pyaar",
    "pyaarr": "pyaar",
    "zyda": "zyada",
    "jyada": "zyada",
    "zada": "zyada",
    "sath": "saath",
    "pas": "paas",
    "baat": "baat",
    "bat": "baat",
    "waqt": "waqt",
    "wakt": "waqt",
    "vakt": "waqt",
    "zaruri": "zaroori",
    "jaruri": "zaroori",
    "jaroor": "zaroor",
    "yakeen": "yaqeen",
    "intezar": "intezaar",
    "dunya": "duniya",
    "muhabbat": "mohabbat",
    "kameena": "kamina",
    "naraz": "naraaz",
    "are": "arre",
    "abey": "abe",
    "jhooth": "jhoot",
    "sacch": "sach",
    "darr": "dar",
    "chup": "chup",
}

# Lightweight deterministic Devanagari -> Roman fallback transliterator (for script hygiene & inspection only;
# NEVER confused with translation!)
_DEVA_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_DEVA_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
_DEVA_MATRAS: dict[str, str] = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "ः": "h", "्": "",
}
_WORD_BOUNDARY_RE = re.compile(r"([A-Za-z]+(?:'[A-Za-z]+)?)")


class RomanizationEngine:
    """Variant-aware Roman Hinglish normalizer, equivalence checker, and script-purity validator."""

    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store
        self.variant_to_canonical: dict[str, str] = dict(DEFAULT_VARIANT_MAP)
        self.canonical_to_variants: dict[str, set[str]] = {}
        for var, canon in DEFAULT_VARIANT_MAP.items():
            self.canonical_to_variants.setdefault(canon, set()).add(var)
        if store is not None:
            self._load_from_store()

    def _load_from_store(self) -> None:
        assert self.store is not None
        import json
        for row in self.store.query_all("SELECT canonical_roman, variants_json FROM romanization_variants"):
            canon = row["canonical_roman"].strip().lower()
            variants = json.loads(row["variants_json"] or "[]")
            self.canonical_to_variants.setdefault(canon, set()).add(canon)
            for v in variants:
                vl = str(v).strip().lower()
                if vl:
                    self.variant_to_canonical[vl] = canon
                    self.canonical_to_variants[canon].add(vl)

    def normalize_roman_hinglish(self, text: str, preserve_english_tokens: set[str] | None = None) -> dict[str, Any]:
        """Normalize Hinglish spelling variants to preferred readable forms while protecting English tokens."""
        keep = {w.lower() for w in (preserve_english_tokens or set())}
        _EN_BEFORE_ME = frozenset({
            "call", "tell", "help", "leave", "for", "with", "to", "trust", "miss", "missed",
            "love", "excuse", "let", "give", "ask", "text", "kill", "killing", "mess",
            "hear", "believe", "show", "watch", "stop", "hold", "kiss", "touch", "texted",
            "called", "told", "helped", "left", "save", "forgive", "follow", "join", "meet",
        })
        changes: list[dict[str, str]] = []
        raw_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
        en_hints = sum(1 for t in raw_words if t.lower() in {"i", "you", "the", "is", "are", "for", "with", "tell", "give", "let", "help", "call", "leave", "miss", "want", "please"})
        is_english_heavy = en_hints >= 2

        def _repl(match: re.Match[str]) -> str:
            tok = match.group(1)
            low = tok.lower()
            if low in keep:
                return tok
            if low == "me":
                prefix = text[: match.start()].rstrip()
                prev_m = re.search(r"([A-Za-z]+)$", prefix)
                prev_word = prev_m.group(1).lower() if prev_m else ""
                if is_english_heavy or prev_word in _EN_BEFORE_ME:
                    return tok
            if low in ("h", "ha", "yr", "fr", "bat") and is_english_heavy:
                return tok
            canon = self.variant_to_canonical.get(low)
            if not canon or canon == low:
                return tok
            # Preserve initial capitalization
            out = canon.capitalize() if tok[0].isupper() else canon
            changes.append({"original": tok, "normalized": out})
            return out

        normalized = _WORD_BOUNDARY_RE.sub(_repl, text.strip())
        normalized = re.sub(r"\s{2,}", " ", normalized)
        script_check = classify_char_scripts(normalized)
        return {
            "original": text,
            "normalized": normalized,
            "changes": changes,
            "roman_only": script_check["is_roman_only"],
            "has_devanagari": script_check["has_devanagari"],
            "has_perso_arabic": script_check["has_perso_arabic"],
        }

    def are_variants_equivalent(self, text_a: str, text_b: str) -> bool:
        """Check whether two Roman Hinglish strings are equivalent up to attested spelling variants."""
        na = self.normalize_roman_hinglish(text_a)["normalized"].lower()
        nb = self.normalize_roman_hinglish(text_b)["normalized"].lower()
        na = re.sub(r"[^\w\s]", "", na).strip()
        nb = re.sub(r"[^\w\s]", "", nb).strip()
        return na == nb

    def validate_roman_output(self, text: str) -> dict[str, Any]:
        """Strictly verify final output contains zero Devanagari or Perso-Arabic characters."""
        scripts = classify_char_scripts(text)
        issues: list[str] = []
        if not text.strip():
            issues.append("empty_output")
        if scripts["has_devanagari"]:
            issues.append("devanagari_leakage_forbidden_in_hi_latn_output")
        if scripts["has_perso_arabic"]:
            issues.append("perso_arabic_leakage_forbidden_in_hi_latn_output")
        if "।" in text or "॥" in text:
            issues.append("devanagari_danda_punctuation_leak")
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "violations": issues,
            "scripts": scripts,
        }

    def validate_roman_only(self, text: str) -> dict[str, Any]:
        """Alias for validate_roman_output."""
        return self.validate_roman_output(text)

    def transliterate_devanagari_reference(self, deva_text: str) -> str:
        """Deterministic Devanagari -> Roman transliteration helper (for internal lexicon/reference only)."""
        out: list[str] = []
        i = 0
        n = len(deva_text)
        while i < n:
            ch = deva_text[i]
            # Handle nukta combinations (e.g., ज़, फ़, क़)
            if i + 1 < n and deva_text[i + 1] == "़" and (ch + "़") in _DEVA_CONSONANTS:
                base = _DEVA_CONSONANTS[ch + "़"]
                i += 2
            elif ch in _DEVA_CONSONANTS:
                base = _DEVA_CONSONANTS[ch]
                i += 1
            elif ch in _DEVA_VOWELS:
                out.append(_DEVA_VOWELS[ch])
                i += 1
                continue
            elif ch in _DEVA_MATRAS:
                out.append(_DEVA_MATRAS[ch])
                i += 1
                continue
            elif ch in ("।", "॥"):
                out.append(".")
                i += 1
                continue
            else:
                out.append(ch)
                i += 1
                continue

            # Check following matra/halant
            if i < n and deva_text[i] in _DEVA_MATRAS:
                matra = deva_text[i]
                out.append(base + _DEVA_MATRAS[matra])
                i += 1
                if i < n and deva_text[i] in ("ं", "ँ"):
                    out.append("n")
                    i += 1
            else:
                # Apply schwa deletion at word end
                at_end = i >= n or deva_text[i].isspace() or not (0x0900 <= ord(deva_text[i]) <= 0x097F)
                out.append(base if at_end else base + "a")
        return re.sub(r"\s{2,}", " ", "".join(out)).strip()
