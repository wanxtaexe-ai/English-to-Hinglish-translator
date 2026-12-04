"""Nuanced 12-check Roman Hinglish dataset validator & quarantine reporter."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from hinglish.data.deduplicate import canonical_key_text
from hinglish.data.schema import CanonicalRecord, QualityStatus

# Non-Latin Indic Unicode range (Devanagari \u0900-\u097F including danda \u0964, plus other Indic blocks)
_INDIC_SCRIPT_RE = re.compile(r"[\u0900-\u0D7F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_MOJIBAKE_RE = re.compile(r"(?:â€[”™“˜¦¢]|Ã[©¨ª«¬­®¯±²³´µ¶·¸¹º»¼½¾¿]|\ufffd)")
_BROKEN_MARKUP_RE = re.compile(r"</?(?:b|i|u|font|br|div|span|script)\b[^>]*>", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# High-precision Roman Hindi function & conversational markers
_ROMAN_HINDI_MARKERS = frozenset(
    {
        "hai", "hain", "hoon", "hun", "hu", "ho", "tha", "thi", "the", "hoga", "hogi", "honge",
        "kya", "kyun", "kyu", "kaise", "kaisa", "kaisi", "kab", "kahan", "kaha", "kaun", "konsa", "konsi",
        "nahi", "nahin", "nhi", "mat", "na",
        "main", "mein", "mai", "me", "mujhe", "muje", "mera", "meri", "mere", "hum", "humein", "hamara", "hamari",
        "tum", "tumhe", "tumhara", "tumhari", "tu", "tujhe", "tera", "teri", "tere", "aap", "aapko", "aapka", "aapki",
        "woh", "wo", "voh", "vo", "yeh", "ye", "unhe", "unhone", "usko", "use", "uski", "uska", "iske", "iski", "iska",
        "kar", "karo", "karna", "karne", "karni", "kardo", "karde", "karen", "kare", "karta", "karti", "karte",
        "karunga", "karungi", "kiya", "kiye", "ki", "ka", "ke", "ko", "se", "par", "pe", "tak", "liye", "wala", "wali", "wale",
        "aur", "ya", "lekin", "par", "agar", "toh", "to", "bhi", "hi", "hee", "kyunki", "isliye", "phir", "fir",
        "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "gya", "gyi", "chuka", "chuki", "chahiye", "sakta", "sakti", "sakte",
        "bahut", "bohot", "thoda", "thodi", "zyada", "jada", "sab", "kuch", "koi", "sirf", "bas", "abhi", "kal", "aaj",
        "raat", "subah", "shaam", "baje", "ghante", "din", "saal", "pehle", "baad", "saath", "paas", "bina", "idhar", "udhar",
        "yaar", "bhai", "didi", "behen", "dost", "baat", "kaam", "ghar", "log", "waqt", "jagah", "cheez", "cheeze",
        "batao", "bata", "dekho", "dekh", "suno", "sun", "bolo", "bol", "chalo", "chal", "ruko", "ruk", "aao", "jao",
        "bhejo", "bhej", "laga", "lagao", "mita", "nikal", "pahunch", "jaunga", "jaungi", "dunga", "dungi", "lena", "dena",
        "farak", "padta", "padti", "panga", "mazaak", "mazak", "lagta", "lagti", "lagte", "pata", "samajh", "theek", "sahi",
        "achha", "accha", "bura", "khush", "dukh", "dard", "pyaar", "gussa", "darr", "sach", "jhoot", "naam", "kitna", "kitne",
        "khabar", "mausam", "waise", "bilkul", "shuru", "khatam", "jaldi", "der", "zyada", "kam",
    }
)

# High-precision English grammatical function words
_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "have", "has", "had", "will", "would", "should",
        "could", "this", "that", "these", "those", "with", "from", "into", "about", "they",
        "them", "their", "there", "where", "when", "what", "which", "while", "because",
        "before", "after", "does", "did", "don't", "doesn't", "didn't", "can't", "won't",
        "your", "you're", "we're", "they're", "going", "want", "need", "think", "know",
    }
)

# Empirically observed literal MT/transliteration artifacts from Dataset A audit
_MT_ARTIFACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sada_hua_literal", re.compile(r"\bsada\s+hua\b", re.IGNORECASE)),
    ("wonder_woman_literal", re.compile(r"\baashchary\s+hai\s+ki\s+mahila\b", re.IGNORECASE)),
    ("ekshan_philm", re.compile(r"\b(?:ekshan\s+philm|komedee|edavenchar|eneemeshan|la\s+la\s+bhoomi|jabade)\b", re.IGNORECASE)),
    ("over_formal_translit", re.compile(r"\b(?:gunavatta|aavashyakata|pradarshan\s+kiya|parichit\s+hain|siphaarish\s+karoonga|vaastavik\s+kahaanee|sangeetamay|romanchakari|pasandeeda\s+shailee)\b", re.IGNORECASE)),
)

# Common modern English nouns that normally stay English in natural Hinglish
_NATURALLY_ENGLISH_TERMS = frozenset(
    {
        "alarm", "reminder", "meeting", "deadline", "laptop", "email", "message", "wifi",
        "battery", "phone", "movie", "ticket", "flight", "traffic", "playlist", "password",
        "update", "server", "app", "video", "photo", "selfie", "weekend", "office",
    }
)


@dataclass(slots=True)
class RecordValidationOutcome:
    accepted: bool
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DatasetValidationSummary:
    total_checked: int
    accepted_rows: int
    quarantined_rows: int
    warning_rows: int
    rejection_reason_counts: dict[str, int] = field(default_factory=dict)
    warning_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ratio_in_vocab(tokens: list[str], vocab: frozenset[str]) -> tuple[int, float]:
    if not tokens:
        return 0, 0.0
    hits = sum(1 for t in tokens if t in vocab)
    return hits, hits / float(len(tokens))


def validate_canonical_record(record: CanonicalRecord) -> RecordValidationOutcome:
    """Run all 12 quality checks without imposing simplistic dual-language rules."""
    reasons: list[str] = []
    warnings: list[str] = []

    # 0. Schema contract validation
    schema_issues = record.validate_schema()
    reasons.extend(schema_issues)

    src = record.source_text.strip()
    tgt = record.target_text.strip()

    # 1. Missing or empty text
    if not src:
        reasons.append("empty_source")
    if not tgt:
        reasons.append("empty_target")
    if not src or not tgt:
        return RecordValidationOutcome(accepted=False, rejection_reasons=reasons, warnings=warnings)

    # 2. Unexpected Devanagari / Indic script in Roman Hinglish output
    if _INDIC_SCRIPT_RE.search(tgt):
        reasons.append("devanagari_or_indic_in_target")
    if not _LATIN_RE.search(tgt):
        reasons.append("no_latin_letters_in_target")
    if _INDIC_SCRIPT_RE.search(src):
        reasons.append("non_latin_indic_in_english_source")

    # 3. Malformed / corrupted text checks
    if _MOJIBAKE_RE.search(src) or _MOJIBAKE_RE.search(tgt):
        reasons.append("mojibake_detected")
    if _CONTROL_RE.search(src) or _CONTROL_RE.search(tgt):
        reasons.append("control_chars_detected")
    if _BROKEN_MARKUP_RE.search(src) or _BROKEN_MARKUP_RE.search(tgt):
        reasons.append("broken_markup_detected")

    alpha_tgt = [c for c in tgt if c.isalpha()]
    if len(alpha_tgt) >= 12:
        upper_ratio = sum(1 for c in alpha_tgt if c.isupper()) / float(len(alpha_tgt))
        if upper_ratio >= 0.85:
            reasons.append("excessive_all_caps_target")

    # 4. Token-level linguistic diagnostics
    src_tokens = _WORD_RE.findall(src.lower())
    tgt_tokens = _WORD_RE.findall(tgt.lower())
    src_hi_cnt, src_hi_ratio = _ratio_in_vocab(src_tokens, _ROMAN_HINDI_MARKERS)
    tgt_hi_cnt, tgt_hi_ratio = _ratio_in_vocab(tgt_tokens, _ROMAN_HINDI_MARKERS)
    tgt_en_cnt, tgt_en_ratio = _ratio_in_vocab(tgt_tokens, _ENGLISH_FUNCTION_WORDS)

    # 5. Incorrect translation direction (Roman Hinglish source -> pure English target)
    if src_hi_cnt >= 2 and src_hi_ratio >= 0.25 and tgt_hi_cnt == 0 and tgt_en_cnt >= 2:
        reasons.append("reversed_direction_suspected")

    # 6. Suspiciously identical source & target (short universal English expressions ALLOWED!)
    src_norm = canonical_key_text(src)
    tgt_norm = canonical_key_text(tgt)
    if src_norm == tgt_norm:
        if len(src_tokens) > 3:
            reasons.append("identical_long_source_target")
        else:
            warnings.append("short_unchanged_english_allowed")

    # 7. English-only output where Hinglish is expected (only flag long multi-clause copies!)
    # Natural Hinglish CAN legitimately be predominantly English for short phrases.
    if (
        len(tgt_tokens) >= 6
        and tgt_hi_cnt == 0
        and tgt_en_cnt >= 2
        and tgt_en_ratio >= 0.20
        and "identical_long_source_target" not in reasons
    ):
        reasons.append("english_only_long_target")

    # 8. Machine-transliteration / literal Hindi MT artifacts
    for label, pat in _MT_ARTIFACT_PATTERNS:
        if pat.search(tgt):
            reasons.append(f"mt_transliteration_artifact:{label}")

    # 9. Non-fatal warning when natural English domain terms were aggressively removed in long sentences
    # (Natural predominantly-Hindi Hinglish like "Mujhe farak nahi padta." is NOT rejected!)
    if len(src_tokens) >= 8 and tgt_hi_ratio >= 0.65:
        src_en_terms = set(src_tokens) & _NATURALLY_ENGLISH_TERMS
        if src_en_terms and not (src_en_terms & set(tgt_tokens)):
            warnings.append("hindi_only_missing_natural_english_terms")

    # 10. Extreme target/source length ratio (skip very short utterances <= 15 chars)
    if len(src) > 15:
        ratio = len(tgt) / float(len(src))
        if ratio < 0.25 or ratio > 4.0:
            reasons.append(f"extreme_length_ratio:{ratio:.2f}")

    # 11. Unbalanced brackets/quotes warning
    if tgt.count("(") != tgt.count(")") or tgt.count("[") != tgt.count("]"):
        warnings.append("unbalanced_brackets")

    return RecordValidationOutcome(
        accepted=(len(reasons) == 0),
        rejection_reasons=reasons,
        warnings=warnings,
    )


def validate_stream(
    records: Iterable[CanonicalRecord],
    mark_cleaned: bool = True,
) -> tuple[list[CanonicalRecord], list[dict[str, Any]], DatasetValidationSummary]:
    """Validate records, quarantining failures with explicit reasons instead of deleting."""
    accepted: list[CanonicalRecord] = []
    quarantined: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    total = 0
    warning_rows = 0

    for rec in records:
        total += 1
        outcome = validate_canonical_record(rec)
        if outcome.warnings:
            warning_rows += 1
            for w in outcome.warnings:
                warning_counts[w] += 1

        if outcome.accepted:
            if mark_cleaned and rec.quality_status == QualityStatus.UNREVIEWED.value:
                rec.quality_status = QualityStatus.CLEANED.value
            accepted.append(rec)
        else:
            for r in outcome.rejection_reasons:
                reason_counts[r] += 1
            q_rec = rec.to_dict()
            q_rec["quality_status"] = QualityStatus.QUARANTINED.value
            quarantined.append(
                {
                    "quarantine_stage": "validate",
                    "rejection_reasons": outcome.rejection_reasons,
                    "warnings": outcome.warnings,
                    "record": q_rec,
                }
            )

    summary = DatasetValidationSummary(
        total_checked=total,
        accepted_rows=len(accepted),
        quarantined_rows=len(quarantined),
        warning_rows=warning_rows,
        rejection_reason_counts=dict(reason_counts.most_common()),
        warning_counts=dict(warning_counts.most_common()),
    )
    return accepted, quarantined, summary
