"""Typed schemas and deterministic identifiers for the multilingual linguistic knowledge system."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


KNOWLEDGE_SCHEMA_VERSION = "1.0.0"


class LanguageIdentity(str, Enum):
    ENGLISH = "en"
    HINDI = "hi"
    URDU = "ur"


class ScriptRepresentation(str, Enum):
    LATIN = "Latn"
    DEVANAGARI = "Deva"
    PERSO_ARABIC = "Arab"
    ROMAN_HINGLISH = "hi-Latn"
    ROMAN_HINDI = "hi-roman"
    ROMAN_URDU = "ur-roman"


class CertaintyState(str, Enum):
    KNOWN = "known"
    INFERRED = "inferred"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


class GovernanceStatus(str, Enum):
    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"
    UNVERIFIED = "unverified"
    EVALUATION_ONLY = "evaluation_only"


class ReviewStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    AUTO_VALIDATED = "auto_validated"
    HUMAN_REVIEWED = "human_reviewed"
    GOLD = "gold"


class ProfanityCategory(str, Enum):
    NONE = "none"
    MILD_EXCLAMATION = "mild_exclamation"
    MILD_CUSSING = "mild_cussing"
    STRONG_PROFANITY = "strong_profanity"
    SEXUAL_PROFANITY = "sexual_profanity"
    ANATOMICAL_PROFANITY = "anatomical_profanity"
    FAMILY_DIRECTED_INSULT = "family_directed_insult"
    RELIGIOUS_PROFANITY = "religious_profanity"
    ANIMAL_INSULT = "animal_insult"
    INTELLIGENCE_INSULT = "intelligence_insult"
    PERSONAL_HUMILIATION = "personal_humiliation"
    THREATENING_LANGUAGE = "threatening_language"
    IDENTITY_TARGETED_SLUR = "identity_targeted_slur"
    REGIONAL_ABUSIVE = "regional_abusive"
    PLAYFUL_PROFANITY = "playful_profanity"
    NON_HOSTILE_FAMILIAR_CUSSING = "non_hostile_familiar_cussing"


class ContrastiveErrorType(str, Enum):
    SEMANTIC_ERROR = "semantic_error"
    GRAMMAR_ERROR = "grammar_error"
    CONTEXT_MISMATCH = "context_mismatch"
    WRONG_TONE = "wrong_tone"
    WRONG_INTENTION = "wrong_intention"
    EXCESSIVE_PROFANITY = "excessive_profanity"
    INSUFFICIENT_INTENSITY = "insufficient_intensity"
    WRONG_GENDER_AGREEMENT = "wrong_gender_agreement"
    UNNATURAL_CODE_SWITCHING = "unnatural_code_switching"
    INAPPROPRIATE_REGISTER = "inappropriate_register"
    WRONG_CHARACTER_VOICE = "wrong_character_voice"


VALID_LANGUAGES = frozenset({e.value for e in LanguageIdentity})
VALID_SCRIPTS = frozenset({e.value for e in ScriptRepresentation})
VALID_GOVERNANCE = frozenset({e.value for e in GovernanceStatus})
VALID_REVIEWS = frozenset({e.value for e in ReviewStatus})


def stable_id(prefix: str, *parts: str) -> str:
    """Create a readable deterministic identifier for knowledge records."""
    cleaned = []
    for p in parts:
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(p).strip())
        slug = "_".join(seg for seg in slug.split("_") if seg)
        if slug:
            cleaned.append(slug[:28])
    joined = "_".join(cleaned)
    if len(joined) <= 52 and joined:
        return f"{prefix}_{joined}"
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]
    head = joined[:36] if joined else "item"
    return f"{prefix}_{head}_{digest}"


@dataclass(slots=True)
class ContextualValue:
    """Represents a context field with explicit certainty & provenance (never fabricated)."""

    value: Any = None
    state: CertaintyState = CertaintyState.UNKNOWN
    evidence: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "state": self.state.value,
            "evidence": self.evidence,
            "source": self.source,
        }


@dataclass(slots=True)
class PragmaticProfile:
    """Seven independent communicative dimensions (never collapsed into one score)."""

    emotions: list[dict[str, Any]] = field(default_factory=list)
    intentions: list[str] = field(default_factory=list)
    tone: list[str] = field(default_factory=list)
    emotional_intensity: int = 0       # 0..5
    aggression: int = 0                # 0..5
    profanity_level: int = 0           # 0..5
    offensive_potential: int = 0       # 0..5
    sexual_explicitness: int = 0       # 0..5
    social_register: str = "conversational"
    directness: str = "neutral"        # indirect | neutral | direct | confrontational
    profanity_categories: list[str] = field(default_factory=list)
    profanity_function: str | None = None  # playful_banter | surprise_exclamation | hostile_insult | intensifier | threat | unknown
    slur_harm_warning: bool = False
    certainty: str = CertaintyState.INFERRED.value
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProvenanceSource:
    source_id: str
    name: str
    publisher: str
    version: str
    license: str
    commercial_allowed: bool
    origin_type: str  # project_authored | licensed_external | controlled_synthetic | research_reference
    languages: list[str]
    scripts: list[str]
    permitted_use: str
    restrictions: str = ""
    quality_notes: str = ""
    url: str = ""
    review_status: str = ReviewStatus.AUTO_VALIDATED.value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
