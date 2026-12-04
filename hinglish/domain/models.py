"""Typed domain models for the English -> Roman Hinglish translator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GenderState(str, Enum):
    """Grammatical gender state used for Roman Hinglish verb/adjective agreement.

    Note: Represents grammatical gender for translation agreement only; never
    assumed to be identical to real-world gender identity.
    """

    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"


class GenderSource(str, Enum):
    EXPLICIT_USER = "explicit_user"
    CHARACTER_PROFILE = "character_profile"
    DIALOGUE_SELF_CUE = "dialogue_self_cue"
    THIRD_PARTY_CONTEXT = "third_party_context"
    SUBTITLE_METADATA = "subtitle_metadata"
    NONE = "none"


class ContextLevel(str, Enum):
    """Six-level hierarchical memory model."""

    IMMEDIATE = "immediate"
    SCENE = "scene"
    EPISODE = "episode"
    MOVIE = "movie"
    SERIES = "series"
    CONVERSATION = "conversation"


class StyleMode(str, Enum):
    ADAPTIVE = "adaptive"
    CASUAL = "casual"
    NEUTRAL = "neutral"
    FORMAL = "formal"


class SlangLevel(str, Enum):
    BALANCED = "balanced"
    LOW = "low"
    HIGH = "high"


class ScriptMode(str, Enum):
    ROMAN = "roman"


@dataclass(slots=True)
class StyleConfig:
    style: StyleMode = StyleMode.ADAPTIVE
    script: ScriptMode = ScriptMode.ROMAN
    slang: SlangLevel = SlangLevel.BALANCED
    preserve_natural_english: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style.value,
            "script": self.script.value,
            "slang": self.slang.value,
            "preserve_natural_english": self.preserve_natural_english,
        }


@dataclass(slots=True)
class GenderEvidence:
    state: GenderState
    source: GenderSource
    confidence: float
    reason: str
    turn_id: str | None = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "source": self.source.value,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "turn_id": self.turn_id,
            "timestamp": self.timestamp,
        }


@dataclass(slots=True)
class ResolvedGender:
    role: str  # "speaker" or "addressee"
    grammatical_gender: GenderState
    confidence: float
    source: GenderSource
    speaker_id: str | None = None
    speaker_name: str | None = None
    neutral_preferred: bool = False
    clarification_needed: bool = False
    clarification_prompt: str | None = None
    evidences: list[GenderEvidence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "grammatical_gender": self.grammatical_gender.value,
            "confidence": round(self.confidence, 3),
            "source": self.source.value,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "neutral_preferred": self.neutral_preferred,
            "clarification_needed": self.clarification_needed,
            "clarification_prompt": self.clarification_prompt,
            "evidences": [e.to_dict() for e in self.evidences],
        }


@dataclass(slots=True)
class GenderResolutionBundle:
    speaker: ResolvedGender
    addressee: ResolvedGender
    third_person_refs: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker.to_dict(),
            "addressee": self.addressee.to_dict(),
            "third_person_refs": list(self.third_person_refs),
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class GenderConditioning:
    """Structured grammatical gender guidance passed to a neural model backend."""

    speaker_gender: GenderState
    addressee_gender: GenderState
    neutral_preferred: bool
    agreement_hints: list[str] = field(default_factory=list)
    avoid_assumptions: bool = False
    control_tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_gender": self.speaker_gender.value,
            "addressee_gender": self.addressee_gender.value,
            "neutral_preferred": self.neutral_preferred,
            "agreement_hints": list(self.agreement_hints),
            "avoid_assumptions": self.avoid_assumptions,
            "control_tags": dict(self.control_tags),
        }


@dataclass(slots=True)
class CharacterProfile:
    character_id: str
    scope_id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    grammatical_gender: GenderState = GenderState.UNKNOWN
    gender_source: GenderSource = GenderSource.NONE
    gender_confidence: float = 0.0
    gender_locked_by_user: bool = False
    gender_notes: str = ""
    personality: str = ""
    speech_style: str = ""
    development_notes: list[str] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "scope_id": self.scope_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "grammatical_gender": self.grammatical_gender.value,
            "gender_source": self.gender_source.value,
            "gender_confidence": round(self.gender_confidence, 3),
            "gender_locked_by_user": self.gender_locked_by_user,
            "gender_notes": self.gender_notes,
            "personality": self.personality,
            "speech_style": self.speech_style,
            "development_notes": list(self.development_notes),
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class Relationship:
    relationship_id: str
    scope_id: str
    speaker_a_id: str
    speaker_b_id: str
    relation_type: str
    address_form: str = ""  # e.g., tu / tum / aap / bhai / sir
    tone_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GlossaryEntry:
    entry_id: str
    scope_id: str
    source_term: str
    preferred_hinglish: str
    keep_english: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RecurringExpression:
    expression_id: str
    scope_id: str
    english_pattern: str
    hinglish_callback: str
    character_id: str | None = None
    occurrence_count: int = 1
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ContextNode:
    node_id: str
    level: ContextLevel
    title: str
    parent_id: str | None = None
    summary: str = ""
    tone: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level.value,
            "title": self.title,
            "parent_id": self.parent_id,
            "summary": self.summary,
            "tone": self.tone,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class DialogueTurn:
    turn_id: str
    context_node_id: str
    sequence_index: int
    source_text: str
    speaker_id: str | None = None
    speaker_name: str | None = None
    addressee_id: str | None = None
    addressee_name: str | None = None
    translated_text: str | None = None
    emotion: str = ""
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ContextBudget:
    """Strict character & window limits preventing full-series prompt bloat."""

    max_total_chars: int = 2400
    max_immediate_turns: int = 6
    max_scene_chars: int = 420
    max_episode_chars: int = 320
    max_movie_chars: int = 280
    max_series_chars: int = 320
    max_conversation_chars: int = 320
    max_glossary_items: int = 6
    max_callbacks: int = 4
    max_recalled_turns: int = 3


@dataclass(slots=True)
class CompressedContextPacket:
    """Bounded hierarchical memory slice retrieved for a single translation request."""

    active_node_id: str | None
    scope_id: str | None
    hierarchy_summaries: dict[str, str] = field(default_factory=dict)
    immediate_turns: list[dict[str, Any]] = field(default_factory=list)
    recalled_turns: list[dict[str, Any]] = field(default_factory=list)
    active_characters: list[dict[str, Any]] = field(default_factory=list)
    relevant_relationships: list[dict[str, Any]] = field(default_factory=list)
    matched_glossary: list[dict[str, Any]] = field(default_factory=list)
    matched_callbacks: list[dict[str, Any]] = field(default_factory=list)
    total_chars: int = 0
    estimated_tokens: int = 0
    budget_limit_chars: int = 2400
    budget_respected: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EngineCapabilities:
    supports_translation: bool
    supports_batch: bool
    supports_alternatives: bool
    supports_context_conditioning: bool
    supports_gender_conditioning: bool
    model_name: str
    backend_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EngineStatus:
    available: bool
    status_code: str  # e.g., "model_unavailable", "ready"
    message: str
    capabilities: EngineCapabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "status_code": self.status_code,
            "message": self.message,
            "capabilities": self.capabilities.to_dict(),
        }


@dataclass(slots=True)
class TranslationRequest:
    source_text: str
    context_node_id: str | None = None
    speaker_id: str | None = None
    speaker_name: str | None = None
    addressee_id: str | None = None
    addressee_name: str | None = None
    explicit_speaker_gender: GenderState | None = None
    explicit_addressee_gender: GenderState | None = None
    emotion_hint: str = ""
    style: StyleConfig = field(default_factory=StyleConfig)
    num_alternatives: int = 1
    record_turn: bool = False
    profanity_mode: str = "preserve"
    intensity_preference: str = "preserve"
    register_override: str = "auto"
    situation_hint: str | None = None
    environment_hint: str | None = None


@dataclass(slots=True)
class TranslationResponse:
    status: str  # "ok" or "model_unavailable" or "error"
    source_text: str
    translation: str | None
    alternatives: list[str]
    model_available: bool
    notice: str
    gender_resolution: GenderResolutionBundle
    gender_conditioning: GenderConditioning
    context_packet: CompressedContextPacket
    style: StyleConfig
    model_input_preview: str = ""
    grammar_audit: dict[str, Any] = field(default_factory=dict)
    linguistic_analysis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source_text": self.source_text,
            "translation": self.translation,
            "alternatives": list(self.alternatives),
            "model_available": self.model_available,
            "notice": self.notice,
            "gender_resolution": self.gender_resolution.to_dict(),
            "gender_conditioning": self.gender_conditioning.to_dict(),
            "context_packet": self.context_packet.to_dict(),
            "style": self.style.to_dict(),
            "model_input_preview": self.model_input_preview,
            "grammar_audit": dict(self.grammar_audit),
            "linguistic_analysis": dict(self.linguistic_analysis),
        }
