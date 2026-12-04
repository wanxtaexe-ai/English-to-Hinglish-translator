"""Lightweight, evidence-based speaker/addressee/3rd-person grammatical gender resolver.

Design principles:
- Never guesses grammatical gender from character names alone.
- Strictly separates speaker grammatical gender from addressee grammatical gender.
- Preserves established character grammatical gender across scenes/episodes/series.
- Treats explicit user overrides as authoritative.
- Never conflates grammatical gender with real-world gender identity.
- Runs in sub-millisecond time using compiled patterns and bounded context windows.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from hinglish.domain.models import (
    CharacterProfile,
    DialogueTurn,
    GenderEvidence,
    GenderResolutionBundle,
    GenderSource,
    GenderState,
    ResolvedGender,
)
from hinglish.storage.sqlite_store import SQLiteMemoryStore

# Explicit English self-identification cues (speaker talking about themselves)
_SELF_MALE_RE = re.compile(
    r"\b(?:i\s+am|i'm|as)\s+(?:a\s+|an\s+|the\s+|your\s+|his\s+|her\s+)?(?:\w+\s+){0,2}"
    r"(?:man|guy|boy|brother|bro|father|dad|husband|boyfriend|son|uncle|grandfather|king|prince|actor)\b",
    re.IGNORECASE,
)
_SELF_FEMALE_RE = re.compile(
    r"\b(?:i\s+am|i'm|as)\s+(?:a\s+|an\s+|the\s+|your\s+|his\s+|her\s+)?(?:\w+\s+){0,2}"
    r"(?:woman|girl|lady|sister|mother|mom|mum|wife|girlfriend|daughter|aunt|grandmother|queen|princess|actress)\b",
    re.IGNORECASE,
)

# Prior Roman Hinglish self-agreement markers (speaker's own prior translated/mixed lines)
_HINGLISH_SELF_MALE_RE = re.compile(
    r"\b(?:main|mein|mai)\b[^.!?]{0,40}\b(?:raha\s+(?:hoon|hun|hu|tha)|gaya\s+(?:hoon|hun|hu|tha)|"
    r"karta\s+(?:hoon|hun|hu|tha)|sakta\s+(?:hoon|hun|hu|tha)|karunga|kar\s+dunga|jaaunga|aaunga|bolunga|dekhunga)\b",
    re.IGNORECASE,
)
_HINGLISH_SELF_FEMALE_RE = re.compile(
    r"\b(?:main|mein|mai)\b[^.!?]{0,40}\b(?:rahi\s+(?:hoon|hun|hu|thi)|gayi\s+(?:hoon|hun|hu|thi)|"
    r"karti\s+(?:hoon|hun|hu|thi)|sakti\s+(?:hoon|hun|hu|thi)|karungi|kar\s+dungi|jaaungi|aaungi|bolungi|dekhungi)\b",
    re.IGNORECASE,
)

# Addressee cues (speaker addressing the other person — informs ADDRESSEE, never SPEAKER)
_ADDRESSEE_MALE_RE = re.compile(
    r"\b(?:you\s+are|you're)\s+(?:a\s+|an\s+|the\s+|such\s+a\s+|my\s+)?(?:\w+\s+){0,2}"
    r"(?:good\s+)?(?:man|guy|boy|brother|father|dad|husband|boyfriend|son|king|prince)\b"
    r"|\b(?:mr\.|sir|bhai|bhaiya|bro)\b",
    re.IGNORECASE,
)
_ADDRESSEE_FEMALE_RE = re.compile(
    r"\b(?:you\s+are|you're)\s+(?:a\s+|an\s+|the\s+|such\s+a\s+|my\s+)?(?:\w+\s+){0,2}"
    r"(?:good\s+)?(?:woman|girl|lady|sister|mother|mom|wife|girlfriend|daughter|queen|princess)\b"
    r"|\b(?:ms\.|mrs\.|ma'am|madam|didi|behen)\b",
    re.IGNORECASE,
)

# Explicit first-person English constructions where Hinglish grammar commonly marks gender
_FIRST_PERSON_GENDER_SENSITIVE_RE = re.compile(
    r"\b(?:i\s+(?:am|was|will|'ll|would|have\s+been|had\s+been|can|could|want\s+to|need\s+to|used\s+to|"
    r"feel|felt|think|thought|know|knew|went|came|got|did|made|said|told|saw|tried|started|finished)|"
    r"i'm|i've|i'd)\b",
    re.IGNORECASE,
)

# Explicit third-person English pronoun cues
_THIRD_MALE_PRONOUN_RE = re.compile(r"\b(?:he|he's|he'd|he'll|him|his|himself)\b", re.IGNORECASE)
_THIRD_FEMALE_PRONOUN_RE = re.compile(r"\b(?:she|she's|she'd|she'll|her|hers|herself)\b", re.IGNORECASE)


class GenderResolver:
    """Context-aware grammatical gender resolver integrated with SQLiteMemoryStore."""

    def __init__(self, store: SQLiteMemoryStore) -> None:
        self.store = store

    def set_manual_gender(
        self,
        scope_id: str,
        gender: GenderState,
        character_id: str | None = None,
        name: str | None = None,
        reason: str = "Explicitly specified by user",
        lock: bool = True,
    ) -> CharacterProfile:
        """Manually specify or correct a character's grammatical gender in context."""
        profile = self._find_or_create_profile(scope_id, character_id, name)
        profile.grammatical_gender = gender
        profile.gender_source = GenderSource.EXPLICIT_USER
        profile.gender_confidence = 1.0 if gender in (GenderState.MALE, GenderState.FEMALE) else 0.5
        profile.gender_locked_by_user = lock
        profile.gender_notes = reason
        self.store.upsert_character(profile)
        self.store.record_gender_evidence(
            profile.character_id,
            scope_id,
            GenderEvidence(
                state=gender,
                source=GenderSource.EXPLICIT_USER,
                confidence=profile.gender_confidence,
                reason=reason,
            ),
        )
        return profile

    def resolve(
        self,
        source_text: str,
        scope_id: str | None = None,
        context_node_id: str | None = None,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
        addressee_id: str | None = None,
        addressee_name: str | None = None,
        explicit_speaker_gender: GenderState | None = None,
        explicit_addressee_gender: GenderState | None = None,
        recent_turns: list[DialogueTurn] | None = None,
        persist_inference: bool = True,
    ) -> GenderResolutionBundle:
        """Resolve speaker, addressee, and third-person grammatical gender cues."""
        if scope_id is None and context_node_id is not None:
            scope_id = self.store.resolve_scope_id(context_node_id)

        turns = recent_turns
        if turns is None and context_node_id is not None:
            turns = self.store.get_recent_turns(context_node_id, limit=10)
        turns = turns or []

        speaker_profile = self._lookup_profile(scope_id, speaker_id, speaker_name)
        addressee_profile = self._lookup_profile(scope_id, addressee_id, addressee_name)

        notes: list[str] = []
        speaker_res = self._resolve_speaker(
            source_text=source_text,
            scope_id=scope_id,
            profile=speaker_profile,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            explicit_gender=explicit_speaker_gender,
            recent_turns=turns,
            persist_inference=persist_inference,
            notes=notes,
        )
        addressee_res = self._resolve_addressee(
            source_text=source_text,
            scope_id=scope_id,
            profile=addressee_profile,
            addressee_id=addressee_id,
            addressee_name=addressee_name,
            explicit_gender=explicit_addressee_gender,
            recent_turns=turns,
            persist_inference=persist_inference,
            notes=notes,
        )
        third_person_refs = self._detect_third_person_refs(source_text, scope_id)

        return GenderResolutionBundle(
            speaker=speaker_res,
            addressee=addressee_res,
            third_person_refs=third_person_refs,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Internal Resolution Helpers
    # ------------------------------------------------------------------
    def _resolve_speaker(
        self,
        source_text: str,
        scope_id: str | None,
        profile: CharacterProfile | None,
        speaker_id: str | None,
        speaker_name: str | None,
        explicit_gender: GenderState | None,
        recent_turns: list[DialogueTurn],
        persist_inference: bool,
        notes: list[str],
    ) -> ResolvedGender:
        eff_id = profile.character_id if profile else speaker_id
        eff_name = profile.name if profile else speaker_name

        # 1. Explicit user override on this request has highest authority
        if explicit_gender is not None:
            ev = GenderEvidence(
                state=explicit_gender,
                source=GenderSource.EXPLICIT_USER,
                confidence=1.0 if explicit_gender in (GenderState.MALE, GenderState.FEMALE) else 0.5,
                reason="Explicitly provided in request",
            )
            if persist_inference and scope_id and (eff_id or eff_name):
                self.set_manual_gender(
                    scope_id=scope_id,
                    gender=explicit_gender,
                    character_id=eff_id,
                    name=eff_name,
                    reason="Explicitly provided in translation request",
                    lock=True,
                )
            return self._finalize_resolution(
                role="speaker",
                state=explicit_gender,
                confidence=ev.confidence,
                source=GenderSource.EXPLICIT_USER,
                speaker_id=eff_id,
                speaker_name=eff_name,
                evidences=[ev],
                source_text=source_text,
            )

        # 2. Established user-locked or known character profile (do NOT flip without evidence)
        if profile and profile.grammatical_gender in (GenderState.MALE, GenderState.FEMALE):
            if profile.gender_locked_by_user or profile.gender_confidence >= 0.7:
                ev = GenderEvidence(
                    state=profile.grammatical_gender,
                    source=GenderSource.CHARACTER_PROFILE
                    if not profile.gender_locked_by_user
                    else GenderSource.EXPLICIT_USER,
                    confidence=profile.gender_confidence or 0.9,
                    reason=profile.gender_notes or "Established grammatical gender in character profile",
                )
                # Check if current text contradicts established profile (note without silently flipping)
                cues = self._extract_self_cues(source_text, turn_id=None)
                if cues and any(c.state != profile.grammatical_gender for c in cues):
                    notes.append(
                        f"Preserved established grammatical gender ({profile.grammatical_gender.value}) "
                        f"for speaker '{profile.name}' despite conflicting surface cue."
                    )
                return self._finalize_resolution(
                    role="speaker",
                    state=profile.grammatical_gender,
                    confidence=ev.confidence,
                    source=ev.source,
                    speaker_id=profile.character_id,
                    speaker_name=profile.name,
                    evidences=[ev],
                    source_text=source_text,
                )

        # 3. Contextual evidence from current utterance + prior turns for the SAME speaker
        evidences: list[GenderEvidence] = []
        evidences.extend(self._extract_self_cues(source_text, turn_id="current"))

        # Check recent turns from the same speaker + third-party references to this speaker
        speaker_key = (eff_id or eff_name or "").strip().lower()
        for turn in recent_turns:
            turn_spk_key = (turn.speaker_id or turn.speaker_name or "").strip().lower()
            turn_addr_key = (turn.addressee_id or turn.addressee_name or "").strip().lower()

            if speaker_key and turn_spk_key == speaker_key:
                evidences.extend(self._extract_self_cues(turn.source_text, turn_id=turn.turn_id))
                if turn.translated_text:
                    evidences.extend(self._extract_self_cues(turn.translated_text, turn_id=turn.turn_id))

            # If a previous turn addressed THIS speaker with gendered terms (e.g., "bro", "sister", "you're a good guy")
            if speaker_key and turn_addr_key == speaker_key:
                evidences.extend(self._extract_addressee_cues(turn.source_text, turn_id=turn.turn_id))

            # Check third-party references in prior turns (e.g., "Rohan said he is tired")
            if eff_name and turn_spk_key != speaker_key:
                evidences.extend(
                    self._extract_named_third_party_cues(turn.source_text, eff_name, turn_id=turn.turn_id)
                )

        # Also check scope-wide prior turns for this speaker if still no evidence
        if not evidences and scope_id and eff_id:
            for turn in self.store.get_speaker_recent_turns(scope_id, eff_id, limit=8):
                evidences.extend(self._extract_self_cues(turn.source_text, turn_id=turn.turn_id))
                if turn.translated_text:
                    evidences.extend(self._extract_self_cues(turn.translated_text, turn_id=turn.turn_id))

        state, conf, src = self._aggregate_evidence(evidences)

        # Persist inferred gender cleanly onto the character profile (only if not user-locked)
        if (
            persist_inference
            and scope_id
            and (eff_id or eff_name)
            and state in (GenderState.MALE, GenderState.FEMALE)
            and conf >= 0.7
        ):
            prof = profile or self._find_or_create_profile(scope_id, eff_id, eff_name)
            if not prof.gender_locked_by_user and prof.grammatical_gender in (
                GenderState.UNKNOWN,
                GenderState.AMBIGUOUS,
            ):
                prof.grammatical_gender = state
                prof.gender_source = src
                prof.gender_confidence = conf
                prof.gender_notes = evidences[0].reason if evidences else "Inferred from dialogue context"
                self.store.upsert_character(prof)
                for ev in evidences[:3]:
                    self.store.record_gender_evidence(prof.character_id, scope_id, ev)
                eff_id = prof.character_id
                eff_name = prof.name

        return self._finalize_resolution(
            role="speaker",
            state=state,
            confidence=conf,
            source=src,
            speaker_id=eff_id,
            speaker_name=eff_name,
            evidences=evidences,
            source_text=source_text,
        )

    def _resolve_addressee(
        self,
        source_text: str,
        scope_id: str | None,
        profile: CharacterProfile | None,
        addressee_id: str | None,
        addressee_name: str | None,
        explicit_gender: GenderState | None,
        recent_turns: list[DialogueTurn],
        persist_inference: bool,
        notes: list[str],
    ) -> ResolvedGender:
        eff_id = profile.character_id if profile else addressee_id
        eff_name = profile.name if profile else addressee_name

        if explicit_gender is not None:
            ev = GenderEvidence(
                state=explicit_gender,
                source=GenderSource.EXPLICIT_USER,
                confidence=1.0 if explicit_gender in (GenderState.MALE, GenderState.FEMALE) else 0.5,
                reason="Explicitly provided addressee gender",
            )
            return self._finalize_resolution(
                role="addressee",
                state=explicit_gender,
                confidence=ev.confidence,
                source=GenderSource.EXPLICIT_USER,
                speaker_id=eff_id,
                speaker_name=eff_name,
                evidences=[ev],
                source_text=source_text,
            )

        if profile and profile.grammatical_gender in (GenderState.MALE, GenderState.FEMALE):
            ev = GenderEvidence(
                state=profile.grammatical_gender,
                source=GenderSource.CHARACTER_PROFILE
                if not profile.gender_locked_by_user
                else GenderSource.EXPLICIT_USER,
                confidence=profile.gender_confidence or 0.9,
                reason=profile.gender_notes or "Established addressee grammatical gender in profile",
            )
            return self._finalize_resolution(
                role="addressee",
                state=profile.grammatical_gender,
                confidence=ev.confidence,
                source=ev.source,
                speaker_id=profile.character_id,
                speaker_name=profile.name,
                evidences=[ev],
                source_text=source_text,
            )

        evidences = self._extract_addressee_cues(source_text, turn_id="current")
        addr_key = (eff_id or eff_name or "").strip().lower()
        if addr_key:
            for turn in recent_turns:
                turn_spk_key = (turn.speaker_id or turn.speaker_name or "").strip().lower()
                if turn_spk_key == addr_key:
                    evidences.extend(self._extract_self_cues(turn.source_text, turn_id=turn.turn_id))
                    if turn.translated_text:
                        evidences.extend(self._extract_self_cues(turn.translated_text, turn_id=turn.turn_id))

        state, conf, src = self._aggregate_evidence(evidences)
        if (
            persist_inference
            and scope_id
            and (eff_id or eff_name)
            and state in (GenderState.MALE, GenderState.FEMALE)
            and conf >= 0.75
        ):
            prof = profile or self._find_or_create_profile(scope_id, eff_id, eff_name)
            if not prof.gender_locked_by_user and prof.grammatical_gender in (
                GenderState.UNKNOWN,
                GenderState.AMBIGUOUS,
            ):
                prof.grammatical_gender = state
                prof.gender_source = src
                prof.gender_confidence = conf
                prof.gender_notes = evidences[0].reason if evidences else "Inferred from addressee cues"
                self.store.upsert_character(prof)
                eff_id = prof.character_id
                eff_name = prof.name

        return self._finalize_resolution(
            role="addressee",
            state=state,
            confidence=conf,
            source=src,
            speaker_id=eff_id,
            speaker_name=eff_name,
            evidences=evidences,
            source_text=source_text,
        )

    def _detect_third_person_refs(
        self, source_text: str, scope_id: str | None
    ) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        has_male = bool(_THIRD_MALE_PRONOUN_RE.search(source_text))
        has_female = bool(_THIRD_FEMALE_PRONOUN_RE.search(source_text))
        if has_male:
            refs.append(
                {
                    "referent": "third_person_pronoun_he",
                    "grammatical_gender": GenderState.MALE.value,
                    "source": GenderSource.THIRD_PARTY_CONTEXT.value,
                }
            )
        if has_female:
            refs.append(
                {
                    "referent": "third_person_pronoun_she",
                    "grammatical_gender": GenderState.FEMALE.value,
                    "source": GenderSource.THIRD_PARTY_CONTEXT.value,
                }
            )
        if scope_id:
            lowered = source_text.lower()
            for char in self.store.list_characters(scope_id):
                if char.grammatical_gender not in (GenderState.MALE, GenderState.FEMALE):
                    continue
                names = [char.name] + list(char.aliases)
                for nm in names:
                    if nm and re.search(rf"\b{re.escape(nm.lower())}\b", lowered):
                        refs.append(
                            {
                                "referent": char.name,
                                "character_id": char.character_id,
                                "grammatical_gender": char.grammatical_gender.value,
                                "source": GenderSource.CHARACTER_PROFILE.value,
                            }
                        )
                        break
        return refs

    @staticmethod
    def _extract_self_cues(text: str, turn_id: str | None) -> list[GenderEvidence]:
        found: list[GenderEvidence] = []
        if _SELF_MALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.MALE,
                    source=GenderSource.DIALOGUE_SELF_CUE,
                    confidence=0.85,
                    reason="Explicit masculine self-reference in dialogue",
                    turn_id=turn_id,
                )
            )
        if _SELF_FEMALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.FEMALE,
                    source=GenderSource.DIALOGUE_SELF_CUE,
                    confidence=0.85,
                    reason="Explicit feminine self-reference in dialogue",
                    turn_id=turn_id,
                )
            )
        if _HINGLISH_SELF_MALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.MALE,
                    source=GenderSource.DIALOGUE_SELF_CUE,
                    confidence=0.82,
                    reason="First-person masculine Hinglish verb/participle agreement in prior text",
                    turn_id=turn_id,
                )
            )
        if _HINGLISH_SELF_FEMALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.FEMALE,
                    source=GenderSource.DIALOGUE_SELF_CUE,
                    confidence=0.82,
                    reason="First-person feminine Hinglish verb/participle agreement in prior text",
                    turn_id=turn_id,
                )
            )
        return found

    @staticmethod
    def _extract_addressee_cues(text: str, turn_id: str | None) -> list[GenderEvidence]:
        found: list[GenderEvidence] = []
        if _ADDRESSEE_MALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.MALE,
                    source=GenderSource.THIRD_PARTY_CONTEXT,
                    confidence=0.78,
                    reason="Masculine form of address directed at addressee",
                    turn_id=turn_id,
                )
            )
        if _ADDRESSEE_FEMALE_RE.search(text):
            found.append(
                GenderEvidence(
                    state=GenderState.FEMALE,
                    source=GenderSource.THIRD_PARTY_CONTEXT,
                    confidence=0.78,
                    reason="Feminine form of address directed at addressee",
                    turn_id=turn_id,
                )
            )
        return found

    @staticmethod
    def _extract_named_third_party_cues(
        text: str, target_name: str, turn_id: str | None
    ) -> list[GenderEvidence]:
        """Detect clear third-party pronoun co-reference in the same sentence as target_name."""
        escaped = re.escape(target_name.strip())
        if not escaped:
            return []
        found: list[GenderEvidence] = []
        male_pat = re.compile(
            rf"\b{escaped}\b[^.!?]{{0,50}}\b(?:he|him|his|himself)\b", re.IGNORECASE
        )
        female_pat = re.compile(
            rf"\b{escaped}\b[^.!?]{{0,50}}\b(?:she|her|hers|herself)\b", re.IGNORECASE
        )
        has_m = bool(male_pat.search(text))
        has_f = bool(female_pat.search(text))
        if has_m and not has_f:
            found.append(
                GenderEvidence(
                    state=GenderState.MALE,
                    source=GenderSource.THIRD_PARTY_CONTEXT,
                    confidence=0.75,
                    reason=f"Prior dialogue referred to '{target_name}' with masculine pronoun",
                    turn_id=turn_id,
                )
            )
        elif has_f and not has_m:
            found.append(
                GenderEvidence(
                    state=GenderState.FEMALE,
                    source=GenderSource.THIRD_PARTY_CONTEXT,
                    confidence=0.75,
                    reason=f"Prior dialogue referred to '{target_name}' with feminine pronoun",
                    turn_id=turn_id,
                )
            )
        return found

    @staticmethod
    def _aggregate_evidence(
        evidences: list[GenderEvidence],
    ) -> tuple[GenderState, float, GenderSource]:
        if not evidences:
            return GenderState.UNKNOWN, 0.0, GenderSource.NONE
        male_score = sum(e.confidence for e in evidences if e.state == GenderState.MALE)
        female_score = sum(e.confidence for e in evidences if e.state == GenderState.FEMALE)
        if male_score > 0 and female_score > 0:
            # Conflicting evidence -> explicitly AMBIGUOUS rather than guessing
            if abs(male_score - female_score) < 0.5:
                return GenderState.AMBIGUOUS, 0.4, evidences[0].source
        if male_score > female_score:
            top = max((e for e in evidences if e.state == GenderState.MALE), key=lambda x: x.confidence)
            return GenderState.MALE, min(0.95, top.confidence), top.source
        if female_score > male_score:
            top = max((e for e in evidences if e.state == GenderState.FEMALE), key=lambda x: x.confidence)
            return GenderState.FEMALE, min(0.95, top.confidence), top.source
        return GenderState.UNKNOWN, 0.0, GenderSource.NONE

    @staticmethod
    def _finalize_resolution(
        role: str,
        state: GenderState,
        confidence: float,
        source: GenderSource,
        speaker_id: str | None,
        speaker_name: str | None,
        evidences: list[GenderEvidence],
        source_text: str,
    ) -> ResolvedGender:
        neutral_preferred = state in (GenderState.UNKNOWN, GenderState.AMBIGUOUS)
        clarification_needed = False
        clarification_prompt: str | None = None
        if role == "speaker" and neutral_preferred and _FIRST_PERSON_GENDER_SENSITIVE_RE.search(source_text):
            clarification_needed = True
            label = f"'{speaker_name}'" if speaker_name else "the speaker"
            clarification_prompt = (
                f"Grammatical gender for {label} is {state.value}. "
                "Prefer a neutral/minimally gendered Hinglish construction or specify speaker gender."
            )
        return ResolvedGender(
            role=role,
            grammatical_gender=state,
            confidence=confidence,
            source=source,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            neutral_preferred=neutral_preferred,
            clarification_needed=clarification_needed,
            clarification_prompt=clarification_prompt,
            evidences=evidences,
        )

    def _lookup_profile(
        self, scope_id: str | None, char_id: str | None, name: str | None
    ) -> CharacterProfile | None:
        if char_id:
            found = self.store.get_character(char_id)
            if found is not None:
                return found
        if scope_id and name:
            return self.store.find_character_by_name(scope_id, name)
        return None

    def _find_or_create_profile(
        self, scope_id: str, char_id: str | None, name: str | None
    ) -> CharacterProfile:
        existing = self._lookup_profile(scope_id, char_id, name)
        if existing is not None:
            return existing
        cid = char_id or f"char_{uuid.uuid4().hex[:10]}"
        display_name = (name or cid).strip()
        prof = CharacterProfile(character_id=cid, scope_id=scope_id, name=display_name)
        return self.store.upsert_character(prof)
