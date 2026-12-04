"""Gender-aware Roman Hinglish grammar conditioning & post-translation agreement auditor."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from hinglish.domain.models import GenderConditioning, GenderResolutionBundle, GenderState

# First-person / self-referential Roman Hinglish grammatical agreement patterns
_MASC_SELF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("progressive_masc", re.compile(r"\braha\s+(?:hoon|hun|hu|tha|hoga)\b", re.IGNORECASE)),
    ("perfective_gaya", re.compile(r"\bgaya\s+(?:hoon|hun|hu|tha)?\b", re.IGNORECASE)),
    ("future_masc", re.compile(r"\b(?:karunga|kar\s+dunga|dunga|jaaunga|jaunga|aaunga|bolunga|dekhunga|rakhunga|rahunga|bataunga)\b", re.IGNORECASE)),
    ("habitual_masc", re.compile(r"\b(?:karta|sakta|chahata|chahta|sochta|maanta|jaanta|rehta|samajhta|lagta)\s+(?:hoon|hun|hu|tha)\b", re.IGNORECASE)),
    ("stative_masc", re.compile(r"\b(?:baitha|khada|leta|thaka|chuka|aaya|bola)\s+(?:hoon|hun|hu|tha)\b", re.IGNORECASE)),
)

_FEM_SELF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("progressive_fem", re.compile(r"\brahi\s+(?:hoon|hun|hu|thi|hogi)\b", re.IGNORECASE)),
    ("perfective_gayi", re.compile(r"\bgayi\s+(?:hoon|hun|hu|thi)?\b", re.IGNORECASE)),
    ("future_fem", re.compile(r"\b(?:karungi|kar\s+dungi|dungi|jaaungi|jaungi|aaungi|bolungi|dekhungi|rakhungi|rahungi|bataungi)\b", re.IGNORECASE)),
    ("habitual_fem", re.compile(r"\b(?:karti|sakti|chahati|chahti|sochti|maanti|jaanti|rehti|samajhti|lagti)\s+(?:hoon|hun|hu|thi)\b", re.IGNORECASE)),
    ("stative_fem", re.compile(r"\b(?:baithi|khadi|leti|thaki|chuki|aayi|boli)\s+(?:hoon|hun|hu|thi)\b", re.IGNORECASE)),
)

# Restrict self-agreement checks to utterances that are first-person or subject-dropped first-person
_SECOND_OR_THIRD_SUBJECT_RE = re.compile(
    r"^\s*(?:woh|wo|voh|vo|usne|usse|tum|aap|tu|yeh|ye|unhone|log|sab)\b", re.IGNORECASE
)


@dataclass(slots=True)
class GenderAgreementReport:
    expected_speaker_gender: str
    detected_markers_male: list[str] = field(default_factory=list)
    detected_markers_female: list[str] = field(default_factory=list)
    status: str = "unverified"  # consistent | mismatch | neutral_or_unmarked | unverified_unknown_gender
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GenderGrammarAnalyzer:
    """Builds model conditioning specs and audits Roman Hinglish gender agreement."""

    def build_conditioning(self, bundle: GenderResolutionBundle) -> GenderConditioning:
        spk = bundle.speaker.grammatical_gender
        addr = bundle.addressee.grammatical_gender
        hints: list[str] = []

        if spk == GenderState.MALE:
            hints.append(
                "Use masculine first-person Hinglish verb/participle agreement "
                "(e.g., 'raha hoon/tha', 'gaya hoon', 'kar dunga', 'karta hoon')."
            )
        elif spk == GenderState.FEMALE:
            hints.append(
                "Use feminine first-person Hinglish verb/participle agreement "
                "(e.g., 'rahi hoon/thi', 'gayi hoon', 'kar dungi', 'karti hoon')."
            )
        else:
            hints.append(
                "Speaker grammatical gender is unresolved; avoid unsupported gendered assumptions "
                "and prefer neutral/minimally gendered phrasing where natural."
            )

        if addr == GenderState.MALE:
            hints.append("Addressee grammatical gender is masculine when second-person forms require agreement.")
        elif addr == GenderState.FEMALE:
            hints.append("Addressee grammatical gender is feminine when second-person forms require agreement.")

        for ref in bundle.third_person_refs:
            hints.append(
                f"Third-person referent '{ref['referent']}' uses {ref['grammatical_gender']} grammatical agreement."
            )

        control_tags = {
            "speaker_gender": spk.value,
            "addressee_gender": addr.value,
            "neutral_preferred": "true" if bundle.speaker.neutral_preferred else "false",
        }
        return GenderConditioning(
            speaker_gender=spk,
            addressee_gender=addr,
            neutral_preferred=bundle.speaker.neutral_preferred,
            agreement_hints=hints,
            avoid_assumptions=bundle.speaker.neutral_preferred,
            control_tags=control_tags,
        )

    def audit_agreement(
        self,
        hinglish_text: str,
        expected_speaker_gender: GenderState,
    ) -> GenderAgreementReport:
        """Check whether a Roman Hinglish translation respects speaker grammatical gender."""
        text = hinglish_text.strip()
        male_hits: list[str] = []
        female_hits: list[str] = []

        # Skip first-person marker attribution if the sentence clearly starts with a 2nd/3rd-person subject
        if not _SECOND_OR_THIRD_SUBJECT_RE.search(text):
            for label, pat in _MASC_SELF_PATTERNS:
                if pat.search(text):
                    male_hits.append(label)
            for label, pat in _FEM_SELF_PATTERNS:
                if pat.search(text):
                    female_hits.append(label)

        if expected_speaker_gender in (GenderState.UNKNOWN, GenderState.AMBIGUOUS):
            if male_hits or female_hits:
                return GenderAgreementReport(
                    expected_speaker_gender=expected_speaker_gender.value,
                    detected_markers_male=male_hits,
                    detected_markers_female=female_hits,
                    status="unverified_unknown_gender",
                    details="Output contains gendered first-person markers while speaker gender is unknown/ambiguous.",
                )
            return GenderAgreementReport(
                expected_speaker_gender=expected_speaker_gender.value,
                status="neutral_or_unmarked",
                details="Output uses neutral or unmarked phrasing suitable for unknown/ambiguous speaker gender.",
            )

        if expected_speaker_gender == GenderState.MALE:
            if female_hits and not male_hits:
                return GenderAgreementReport(
                    expected_speaker_gender="male",
                    detected_markers_male=male_hits,
                    detected_markers_female=female_hits,
                    status="mismatch",
                    details=f"Expected masculine speaker agreement but detected feminine markers: {female_hits}",
                )
            if male_hits and female_hits:
                return GenderAgreementReport(
                    expected_speaker_gender="male",
                    detected_markers_male=male_hits,
                    detected_markers_female=female_hits,
                    status="mismatch",
                    details="Mixed masculine and feminine first-person agreement markers detected.",
                )
            if male_hits:
                return GenderAgreementReport(
                    expected_speaker_gender="male",
                    detected_markers_male=male_hits,
                    status="consistent",
                    details="Masculine first-person agreement matches expected speaker gender.",
                )
            return GenderAgreementReport(
                expected_speaker_gender="male",
                status="neutral_or_unmarked",
                details="No explicit gendered first-person markers required or detected.",
            )

        # expected_speaker_gender == GenderState.FEMALE
        if male_hits and not female_hits:
            return GenderAgreementReport(
                expected_speaker_gender="female",
                detected_markers_male=male_hits,
                detected_markers_female=female_hits,
                status="mismatch",
                details=f"Expected feminine speaker agreement but detected masculine markers: {male_hits}",
            )
        if male_hits and female_hits:
            return GenderAgreementReport(
                expected_speaker_gender="female",
                detected_markers_male=male_hits,
                detected_markers_female=female_hits,
                status="mismatch",
                details="Mixed masculine and feminine first-person agreement markers detected.",
            )
        if female_hits:
            return GenderAgreementReport(
                expected_speaker_gender="female",
                detected_markers_female=female_hits,
                status="consistent",
                details="Feminine first-person agreement matches expected speaker gender.",
            )
        return GenderAgreementReport(
            expected_speaker_gender="female",
            status="neutral_or_unmarked",
            details="No explicit gendered first-person markers required or detected.",
        )
