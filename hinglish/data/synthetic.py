"""Reproducible controlled synthetic Roman Hinglish dataset pipeline & quality gate.

Policy:
- Synthetic data is ALWAYS labeled source_type='synthetic' and provenance.origin_stage='generated'.
- Synthetic data is NEVER labeled as human-authored or human-reviewed.
- Designed around natural conversational, subtitle, anime-dialogue, emotional, gender-aware,
  idiomatic, and naturally-English-retaining Hinglish patterns — never random word replacement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from hinglish.data.schema import (
    CanonicalRecord,
    ContextType,
    OriginStage,
    Provenance,
    QualityStatus,
    SourceType,
    make_deterministic_id,
)
from hinglish.data.validate import validate_canonical_record
from hinglish.domain.models import GenderState
from hinglish.gender.grammar import GenderGrammarAnalyzer


@dataclass(slots=True)
class SyntheticQualityReport:
    total_generated: int
    passed_qc: int
    quarantined_qc: int
    category_counts: dict[str, int] = field(default_factory=dict)
    flag_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Hand-crafted seed blueprints (explicitly synthetic, covering all 13 priority domains)
_CONTROLLED_BLUEPRINTS: list[dict[str, Any]] = [
    # 1. Everyday conversation + multi-alternative support
    {
        "group_id": "synth_everyday_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "What are you doing?",
        "target_text": "Kya kar rahe ho?",
        "alternatives": ["Kya kar rahi ho?", "Kya chal raha hai?"],
        "tone": "casual",
        "emotion": "curious",
        "categories": ["everyday_conversation", "multi_alternative"],
    },
    {
        "group_id": "synth_everyday_02",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Are you kidding me?",
        "target_text": "Mazaak kar rahe ho kya?",
        "alternatives": ["Seriously? Mazaak chal raha hai kya?"],
        "tone": "informal",
        "emotion": "disbelief",
        "categories": ["everyday_conversation", "sarcasm_teasing", "multi_alternative"],
    },
    {
        "group_id": "synth_everyday_03",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "I don't care.",
        "target_text": "Mujhe farak nahi padta.",
        "alternatives": ["Mujhe koi farak nahi padta."],
        "tone": "blunt",
        "emotion": "indifferent",
        "categories": ["everyday_conversation", "emotional_expression"],
    },
    # 2. Arguments and confrontations
    {
        "group_id": "synth_confrontation_01",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "Don't mess with me.",
        "target_text": "Mere se panga mat lena.",
        "alternatives": ["Mujhse panga mat le."],
        "tone": "confrontational",
        "emotion": "angry",
        "categories": ["arguments_confrontations", "casual_slang"],
    },
    {
        "group_id": "synth_confrontation_02",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "Stop making excuses and tell me the truth.",
        "target_text": "Bahane banana band karo aur sach batao.",
        "tone": "firm",
        "emotion": "frustrated",
        "context_before": ["Wait, let me explain what happened."],
        "categories": ["arguments_confrontations", "subtitle_dialogue"],
    },
    # 3. Romantic dialogue + gender agreement
    {
        "group_id": "synth_romantic_01",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "You look beautiful.",
        "target_text": "Tum bahut beautiful lag rahi ho.",
        "addressee_gender": "female",
        "tone": "warm",
        "emotion": "affectionate",
        "categories": ["romantic_dialogue", "gender_agreement"],
    },
    {
        "group_id": "synth_romantic_02",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "I missed you so much today.",
        "target_text": "Aaj maine tumhe bahut miss kiya.",
        "tone": "warm",
        "emotion": "affectionate",
        "categories": ["romantic_dialogue", "emotional_expression"],
    },
    # 4. Anime-style dialogue (dramatic, character-driven)
    {
        "group_id": "synth_anime_01",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "No matter how strong you are, I won't back down!",
        "target_text": "Tum chahe jitne bhi strong kyun na ho, main peeche nahi hatunga!",
        "speaker_gender": "male",
        "tone": "determined",
        "emotion": "fierce",
        "context_before": ["Just give up already, you don't stand a chance."],
        "categories": ["anime_dialogue", "gender_agreement", "arguments_confrontations"],
    },
    {
        "group_id": "synth_anime_01",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "No matter how strong you are, I won't back down!",
        "target_text": "Tum chahe jitne bhi strong kyun na ho, main peeche nahi hatungi!",
        "speaker_gender": "female",
        "tone": "determined",
        "emotion": "fierce",
        "context_before": ["Just give up already, you don't stand a chance."],
        "categories": ["anime_dialogue", "gender_agreement", "arguments_confrontations"],
    },
    {
        "group_id": "synth_anime_02",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "That's impossible... nobody has ever survived that attack!",
        "target_text": "Ye impossible hai... us attack ke baad koi zinda nahi bacha!",
        "tone": "dramatic",
        "emotion": "shocked",
        "categories": ["anime_dialogue", "emotional_expression"],
    },
    # 5. Gender-dependent grammatical agreement pairs (male vs female)
    {
        "group_id": "synth_gender_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "I am tired after today's work.",
        "target_text": "Aaj ke kaam ke baad main thak gaya hoon.",
        "speaker_gender": "male",
        "tone": "casual",
        "emotion": "tired",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    {
        "group_id": "synth_gender_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "I am tired after today's work.",
        "target_text": "Aaj ke kaam ke baad main thak gayi hoon.",
        "speaker_gender": "female",
        "tone": "casual",
        "emotion": "tired",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    {
        "group_id": "synth_gender_02",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "I was thinking about what you said.",
        "target_text": "Jo tumne kaha tha, main usi ke baare mein soch raha tha.",
        "speaker_gender": "male",
        "tone": "reflective",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    {
        "group_id": "synth_gender_02",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "I was thinking about what you said.",
        "target_text": "Jo tumne kaha tha, main usi ke baare mein soch rahi thi.",
        "speaker_gender": "female",
        "tone": "reflective",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    {
        "group_id": "synth_gender_03",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Don't worry, I will handle it.",
        "target_text": "Tension mat lo, main sambhaal lunga.",
        "speaker_gender": "male",
        "tone": "reassuring",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    {
        "group_id": "synth_gender_03",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Don't worry, I will handle it.",
        "target_text": "Tension mat lo, main sambhaal lungi.",
        "speaker_gender": "female",
        "tone": "reassuring",
        "categories": ["gender_agreement", "everyday_conversation"],
    },
    # 6. Sarcasm & teasing
    {
        "group_id": "synth_sarcasm_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Oh great, another brilliant plan from you.",
        "target_text": "Waah, ek aur brilliant plan tumhari taraf se.",
        "tone": "sarcastic",
        "emotion": "amused",
        "categories": ["sarcasm_teasing", "character_patterns"],
    },
    {
        "group_id": "synth_sarcasm_02",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Look who finally decided to show up on time.",
        "target_text": "Dekho toh sahi, aaj kaun time pe aa gaya.",
        "tone": "teasing",
        "emotion": "playful",
        "categories": ["sarcasm_teasing", "everyday_conversation"],
    },
    # 7. Formal speech vs casual slang
    {
        "group_id": "synth_formal_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Please review the report before the evening meeting.",
        "target_text": "Please shaam ki meeting se pehle report review kar lijiye.",
        "tone": "formal",
        "categories": ["formal_speech", "english_retention"],
    },
    {
        "group_id": "synth_slang_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Chill out, man, it's not a big deal.",
        "target_text": "Chill kar yaar, itni badi baat nahi hai.",
        "tone": "casual",
        "categories": ["casual_slang", "everyday_conversation"],
    },
    # 8. Idioms & culturally dependent expressions (non-literal!)
    {
        "group_id": "synth_idiom_01",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "You're pulling my leg, right?",
        "target_text": "Tum mera mazaak uda rahe ho na?",
        "alternatives": ["Meri taang kheench rahe ho na?"],
        "tone": "playful",
        "categories": ["idioms_cultural", "sarcasm_teasing", "multi_alternative"],
    },
    {
        "group_id": "synth_idiom_02",
        "context_type": ContextType.SUBTITLE.value,
        "source_text": "He lost his cool during the argument.",
        "target_text": "Argument ke beech mein uska dimaag kharab ho gaya.",
        "alternatives": ["Argument ke dauraan woh aape se bahar ho gaya."],
        "tone": "narrative",
        "categories": ["idioms_cultural", "arguments_confrontations"],
    },
    # 9. English phrases that naturally remain unchanged in Hinglish
    {
        "group_id": "synth_unchanged_01",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "No way!",
        "target_text": "No way!",
        "alternatives": ["Hona hi nahi hai!", "Kya baat kar rahe ho!"],
        "tone": "casual",
        "emotion": "surprised",
        "categories": ["english_unchanged", "multi_alternative"],
    },
    {
        "group_id": "synth_unchanged_02",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Seriously?",
        "target_text": "Seriously?",
        "alternatives": ["Sach mein?"],
        "tone": "casual",
        "emotion": "skeptical",
        "categories": ["english_unchanged", "multi_alternative"],
    },
    {
        "group_id": "synth_unchanged_03",
        "context_type": ContextType.DIALOGUE.value,
        "source_text": "Good luck!",
        "target_text": "Good luck!",
        "alternatives": ["All the best!"],
        "tone": "friendly",
        "categories": ["english_unchanged"],
    },
    # 10. Context-dependent & character-specific dialogue continuity (multi-turn mini-scene)
    {
        "group_id": "synth_scene_office_01",
        "context_type": ContextType.SUBTITLE.value,
        "sequence_index": 1,
        "source_text": "Did you push the latest build before the deadline?",
        "target_text": "Kya tumne deadline se pehle latest build push kar diya?",
        "tone": "urgent",
        "context_after": ["Almost done, just fixing one bug."],
        "categories": ["subtitle_dialogue", "english_retention", "context_dependent"],
    },
    {
        "group_id": "synth_scene_office_01",
        "context_type": ContextType.SUBTITLE.value,
        "sequence_index": 2,
        "source_text": "Almost done, just fixing one last bug.",
        "target_text": "Bas hone hi wala hai, ek aakhiri bug fix kar raha hoon.",
        "speaker_gender": "male",
        "tone": "focused",
        "context_before": ["Did you push the latest build before the deadline?"],
        "categories": ["subtitle_dialogue", "english_retention", "gender_agreement", "context_dependent"],
    },
    {
        "group_id": "synth_scene_office_01",
        "context_type": ContextType.SUBTITLE.value,
        "sequence_index": 3,
        "source_text": "Hurry up, the client call starts in five minutes.",
        "target_text": "Jaldi karo, paanch minute mein client call start hone wali hai.",
        "tone": "urgent",
        "context_before": ["Almost done, just fixing one last bug."],
        "categories": ["subtitle_dialogue", "english_retention", "context_dependent"],
    },
]


def quality_check_synthetic_record(record: CanonicalRecord) -> tuple[bool, list[str], list[str]]:
    """Run core validation + synthetic-specific gender & naturalness quality gates."""
    outcome = validate_canonical_record(record)
    flags = list(outcome.rejection_reasons)
    warnings = list(outcome.warnings)

    # Enforce strict provenance labeling for synthetic records
    if record.source_type != SourceType.SYNTHETIC.value:
        flags.append("synthetic_missing_source_type_tag")
    if record.provenance.origin_stage != OriginStage.GENERATED.value:
        flags.append("synthetic_missing_generated_stage")
    if record.quality_status in (QualityStatus.HUMAN_REVIEWED.value, QualityStatus.GOLD.value):
        flags.append("synthetic_cannot_auto_claim_human_reviewed")

    # Verify gender grammatical agreement if speaker_gender is explicitly labeled
    spk_gender = record.provenance.speaker_gender
    if spk_gender in ("male", "female"):
        analyzer = GenderGrammarAnalyzer()
        rep = analyzer.audit_agreement(record.target_text, GenderState(spk_gender))
        if rep.status == "mismatch":
            flags.append(f"synthetic_gender_grammar_mismatch:{rep.details}")

    return len(flags) == 0, flags, warnings


def generate_controlled_synthetic_batch(
    max_records: int | None = None,
) -> tuple[list[CanonicalRecord], list[dict[str, Any]], SyntheticQualityReport]:
    """Generate a reproducible, quality-gated synthetic batch strictly marked as synthetic."""
    items = _CONTROLLED_BLUEPRINTS[:max_records] if max_records is not None else _CONTROLLED_BLUEPRINTS

    passed: list[CanonicalRecord] = []
    quarantined: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    flag_counts: dict[str, int] = {}

    for idx, bp in enumerate(items, start=1):
        orig_id = f"synth_v1_{idx:04d}"
        rec = CanonicalRecord(
            id=make_deterministic_id("project_synthetic_v1", orig_id),
            source_text=bp["source_text"],
            target_text=bp["target_text"],
            source_language="en",
            target_language="hi-Latn",
            source_dataset="project_synthetic_v1",
            source_type=SourceType.SYNTHETIC.value,
            context_type=bp.get("context_type", ContextType.DIALOGUE.value),
            speaker=None,  # Never fabricate character identities
            addressee=None,
            emotion=bp.get("emotion"),
            tone=bp.get("tone"),
            license="project-internal-synthetic",
            quality_status=QualityStatus.UNREVIEWED.value,
            split=None,
            provenance=Provenance(
                original_id=orig_id,
                original_split=None,
                source_url="internal://scripts/generate_synthetic.py",
                origin_stage=OriginStage.GENERATED.value,
                group_id=bp["group_id"],
                domain="conversational_subtitle_seed",
                sequence_index=bp.get("sequence_index"),
                context_before=list(bp.get("context_before", [])),
                context_after=list(bp.get("context_after", [])),
                speaker_gender=bp.get("speaker_gender"),
                addressee_gender=bp.get("addressee_gender"),
                alternatives=list(bp.get("alternatives", [])),
                category_tags=list(bp.get("categories", [])),
            ),
        )

        ok, flags, warnings = quality_check_synthetic_record(rec)
        if ok:
            rec.quality_status = QualityStatus.CLEANED.value
            passed.append(rec)
            for c in rec.provenance.category_tags:
                cat_counts[c] = cat_counts.get(c, 0) + 1
        else:
            for f in flags:
                flag_counts[f] = flag_counts.get(f, 0) + 1
            q_rec = rec.to_dict()
            q_rec["quality_status"] = QualityStatus.QUARANTINED.value
            quarantined.append(
                {
                    "quarantine_stage": "synthetic_qc",
                    "rejection_reasons": flags,
                    "warnings": warnings,
                    "record": q_rec,
                }
            )

    report = SyntheticQualityReport(
        total_generated=len(items),
        passed_qc=len(passed),
        quarantined_qc=len(quarantined),
        category_counts=dict(sorted(cat_counts.items())),
        flag_counts=dict(sorted(flag_counts.items())),
    )
    return passed, quarantined, report
