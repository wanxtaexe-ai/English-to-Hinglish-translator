"""Canonical English -> Roman Hinglish (hi-Latn) dataset schema & verified registry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator


class AuditStatus(str, Enum):
    APPROVED = "APPROVED"
    APPROVED_WITH_RESTRICTIONS = "APPROVED_WITH_RESTRICTIONS"
    RESEARCH_ONLY = "RESEARCH_ONLY"
    REJECTED = "REJECTED"
    UNVERIFIED = "UNVERIFIED"


class SourceType(str, Enum):
    HUMAN = "human"
    SYNTHETIC = "synthetic"
    TRANSFORMED = "transformed"


class OriginStage(str, Enum):
    ORIGINAL = "original"
    TRANSFORMED = "transformed"
    GENERATED = "generated"


class ContextType(str, Enum):
    SENTENCE = "sentence"
    DIALOGUE = "dialogue"
    SUBTITLE = "subtitle"
    QUERY = "query"


class QualityStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    CLEANED = "cleaned"
    HUMAN_REVIEWED = "human_reviewed"
    GOLD = "gold"
    QUARANTINED = "quarantined"


VALID_SPLITS = frozenset({"train", "validation", "test"})


@dataclass(slots=True)
class DatasetMetadata:
    key: str
    name: str
    source_url: str
    organization: str
    license: str
    audit_status: AuditStatus
    translation_direction: str
    script_type: str
    human_or_synthetic: str
    reported_rows: int | None
    sandbox_downloadable: bool
    import_allowed_by_default: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["audit_status"] = self.audit_status.value
        return d


# Verified metadata from docs/DATASET_AUDIT.md — never invent licenses or approvals.
DATASET_REGISTRY: dict[str, DatasetMetadata] = {
    "findnitai_english_to_hinglish": DatasetMetadata(
        key="findnitai_english_to_hinglish",
        name="findnitai/english-to-hinglish",
        source_url="https://huggingface.co/datasets/findnitai/english-to-hinglish",
        organization="findnitai (Hugging Face community aggregator)",
        license="CONFLICTING (declared Apache-2.0; aggregates CC-BY-SA-3.0, GFDL, CC-BY-4.0, IIT-B NC)",
        audit_status=AuditStatus.REJECTED,
        translation_direction="mixed (en->hi-Latn + reversed PHINC hi-Latn->en)",
        script_type="mostly Roman with Devanagari punctuation leaks",
        human_or_synthetic="mixed; source=1 flag unreliable (contains MT artifacts)",
        reported_rows=189102,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Rejected for direct bulk import; acquire verified upstream sources individually.",
    ),
    "cmu_hinglish_dog": DatasetMetadata(
        key="cmu_hinglish_dog",
        name="CMU Hinglish DoG (festvox/cmu_hinglish_dog)",
        source_url="https://huggingface.co/datasets/festvox/cmu_hinglish_dog",
        organization="Carnegie Mellon University (Prof. Alan W. Black group)",
        license="CC-BY-SA-3.0; GFDL (card body incomplete; verify ShareAlike obligations)",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en<->hi-Latn",
        script_type="Roman Hinglish (hi-Latn)",
        human_or_synthetic="crowdsourced with noisy MT-like rows requiring filtering",
        reported_rows=9962,
        sandbox_downloadable=False,
        import_allowed_by_default=True,
        notes="Multi-turn movie dialogue context. Requires external download (HF blocked in sandbox) + CC-BY-SA-3.0 compliance + strict cleaning.",
    ),
    "wmt22_mixmt": DatasetMetadata(
        key="wmt22_mixmt",
        name="WMT 2022 MixMT Shared Task",
        source_url="https://www.statmt.org/wmt22/code-mixed-translation-task.html",
        organization="Vivek Srivastava (TCS Research) & Mayank Singh (IIT Gandhinagar)",
        license="UNSPECIFIED_SHARED_TASK (inherits HinGE/IIT-B NC lineage & PHINC CC-BY-4.0)",
        audit_status=AuditStatus.RESEARCH_ONLY,
        translation_direction="Subtask 1: (en+hi-Deva)->hi-Latn; Subtask 2: hi-Latn->en",
        script_type="Roman Hinglish target (Subtask 1)",
        human_or_synthetic="separated human + rule-based synthetic",
        reported_rows=None,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Research benchmark only; Google Drive/Zenodo blocked in sandbox.",
    ),
    "calcs2021_lince": DatasetMetadata(
        key="calcs2021_lince",
        name="CALCS 2021 / LinCE MT (eng-hinglish)",
        source_url="https://arxiv.org/abs/2202.09625",
        organization="University of Houston (RiTUAL Lab) & Meta AI",
        license="Research-Only (LinCE portal terms; wraps CMU Hinglish DoG)",
        audit_status=AuditStatus.RESEARCH_ONLY,
        translation_direction="en->hi-Latn",
        script_type="Roman Hinglish (hi-Latn)",
        human_or_synthetic="100% derived from CMU Hinglish DoG (8,060 train / 942-960 dev-test; 519 exact train duplicates)",
        reported_rows=9962,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Verified 100% duplicate of festvox/cmu_hinglish_dog (arXiv:2202.09625 Sec. 4.1) stripped of conversation context metadata. 0 new unique rows.",
    ),
    "hinge": DatasetMetadata(
        key="hinge",
        name="HinGE (LingoIITGN/HinGE, Eval4NLP 2021)",
        source_url="https://huggingface.co/datasets/LingoIITGN/HinGE",
        organization="Vivek Srivastava (TCS Research) & Mayank Singh (IIT Gandhinagar)",
        license="CONFLICT: HF card declares CC-BY-4.0, but English/Hindi source sentences come verbatim from IITB Parallel Corpus (CC-BY-NC-4.0)",
        audit_status=AuditStatus.RESEARCH_ONLY,
        translation_direction="(en+hi-Deva)->hi-Latn",
        script_type="Roman Hinglish (hi-Latn) target; Devanagari Hindi + English sources",
        human_or_synthetic="1,976 pairs: 4,803 human Hinglish refs + 3,952 rule-based synthetic (WAC/PAC) with 1-10 ratings",
        reported_rows=1976,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="File HinGE.csv (1.59 MB, 9 cols). Unresolved IITB CC-BY-NC-4.0 upstream conflict + formal govt/UI/judicial domain. Research benchmark only.",
    ),
    "phinc": DatasetMetadata(
        key="phinc",
        name="PHINC (LingoIITGN/PHINC)",
        source_url="https://huggingface.co/datasets/LingoIITGN/PHINC",
        organization="Lingo Research Group, IIT Gandhinagar",
        license="CC-BY-4.0",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="hi-Latn->en (REVERSE of target direction!)",
        script_type="Roman Hinglish source -> English target",
        human_or_synthetic="13,738 human-authored tweets + human English translations (54 annotators)",
        reported_rows=13738,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="File PHINC.csv (2.13 MB, 2 cols: Sentence, English_Translation; Zenodo md5:8d423e1a34abf6a936c79fe7aa0727d6). DO NOT reverse into En->Hinglish training data. Lexicon & pattern analysis only.",
    ),
    "mendeley_hinglish_v3": DatasetMetadata(
        key="mendeley_hinglish_v3",
        name="Mendeley Hinglish Language Corpus v3 (10.17632/vdtcp2yt9n.3)",
        source_url="https://data.mendeley.com/datasets/vdtcp2yt9n/3",
        organization="Puneet Arora (Mendeley Data)",
        license="CC-BY-4.0",
        audit_status=AuditStatus.REJECTED,
        translation_direction="unpaired_monolingual_noisy (NOT aligned en->hi-Latn; includes 508 KB Bhojpuri file)",
        script_type="Mixed Roman + Devanagari + Perso-Arabic/Urdu + Markdown/LLM prompts",
        human_or_synthetic="Unlabeled mix of LLM outputs (ChatGPT/Gemini/Claude/Groq/DeepSeek) and claimed manual text; zero separation",
        reported_rows=None,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="File-level audit rejected all 8 txt files: verbatim duplicate files (HinglishData7==Hinglish_Dataset5), literal prompt artifacts, markdown bolding, inline glosses, Devanagari/Urdu leaks, and Bhojpuri.",
    ),
    "hinglish_top_human": DatasetMetadata(
        key="hinglish_top_human",
        name="Google Research Hinglish-TOP (Human Annotated Data)",
        source_url="https://github.com/google-research-datasets/Hinglish-TOP-Dataset",
        organization="Google Research",
        license="Apache-2.0",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en->hi-Latn",
        script_type="Roman Hinglish (hi-Latn)",
        human_or_synthetic="human-annotated (10,896 raw rows strictly separated from 170K synthetic CST5 file)",
        reported_rows=10896,
        sandbox_downloadable=True,
        import_allowed_by_default=True,
        notes="Verified Apache-2.0, directly downloadable from GitHub (~3.15 MB). Restriction: task-oriented voice-assistant domain, not movie/anime dialogue.",
    ),
    "comi_lingua": DatasetMetadata(
        key="comi_lingua",
        name="COMI-LINGUA (EMNLP 2025)",
        source_url="https://github.com/lingo-iitgn/COMI-LINGUA",
        organization="Lingo Research Group, IIT Gandhinagar",
        license="DISCREPANCY (GitHub/badge CC-BY-SA-4.0 vs README CC-BY-4.0)",
        audit_status=AuditStatus.UNVERIFIED,
        translation_direction="news Devanagari+English -> English / formal Romanized Hindi",
        script_type="mixed Devanagari source + formal Romanized Hindi",
        human_or_synthetic="LLM-generated (Llama 3.3 70B) + manually refined",
        reported_rows=181463,
        sandbox_downloadable=True,
        import_allowed_by_default=False,
        notes="License discrepancy + formal news register; not approved for conversational subtitle training.",
    ),
    "project_synthetic_v1": DatasetMetadata(
        key="project_synthetic_v1",
        name="Project Controlled Synthetic Hinglish v1",
        source_url="internal://scripts/generate_synthetic.py",
        organization="English-to-Hinglish-translator project",
        license="project-internal-synthetic",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en->hi-Latn",
        script_type="Roman Hinglish (hi-Latn)",
        human_or_synthetic="synthetic (controlled dialogue/subtitle/gender/idiom templates)",
        reported_rows=None,
        sandbox_downloadable=True,
        import_allowed_by_default=True,
        notes="Strictly tagged source_type='synthetic' and origin_stage='generated'; never counted as human-authored or human-reviewed.",
    ),
    "opus_tatoeba_en_hi": DatasetMetadata(
        key="opus_tatoeba_en_hi",
        name="OPUS Tatoeba en-hi (v2026-07-08)",
        source_url="https://opus.nlpl.eu/Tatoeba/en&hi/v2026-07-08/Tatoeba",
        organization="Tatoeba / OPUS",
        license="CC BY 2.0 FR",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en->hi-Deva (semantic/grammar backbone; requires Hindi->Roman Hinglish bridge, NOT direct target)",
        script_type="English -> Devanagari Hindi",
        human_or_synthetic="human-authored community translations (~11,201 pairs)",
        reported_rows=11201,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Audited in docs/NEXT_DATA_SOURCES.md (Cat 2). Commercial-safe CC BY 2.0 FR with attribution; blocked by sandbox egress.",
    ),
    "ai4bharat_bpcc_h_daily": DatasetMetadata(
        key="ai4bharat_bpcc_h_daily",
        name="AI4Bharat BPCC-H-Daily (hin_Deva)",
        source_url="https://huggingface.co/datasets/ai4bharat/BPCC",
        organization="AI4Bharat (IIT Madras)",
        license="CC-BY-4.0",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en->hi-Deva (newly created human conversational pairs; exclude BPCC-Mined)",
        script_type="English -> Devanagari Hindi",
        human_or_synthetic="human-translated conversational pairs",
        reported_rows=None,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Audited in docs/NEXT_DATA_SOURCES.md (Cat 2). Gated HF download; never mix BPCC-Mined web-mined splits.",
    ),
    "ai4bharat_in22_conv": DatasetMetadata(
        key="ai4bharat_in22_conv",
        name="AI4Bharat IN22-Conv (hin_Deva)",
        source_url="https://huggingface.co/datasets/ai4bharat/IN22-Conv",
        organization="AI4Bharat (IIT Madras)",
        license="CC-BY-4.0",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="en->hi-Deva (HELD-OUT EVALUATION ONLY — NEVER MERGE INTO TRAINING)",
        script_type="English -> Devanagari Hindi",
        human_or_synthetic="1,503 multi-turn human conversational benchmark sentences",
        reported_rows=1503,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Audited in docs/NEXT_DATA_SOURCES.md (Cat 2). Strictly held-out evaluation benchmark only.",
    ),
    "google_dakshina_hi": DatasetMetadata(
        key="google_dakshina_hi",
        name="Google Research Dakshina v1.0 (Hindi)",
        source_url="https://github.com/google-research-datasets/dakshina",
        organization="Google Research",
        license="CC BY-SA 4.0",
        audit_status=AuditStatus.APPROVED_WITH_RESTRICTIONS,
        translation_direction="hi-Deva<->hi-Latn (Romanization spelling-variant calibration lexicon; NOT en->hi-Latn MT)",
        script_type="Devanagari Hindi <-> human Romanized Hindi (10,000 sentences + lexicon)",
        human_or_synthetic="human-romanized Wikipedia sentences + spelling frequency lexicon",
        reported_rows=10000,
        sandbox_downloadable=False,
        import_allowed_by_default=False,
        notes="Audited in docs/NEXT_DATA_SOURCES.md (Cat 3). Used strictly for Romanization variant calibration.",
    ),
}


@dataclass(slots=True)
class Provenance:
    original_id: str | None = None
    original_split: str | None = None
    source_url: str | None = None
    origin_stage: str = OriginStage.ORIGINAL.value
    group_id: str | None = None
    domain: str | None = None
    sequence_index: int | None = None
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    context_before: list[str] = field(default_factory=list)
    context_after: list[str] = field(default_factory=list)
    speaker_gender: str | None = None
    addressee_gender: str | None = None
    alternatives: list[str] = field(default_factory=list)
    category_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Provenance":
        if not raw:
            return cls()
        return cls(
            original_id=raw.get("original_id"),
            original_split=raw.get("original_split"),
            source_url=raw.get("source_url"),
            origin_stage=str(raw.get("origin_stage") or OriginStage.ORIGINAL.value),
            group_id=raw.get("group_id"),
            domain=raw.get("domain"),
            sequence_index=raw.get("sequence_index"),
            timestamp_start=raw.get("timestamp_start"),
            timestamp_end=raw.get("timestamp_end"),
            context_before=list(raw.get("context_before") or []),
            context_after=list(raw.get("context_after") or []),
            speaker_gender=raw.get("speaker_gender"),
            addressee_gender=raw.get("addressee_gender"),
            alternatives=list(raw.get("alternatives") or []),
            category_tags=list(raw.get("category_tags") or []),
        )


@dataclass(slots=True)
class CanonicalRecord:
    """Canonical schema for all English -> Roman Hinglish dataset entries."""

    id: str
    source_text: str
    target_text: str
    source_language: str = "en"
    target_language: str = "hi-Latn"
    source_dataset: str = ""
    source_type: str = SourceType.HUMAN.value
    context_type: str = ContextType.SENTENCE.value
    speaker: str | None = None
    addressee: str | None = None
    emotion: str | None = None
    tone: str | None = None
    license: str = "unverified"
    quality_status: str = QualityStatus.UNREVIEWED.value
    split: str | None = None
    provenance: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_text": self.source_text,
            "target_text": self.target_text,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "source_dataset": self.source_dataset,
            "source_type": self.source_type,
            "context_type": self.context_type,
            "speaker": self.speaker,
            "addressee": self.addressee,
            "emotion": self.emotion,
            "tone": self.tone,
            "license": self.license,
            "quality_status": self.quality_status,
            "split": self.split,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CanonicalRecord":
        return cls(
            id=str(raw["id"]),
            source_text=str(raw.get("source_text", "")),
            target_text=str(raw.get("target_text", "")),
            source_language=str(raw.get("source_language", "en")),
            target_language=str(raw.get("target_language", "hi-Latn")),
            source_dataset=str(raw.get("source_dataset", "")),
            source_type=str(raw.get("source_type", SourceType.HUMAN.value)),
            context_type=str(raw.get("context_type", ContextType.SENTENCE.value)),
            speaker=raw.get("speaker"),
            addressee=raw.get("addressee"),
            emotion=raw.get("emotion"),
            tone=raw.get("tone"),
            license=str(raw.get("license", "unverified")),
            quality_status=str(raw.get("quality_status", QualityStatus.UNREVIEWED.value)),
            split=raw.get("split"),
            provenance=Provenance.from_dict(raw.get("provenance")),
        )

    def validate_schema(self) -> list[str]:
        issues: list[str] = []
        if not self.id.strip():
            issues.append("missing_id")
        if self.source_language != "en":
            issues.append(f"invalid_source_language:{self.source_language}")
        if self.target_language != "hi-Latn":
            issues.append(f"invalid_target_language:{self.target_language}")
        if not self.source_dataset.strip():
            issues.append("missing_source_dataset")
        if self.source_type not in {s.value for s in SourceType}:
            issues.append(f"invalid_source_type:{self.source_type}")
        if self.context_type not in {c.value for c in ContextType}:
            issues.append(f"invalid_context_type:{self.context_type}")
        if self.quality_status not in {q.value for q in QualityStatus}:
            issues.append(f"invalid_quality_status:{self.quality_status}")
        if self.split is not None and self.split not in VALID_SPLITS:
            issues.append(f"invalid_split:{self.split}")
        if self.provenance.origin_stage not in {o.value for o in OriginStage}:
            issues.append(f"invalid_origin_stage:{self.provenance.origin_stage}")
        if not self.license.strip():
            issues.append("missing_license")
        # Never allow synthetic data to masquerade as human-authored
        if self.provenance.origin_stage == OriginStage.GENERATED.value and self.source_type == SourceType.HUMAN.value:
            issues.append("synthetic_labeled_as_human")
        return issues


def make_deterministic_id(source_dataset: str, original_id: str) -> str:
    digest = hashlib.sha256(f"{source_dataset}:{original_id}".encode("utf-8")).hexdigest()[:12]
    safe_ds = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in source_dataset.lower())
    return f"{safe_ds}_{digest}"


def iter_canonical_jsonl(path: str | Path) -> Iterator[CanonicalRecord]:
    """Stream canonical JSONL records line-by-line with O(1) memory."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
            yield CanonicalRecord.from_dict(raw)


def write_canonical_jsonl(
    records: Iterable[CanonicalRecord], path: str | Path
) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def append_quarantine_jsonl(
    records: Iterable[dict[str, Any]], path: str | Path
) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for item in records:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count
