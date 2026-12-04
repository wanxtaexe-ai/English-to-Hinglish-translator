"""Dataset schema validation, cleaning, grouped splitting, and training formatters."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hinglish.domain.models import GenderState, SlangLevel, StyleMode

# Devanagari Unicode block (\u0900-\u097F) and common Indic blocks that violate Roman Hinglish script
_NON_ROMAN_INDIC_RE = re.compile(r"[\u0900-\u0D7F]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

_VALID_GENDERS = {g.value for g in GenderState}
_VALID_STYLES = {s.value for s in StyleMode}
_VALID_SLANG = {s.value for s in SlangLevel}


def is_roman_script_pure(text: str) -> bool:
    """Return True if text contains Latin script and ZERO Devanagari/Indic characters."""
    if not text or not text.strip():
        return False
    if _NON_ROMAN_INDIC_RE.search(text):
        return False
    return bool(_LATIN_LETTER_RE.search(text))


@dataclass(slots=True)
class DatasetRecord:
    record_id: str
    group_id: str
    source_en: str
    target_hinglish: str
    speaker_gender: str = "unknown"
    addressee_gender: str = "unknown"
    style: str = "adaptive"
    slang: str = "balanced"
    emotion: str = ""
    context_summary: str = ""
    previous_turns: list[str] = field(default_factory=list)
    keep_english_terms: list[str] = field(default_factory=list)
    source_attribution: str = ""
    verified_by_human: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetRecord":
        return cls(
            record_id=str(raw.get("record_id", "")),
            group_id=str(raw.get("group_id", "")),
            source_en=str(raw.get("source_en", "")),
            target_hinglish=str(raw.get("target_hinglish", "")),
            speaker_gender=str(raw.get("speaker_gender", "unknown")).lower(),
            addressee_gender=str(raw.get("addressee_gender", "unknown")).lower(),
            style=str(raw.get("style", "adaptive")).lower(),
            slang=str(raw.get("slang", "balanced")).lower(),
            emotion=str(raw.get("emotion", "")),
            context_summary=str(raw.get("context_summary", "")),
            previous_turns=list(raw.get("previous_turns", []) or []),
            keep_english_terms=list(raw.get("keep_english_terms", []) or []),
            source_attribution=str(raw.get("source_attribution", "")),
            verified_by_human=bool(raw.get("verified_by_human", False)),
        )


@dataclass(slots=True)
class ValidationReport:
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: str | Path) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            records.append(DatasetRecord.from_dict(raw))
    return records


def save_jsonl(records: list[DatasetRecord] | list[dict[str, Any]], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in records:
            obj = item.to_dict() if isinstance(item, DatasetRecord) else item
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def validate_records(records: list[DatasetRecord]) -> ValidationReport:
    errors: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    valid = 0
    dups = 0

    for idx, rec in enumerate(records):
        rec_errors: list[str] = []
        src = rec.source_en.strip()
        tgt = rec.target_hinglish.strip()

        if not rec.record_id.strip():
            rec_errors.append("missing record_id")
        if not rec.group_id.strip():
            rec_errors.append("missing group_id (required for leak-free splitting)")
        if not src:
            rec_errors.append("empty source_en")
        if not tgt:
            rec_errors.append("empty target_hinglish")
        elif not is_roman_script_pure(tgt):
            rec_errors.append("target_hinglish violates Roman script purity (contains Indic/Devanagari or lacks Latin letters)")

        if rec.speaker_gender not in _VALID_GENDERS:
            rec_errors.append(f"invalid speaker_gender: {rec.speaker_gender}")
        if rec.addressee_gender not in _VALID_GENDERS:
            rec_errors.append(f"invalid addressee_gender: {rec.addressee_gender}")
        if rec.style not in _VALID_STYLES:
            rec_errors.append(f"invalid style: {rec.style}")
        if rec.slang not in _VALID_SLANG:
            rec_errors.append(f"invalid slang: {rec.slang}")

        if src and tgt:
            ratio = len(tgt) / max(1, len(src))
            if ratio < 0.2 or ratio > 5.0:
                rec_errors.append(f"suspicious target/source length ratio: {ratio:.2f}")

        dedup_key = (src.lower(), tgt.lower(), rec.speaker_gender)
        if dedup_key in seen_keys:
            dups += 1
            rec_errors.append("duplicate (source_en, target_hinglish, speaker_gender)")
        else:
            seen_keys.add(dedup_key)

        if rec_errors:
            errors.append({"index": idx, "record_id": rec.record_id, "issues": rec_errors})
        else:
            valid += 1

    return ValidationReport(
        total_records=len(records),
        valid_records=valid,
        invalid_records=len(records) - valid,
        duplicate_records=dups,
        errors=errors,
    )


def clean_and_deduplicate(records: list[DatasetRecord]) -> list[DatasetRecord]:
    cleaned: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    for rec in records:
        src = " ".join(rec.source_en.split())
        tgt = " ".join(rec.target_hinglish.split())
        if not src or not tgt or not is_roman_script_pure(tgt):
            continue
        if rec.speaker_gender not in _VALID_GENDERS or rec.addressee_gender not in _VALID_GENDERS:
            continue
        key = (src.lower(), tgt.lower(), rec.speaker_gender)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            DatasetRecord(
                record_id=rec.record_id.strip() or f"rec_{len(cleaned) + 1}",
                group_id=rec.group_id.strip() or "default_group",
                source_en=src,
                target_hinglish=tgt,
                speaker_gender=rec.speaker_gender,
                addressee_gender=rec.addressee_gender,
                style=rec.style if rec.style in _VALID_STYLES else "adaptive",
                slang=rec.slang if rec.slang in _VALID_SLANG else "balanced",
                emotion=rec.emotion.strip(),
                context_summary=rec.context_summary.strip(),
                previous_turns=[" ".join(t.split()) for t in rec.previous_turns if t.strip()],
                keep_english_terms=[t.strip() for t in rec.keep_english_terms if t.strip()],
                source_attribution=rec.source_attribution.strip(),
                verified_by_human=rec.verified_by_human,
            )
        )
    return cleaned


def grouped_split(
    records: list[DatasetRecord],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[DatasetRecord]]:
    """Deterministic split grouped by `group_id` so episodes/conversations never leak across splits."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")

    buckets: dict[str, list[DatasetRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        digest = hashlib.sha256(f"{seed}:{rec.group_id}".encode("utf-8")).digest()
        frac = int.from_bytes(digest[:4], "big") / float(2**32)
        if frac < test_ratio:
            buckets["test"].append(rec)
        elif frac < test_ratio + val_ratio:
            buckets["val"].append(rec)
        else:
            buckets["train"].append(rec)
    return buckets


def format_for_training(
    record: DatasetRecord, format_type: str = "instruction"
) -> dict[str, str]:
    """Format a validated record into consistent model input/target pairs."""
    lines = [
        "[TASK] Translate English to natural Roman Hinglish (Latin script only).",
        (
            f"[CONTROLS] style={record.style} script=roman slang={record.slang} "
            f"speaker_gender={record.speaker_gender} addressee_gender={record.addressee_gender}"
        ),
    ]
    if record.emotion:
        lines.append(f"[EMOTION] {record.emotion}")
    if record.context_summary:
        lines.append(f"[CONTEXT] {record.context_summary}")
    if record.keep_english_terms:
        lines.append("[KEEP_ENGLISH] " + ", ".join(record.keep_english_terms))
    if record.previous_turns:
        lines.append("[IMMEDIATE_DIALOGUE]")
        for turn in record.previous_turns[-4:]:
            lines.append(f"  - {turn}")
    lines.append(f"[SOURCE_EN] {record.source_en}")
    prompt = "\n".join(lines)

    if format_type == "seq2seq":
        return {"input_text": prompt, "target_text": record.target_hinglish}
    return {
        "prompt": prompt,
        "completion": record.target_hinglish,
        "text": f"{prompt}\n[TARGET_HINGLISH] {record.target_hinglish}",
    }
