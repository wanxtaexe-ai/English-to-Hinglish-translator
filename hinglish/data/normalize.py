"""Safe Unicode, whitespace, and punctuation normalization preserving dialogue formatting."""

from __future__ import annotations

import re
import unicodedata

from hinglish.data.schema import CanonicalRecord, OriginStage

# Invisible / zero-width / bidi control characters that corrupt tokenization
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")

# Tokenized punctuation spacing artifacts common in TOP / Moses-style corpora:
# e.g., "9 : 30 am", "11 pm ?", "hello , world !"
_TIME_COLON_RE = re.compile(r"(\d)\s+:\s+(\d)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([?!,.;:])(?=\s|$)")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]}])")
_CONTRACTION_SPACE_RE = re.compile(r"\b([A-Za-z]+)\s+'\s*(s|t|m|re|ve|ll|d)\b")

_SMART_PUNCT_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def normalize_text(text: str, repair_tokenized_punct: bool = True) -> str:
    """Safely normalize Unicode & whitespace while preserving dialogue formatting and punctuation."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = _CONTROL_CHAR_RE.sub(" ", out)
    out = out.translate(_SMART_PUNCT_TABLE)

    # Preserve intentional multi-line dialogue structure (e.g., dual-speaker subtitle cues)
    lines = out.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    norm_lines: list[str] = []
    for ln in lines:
        s = _MULTI_SPACE_RE.sub(" ", ln).strip()
        if not s:
            continue
        if repair_tokenized_punct:
            s = _TIME_COLON_RE.sub(r"\1:\2", s)
            s = _CONTRACTION_SPACE_RE.sub(r"\1'\2", s)
            s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
            s = _SPACE_AFTER_OPEN_RE.sub(r"\1", s)
            s = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", s)
            s = _MULTI_SPACE_RE.sub(" ", s).strip()
        norm_lines.append(s)

    return "\n".join(norm_lines)


def normalize_record(
    record: CanonicalRecord,
    repair_tokenized_punct: bool = True,
) -> tuple[CanonicalRecord, bool]:
    """Return a normalized copy of `record` and whether text changed."""
    new_src = normalize_text(record.source_text, repair_tokenized_punct=repair_tokenized_punct)
    new_tgt = normalize_text(record.target_text, repair_tokenized_punct=repair_tokenized_punct)
    changed = (new_src != record.source_text) or (new_tgt != record.target_text)

    prov = record.provenance
    new_alts = [normalize_text(a, repair_tokenized_punct=repair_tokenized_punct) for a in prov.alternatives]
    new_before = [normalize_text(c, repair_tokenized_punct=repair_tokenized_punct) for c in prov.context_before]
    new_after = [normalize_text(c, repair_tokenized_punct=repair_tokenized_punct) for c in prov.context_after]

    origin_stage = prov.origin_stage
    if changed and origin_stage == OriginStage.ORIGINAL.value:
        origin_stage = OriginStage.TRANSFORMED.value

    updated = CanonicalRecord(
        id=record.id,
        source_text=new_src,
        target_text=new_tgt,
        source_language=record.source_language,
        target_language=record.target_language,
        source_dataset=record.source_dataset,
        source_type=record.source_type,
        context_type=record.context_type,
        speaker=normalize_text(record.speaker, False) if record.speaker else None,
        addressee=normalize_text(record.addressee, False) if record.addressee else None,
        emotion=record.emotion,
        tone=record.tone,
        license=record.license,
        quality_status=record.quality_status,
        split=record.split,
        provenance=type(prov)(
            original_id=prov.original_id,
            original_split=prov.original_split,
            source_url=prov.source_url,
            origin_stage=origin_stage,
            group_id=prov.group_id,
            domain=prov.domain,
            sequence_index=prov.sequence_index,
            timestamp_start=prov.timestamp_start,
            timestamp_end=prov.timestamp_end,
            context_before=new_before,
            context_after=new_after,
            speaker_gender=prov.speaker_gender,
            addressee_gender=prov.addressee_gender,
            alternatives=[a for a in new_alts if a],
            category_tags=list(prov.category_tags),
        ),
    )
    return updated, changed
