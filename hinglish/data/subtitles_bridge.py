"""Subtitle (SRT/VTT) to canonical sequence-aware dataset bridge."""

from __future__ import annotations

from typing import Iterable

from hinglish.data.schema import (
    CanonicalRecord,
    ContextType,
    OriginStage,
    Provenance,
    QualityStatus,
    SourceType,
    make_deterministic_id,
)
from hinglish.subtitles.processor import iter_subtitle_cues


def subtitle_pairs_to_canonical_records(
    source_subtitle_text: str,
    target_translations: Iterable[str] | None,
    source_dataset: str,
    group_id: str,
    license_id: str,
    source_type: str = SourceType.HUMAN.value,
    context_window: int = 2,
    scene_gap_ms: int = 15000,
) -> list[CanonicalRecord]:
    """Convert SRT/VTT dialogue sequences into context-preserving canonical records.

    Preserves cue order, timestamps, speaker labels (when present; otherwise null),
    and preceding/following dialogue context without fabricating character identities.
    """
    cues = list(iter_subtitle_cues(source_subtitle_text, scene_gap_ms=scene_gap_ms))
    flat_items: list[tuple[int, str, str, str | None, str, int]] = []
    scene_idx = 1
    for cue in cues:
        if cue.scene_break_before:
            scene_idx += 1
        for seg in cue.segments:
            flat_items.append(
                (cue.index, cue.start, cue.end, seg.speaker_name, seg.text, scene_idx)
            )

    targets = list(target_translations) if target_translations is not None else [""] * len(flat_items)
    if len(targets) != len(flat_items):
        raise ValueError(
            f"Subtitle segment count ({len(flat_items)}) does not match target translation count ({len(targets)})"
        )

    records: list[CanonicalRecord] = []
    for idx, (cue_idx, start_ts, end_ts, speaker_name, text, sc_num) in enumerate(flat_items):
        before = [
            f"{flat_items[j][3]}: {flat_items[j][4]}" if flat_items[j][3] else flat_items[j][4]
            for j in range(max(0, idx - context_window), idx)
            if flat_items[j][5] == sc_num  # Only keep same-scene immediate turns
        ]
        after = [
            f"{flat_items[j][3]}: {flat_items[j][4]}" if flat_items[j][3] else flat_items[j][4]
            for j in range(idx + 1, min(len(flat_items), idx + 1 + context_window))
            if flat_items[j][5] == sc_num
        ]
        orig_id = f"{group_id}:cue_{cue_idx}:seg_{idx + 1}"
        records.append(
            CanonicalRecord(
                id=make_deterministic_id(source_dataset, orig_id),
                source_text=text,
                target_text=targets[idx],
                source_language="en",
                target_language="hi-Latn",
                source_dataset=source_dataset,
                source_type=source_type,
                context_type=ContextType.SUBTITLE.value,
                speaker=speaker_name,  # Explicitly None when absent in subtitle
                addressee=None,
                emotion=None,
                tone=None,
                license=license_id,
                quality_status=QualityStatus.UNREVIEWED.value,
                split=None,
                provenance=Provenance(
                    original_id=orig_id,
                    origin_stage=OriginStage.ORIGINAL.value,
                    group_id=group_id,
                    sequence_index=idx + 1,
                    timestamp_start=start_ts,
                    timestamp_end=end_ts,
                    context_before=before,
                    context_after=after,
                ),
            )
        )
    return records
