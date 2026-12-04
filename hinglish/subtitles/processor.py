"""Memory-efficient streaming SRT/VTT subtitle processor with speaker & scene cues."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator

_TIMECODE_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{3}|\d{2}:\d{2}\.\d{3})\s*-->\s*"
    r"(\d{1,2}:\d{2}:\d{2}[,.]\d{3}|\d{2}:\d{2}\.\d{3})"
)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_SPEAKER_COLON_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 .'-]{0,24}):\s+(.+)$")
_SPEAKER_BRACKET_RE = re.compile(r"^\s*[\[\(]([A-Za-z][A-Za-z0-9 .'-]{0,24})[\]\)]\s*[:\-]?\s*(.+)$")


@dataclass(slots=True)
class SubtitleSegment:
    """Single speaker utterance inside a subtitle cue (supports dual-speaker cues)."""

    speaker_name: str | None
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SubtitleCue:
    index: int
    start: str
    end: str
    start_ms: int
    end_ms: int
    raw_text: str
    segments: list[SubtitleSegment] = field(default_factory=list)
    scene_break_before: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "raw_text": self.raw_text,
            "segments": [s.to_dict() for s in self.segments],
            "scene_break_before": self.scene_break_before,
        }


def parse_timestamp_ms(ts: str) -> int:
    clean = ts.strip().replace(",", ".")
    parts = clean.split(":")
    if len(parts) == 2:
        h = 0
        m = int(parts[0])
        s_str = parts[1]
    elif len(parts) == 3:
        h = int(parts[0])
        m = int(parts[1])
        s_str = parts[2]
    else:
        return 0
    sec_parts = s_str.split(".")
    sec = int(sec_parts[0])
    ms = int(sec_parts[1].ljust(3, "0")[:3]) if len(sec_parts) > 1 else 0
    return ((h * 3600) + (m * 60) + sec) * 1000 + ms


def _extract_segments(lines: list[str]) -> list[SubtitleSegment]:
    cleaned_lines = [_HTML_TAG_RE.sub("", ln).strip() for ln in lines if ln.strip()]
    if not cleaned_lines:
        return []

    # Dual-speaker cues commonly start lines with "- "
    if len(cleaned_lines) >= 2 and all(ln.startswith("-") for ln in cleaned_lines):
        segs: list[SubtitleSegment] = []
        for ln in cleaned_lines:
            body = ln.lstrip("-").strip()
            segs.append(_extract_single_segment(body))
        return segs

    joined = " ".join(cleaned_lines)
    if joined.startswith("-"):
        joined = joined.lstrip("-").strip()
    return [_extract_single_segment(joined)]


def _extract_single_segment(text: str) -> SubtitleSegment:
    m_bracket = _SPEAKER_BRACKET_RE.match(text)
    if m_bracket:
        return SubtitleSegment(speaker_name=m_bracket.group(1).strip(), text=m_bracket.group(2).strip())
    m_colon = _SPEAKER_COLON_RE.match(text)
    if m_colon:
        candidate = m_colon.group(1).strip()
        # Avoid falsely treating timestamps or common phrases like "Note" as speakers if multi-word weirdness
        if len(candidate.split()) <= 3:
            return SubtitleSegment(speaker_name=candidate, text=m_colon.group(2).strip())
    return SubtitleSegment(speaker_name=None, text=text.strip())


def detect_subtitle_format(sample_text: str) -> str:
    stripped = sample_text.lstrip("\ufeff").strip()
    if stripped.upper().startswith("WEBVTT"):
        return "vtt"
    return "srt"


def iter_srt_cues(
    lines: Iterable[str], scene_gap_ms: int = 15000
) -> Iterator[SubtitleCue]:
    """Stream SRT cues one-by-one with O(1) memory."""
    block: list[str] = []
    cue_num = 0
    prev_end_ms: int | None = None

    def flush_block(blk: list[str]) -> SubtitleCue | None:
        nonlocal cue_num, prev_end_ms
        if not blk:
            return None
        tc_idx = -1
        match = None
        for i, ln in enumerate(blk):
            m = _TIMECODE_RE.match(ln)
            if m:
                tc_idx = i
                match = m
                break
        if match is None:
            return None
        cue_num += 1
        start_s, end_s = match.group(1), match.group(2)
        start_ms = parse_timestamp_ms(start_s)
        end_ms = parse_timestamp_ms(end_s)
        text_lines = blk[tc_idx + 1 :]
        raw_text = "\n".join(text_lines).strip()
        if not raw_text:
            return None
        scene_break = prev_end_ms is not None and (start_ms - prev_end_ms) >= scene_gap_ms
        prev_end_ms = end_ms
        return SubtitleCue(
            index=cue_num,
            start=start_s,
            end=end_s,
            start_ms=start_ms,
            end_ms=end_ms,
            raw_text=raw_text,
            segments=_extract_segments(text_lines),
            scene_break_before=scene_break,
        )

    for raw_line in lines:
        line = raw_line.lstrip("\ufeff").rstrip("\r\n")
        if not line.strip():
            cue = flush_block(block)
            block = []
            if cue is not None:
                yield cue
        else:
            block.append(line)

    cue = flush_block(block)
    if cue is not None:
        yield cue


def iter_vtt_cues(
    lines: Iterable[str], scene_gap_ms: int = 15000
) -> Iterator[SubtitleCue]:
    """Stream WebVTT cues one-by-one with O(1) memory."""

    def strip_header(src: Iterable[str]) -> Iterator[str]:
        skip_note = False
        for raw_line in src:
            line = raw_line.lstrip("\ufeff").rstrip("\r\n")
            upper = line.strip().upper()
            if upper.startswith("WEBVTT"):
                continue
            if upper.startswith("NOTE"):
                skip_note = True
                continue
            if skip_note:
                if not line.strip():
                    skip_note = False
                continue
            yield line

    yield from iter_srt_cues(strip_header(lines), scene_gap_ms=scene_gap_ms)


def iter_subtitle_cues(
    text: str, fmt: str | None = None, scene_gap_ms: int = 15000
) -> Iterator[SubtitleCue]:
    detected = fmt or detect_subtitle_format(text)
    lines = text.splitlines()
    if detected == "vtt":
        yield from iter_vtt_cues(lines, scene_gap_ms=scene_gap_ms)
    else:
        yield from iter_srt_cues(lines, scene_gap_ms=scene_gap_ms)


def format_srt_cue(index: int, start: str, end: str, text: str) -> str:
    return f"{index}\n{start.replace('.', ',')} --> {end.replace('.', ',')}\n{text.strip()}\n"
