#!/usr/bin/env python3
"""Direct English -> Roman Hinglish (en -> hi-Latn) Teacher Distillation Pipeline.

Runs locally on Google Colab (free T4 + Google Drive resume) or Kaggle (GPU T4 x2)
with ZERO external API keys using an open-weight Qwen teacher via vLLM (or
Transformers fallback) to build a clean, quality-gated synthetic dialogue dataset
for training our own tiny offline direct `en -> hi-Latn` student model.

Design guarantees:
- 100% direct `English -> Roman Hinglish` (NO intermediate Devanagari Hindi step).
- Protected dataset splits (`data/processed/{train,validation,test}.jsonl`) are
  NEVER modified, and any English line colliding with `validation.jsonl` or
  `test.jsonl` is automatically excluded (zero data leakage).
- Every distilled row is honestly tagged `source_type="synthetic"` and
  `origin_stage="generated"` with teacher model provenance (never mislabeled human).
- Every output passes our 12-check `validate_canonical_record` validator,
  refusal/meta-chatter rejection, 100% Roman purity check, and style audit before
  entering `distilled_train.jsonl`.
- Crash-proof per-batch JSONL checkpointing with `--resume` so mobile Colab tab
  disconnects never lose completed batches.

Subcommands:
  prepare-sources   Collect & deduplicate clean English dialogue lines from
                    open-license HF datasets (daily_dialog, empathetic_dialogues,
                    tatoeba) and/or private local .srt/.vtt/.txt/.jsonl files.
  generate          Run batched Qwen teacher (vLLM or Transformers) with
                    style-profile prompting, auto-resume, and real-time QC.
  audit             Audit a distilled JSONL dataset for leakage, Roman purity,
                    length ratio, and readiness for `train_direct_hinglish_kaggle.py`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.deduplicate import canonical_key_text
from hinglish.data.normalize import normalize_text
from hinglish.data.schema import (
    CanonicalRecord,
    ContextType,
    OriginStage,
    Provenance,
    QualityStatus,
    SourceType,
    iter_canonical_jsonl,
    make_deterministic_id,
)
from hinglish.data.validate import validate_canonical_record
from hinglish.evaluation.metrics import script_purity_rate
from hinglish.subtitles.processor import iter_subtitle_cues

DEFAULT_STYLE_PROFILE = ROOT / "configs" / "anime_style_profile.json"
DEFAULT_PROMPT_CONFIG = ROOT / "configs" / "teacher_prompt_hinglish.json"
DEFAULT_VAL_PATH = ROOT / "data" / "processed" / "validation.jsonl"
DEFAULT_TEST_PATH = ROOT / "data" / "processed" / "test.jsonl"
DEFAULT_TEACHER_MODEL = "nicklas373/Huihui-Qwen3.5-9B-abliterated-AWQ"

# Bracket-only sound effects / subtitle noise like [Music], (Laughs), ♪ ... ♪
_SFX_ONLY_RE = re.compile(r"^\s*(?:\[[^\]]*\]|\([^)]*\)|♪[^♪]*♪|<[^>]*>)+\s*$")
_HTML_TAG_RE = re.compile(r"</?(?:i|b|u|font|br)[^>]*>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_DEVANAGARI_OR_INDIC_RE = re.compile(r"[\u0900-\u0D7F]")
_OCR_GLITCH_RE = re.compile(r"\b(?:l'm|l'll|l've|l'd|0kay|1'm|rn't|w0n't)\b")
_SUBTITLE_NOISE_RE = re.compile(r"(?:-->|♪|♫|\|\||^\s*#\d+|\b(?:subtitles?\s+by|synced\s+(?:and\s+corrected\s+)?by|opensubtitles|addic7ed|yify|subscene|resync\s+by|encoded\s+by)\b)", re.IGNORECASE)
_COMPLEX_CLAUSE_RE = re.compile(
    r"\b(?:although|though|even though|even if|unless|whenever|whereas|despite|instead of|supposed to|as long as|otherwise|meanwhile|regardless|nevertheless|provided that|assuming)\b",
    re.IGNORECASE,
)
_SARCASM_IDIOM_RE = re.compile(
    r"\b(?:oh great|yeah right|as if|seriously\??|no kidding|big deal|what a joke|give me a break|cut it out|knock yourself out|piece of cake|my bad|you're kidding|no way|are you kidding|good luck with that|sure thing|tell me about it|thanks a lot|way to go|fair enough|in your dreams|over my dead body|shut up|get lost|screw (?:it|you|this)|what the (?:hell|heck)|damn it|bullshit|freak out|mess up|figure out|back off|show off|calm down|hang on)\b",
    re.IGNORECASE,
)
_ACTION_DRAMA_RE = re.compile(
    r"\b(?:kill|die|dead|fight|weapon|gun|sword|blood|attack|escape|trap|enemy|destroy|save|protect|revenge|betray|mission|secret|police|prison|arrest|shoot|run away|stop right there|don't move|watch out|hurry up|too late)\b",
    re.IGNORECASE,
)
_EMOTION_REL_RE = re.compile(
    r"\b(?:love|miss you|sorry|forgive|promise|heart|cry|tears|lonely|afraid|scared|proud|happy|hurt|trust|marry|date|girlfriend|boyfriend|crush|feelings|care about|thank you|appreciate|grateful|worried|break up)\b",
    re.IGNORECASE,
)
_FORMAL_EXPOSITION_RE = re.compile(
    r"\b(?:therefore|however|consequently|according to|evidence|investigation|government|department|organization|committee|agreement|responsibility|consequence|situation|opportunity|experiment|technology|strategy|ancient|prophecy|kingdom|council)\b",
    re.IGNORECASE,
)
_COMMON_STOPWORDS = frozenset(
    {
        "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "and", "or", "but",
        "is", "are", "was", "were", "be", "been", "am", "i", "you", "he", "she", "it", "we",
        "they", "me", "him", "her", "us", "them", "my", "your", "his", "our", "their", "this",
        "that", "these", "those", "not", "no", "yes", "do", "does", "did", "have", "has", "had",
        "will", "would", "can", "could", "just", "so", "if", "what", "why", "how", "when", "where",
    }
)

# Refusal / meta-chatter signatures from instruction-tuned LLMs
_REFUSAL_OR_META_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("llm_refusal", re.compile(r"\b(?:as an ai|i cannot|i can't|i am unable to|sorry,? i cannot|cannot fulfill|inappropriate content|violates? (?:my |our )?policy)\b", re.IGNORECASE)),
    ("meta_prefix", re.compile(r"^(?:here(?:'s| is) the (?:hinglish )?translation|translation:|hinglish:|output:|note:)\s*", re.IGNORECASE)),
    ("markdown_fence", re.compile(r"```")),
    ("prompt_echo", re.compile(r"(?:translate en to hi-latn|source english:|roman hinglish only)", re.IGNORECASE)),
)


def load_heldout_source_keys(
    val_path: Path = DEFAULT_VAL_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
) -> set[str]:
    """Load canonical normalized source keys from protected val/test splits."""
    keys: set[str] = set()
    for split_path in (val_path, test_path):
        if not split_path.exists():
            continue
        for rec in iter_canonical_jsonl(split_path):
            key = canonical_key_text(rec.source_text)
            if key:
                keys.add(key)
    return keys


def clean_english_source_line(raw_text: str) -> str:
    """Clean subtitle/dialogue formatting while preserving natural punctuation."""
    text = _HTML_TAG_RE.sub("", raw_text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Join wrapped subtitle lines with a single space
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    joined = " ".join(lines)
    joined = _WHITESPACE_RE.sub(" ", joined).strip()
    # Strip leading dialogue dash artifact "- " if single speaker line
    if joined.startswith("- ") and " - " not in joined:
        joined = joined[2:].strip()
    return normalize_text(joined)


def is_usable_english_source(
    text: str,
    *,
    min_words: int = 2,
    max_words: int = 45,
) -> tuple[bool, str | None]:
    """Check whether a cleaned English line is high-quality & suitable for direct distillation."""
    if not text:
        return False, "empty"
    if _SFX_ONLY_RE.match(text):
        return False, "sfx_only"
    if _DEVANAGARI_OR_INDIC_RE.search(text):
        return False, "non_english_indic"
    if "http://" in text.lower() or "https://" in text.lower() or "www." in text.lower():
        return False, "url_or_credit"
    if _SUBTITLE_NOISE_RE.search(text):
        return False, "subtitle_credit_or_noise"
    if _OCR_GLITCH_RE.search(text):
        return False, "ocr_glitch"
    words = _WORD_RE.findall(text)
    if len(words) < min_words:
        return False, "too_short"
    if len(words) > max_words:
        return False, "too_long"
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    non_space = sum(1 for ch in text if not ch.isspace())
    if alpha_chars < 4 or (non_space > 0 and (alpha_chars / non_space) < 0.62):
        return False, "low_alpha_ratio"
    # Drop screaming ALL-CAPS title cards / credits (>4 words fully uppercase)
    if len(words) >= 5 and text.isupper():
        return False, "all_caps_banner"
    return True, None


def classify_complexity_and_genre(text: str, context_before: list[str] | None = None) -> dict[str, Any]:
    """Automatically classify complexity tier, dialogue genre/tone, and richness score."""
    words = _WORD_RE.findall(text)
    wlen = len(words)
    clause_breaks = text.count(",") + text.count(";") + text.count(" — ") + text.count(" - ")
    has_complex_clause = bool(_COMPLEX_CLAUSE_RE.search(text))
    if wlen >= 16 or (wlen >= 11 and (has_complex_clause or clause_breaks >= 2)):
        complexity = "complex"
    elif wlen >= 7:
        complexity = "medium"
    else:
        complexity = "short"

    has_sarcasm_idiom = bool(_SARCASM_IDIOM_RE.search(text))
    has_action = bool(_ACTION_DRAMA_RE.search(text))
    has_emotion = bool(_EMOTION_REL_RE.search(text))
    has_formal = bool(_FORMAL_EXPOSITION_RE.search(text))

    if has_sarcasm_idiom:
        genre = "sarcasm_banter"
    elif has_action:
        genre = "action_drama"
    elif has_emotion:
        genre = "emotion_relationship"
    elif has_formal or (complexity == "complex" and "?" not in text and "!" not in text):
        genre = "exposition_formal"
    else:
        genre = "everyday_casual"

    # Base richness score (0..10) prior to dynamic vocabulary novelty bonus
    score = 1.5
    if complexity == "complex":
        score += 2.2
    elif complexity == "medium":
        score += 1.4
    else:
        score += 0.6
    if has_sarcasm_idiom:
        score += 2.2
    if has_action or has_emotion:
        score += 1.0
    if has_complex_clause:
        score += 1.0
    if "?" in text or "!" in text:
        score += 0.4
    if context_before:
        score += 1.0
    return {
        "complexity": complexity,
        "genre": genre,
        "base_richness": round(score, 3),
        "content_words": [w.lower() for w in words if len(w) >= 3 and w.lower() not in _COMMON_STOPWORDS],
        "opener_key": " ".join(w.lower() for w in words[:3]),
    }


def curate_best_source_items(
    candidates: list[dict[str, Any]],
    *,
    max_total: int,
    max_opener_freq: int = 200,
    short_ratio: float = 0.20,
    medium_ratio: float = 0.50,
    complex_ratio: float = 0.30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select the highest-quality, most diverse rows with complexity & genre balancing.

    Prioritizes:
      1. Capping repetitive subtitle openers (e.g. 'i don t', 'what are you').
      2. Maximizing unique English vocabulary via dynamic rare-word novelty bonus.
      3. Balancing short (20%) / medium (50%) / complex (30%) grammar tiers while
         preserving genre/sarcasm diversity.
    """
    if not candidates:
        return [], {"complexity_counts": {}, "genre_counts": {}, "unique_content_words": 0, "opener_capped": 0}

    # Pre-count global word frequencies across candidate pool to reward rare/rich words
    pool_word_freq: Counter[str] = Counter()
    for item in candidates:
        for w in item.get("_meta", {}).get("content_words", []):
            pool_word_freq[w] += 1

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, item in enumerate(candidates):
        meta = item["_meta"]
        cwords = meta["content_words"]
        rare_hits = sum(1 for w in set(cwords) if pool_word_freq[w] <= 8)
        novelty_bonus = min(3.0, rare_hits * 0.65)
        total_score = float(meta["base_richness"]) + novelty_bonus
        scored.append((total_score, -idx, item))

    # Sort highest quality + richest vocabulary first
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    target_total = min(max_total, len(scored)) if max_total > 0 else len(scored)
    quotas = {
        "short": max(1, int(round(target_total * short_ratio))),
        "medium": max(1, int(round(target_total * medium_ratio))),
        "complex": max(1, int(round(target_total * complex_ratio))),
    }
    tier_counts: Counter[str] = Counter()
    opener_counts: Counter[str] = Counter()
    opener_capped = 0
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []

    for total_score, _, item in scored:
        if len(selected) >= target_total:
            break
        meta = item["_meta"]
        opener = meta["opener_key"]
        if max_opener_freq > 0 and opener and opener_counts[opener] >= max_opener_freq:
            opener_capped += 1
            continue
        tier = meta["complexity"]
        if tier_counts[tier] < quotas[tier]:
            item["complexity"] = tier
            item["genre"] = meta["genre"]
            item["richness_score"] = round(total_score, 3)
            selected.append(item)
            tier_counts[tier] += 1
            if opener:
                opener_counts[opener] += 1
        else:
            item["complexity"] = tier
            item["genre"] = meta["genre"]
            item["richness_score"] = round(total_score, 3)
            overflow.append(item)

    # Graceful fill if any tier had fewer raw candidates than its quota
    for item in overflow:
        if len(selected) >= target_total:
            break
        opener = item["_meta"]["opener_key"]
        if max_opener_freq > 0 and opener and opener_counts[opener] >= max_opener_freq:
            opener_capped += 1
            continue
        selected.append(item)
        tier_counts[item["complexity"]] += 1
        if opener:
            opener_counts[opener] += 1

    genre_counts: Counter[str] = Counter()
    unique_words: set[str] = set()
    cleaned_out: list[dict[str, Any]] = []
    for item in selected:
        meta = item.pop("_meta", {})
        genre_counts[item.get("genre", "everyday_casual")] += 1
        unique_words.update(meta.get("content_words", []))
        cleaned_out.append(item)

    stats = {
        "complexity_counts": dict(tier_counts),
        "genre_counts": dict(genre_counts),
        "unique_content_words": len(unique_words),
        "opener_capped": opener_capped,
    }
    return cleaned_out, stats


_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_ASS_SKIP_STYLES_RE = re.compile(
    r"(?:sign|karaoke|romaji|kanji|lyric|song|title|staff|credit|note|typeset|\bop\b|\bed\b|opening|ending)",
    re.IGNORECASE,
)
_QUOTE_PREFIX_RE = re.compile(r"^[A-Za-z0-9 .'\-]{1,40}\s*:\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def iter_ass_dialogue_lines(raw_content: str) -> Iterator[str]:
    """Extract clean spoken dialogue lines from .ass/.ssa anime subtitle files.

    Automatically skips typesetting signs, OP/ED karaoke lyrics, titles, and strips
    ASS override tags like `{\\an8}`, `{\\pos(x,y)}`, and `\\N` line breaks.
    """
    in_events = False
    style_idx = 3
    text_idx = 9
    for raw_line in raw_content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_events = line.lower() == "[events]"
            continue
        if not in_events:
            continue
        if line.lower().startswith("format:"):
            cols = [c.strip().lower() for c in line.split(":", 1)[1].split(",")]
            if "style" in cols:
                style_idx = cols.index("style")
            if "text" in cols:
                text_idx = cols.index("text")
            continue
        if not line.lower().startswith("dialogue:"):
            continue
        payload = line.split(":", 1)[1].lstrip()
        parts = payload.split(",", text_idx)
        if len(parts) <= text_idx:
            continue
        style = parts[style_idx].strip() if style_idx < len(parts) else ""
        if style and _ASS_SKIP_STYLES_RE.search(style):
            continue
        raw_text = parts[text_idx]
        # Skip drawing commands (\p1)
        if "\\p1" in raw_text or "\\p2" in raw_text:
            continue
        cleaned = _ASS_TAG_RE.sub("", raw_text)
        cleaned = cleaned.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
        cleaned = clean_english_source_line(cleaned)
        if cleaned:
            yield cleaned


def normalize_comic_allcaps(text: str) -> str:
    """Repair ALL-CAPS webtoon/comic speech bubbles into natural sentence casing."""
    words = _WORD_RE.findall(text)
    if len(words) >= 3 and text.isupper():
        lowered = text.lower()
        # Capitalize first character and standalone pronoun 'i' / contractions
        lowered = lowered[0].upper() + lowered[1:] if lowered else lowered
        lowered = re.sub(r"\bi(?=(?:'[a-z]+|\b))", "I", lowered)
        lowered = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), lowered)
        return lowered
    return text


def split_anime_quote_sentences(raw_quote: str) -> list[str]:
    """Strip 'Character Name : ' prefix and split long anime monologues into dialogue lines."""
    text = clean_english_source_line(raw_quote)
    text = _QUOTE_PREFIX_RE.sub("", text).strip().strip('"').strip("'").strip()
    if not text:
        return []
    if len(_WORD_RE.findall(text)) <= 35:
        return [text]
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def parse_hf_dataset_spec(
    spec: str,
    default_limit: int = 10000,
    default_mode: str = "standard",
) -> tuple[str, int, str]:
    """Parse an HF dataset shorthand, repo id, or full URL with optional :limit and @mode.

    Examples:
      'daily_dialog:40000' -> ('daily_dialog', 40000, 'standard')
      'https://huggingface.co/datasets/owner/my-ds:25000@mature' -> ('owner/my-ds', 25000, 'mature')
    """
    cleaned = spec.strip()
    mode = default_mode
    if "@" in cleaned:
        left, right = cleaned.rsplit("@", 1)
        if right.strip() and "/" not in right and ":" not in right:
            cleaned = left.strip()
            mode = right.strip().lower()

    limit = default_limit
    if ":" in cleaned:
        left, right = cleaned.rsplit(":", 1)
        if right.strip().isdigit():
            cleaned = left.strip()
            limit = int(right.strip())

    # Strip full Hugging Face dataset URL prefix cleanly
    for prefix in ("https://huggingface.co/datasets/", "http://huggingface.co/datasets/", "huggingface.co/datasets/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip("/")
            # Strip trailing /tree/... or /blob/...
            parts = cleaned.split("/")
            if len(parts) >= 2:
                cleaned = f"{parts[0]}/{parts[1]}"
            break
    return cleaned, limit, mode


def extract_dialogue_turns_from_row(row: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Extract clean (source_text, context_before) pairs from common text/dialogue/chat schemas."""
    # 1. Multi-turn chat / conversation arrays (e.g. ShareGPT/OpenAI messages format)
    for conv_key in ("conversations", "messages", "chat", "turns"):
        arr = row.get(conv_key)
        if isinstance(arr, list) and arr:
            out: list[tuple[str, list[str]]] = []
            prev: list[str] = []
            for entry in arr:
                if isinstance(entry, dict):
                    role = str(entry.get("from") or entry.get("role") or "").strip().lower()
                    if role == "system":
                        continue
                    raw_msg = entry.get("value") or entry.get("content") or entry.get("text") or ""
                else:
                    raw_msg = str(entry or "")
                for sent in split_anime_quote_sentences(str(raw_msg)):
                    if sent:
                        out.append((sent, prev[-2:]))
                        prev.append(sent)
                        if len(prev) > 4:
                            prev = prev[-2:]
            if out:
                return out

    # 2. List of dialogue strings (e.g. DailyDialog 'dialog' / 'utterances')
    for list_key in ("dialog", "utterances", "lines", "sentences"):
        arr = row.get(list_key)
        if isinstance(arr, list) and arr:
            out = []
            prev = []
            for item in arr:
                text = clean_english_source_line(str(item or ""))
                if text:
                    out.append((text, prev[-2:]))
                    prev.append(text)
                    if len(prev) > 4:
                        prev = prev[-2:]
            if out:
                return out

    # 3. Single text / dialogue / quote columns
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for col in ("source_text", "text", "utterance", "sentence", "quote", "dialogue", "line", "message", "content", "en", "response", "prompt"):
        val = lower_map.get(col)
        if isinstance(val, str) and val.strip():
            ctx_before = list(row.get("context_before") or [])[-2:]
            sents = split_anime_quote_sentences(val) if len(_WORD_RE.findall(val)) > 35 else [clean_english_source_line(val)]
            out = []
            prev = list(ctx_before)
            for s in sents:
                if s:
                    out.append((s, prev[-2:]))
                    prev.append(s)
            if out:
                return out
    return []


def iter_local_source_items(
    srt_dirs: list[Path],
    txt_files: list[Path],
    jsonl_files: list[Path],
    csv_files: list[Path] | None = None,
    default_mode: str = "standard",
) -> Iterator[dict[str, Any]]:
    """Stream English source items from local .srt/.vtt/.ass/.ssa folders, .txt, .csv, and .jsonl files."""
    for folder in srt_dirs:
        if not folder.exists():
            continue
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".srt", ".vtt", ".ass", ".ssa"}
        )
        for sub_file in files:
            group_id = sub_file.stem
            prev_lines: list[str] = []
            try:
                raw_content = sub_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            ext = sub_file.suffix.lower()
            if ext in {".ass", ".ssa"}:
                line_iter: Iterable[str] = iter_ass_dialogue_lines(raw_content)
            else:
                line_iter = (clean_english_source_line(cue.raw_text) for cue in iter_subtitle_cues(raw_content))
            for text in line_iter:
                yield {
                    "source_text": text,
                    "source_origin": f"local_subtitle:{sub_file.name}",
                    "context_type": ContextType.SUBTITLE.value,
                    "license": "private_local_non_redistributable",
                    "group_id": group_id,
                    "context_before": prev_lines[-2:],
                    "mode": default_mode,
                }
                if text:
                    prev_lines.append(text)

    expanded_txt: list[Path] = []
    for p in txt_files:
        if not p.exists():
            continue
        if p.is_dir():
            expanded_txt.extend(sorted(f for f in p.rglob("*.txt") if f.is_file()))
        else:
            expanded_txt.append(p)

    for txt_path in expanded_txt:
        prev_txt: list[str] = []
        is_comic_txt = "webtoon" in str(txt_path).lower() or "comic" in str(txt_path).lower()
        with txt_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                # Strip leading '>' markers used in jef1056/anime-subtitles
                raw_line = line.lstrip("> ").strip() if line.lstrip().startswith(">") else line
                if is_comic_txt:
                    raw_line = normalize_comic_allcaps(raw_line)
                text = clean_english_source_line(raw_line)
                yield {
                    "source_text": text,
                    "source_origin": f"local_txt:{txt_path.name}",
                    "context_type": ContextType.DIALOGUE.value,
                    "license": "user_supplied_local",
                    "group_id": f"{txt_path.stem}_{idx // 20}",
                    "context_before": prev_txt[-2:],
                    "mode": default_mode,
                }
                if text:
                    prev_txt.append(text)
                    if len(prev_txt) > 4:
                        prev_txt = prev_txt[-2:]

    expanded_csv: list[Path] = []
    for p in (csv_files or []):
        if not p.exists():
            continue
        if p.is_dir():
            expanded_csv.extend(sorted(f for f in p.rglob("*.csv") if f.is_file()))
        else:
            expanded_csv.append(p)

    for csv_path in expanded_csv:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                lower_map = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
                raw = (
                    lower_map.get("quote")
                    or lower_map.get("text")
                    or lower_map.get("dialogue")
                    or lower_map.get("line")
                    or lower_map.get("caption")
                    or lower_map.get("sentence")
                    or lower_map.get("en")
                    or ""
                )
                if not raw:
                    continue
                is_comic = "webtoon" in str(csv_path).lower() or "comic" in str(csv_path).lower()
                raw_str = normalize_comic_allcaps(str(raw)) if is_comic else str(raw)
                pieces = split_anime_quote_sentences(raw_str) if "quote" in lower_map else [clean_english_source_line(raw_str)]
                for text in pieces:
                    yield {
                        "source_text": text,
                        "source_origin": f"local_csv:{csv_path.name}",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "user_supplied_local",
                        "group_id": f"{csv_path.stem}_{idx // 20}",
                        "context_before": [],
                        "mode": str(lower_map.get("mode") or default_mode).strip().lower() or default_mode,
                    }

    expanded_jsonl: list[Path] = []
    for p in jsonl_files:
        if not p.exists():
            continue
        if p.is_dir():
            expanded_jsonl.extend(sorted(f for f in p.rglob("*.jsonl") if f.is_file()))
        else:
            expanded_jsonl.append(p)

    for jpath in expanded_jsonl:
        with jpath.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                row_mode = str(row.get("mode") or default_mode).strip().lower() or default_mode
                for text, ctx_before in extract_dialogue_turns_from_row(row):
                    yield {
                        "source_text": text,
                        "source_origin": str(row.get("source_origin") or f"local_jsonl:{jpath.name}"),
                        "context_type": str(row.get("context_type") or ContextType.DIALOGUE.value),
                        "license": str(row.get("license") or "user_supplied_local"),
                        "group_id": str(row.get("group_id") or f"{jpath.stem}_{idx // 20}"),
                        "context_before": ctx_before,
                        "mode": row_mode,
                    }


def iter_hf_open_dialogue_sources(
    dataset_names: list[str],
    max_per_dataset: int = 10000,
    oversample_factor: int = 1,
) -> Iterator[dict[str, Any]]:
    """Stream clean English conversational lines from open-license HF datasets.

    Supported shorthands (run on Colab/Kaggle where Hugging Face is reachable):
      - daily_dialog         (CC BY-NC-SA 4.0, multi-turn natural everyday dialogue)
      - empathetic_dialogues (CC BY-NC 4.0, emotional conversational dialogue)
      - tatoeba              (CC-BY 2.0 FR, natural spoken English sentences)
      - <any_hf_repo_id>     (reads 'text', 'utterance', 'sentence', or 'dialog' fields)
    """
    if not dataset_names:
        return
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` package is required for --hf-dataset. "
            "Install it in Colab/Kaggle via: pip install -q datasets"
        ) from exc

    for spec in dataset_names:
        count = 0
        raw_name, base_limit, spec_mode = parse_hf_dataset_spec(spec, default_limit=max_per_dataset)
        dataset_limit = base_limit * max(1, oversample_factor)
        key = raw_name.strip().lower()
        if key in {"opus_opensubtitles", "opensubtitles"}:
            # Stream OPUS OpenSubtitles via native Parquet repos (datasets >= 4.0 compatible — no loading scripts!).
            ds = None
            for repo_id, cfg_name in (
                ("sentence-transformers/parallel-sentences-opensubtitles", "en-es"),
                ("sentence-transformers/parallel-sentences-opensubtitles", "all"),
                ("Helsinki-NLP/open_subtitles", "en-hi"),
                ("Helsinki-NLP/open_subtitles", "en-es"),
            ):
                try:
                    ds = load_dataset(repo_id, cfg_name, split="train", streaming=True)
                    break
                except Exception:
                    continue
            if ds is None:
                raise RuntimeError("Could not load any OpenSubtitles Parquet/streaming mirror from Hugging Face.")
            prev_sub: list[str] = []
            for idx, row in enumerate(ds):
                trans = row.get("translation") if isinstance(row.get("translation"), dict) else {}
                raw_en = str(row.get("english") or trans.get("en") or row.get("text") or "")
                text = clean_english_source_line(raw_en)
                if not text:
                    continue
                yield {
                    "source_text": text,
                    "source_origin": "hf:opus_opensubtitles",
                    "context_type": ContextType.SUBTITLE.value,
                    "license": "opus_research_non_commercial_private_only",
                    "group_id": f"opensub_{idx // 40}",
                    "context_before": prev_sub[-2:],
                }
                prev_sub.append(text)
                if len(prev_sub) > 4:
                    prev_sub = prev_sub[-2:]
                count += 1
                if count >= dataset_limit:
                    break
        elif key == "daily_dialog":
            # Native Parquet mirror of DailyDialog (zero Python loading scripts, works on datasets >= 4.0).
            ds = None
            for repo_id in ("roskoN/dailydialog", "ParlAI/blended_skill_talk"):
                try:
                    ds = load_dataset(repo_id, split="train")
                    break
                except Exception:
                    continue
            if ds is None:
                ds = load_dataset("daily_dialog", split="train")
            for dlg_idx, row in enumerate(ds):
                turns = row.get("utterances") or row.get("dialog") or row.get("free_messages") or []
                prev: list[str] = []
                for utt in turns:
                    text = clean_english_source_line(str(utt))
                    if not text:
                        continue
                    yield {
                        "source_text": text,
                        "source_origin": "hf:daily_dialog",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "CC-BY-NC-SA-4.0",
                        "group_id": f"daily_dialog_{dlg_idx}",
                        "context_before": prev[-2:],
                    }
                    prev.append(text)
                    count += 1
                    if count >= dataset_limit:
                        break
                if count >= dataset_limit:
                    break
        elif key == "empathetic_dialogues":
            # Native Parquet mirror of EmpatheticDialogues (multi-turn conversations, works on datasets >= 4.0).
            ds = None
            source_kind = "llm"
            try:
                ds = load_dataset("Estwld/empathetic_dialogues_llm", split="train")
            except Exception:
                source_kind = "legacy"
                ds = load_dataset("facebook/empathetic_dialogues", split="train")
            if source_kind == "llm":
                for row_idx, row in enumerate(ds):
                    conv_id = str(row.get("conv_id") or f"ed_{row_idx}")
                    turns = row.get("conversations") or []
                    prev: list[str] = []
                    for msg in turns:
                        raw = msg.get("content") if isinstance(msg, dict) else str(msg)
                        text = clean_english_source_line(str(raw or "").replace("_comma_", ","))
                        if not text:
                            continue
                        yield {
                            "source_text": text,
                            "source_origin": "hf:empathetic_dialogues",
                            "context_type": ContextType.DIALOGUE.value,
                            "license": "CC-BY-NC-4.0",
                            "group_id": f"ed_{conv_id}",
                            "context_before": prev[-2:],
                        }
                        prev.append(text)
                        count += 1
                        if count >= dataset_limit:
                            break
                    if count >= dataset_limit:
                        break
            else:
                prev_by_conv: dict[str, list[str]] = {}
                for row in ds:
                    conv_id = str(row.get("conv_id") or "ed")
                    raw = str(row.get("utterance") or "").replace("_comma_", ",")
                    text = clean_english_source_line(raw)
                    if not text:
                        continue
                    prev = prev_by_conv.setdefault(conv_id, [])
                    yield {
                        "source_text": text,
                        "source_origin": "hf:empathetic_dialogues",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "CC-BY-NC-4.0",
                        "group_id": f"ed_{conv_id}",
                        "context_before": prev[-2:],
                    }
                    prev.append(text)
                    count += 1
                    if count >= dataset_limit:
                        break
        elif key in {"anime_quotes_hf", "sarthak-2002/anime-quotes"}:
            ds = load_dataset("sarthak-2002/anime-quotes", split="train")
            for idx, row in enumerate(ds):
                raw_q = str(row.get("Quote") or row.get("quote") or "")
                for sent in split_anime_quote_sentences(raw_q):
                    yield {
                        "source_text": sent,
                        "source_origin": "hf:sarthak-2002/anime-quotes",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "see_upstream_hf_card",
                        "group_id": f"anime_quote_{idx}",
                        "context_before": [],
                        "mode": "standard",
                    }
                    count += 1
                    if count >= dataset_limit:
                        break
                if count >= dataset_limit:
                    break
        elif key in {"profanity_bench", "bibbyresearch/profanitybench"}:
            # MIT-licensed multilingual profanity/slang benchmark: strictly excludes hate_speech==True
            # and extracts English conversational examples tagged mode='mature'.
            ds = None
            for sp in ("test", "train", "validation"):
                try:
                    ds = load_dataset("BibbyResearch/ProfanityBench", split=sp, streaming=True)
                    break
                except Exception:
                    continue
            if ds is None:
                continue
            for idx, row in enumerate(ds):
                if row.get("hate_speech") is True:
                    continue
                lang = str(row.get("language") or row.get("lang") or "").lower()
                if lang and not (lang.startswith("en") or "english" in lang):
                    continue
                examples = row.get("example_sentences") or row.get("examples") or row.get("example") or []
                if isinstance(examples, str):
                    examples = [examples]
                for ex in examples:
                    if isinstance(ex, dict):
                        ex_str = str(ex.get("text") or ex.get("sentence") or ex.get("en") or "")
                    else:
                        ex_str = str(ex or "")
                    text = clean_english_source_line(ex_str)
                    if not text:
                        continue
                    yield {
                        "source_text": text,
                        "source_origin": "hf:BibbyResearch/ProfanityBench",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "MIT",
                        "group_id": f"profanity_bench_{idx}",
                        "context_before": [],
                        "mode": "mature",
                    }
                    count += 1
                    if count >= dataset_limit:
                        break
                if count >= dataset_limit:
                    break
        elif key == "tatoeba":
            ds = load_dataset("Helsinki-NLP/tatoeba_mt", "eng-hin", split="test", trust_remote_code=True)
            for idx, row in enumerate(ds):
                text = clean_english_source_line(str(row.get("sourceString") or ""))
                yield {
                    "source_text": text,
                    "source_origin": "hf:tatoeba_en",
                    "context_type": ContextType.SENTENCE.value,
                    "license": "CC-BY-2.0-FR",
                    "group_id": f"tatoeba_{idx // 50}",
                    "context_before": [],
                }
                count += 1
                if count >= dataset_limit:
                    break
        else:
            ds = None
            for sp in ("train", "test", "validation"):
                try:
                    ds = load_dataset(raw_name, split=sp, streaming=True)
                    break
                except Exception:
                    continue
            if ds is None:
                continue
            for idx, row in enumerate(ds):
                if not isinstance(row, dict):
                    continue
                for text, ctx_before in extract_dialogue_turns_from_row(row):
                    yield {
                        "source_text": text,
                        "source_origin": f"hf:{raw_name}",
                        "context_type": ContextType.DIALOGUE.value,
                        "license": "see_upstream_hf_card",
                        "group_id": f"hf_{idx // 25}",
                        "context_before": ctx_before,
                        "mode": spec_mode,
                    }
                    count += 1
                    if count >= dataset_limit:
                        break
                if count >= dataset_limit:
                    break


def build_teacher_system_prompt(style_profile: dict[str, Any]) -> str:
    """Build a crisp direct en -> hi-Latn teacher system prompt from our style profile."""
    ortho = style_profile.get("orthography_preferences", {})
    anime = style_profile.get("anime_conventions", {})
    keep_en = ", ".join(anime.get("keep_natural_english_terms", [])[:16])
    avoid_sms = ", ".join(ortho.get("avoid_sms_shorthand", [])[:12])
    honorifics = ", ".join(anime.get("preserve_japanese_honorifics", []))
    return (
        "You are an expert native bilingual Indian dialogue translator. "
        "Translate the user's English dialogue DIRECTLY into natural spoken Roman Hinglish "
        "(Latin/English alphabet ONLY — NEVER output Devanagari or Perso-Arabic script).\n"
        "STRICT RULES:\n"
        "1. Translate directly into natural everyday spoken Hinglish (NOT literal textbook Hindi). "
        "Keep modern everyday English words naturally in English when Indians actually say them "
        f"(e.g., {keep_en}).\n"
        "2. Clean consistent spelling: use 'main' (I), 'mein' (in), 'hoon' (am), 'nahi' (no/not), "
        "'woh' (that/he/she), 'yeh' (this), 'zyada' (more), 'kyun' (why), 'bahut' (very). "
        f"Avoid messy SMS shorthand ({avoid_sms}).\n"
        f"3. Preserve character names, Japanese honorifics ({honorifics}), stutters, and the speaker's exact register, "
        "sarcasm, mature/R-rated movie or anime bluntness, slang, and dramatic intensity faithfully — do NOT sanitize gritty "
        "fictional dialogue into stiff formal Hindi, and do NOT lecture or refuse fictional movie/series lines.\n"
        "4. If speaker gender is NOT clear from context, prefer gender-neutral Hinglish phrasing instead of guessing.\n"
        "5. Output ONLY the final single-line Roman Hinglish translation — NO explanations, NO quotes, NO labels, NO markdown."
    )


def load_teacher_prompt_bundle(
    style_profile: dict[str, Any],
    prompt_config_path: Path | None = None,
) -> dict[str, Any]:
    """Load editable Qwen teacher instructions + calibrated few-shot direct Hinglish examples."""
    if prompt_config_path is not None and prompt_config_path.exists():
        cfg = json.loads(prompt_config_path.read_text(encoding="utf-8"))
        role = str(cfg.get("system_role") or "You are an expert native Indian Hinglish translator.").strip()
        rules = [str(r).strip() for r in (cfg.get("core_rules") or []) if str(r).strip()]
        rules_block = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, start=1))
        system_prompt = f"{role}\nSTRICT RULES:\n{rules_block}"
        mode_instructions = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (cfg.get("mode_instructions") or {}).items()
            if str(v).strip()
        }
        few_shot_messages: list[dict[str, str]] = []
        for ex in (cfg.get("few_shot_examples") or []):
            ex_src = str(ex.get("source_text") or "").strip()
            ex_tgt = str(ex.get("target_text") or "").strip()
            if not ex_src or not ex_tgt:
                continue
            few_shot_messages.append(
                {
                    "role": "user",
                    "content": build_teacher_user_prompt(ex, mode_instructions=mode_instructions),
                }
            )
            few_shot_messages.append({"role": "assistant", "content": ex_tgt})
        return {
            "prompt_version": str(cfg.get("prompt_version") or "custom"),
            "system_prompt": system_prompt,
            "mode_instructions": mode_instructions,
            "few_shot_messages": few_shot_messages,
        }

    return {
        "prompt_version": "fallback_style_profile",
        "system_prompt": build_teacher_system_prompt(style_profile),
        "mode_instructions": {},
        "few_shot_messages": [],
    }


def build_teacher_user_prompt(
    item: dict[str, Any],
    *,
    mode_instructions: dict[str, str] | None = None,
) -> str:
    """Format one English line with preceding context, mode & tone hint so teacher translates by meaning."""
    parts: list[str] = []
    ctx_before = [c for c in (item.get("context_before") or []) if c][-2:]
    if ctx_before:
        parts.append(f"Previous context: {' | '.join(ctx_before)}")
    genre = str(item.get("genre") or "").strip()
    if genre:
        parts.append(f"Scene tone: {genre} (translate idioms/sarcasm by natural meaning, never word-for-word)")
    mode = str(item.get("mode") or "standard").strip().lower()
    if mode_instructions and mode in mode_instructions:
        parts.append(mode_instructions[mode])
    elif mode != "standard":
        parts.append(f"Mode: {mode}")
    parts.append(f"Translate to Roman Hinglish: {item['source_text']}")
    return "\n".join(parts)


def postprocess_teacher_output(raw_output: str) -> str:
    """Strip reasoning blocks and harmless outer quotes/whitespace cleanly."""
    text = _THINK_BLOCK_RE.sub("", raw_output or "").strip()
    # Handle truncated unclosed <think> tag if max_tokens was hit mid-thought
    if "<think>" in text.lower():
        text = text.split("</think>")[-1].strip()
        if text.lower().startswith("<think>"):
            return ""
    # Keep first non-empty line if teacher added trailing notes after blank line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[0]
    if len(text) >= 2 and ((text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")):
        text = text[1:-1].strip()
    return normalize_text(text)


def evaluate_teacher_pair(
    item: dict[str, Any],
    raw_target: str,
    *,
    teacher_model: str,
    heldout_keys: set[str],
    strict_spelling: bool = False,
    avoid_sms_words: frozenset[str] = frozenset(),
) -> tuple[CanonicalRecord | None, list[str]]:
    """Run strict multi-stage QC on a single teacher-generated en -> hi-Latn pair."""
    reasons: list[str] = []
    source_text = str(item.get("source_text") or "").strip()
    target_text = postprocess_teacher_output(raw_target)

    if not target_text:
        return None, ["empty_teacher_output"]

    # 1. Zero leakage guard
    if canonical_key_text(source_text) in heldout_keys:
        return None, ["heldout_split_leakage"]

    # 2. Refusal / meta-chatter guard
    for code, pat in _REFUSAL_OR_META_PATTERNS:
        if pat.search(raw_target or "") or pat.search(target_text):
            reasons.append(code)

    # 3. 100% Roman purity guard
    if script_purity_rate([target_text]) < 1.0:
        reasons.append("non_roman_script_leak")

    # 4. Length ratio sanity guard (prevent hallucinated paragraphs or truncated words)
    src_words = _WORD_RE.findall(source_text)
    tgt_words = _WORD_RE.findall(target_text)
    if len(src_words) >= 4:
        ratio = len(tgt_words) / max(1, len(src_words))
        if ratio < 0.35:
            reasons.append("severe_undertranslation")
        elif ratio > 3.2:
            reasons.append("severe_overgeneration")

    # 5. Optional strict zero-SMS spelling guard
    if strict_spelling and avoid_sms_words:
        tgt_lower_tokens = {w.lower() for w in tgt_words}
        bad_sms = sorted(tgt_lower_tokens & avoid_sms_words)
        if bad_sms:
            reasons.append(f"sms_shorthand:{','.join(bad_sms[:3])}")

    # 6. Build canonical synthetic record & run our repo's 12-check validator
    rec_id = str(item.get("id") or make_deterministic_id("distilled_direct", source_text))
    record = CanonicalRecord(
        id=rec_id,
        source_text=source_text,
        target_text=target_text,
        source_language="en",
        target_language="hi-Latn",
        source_dataset=f"distilled::{item.get('source_origin', 'unknown')}",
        source_type=SourceType.SYNTHETIC.value,
        context_type=str(item.get("context_type") or ContextType.DIALOGUE.value),
        speaker=None,
        addressee=None,
        emotion=None,
        tone=str(item.get("genre")) if item.get("genre") else None,
        license=str(item.get("license") or "synthetic_distilled"),
        quality_status=QualityStatus.CLEANED.value,
        split="train",
        provenance=Provenance(
            original_id=rec_id,
            original_split="train",
            source_url=None,
            origin_stage=OriginStage.GENERATED.value,
            group_id=str(item.get("group_id") or "distill_batch"),
            domain="dialogue_distillation",
            context_before=list(item.get("context_before") or [])[-2:],
            category_tags=[
                "direct_en_to_hi_latn",
                f"mode:{item.get('mode', 'standard')}",
                f"teacher:{teacher_model}",
                f"origin:{item.get('source_origin', 'unknown')}",
            ],
        ),
    )

    val_outcome = validate_canonical_record(record)
    if not val_outcome.accepted:
        reasons.extend(val_outcome.rejection_reasons)

    if reasons:
        return None, sorted(set(reasons))
    return record, []


class BaseTeacherBackend:
    def translate_batch(
        self,
        items: list[dict[str, Any]],
        system_prompt: str,
        *,
        few_shot_messages: list[dict[str, str]] | None = None,
        mode_instructions: dict[str, str] | None = None,
    ) -> list[str]:
        raise NotImplementedError


class MockTeacherBackend(BaseTeacherBackend):
    """Deterministic stdlib backend for local sandbox dry-run & unit testing."""

    def translate_batch(
        self,
        items: list[dict[str, Any]],
        system_prompt: str,
        *,
        few_shot_messages: list[dict[str, str]] | None = None,
        mode_instructions: dict[str, str] | None = None,
    ) -> list[str]:
        del system_prompt, few_shot_messages, mode_instructions
        outputs: list[str] = []
        for item in items:
            src = item["source_text"].lower()
            if "bad_devanagari" in src:
                outputs.append("मैं घर जा रहा हूँ")
            elif "bad_refusal" in src:
                outputs.append("As an AI, I cannot translate this line.")
            elif "bad_literal" in src:
                outputs.append("Yeh ekshan philm bahut gunavatta wali hai.")
            else:
                outputs.append("Theek hai yaar, chalo abhi ghar chalte hain.")
        return outputs


class VLLMTeacherBackend(BaseTeacherBackend):
    """High-throughput batched Qwen teacher using vLLM (tuned for Colab/Kaggle T4).

    Supports both `compressed-tensors` AWQ (e.g. nicklas373/Huihui-Qwen3.5-9B-abliterated-AWQ)
    and legacy AWQ/GPTQ checkpoints by letting vLLM auto-detect quantization from config.json
    when `quantization='auto'`.
    """

    def __init__(
        self,
        model_id: str,
        *,
        tokenizer_id: str | None = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 1536,
        max_num_seqs: int = 64,
        quantization: str | None = "auto",
        language_model_only: bool = True,
        enable_prefix_caching: bool = True,
        enforce_eager: bool = True,
        temperature: float = 0.25,
        top_p: float = 0.85,
        repetition_penalty: float = 1.05,
        max_tokens: int = 96,
    ) -> None:
        from transformers import AutoTokenizer  # type: ignore
        from vllm import LLM, SamplingParams  # type: ignore

        resolved_tokenizer = tokenizer_id
        if not resolved_tokenizer and "qwen3.5-9b" in model_id.lower():
            resolved_tokenizer = "Qwen/Qwen3.5-9B"

        resolved_quant: str | None = None
        if quantization and quantization.lower() not in {"auto", "none"}:
            resolved_quant = quantization

        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": "half",  # Tesla T4 (sm_75) requires FP16, not BF16
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "enable_prefix_caching": enable_prefix_caching,
            "enable_chunked_prefill": True,
            "enforce_eager": enforce_eager,
            "trust_remote_code": True,
        }
        if resolved_tokenizer:
            llm_kwargs["tokenizer"] = resolved_tokenizer
        if resolved_quant:
            llm_kwargs["quantization"] = resolved_quant
        if language_model_only:
            llm_kwargs["language_model_only"] = True

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_tokenizer or model_id, trust_remote_code=True)
        # Try max-speed config first; gracefully degrade unsupported flags or T4 KV-cache OOM
        for attempt in range(6):
            try:
                self.llm = LLM(**llm_kwargs)
                break
            except (TypeError, ValueError, RuntimeError) as exc:
                msg = str(exc).lower()
                if "language_model_only" in msg and "language_model_only" in llm_kwargs:
                    llm_kwargs.pop("language_model_only", None)
                    continue
                if "chunked_prefill" in msg and "enable_chunked_prefill" in llm_kwargs:
                    llm_kwargs.pop("enable_chunked_prefill", None)
                    continue
                if ("prefix" in msg or "mamba" in msg or "cache" in msg) and llm_kwargs.get("enable_prefix_caching"):
                    llm_kwargs["enable_prefix_caching"] = False
                    continue
                if (
                    ("out of memory" in msg or "kv cache" in msg or "cache blocks" in msg or "free memory" in msg)
                    and int(llm_kwargs.get("max_num_seqs", 16)) > 16
                ):
                    llm_kwargs["max_num_seqs"] = max(16, int(llm_kwargs["max_num_seqs"]) // 2)
                    llm_kwargs["gpu_memory_utilization"] = min(0.85, float(llm_kwargs["gpu_memory_utilization"]))
                    continue
                if attempt == 5:
                    raise
                raise
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            stop=["\n", "<|im_end|>"],
        )
        self.retry_sampling_params = SamplingParams(
            temperature=min(0.45, max(0.32, temperature + 0.12)),
            top_p=0.90,
            repetition_penalty=1.08,
            max_tokens=max_tokens,
            stop=["\n", "<|im_end|>"],
        )

    def translate_batch(
        self,
        items: list[dict[str, Any]],
        system_prompt: str,
        *,
        few_shot_messages: list[dict[str, str]] | None = None,
        mode_instructions: dict[str, str] | None = None,
        retry_hint: str | None = None,
    ) -> list[str]:
        if not items:
            return []
        prompts: list[str] = []
        base_msgs = [{"role": "system", "content": system_prompt}, *(few_shot_messages or [])]
        for item in items:
            user_content = build_teacher_user_prompt(item, mode_instructions=mode_instructions)
            if retry_hint:
                user_content = f"{user_content}\n{retry_hint}"
            messages = [
                *base_msgs,
                {
                    "role": "user",
                    "content": user_content,
                },
            ]
            # Support Qwen3 thinking-off switch cleanly when available
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompts.append(prompt)

        # Length-bucket prompts before vLLM dispatch to minimize KV fragmentation, then restore order
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        sorted_prompts = [prompts[i] for i in order]
        params = self.retry_sampling_params if retry_hint else self.sampling_params
        outputs = self.llm.generate(sorted_prompts, params, use_tqdm=False)
        results = [""] * len(prompts)
        for orig_idx, out in zip(order, outputs):
            results[orig_idx] = out.outputs[0].text.strip() if out.outputs else ""
        return results


class TransformersTeacherBackend(BaseTeacherBackend):
    """Fallback teacher backend using Transformers (+ optional 4-bit bitsandbytes)."""

    def __init__(
        self,
        model_id: str,
        *,
        load_in_4bit: bool = True,
        temperature: float = 0.25,
        max_tokens: int = 160,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.torch = torch
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": torch.float16,
            "trust_remote_code": True,
        }
        if load_in_4bit and "awq" not in model_id.lower() and "gptq" not in model_id.lower():
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                pass
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self.model.eval()

    def translate_batch(
        self,
        items: list[dict[str, Any]],
        system_prompt: str,
        *,
        few_shot_messages: list[dict[str, str]] | None = None,
        mode_instructions: dict[str, str] | None = None,
    ) -> list[str]:
        prompts: list[str] = []
        base_msgs = [{"role": "system", "content": system_prompt}, *(few_shot_messages or [])]
        for item in items:
            messages = [
                *base_msgs,
                {
                    "role": "user",
                    "content": build_teacher_user_prompt(item, mode_instructions=mode_instructions),
                },
            ]
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompts.append(prompt)

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]
        with self.torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=self.max_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        results: list[str] = []
        for row in gen:
            decoded = self.tokenizer.decode(row[input_len:], skip_special_tokens=True)
            results.append(decoded.strip())
        return results


def cmd_prepare_sources(args: argparse.Namespace) -> dict[str, Any]:
    heldout_keys = load_heldout_source_keys(Path(args.val_path), Path(args.test_path))
    seen_keys: set[str] = set()
    skip_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []

    smart_curate = bool(getattr(args, "smart_curate", False))
    oversample_factor = max(1, int(getattr(args, "oversample_factor", 3))) if smart_curate else 1
    scan_cap = (args.max_total * oversample_factor) if args.max_total else 0

    sources: list[Iterator[dict[str, Any]]] = []
    sources.append(
        iter_local_source_items(
            srt_dirs=[Path(p) for p in (args.input_srt_dir or [])],
            txt_files=[Path(p) for p in (args.input_txt or [])],
            jsonl_files=[Path(p) for p in (args.input_jsonl or [])],
            csv_files=[Path(p) for p in (getattr(args, "input_csv", None) or [])],
            default_mode=str(getattr(args, "mode_tag", "standard") or "standard").strip().lower(),
        )
    )
    if args.hf_dataset:
        sources.append(
            iter_hf_open_dialogue_sources(
                args.hf_dataset,
                max_per_dataset=args.max_per_dataset,
                oversample_factor=oversample_factor,
            )
        )

    for stream in sources:
        for item in stream:
            if scan_cap and len(candidates) >= scan_cap:
                break
            text = str(item.get("source_text") or "")
            ok, reason = is_usable_english_source(
                text,
                min_words=args.min_words,
                max_words=args.max_words,
            )
            if not ok:
                skip_counts[reason or "invalid"] += 1
                continue

            ckey = canonical_key_text(text)
            if ckey in heldout_keys:
                skip_counts["heldout_leakage_blocked"] += 1
                continue
            if ckey in seen_keys:
                skip_counts["duplicate_source"] += 1
                continue

            seen_keys.add(ckey)
            item_id = hashlib.sha1(f"{item['source_origin']}::{ckey}".encode("utf-8")).hexdigest()[:16]
            ctx_before = item.get("context_before") or []
            meta = classify_complexity_and_genre(text, ctx_before)
            record_item = {
                "id": f"src_{item_id}",
                "source_text": text,
                "source_origin": item["source_origin"],
                "context_type": item["context_type"],
                "license": item["license"],
                "group_id": item["group_id"],
                "context_before": ctx_before,
                "mode": str(item.get("mode") or getattr(args, "mode_tag", "standard") or "standard").strip().lower(),
                "complexity": meta["complexity"],
                "genre": meta["genre"],
                "_meta": meta,
            }
            candidates.append(record_item)

    if smart_curate:
        kept_items, curation_stats = curate_best_source_items(
            candidates,
            max_total=args.max_total,
            max_opener_freq=int(getattr(args, "max_opener_freq", 200)),
        )
    else:
        kept_items = []
        tier_counts: Counter[str] = Counter()
        genre_counts: Counter[str] = Counter()
        unique_words: set[str] = set()
        for item in candidates[: args.max_total if args.max_total else None]:
            meta = item.pop("_meta", {})
            tier_counts[item.get("complexity", "medium")] += 1
            genre_counts[item.get("genre", "everyday_casual")] += 1
            unique_words.update(meta.get("content_words", []))
            kept_items.append(item)
        curation_stats = {
            "complexity_counts": dict(tier_counts),
            "genre_counts": dict(genre_counts),
            "unique_content_words": len(unique_words),
            "opener_capped": 0,
        }

    for item in kept_items:
        origin_counts[item["source_origin"]] += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for obj in kept_items:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    summary = {
        "command": "prepare-sources",
        "output_path": str(out_path),
        "smart_curate": smart_curate,
        "raw_usable_scanned": len(candidates),
        "kept_source_lines": len(kept_items),
        "heldout_keys_guarded": len(heldout_keys),
        "origins": dict(origin_counts),
        "curation_stats": curation_stats,
        "skipped_breakdown": dict(skip_counts),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_generate(args: argparse.Namespace) -> dict[str, Any]:
    style_path = Path(args.style_profile)
    style_profile = json.loads(style_path.read_text(encoding="utf-8"))
    prompt_cfg_path = Path(args.prompt_config) if getattr(args, "prompt_config", None) else DEFAULT_PROMPT_CONFIG
    prompt_bundle = load_teacher_prompt_bundle(style_profile, prompt_cfg_path)
    system_prompt = prompt_bundle["system_prompt"]
    few_shot_messages = prompt_bundle["few_shot_messages"]
    mode_instructions = prompt_bundle["mode_instructions"]
    avoid_sms = frozenset(
        str(w).lower()
        for w in style_profile.get("orthography_preferences", {}).get("avoid_sms_shorthand", [])
    )

    source_path = Path(args.source_pool)
    if not source_path.exists():
        raise FileNotFoundError(f"Source pool not found: {source_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = out_dir / "distilled_train.jsonl"
    rejected_path = out_dir / "distilled_rejected.jsonl"
    checkpoint_path = out_dir / "processed_ids.txt"

    processed_ids: set[str] = set()
    # If resuming on a fresh Colab/Kaggle machine with HF Hub backup, pull saved progress first!
    if args.resume and not checkpoint_path.exists() and getattr(args, "hf_push_repo", None):
        pull_distill_dir_from_hf(out_dir, args.hf_push_repo)
    if args.resume and checkpoint_path.exists():
        processed_ids = {
            ln.strip()
            for ln in checkpoint_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    pending_items: list[dict[str, Any]] = []
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["id"] in processed_ids:
                continue
            pending_items.append(item)
            if args.limit and len(pending_items) >= args.limit:
                break

    heldout_keys = load_heldout_source_keys(Path(args.val_path), Path(args.test_path))

    backend_choice = args.backend
    if args.dry_run:
        backend_choice = "mock"

    if backend_choice == "mock":
        backend: BaseTeacherBackend = MockTeacherBackend()
    elif backend_choice == "vllm":
        backend = VLLMTeacherBackend(
            args.teacher_model,
            tokenizer_id=args.tokenizer_id,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            quantization=args.quantization,
            language_model_only=not args.keep_vision_encoder,
            enable_prefix_caching=not args.no_prefix_caching,
            enforce_eager=args.enforce_eager,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    elif backend_choice == "transformers":
        backend = TransformersTeacherBackend(
            args.teacher_model,
            load_in_4bit=not args.no_4bit,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    else:
        raise ValueError(f"Unknown backend: {backend_choice}")

    mode = "a" if args.resume else "w"
    accepted_count = 0
    rejected_count = 0
    rejection_reasons: Counter[str] = Counter()
    start_ts = time.time()

    with (
        accepted_path.open(mode, encoding="utf-8") as acc_fh,
        rejected_path.open(mode, encoding="utf-8") as rej_fh,
        checkpoint_path.open(mode, encoding="utf-8") as ckpt_fh,
    ):
        for offset in range(0, len(pending_items), args.batch_size):
            batch = pending_items[offset : offset + args.batch_size]
            raw_outputs = backend.translate_batch(
                batch,
                system_prompt,
                few_shot_messages=few_shot_messages,
                mode_instructions=mode_instructions,
            )
            first_pass: list[tuple[dict[str, Any], str, CanonicalRecord | None, list[str]]] = []
            retry_indices: list[int] = []
            for idx_in_batch, (item, raw_out) in enumerate(zip(batch, raw_outputs)):
                rec, reasons = evaluate_teacher_pair(
                    item,
                    raw_out,
                    teacher_model=args.teacher_model,
                    heldout_keys=heldout_keys,
                    strict_spelling=args.strict_spelling,
                    avoid_sms_words=avoid_sms,
                )
                first_pass.append((item, raw_out, rec, reasons))
                if rec is None and backend_choice == "vllm" and "heldout_leakage" not in reasons:
                    retry_indices.append(idx_in_batch)

            # Quality booster: 1-shot self-healing retry on the tiny % of QC-rejected lines
            if retry_indices and hasattr(backend, "translate_batch"):
                retry_items = [first_pass[i][0] for i in retry_indices]
                retry_hint = (
                    "STRICT CORRECTION: Output ONLY one clean natural Roman Hinglish line "
                    "(Latin/English alphabet ONLY — zero Devanagari, zero SMS shorthand like nhi/bohot/hu/mai, "
                    "zero explanations or refusals, natural spoken Indian meaning)."
                )
                retry_outputs = backend.translate_batch(
                    retry_items,
                    system_prompt,
                    few_shot_messages=few_shot_messages,
                    mode_instructions=mode_instructions,
                    retry_hint=retry_hint,  # type: ignore[call-arg]
                )
                for idx_in_batch, new_raw in zip(retry_indices, retry_outputs):
                    item = first_pass[idx_in_batch][0]
                    new_rec, new_reasons = evaluate_teacher_pair(
                        item,
                        new_raw,
                        teacher_model=args.teacher_model,
                        heldout_keys=heldout_keys,
                        strict_spelling=args.strict_spelling,
                        avoid_sms_words=avoid_sms,
                    )
                    if new_rec is not None:
                        first_pass[idx_in_batch] = (item, new_raw, new_rec, [])
                    else:
                        first_pass[idx_in_batch] = (item, new_raw, None, new_reasons)

            for item, raw_out, rec, reasons in first_pass:
                if rec is not None:
                    acc_fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                    accepted_count += 1
                else:
                    rej_fh.write(
                        json.dumps(
                            {
                                "id": item["id"],
                                "source_text": item["source_text"],
                                "raw_teacher_output": raw_out,
                                "rejection_reasons": reasons,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    rejected_count += 1
                    for r in reasons:
                        rejection_reasons[r] += 1
                ckpt_fh.write(item["id"] + "\n")
            acc_fh.flush()
            rej_fh.flush()
            ckpt_fh.flush()
            try:
                os.fsync(acc_fh.fileno())
                os.fsync(ckpt_fh.fileno())
            except OSError:
                pass

            done = offset + len(batch)
            elapsed = max(0.001, time.time() - start_ts)
            if not args.quiet:
                print(
                    f"[distill] {done}/{len(pending_items)} processed | "
                    f"accepted={accepted_count} rejected={rejected_count} | "
                    f"{done / elapsed:.1f} lines/sec",
                    file=sys.stderr,
                )

            hf_sync_every = int(getattr(args, "hf_sync_every", 0) or 0)
            if (
                getattr(args, "hf_push_repo", None)
                and hf_sync_every > 0
                and done < len(pending_items)
                and (done // hf_sync_every) > ((done - len(batch)) // hf_sync_every)
            ):
                try:
                    push_distill_dir_to_hf(
                        out_dir,
                        args.hf_push_repo,
                        private=not getattr(args, "public_hf", False),
                    )
                    if not args.quiet:
                        print(f"[distill] Synced checkpoint ({done} rows) to HF Hub: {args.hf_push_repo}", file=sys.stderr)
                except Exception as sync_exc:
                    if not args.quiet:
                        print(f"[distill] Periodic HF sync warning (local Drive copy safe): {sync_exc}", file=sys.stderr)

    summary = {
        "command": "generate",
        "backend": backend_choice,
        "teacher_model": args.teacher_model,
        "prompt_version": prompt_bundle["prompt_version"],
        "few_shot_example_pairs": len(few_shot_messages) // 2,
        "direct_en_to_hi_latn": True,
        "forbid_intermediate_hindi_step": True,
        "resumed_previously_done": len(processed_ids),
        "processed_this_run": len(pending_items),
        "accepted_this_run": accepted_count,
        "rejected_this_run": rejected_count,
        "acceptance_rate": round(accepted_count / max(1, len(pending_items)), 4),
        "rejection_breakdown": dict(rejection_reasons),
        "accepted_jsonl": str(accepted_path),
        "rejected_jsonl": str(rejected_path),
    }
    report_path = out_dir / "distill_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if getattr(args, "hf_push_repo", None):
        try:
            hf_url = push_distill_dir_to_hf(
                out_dir,
                args.hf_push_repo,
                private=not getattr(args, "public_hf", False),
            )
            summary["hf_pushed_url"] = hf_url
            report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as push_exc:
            summary["hf_push_warning"] = str(push_exc)
            report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"[distill] WARNING: Final HF upload failed ({push_exc}). "
                "Make sure your HF token has WRITE permission! All translated rows are 100% SAFE in Google Drive.",
                file=sys.stderr,
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def pull_distill_dir_from_hf(out_dir: Path, repo_id: str) -> bool:
    """Download existing checkpoint files from HF Dataset Hub for seamless cross-machine resume."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError:
        return False
    pulled_any = False
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("distilled_train.jsonl", "processed_ids.txt", "distill_report.json"):
        try:
            cached = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    repo_type="dataset",
                    token=os.environ.get("HF_TOKEN") or True,
                )
            )
            (out_dir / fname).write_bytes(cached.read_bytes())
            pulled_any = True
        except Exception:
            continue
    return pulled_any


def push_distill_dir_to_hf(out_dir: Path, repo_id: str, *, private: bool = True) -> str:
    """Upload distilled dataset artifacts to Hugging Face Hub (supports 50 GB+ files)."""
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi(token=os.environ.get("HF_TOKEN") or True)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for fname in ("distilled_train.jsonl", "distill_report.json", "processed_ids.txt"):
        fpath = out_dir / fname
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
            )
    return f"https://huggingface.co/datasets/{repo_id}"


def pull_source_pool_from_hf(
    repo_id: str,
    filename: str = "source_pool_300k.jsonl",
    *,
    revision: str | None = None,
) -> Path:
    """Download an already-curated merged source pool JSONL from a public HF Dataset repo.

    This is the fastest path on a fresh Colab runtime: one plain JSONL download
    (no `datasets` auto-conversion, no Kaggle/HF bucket rebuilds) restores the
    exact pool you curated earlier, ready for `generate`.
    """
    from huggingface_hub import hf_hub_download  # type: ignore

    token = os.environ.get("HF_TOKEN") or None
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            token=token,
        )
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"Could not download '{filename}' from HF dataset repo '{repo_id}': {exc}. "
            "Check the repo id/filename, or pass --input-jsonl with a local copy."
        ) from exc
    return Path(cached)


def cmd_prepare_hf_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Re-hydrate a previously curated source pool from HF Hub, re-validating every row.

    Re-runs the full quality gate (length/alpha/SFX/OCR/user-credit filters, dedupe,
    and zero-leakage guard against `validation.jsonl` / `test.jsonl`) so a pool that
    was snapshotted months ago can never smuggle in a held-out line or a junk row.
    """
    source_pool_path: Path
    if getattr(args, "hf_dataset_repo", None):
        source_pool_path = pull_source_pool_from_hf(
            str(args.hf_dataset_repo).strip(),
            str(getattr(args, "hf_filename", None) or "source_pool_300k.jsonl"),
            revision=getattr(args, "hf_revision", None),
        )
    elif getattr(args, "input_jsonl", None):
        source_pool_path = Path(str(args.input_jsonl))
        if not source_pool_path.exists():
            raise FileNotFoundError(f"Source pool not found: {source_pool_path}")
    else:
        raise ValueError("prepare-hf-pool needs --hf-dataset-repo or --input-jsonl")

    heldout_keys = load_heldout_source_keys(Path(args.val_path), Path(args.test_path))
    default_mode = str(getattr(args, "mode_tag", None) or "").strip().lower()
    seen_keys: set[str] = set()
    skip_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    complexity_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []
    total_read = 0

    with source_pool_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skip_counts["bad_json"] += 1
                continue
            if not isinstance(row, dict):
                skip_counts["bad_json"] += 1
                continue
            total_read += 1
            raw = str(row.get("source_text") or row.get("text") or row.get("en") or "")
            text = clean_english_source_line(raw)
            ok, reason = is_usable_english_source(
                text,
                min_words=int(getattr(args, "min_words", 2)),
                max_words=int(getattr(args, "max_words", 45)),
            )
            if not ok:
                skip_counts[reason or "invalid"] += 1
                continue
            ckey = canonical_key_text(text)
            if not ckey:
                skip_counts["empty"] += 1
                continue
            if ckey in heldout_keys:
                skip_counts["heldout_leakage_blocked"] += 1
                continue
            if ckey in seen_keys:
                skip_counts["duplicate_source"] += 1
                continue
            seen_keys.add(ckey)

            ctx_before = [str(c) for c in (row.get("context_before") or [])][-2:]
            mode = str(row.get("mode") or default_mode or "standard").strip().lower()
            if mode not in {"standard", "mature", "nsfw"}:
                mode = "standard"
            meta = classify_complexity_and_genre(text, ctx_before)
            origin = str(row.get("source_origin") or "hf_pool")
            items.append(
                {
                    "id": str(row.get("id") or f"src_{hashlib.sha1(f'{origin}::{ckey}'.encode('utf-8')).hexdigest()[:16]}"),
                    "source_text": text,
                    "source_origin": origin,
                    "context_type": str(row.get("context_type") or ContextType.DIALOGUE.value),
                    "license": str(row.get("license") or "see_upstream_hf_card"),
                    "group_id": str(row.get("group_id") or ""),
                    "context_before": ctx_before,
                    "mode": mode,
                    "complexity": str(row.get("complexity") or meta["complexity"]),
                    "genre": str(row.get("genre") or meta["genre"]),
                }
            )

    if getattr(args, "shuffle", True):
        random.Random(int(getattr(args, "seed", 42))).shuffle(items)
    max_total = int(getattr(args, "max_total", 0) or 0)
    if max_total > 0:
        items = items[:max_total]

    for item in items:
        origin_counts[item["source_origin"]] += 1
        mode_counts[item["mode"]] += 1
        complexity_counts[item["complexity"]] += 1
        genre_counts[item["genre"]] += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for obj in items:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    summary = {
        "command": "prepare-hf-pool",
        "source_pool": str(source_pool_path),
        "output_path": str(out_path),
        "rows_read": total_read,
        "kept_source_lines": len(items),
        "heldout_keys_guarded": len(heldout_keys),
        "mode_breakdown": dict(mode_counts),
        "complexity_breakdown": dict(complexity_counts),
        "genre_breakdown": dict(genre_counts),
        "origins": dict(origin_counts),
        "skipped_breakdown": dict(skip_counts),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_merge_pools(args: argparse.Namespace) -> dict[str, Any]:
    """Merge multiple curated source pools (e.g., 220k built-in + 80k personal) without duplicates or leakage."""
    heldout_keys = load_heldout_source_keys(Path(args.val_path), Path(args.test_path))
    seen_keys: set[str] = set()
    merged: list[dict[str, Any]] = []
    pool_counts: dict[str, int] = {}
    mode_counts: Counter[str] = Counter()
    duplicates_dropped = 0

    for pool_str in args.pool:
        p = Path(pool_str)
        if not p.exists():
            pool_counts[str(p)] = 0
            continue
        added = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                ckey = canonical_key_text(str(item.get("source_text") or ""))
                if not ckey or ckey in heldout_keys:
                    continue
                if ckey in seen_keys:
                    duplicates_dropped += 1
                    continue
                seen_keys.add(ckey)
                merged.append(item)
                mode_counts[str(item.get("mode") or "standard")] += 1
                added += 1
        pool_counts[str(p)] = added

    if not args.no_shuffle:
        rng = random.Random(int(args.seed))
        rng.shuffle(merged)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for obj in merged:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    summary = {
        "command": "merge-pools",
        "output_path": str(out_path),
        "total_merged_lines": len(merged),
        "cross_pool_duplicates_dropped": duplicates_dropped,
        "pool_contributions": pool_counts,
        "mode_breakdown": dict(mode_counts),
        "shuffled_seed": None if args.no_shuffle else int(args.seed),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_push_hf(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    if not (out_dir / "distilled_train.jsonl").exists():
        raise FileNotFoundError(f"distilled_train.jsonl not found inside {out_dir}")
    url = push_distill_dir_to_hf(out_dir, args.hf_repo, private=not args.public)
    summary = {
        "command": "push-hf",
        "output_dir": str(out_dir),
        "hf_repo": args.hf_repo,
        "private": not args.public,
        "url": url,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_audit(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"Distilled JSONL not found: {input_path}")

    heldout_keys = load_heldout_source_keys(Path(args.val_path), Path(args.test_path))
    total = 0
    valid_records = 0
    leaked = 0
    non_roman = 0
    mislabeled_human = 0
    seen_pairs: set[tuple[str, str]] = set()
    duplicates = 0
    length_ratios: list[float] = []
    origin_counts: Counter[str] = Counter()

    for rec in iter_canonical_jsonl(input_path):
        total += 1
        origin_counts[rec.source_dataset] += 1
        if rec.source_type != SourceType.SYNTHETIC.value:
            mislabeled_human += 1
        if canonical_key_text(rec.source_text) in heldout_keys:
            leaked += 1
        if script_purity_rate([rec.target_text]) < 1.0:
            non_roman += 1
        pair_key = (canonical_key_text(rec.source_text), canonical_key_text(rec.target_text))
        if pair_key in seen_pairs:
            duplicates += 1
        else:
            seen_pairs.add(pair_key)
        outcome = validate_canonical_record(rec)
        if outcome.accepted:
            valid_records += 1
        src_w = max(1, len(_WORD_RE.findall(rec.source_text)))
        tgt_w = len(_WORD_RE.findall(rec.target_text))
        length_ratios.append(tgt_w / src_w)

    ready = (
        total > 0
        and leaked == 0
        and non_roman == 0
        and mislabeled_human == 0
        and valid_records == total
    )
    summary = {
        "command": "audit",
        "input_jsonl": str(input_path),
        "total_records": total,
        "validator_passed": valid_records,
        "heldout_leakage_count": leaked,
        "non_roman_count": non_roman,
        "mislabeled_non_synthetic_count": mislabeled_human,
        "exact_duplicate_pairs": duplicates,
        "avg_target_to_source_word_ratio": round(sum(length_ratios) / max(1, len(length_ratios)), 3),
        "source_datasets": dict(origin_counts),
        "ready_for_direct_student_training": ready,
        "next_train_command": (
            f"python3 scripts/train_direct_hinglish_kaggle.py "
            f"--config configs/train_direct_hinglish_mt5_small.json "
            f"--extra-train-jsonl {input_path} "
            f"--output-dir ./hinglish_direct_v2"
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct English -> Roman Hinglish (en -> hi-Latn) teacher distillation pipeline (vLLM/Transformers, zero API keys)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_prep = sub.add_parser("prepare-sources", help="Collect & deduplicate clean English dialogue lines.")
    p_prep.add_argument("--hf-dataset", action="append", default=[], help="Open-license HF dataset (daily_dialog, empathetic_dialogues, tatoeba, or repo id).")
    p_prep.add_argument("--input-srt-dir", action="append", default=[], help="Local folder with .srt/.vtt/.ass/.ssa subtitle files (kept private, never committed).")
    p_prep.add_argument("--input-txt", action="append", default=[], help="Local plain-text file (1 English line per row; auto-strips '>' prefixes).")
    p_prep.add_argument("--input-csv", action="append", default=[], help="Local CSV file (reads quote/text/dialogue/line/caption/en columns; repairs ALL-CAPS comic bubbles).")
    p_prep.add_argument("--input-jsonl", action="append", default=[], help="Local JSONL file with source_text/text/en, optional context_before, and optional mode field.")
    p_prep.add_argument("--mode-tag", default="standard", help="Default adaptive mode tag for imported rows (e.g. standard, mature, or nsfw).")
    p_prep.add_argument("--max-per-dataset", type=int, default=15000)
    p_prep.add_argument("--max-total", type=int, default=50000)
    p_prep.add_argument("--min-words", type=int, default=2)
    p_prep.add_argument("--max-words", type=int, default=45)
    p_prep.add_argument("--smart-curate", action="store_true", help="Enable automatic 20/50/30 complexity balancing, sarcasm/idiom boost, rare-word novelty scoring & repetitive opener cap.")
    p_prep.add_argument("--oversample-factor", type=int, default=3, help="Scan Nx raw candidates per target row when --smart-curate is enabled so only the richest rows are kept.")
    p_prep.add_argument("--max-opener-freq", type=int, default=200, help="Max occurrences allowed for the same 3-word opener when --smart-curate is enabled.")
    p_prep.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    p_prep.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))
    p_prep.add_argument("--output", required=True, help="Output JSONL path for source_pool.jsonl.")

    p_gen = sub.add_parser("generate", help="Run Qwen teacher distillation with auto-resume & 12-check QC.")
    p_gen.add_argument("--source-pool", required=True, help="Input source_pool.jsonl from prepare-sources.")
    p_gen.add_argument("--output-dir", required=True, help="Output directory (e.g. /content/drive/MyDrive/hinglish_distill).")
    p_gen.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL, help="Hugging Face Qwen checkpoint (default: nicklas373/Huihui-Qwen3.5-9B-abliterated-AWQ).")
    p_gen.add_argument("--tokenizer-id", default=None, help="Optional tokenizer repo override (auto-uses Qwen/Qwen3.5-9B for Qwen3.5-9B checkpoints).")
    p_gen.add_argument("--backend", choices=["vllm", "transformers", "mock"], default="vllm")
    p_gen.add_argument("--style-profile", default=str(DEFAULT_STYLE_PROFILE))
    p_gen.add_argument("--prompt-config", default=str(DEFAULT_PROMPT_CONFIG), help="Editable JSON file with Qwen translation rules, mode instructions & few-shot Hinglish examples.")
    p_gen.add_argument("--batch-size", type=int, default=128)
    p_gen.add_argument("--tensor-parallel-size", type=int, default=1, help="1 for Colab T4, 2 for Kaggle T4 x2.")
    p_gen.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_gen.add_argument("--max-model-len", type=int, default=1536)
    p_gen.add_argument("--max-num-seqs", type=int, default=64, help="Max concurrent vLLM sequences (64 maximizes T4 throughput with 1536 ctx).")
    p_gen.add_argument("--quantization", default="auto", help="auto (reads config.json: compressed-tensors/awq/gptq), compressed-tensors, awq, gptq, bitsandbytes, or none.")
    p_gen.add_argument("--keep-vision-encoder", action="store_true", help="Keep VLM vision encoder loaded (default skips it via language_model_only=True to save ~2GB VRAM on T4).")
    p_gen.add_argument("--no-prefix-caching", action="store_true", help="Disable vLLM automatic prefix caching (enabled by default to speed up few-shot prompts).")
    p_gen.add_argument("--enforce-eager", action="store_true", default=True, help="Enable eager mode on Tesla T4 (sm_75) to avoid CUDA graph / Mamba cache OOM.")
    p_gen.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false", help="Enable CUDA graphs on newer GPUs (L4/A100/H100).")
    p_gen.add_argument("--no-4bit", action="store_true", help="Disable 4-bit bitsandbytes in transformers fallback.")
    p_gen.add_argument("--temperature", type=float, default=0.25)
    p_gen.add_argument("--max-tokens", type=int, default=96)
    p_gen.add_argument("--strict-spelling", action="store_true", help="Reject outputs containing SMS shorthand listed in anime_style_profile.json.")
    p_gen.add_argument("--resume", action="store_true", help="Resume from processed_ids.txt (or HF Hub backup) without re-translating done rows.")
    p_gen.add_argument("--limit", type=int, default=0, help="Optional cap on lines processed in this run (0 = all).")
    p_gen.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    p_gen.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))
    p_gen.add_argument("--dry-run", action="store_true", help="Use mock teacher locally for zero-GPU pipeline verification.")
    p_gen.add_argument("--hf-push-repo", default=None, help="Optional HF Dataset repo (e.g. username/hinglish-300k-direct) for immediate periodic + final backup.")
    p_gen.add_argument("--hf-sync-every", type=int, default=5000, help="Auto-sync progress to HF Dataset Hub every N rows during long runs (0 = end of run only).")
    p_gen.add_argument("--public-hf", action="store_true", help="Make pushed HF dataset public (default: private).")
    p_gen.add_argument("--quiet", action="store_true")

    p_hfpool = sub.add_parser(
        "prepare-hf-pool",
        help="Re-hydrate an already-curated source pool straight from HF Hub (fastest fresh-runtime path).",
    )
    p_hfpool.add_argument("--hf-dataset-repo", default=None, help="HF Dataset repo holding the curated pool, e.g. Gunpark7965/english-text-dataset-include-nsfw.")
    p_hfpool.add_argument("--hf-filename", default="source_pool_300k.jsonl", help="File name inside the HF dataset repo.")
    p_hfpool.add_argument("--hf-revision", default=None, help="Optional branch/revision of the HF dataset repo.")
    p_hfpool.add_argument("--input-jsonl", default=None, help="Or use a local curated pool JSONL instead of downloading.")
    p_hfpool.add_argument("--output", required=True, help="Output source pool JSONL path (e.g. Drive source_pool_300k.jsonl).")
    p_hfpool.add_argument("--max-total", type=int, default=0, help="Optional cap on kept rows (0 = keep all).")
    p_hfpool.add_argument("--mode-tag", default=None, help="Fallback mode when a row carries no mode (standard/mature/nsfw).")
    p_hfpool.add_argument("--min-words", type=int, default=2)
    p_hfpool.add_argument("--max-words", type=int, default=45)
    p_hfpool.add_argument("--seed", type=int, default=42)
    p_hfpool.add_argument("--no-shuffle", dest="shuffle", action="store_false", help="Keep original file order.")
    p_hfpool.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    p_hfpool.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))

    p_merge = sub.add_parser("merge-pools", help="Merge multiple curated pools (e.g. 220k built-in + 80k personal) into one shuffled pool.")
    p_merge.add_argument("--pool", action="append", required=True, help="Input pool JSONL path (repeat for multiple pools).")
    p_merge.add_argument("--output", required=True, help="Merged output pool JSONL path.")
    p_merge.add_argument("--seed", type=int, default=42)
    p_merge.add_argument("--no-shuffle", action="store_true")
    p_merge.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    p_merge.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))

    p_aud = sub.add_parser("audit", help="Audit distilled JSONL for zero leakage, Roman purity & training readiness.")
    p_aud.add_argument("--input-jsonl", required=True)
    p_aud.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    p_aud.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))

    p_push = sub.add_parser("push-hf", help="Upload distilled_train.jsonl + resume state to Hugging Face Dataset Hub.")
    p_push.add_argument("--output-dir", required=True)
    p_push.add_argument("--hf-repo", required=True, help="Target HF Dataset repo id (e.g. username/hinglish-300k-direct).")
    p_push.add_argument("--public", action="store_true", help="Make repo public (default: private).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "prepare-sources":
        cmd_prepare_sources(args)
    elif args.subcommand == "prepare-hf-pool":
        cmd_prepare_hf_pool(args)
    elif args.subcommand == "generate":
        cmd_generate(args)
    elif args.subcommand == "audit":
        cmd_audit(args)
    elif args.subcommand == "merge-pools":
        cmd_merge_pools(args)
    elif args.subcommand == "push-hf":
        cmd_push_hf(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
