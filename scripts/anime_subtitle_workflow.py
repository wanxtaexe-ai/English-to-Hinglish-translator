#!/usr/bin/env python3
"""Android-friendly, stdlib-only Anime Subtitle Translation Workflow.

100% executable inside the zero-dependency Arena sandbox (and on Android Termux or Kaggle)
without requiring a laptop, local GPU, or paid services.

Subcommands:
  1. `profile`: Inspects a user-subbed English + Hinglish .srt/.vtt pair and reports alignment,
     Roman purity, spelling fingerprint, Japanese honorific retention, and style diagnostics.
  2. `prepare`: Reads a raw English .srt/.vtt episode (with or without Speaker: prefixes), applies
     `configs/anime_style_profile.json`, a character cast sheet (`--cast-json` or `--characters-json`),
     and our connected SQLite LinguisticTranslationPlanner, exporting compact 25-cue prompt batches
     ready for free Google AI Studio (Android Chrome) or free Gemini/Groq/OpenRouter APIs.
  3. `assemble`: Validates returned JSON translations (100% Roman-only purity, Hindi/Hinglish gender
     grammar audit on known speakers, cue alignment) and rebuilds a ready-to-watch Roman Hinglish `.srt`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.domain.models import GenderConditioning, GenderState
from hinglish.gender.grammar import GenderGrammarAnalyzer
from hinglish.knowledge.bootstrap import open_knowledge_store
from hinglish.knowledge.phonology import RomanizationEngine
from hinglish.knowledge.planner import LinguisticTranslationPlanner
from hinglish.subtitles.processor import format_srt_cue, iter_subtitle_cues

DEFAULT_STYLE_PROFILE_PATH = ROOT / "configs" / "anime_style_profile.json"


def _load_json_optional(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_cast_sheet(
    characters_json: dict[str, Any] | None = None,
    cast_json: dict[str, Any] | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Normalize either simple {name: gender} or rich cast list/dict into gender map + prompt cast sheet."""
    gender_map: dict[str, str] = {}
    cast_entries: list[dict[str, Any]] = []

    if characters_json:
        for name, val in characters_json.items():
            if isinstance(val, dict):
                g = str(val.get("gender", "unknown")).strip().lower()
                gender_map[str(name).strip().lower()] = g
                entry = {"name": str(name).strip(), "gender": g}
                for k in ("role", "honorific", "voice", "notes"):
                    if k in val:
                        entry[k] = val[k]
                cast_entries.append(entry)
            else:
                g = str(val).strip().lower()
                gender_map[str(name).strip().lower()] = g
                cast_entries.append({"name": str(name).strip(), "gender": g})

    if cast_json:
        items = cast_json.get("characters", cast_json) if isinstance(cast_json, dict) else cast_json
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                name = str(item["name"]).strip()
                g = str(item.get("gender", "unknown")).strip().lower()
                gender_map[name.lower()] = g
                cast_entries.append(item)
        elif isinstance(items, dict):
            for name, val in items.items():
                if isinstance(val, dict):
                    g = str(val.get("gender", "unknown")).strip().lower()
                    gender_map[str(name).strip().lower()] = g
                    cast_entries.append({"name": str(name).strip(), **val, "gender": g})
                else:
                    g = str(val).strip().lower()
                    gender_map[str(name).strip().lower()] = g
                    cast_entries.append({"name": str(name).strip(), "gender": g})

    return gender_map, cast_entries


def _build_system_instructions(style_profile: dict[str, Any], profanity_mode: str) -> str:
    ortho = style_profile.get("orthography_preferences", {})
    anime = style_profile.get("anime_conventions", {})
    avoid = ", ".join(ortho.get("avoid_sms_shorthand", ["nhi", "hu", "mai", "wo", "ye", "bohot"]))
    hon = ", ".join(anime.get("preserve_japanese_honorifics", ["-senpai", "-kun", "-chan", "-san", "-sama", "-sensei"]))
    lines = [
        "You are an expert English -> natural Roman Hinglish anime subtitle translator.",
        "Hard rules:",
        "1. Output ONLY Roman script (Latin alphabet A-Z, digits, standard punctuation, anime title brackets 「」 or —). NEVER use Devanagari or Urdu script.",
        f"2. Follow clean standard Hinglish spelling: '{ortho.get('first_person_pronoun', 'main')}' (I) vs '{ortho.get('in_postposition', 'mein')}' (in), "
        f"'{ortho.get('copula_1sg', 'hoon')}', '{ortho.get('negation', 'nahi')}', '{ortho.get('third_person_distal', 'woh')}', "
        f"'{ortho.get('third_person_proximal', 'yeh')}', '{ortho.get('more_adverb', 'zyada')}', '{ortho.get('why_question', 'kyun')}', "
        f"'{ortho.get('very_intensifier', 'bahut')}'. AVOID SMS shorthand ({avoid}).",
        f"3. Preserve Japanese anime honorifics ({hon}), stutters/cutoffs (e.g. 'D-Do...' -> 'K-Kya...', 'Wh—' -> 'Ky—'), and natural English nouns/verbs (school, club, sorry, please, date, master, depend karta hai).",
        "4. Strictly obey locked character genders from the cast sheet for Hindi/Hinglish verbs & adjectives (e.g., female 'dungi/rahi hoon', male 'dunga/raha hoon'). "
        "When speaker is unlabeled in the raw .srt, infer who is speaking from dialogue flow + cast sheet; if genuinely unknown, avoid unsupported gendered assumptions.",
        f"5. Match each cue's pragmatic tone (playful vs hostile, formal aap vs informal tum/tu, profanity_mode={profanity_mode}). Do NOT artificially censor adult/ecchi/action comedy when profanity_mode=preserve.",
        '6. Return ONLY a valid JSON array with exact objects: [{"index": <int>, "hinglish": "<roman hinglish>"}]. Preserve exact cue count and indices.',
    ]
    return "\n".join(lines)


def _to_gender_state(val: str | None) -> GenderState:
    if not val:
        return GenderState.UNKNOWN
    try:
        return GenderState(val.strip().lower())
    except ValueError:
        return GenderState.UNKNOWN


def profile_parallel_subtitles(en_path: Path, hi_path: Path) -> dict[str, Any]:
    """Analyze a user-subbed English + Hinglish subtitle pair for alignment, purity & style fingerprint."""
    en_cues = list(iter_subtitle_cues(en_path.read_text(encoding="utf-8-sig")))
    hi_cues = list(iter_subtitle_cues(hi_path.read_text(encoding="utf-8-sig")))
    romanizer = RomanizationEngine()

    idx_mismatches = sum(1 for e, h in zip(en_cues, hi_cues) if e.index != h.index)
    ts_mismatches = sum(1 for e, h in zip(en_cues, hi_cues) if e.start != h.start or e.end != h.end)

    purity_failures: list[dict[str, Any]] = []
    word_counts: Counter[str] = Counter()
    jp_honorifics: Counter[str] = Counter()
    en_kept: Counter[str] = Counter()
    labeled_speakers = 0

    for e, h in zip(en_cues, hi_cues):
        if e.segments and e.segments[0].speaker_name:
            labeled_speakers += 1
        p = romanizer.validate_roman_only(h.raw_text)
        if not p["valid"]:
            purity_failures.append({"index": h.index, "text": h.raw_text, "issues": p["issues"]})
        for tok in re.findall(r"[A-Za-z']+", h.raw_text):
            word_counts[tok.lower()] += 1
        for m in re.findall(r"[A-Za-z]+-(?:senpai|kun|chan|san|sama|sensei)\b", h.raw_text, re.I):
            jp_honorifics[m.lower()] += 1
        e_toks = set(re.findall(r"[A-Za-z']+", e.raw_text.lower()))
        h_toks = set(re.findall(r"[A-Za-z']+", h.raw_text.lower()))
        for shared in e_toks & h_toks:
            if len(shared) >= 4:
                en_kept[shared] += 1

    spelling_groups = {
        "main_vs_mein_vs_mai": {w: word_counts[w] for w in ("main", "mein", "mai", "me")},
        "hoon_vs_hu": {w: word_counts[w] for w in ("hoon", "hu", "hun")},
        "nahi_vs_nahin_vs_nhi": {w: word_counts[w] for w in ("nahi", "nahin", "nhi")},
        "woh_vs_wo": {w: word_counts[w] for w in ("woh", "wo", "voh", "vo")},
        "yeh_vs_ye": {w: word_counts[w] for w in ("yeh", "ye")},
        "zyada_vs_jada": {w: word_counts[w] for w in ("zyada", "jyada", "jada")},
        "kyun_vs_kyu": {w: word_counts[w] for w in ("kyun", "kyu", "kyo")},
        "bahut_vs_bohot": {w: word_counts[w] for w in ("bahut", "bohot", "bohat")},
        "honorific_pronouns": {w: word_counts[w] for w in ("aap", "tum", "tu")},
    }

    return {
        "en_cues": len(en_cues),
        "hi_cues": len(hi_cues),
        "aligned_1_to_1": (len(en_cues) == len(hi_cues) and idx_mismatches == 0 and ts_mismatches == 0),
        "index_mismatches": idx_mismatches,
        "timestamp_mismatches": ts_mismatches,
        "has_explicit_speaker_prefixes": labeled_speakers > 0,
        "explicit_speaker_prefix_cues": labeled_speakers,
        "roman_purity_failures": purity_failures,
        "roman_purity_rate": round((len(hi_cues) - len(purity_failures)) / max(1, len(hi_cues)), 4),
        "spelling_fingerprint": spelling_groups,
        "top_japanese_honorifics": jp_honorifics.most_common(12),
        "top_retained_english_words": en_kept.most_common(20),
    }


def prepare_subtitle_batches(
    subtitle_path: Path,
    out_dir: Path,
    *,
    series_title: str = "Untitled Anime",
    episode_label: str = "Episode 1",
    batch_size: int = 25,
    profanity_mode: str = "preserve",
    character_genders: dict[str, Any] | None = None,
    cast_sheet: dict[str, Any] | None = None,
    style_profile_path: Path | None = None,
    knowledge_db: str | Path | None = None,
) -> dict[str, Any]:
    """Generate context-, cast-, style- & pragmatics-conditioned subtitle translation prompt batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    text = subtitle_path.read_text(encoding="utf-8-sig")
    cues = list(iter_subtitle_cues(text))
    if not cues:
        raise ValueError(f"No subtitle cues found in {subtitle_path}")

    genders, cast_entries = _normalize_cast_sheet(character_genders, cast_sheet)
    style_path = style_profile_path if style_profile_path is not None else DEFAULT_STYLE_PROFILE_PATH
    style_profile = _load_json_optional(style_path)
    system_prompt = _build_system_instructions(style_profile, profanity_mode)

    kb = open_knowledge_store(knowledge_db or ":memory:")
    planner = LinguisticTranslationPlanner(kb)
    try:
        enriched_cues: list[dict[str, Any]] = []
        for cue in cues:
            speaker = cue.segments[0].speaker_name if cue.segments else None
            spk_gender_str = genders.get(speaker.lower(), "unknown") if speaker else "unknown"
            g_cond = GenderConditioning(
                speaker_gender=_to_gender_state(spk_gender_str),
                addressee_gender=GenderState.UNKNOWN,
                neutral_preferred=(spk_gender_str == "unknown"),
            )
            plan = planner.analyze(
                source_text=cue.raw_text,
                gender_conditioning=g_cond,
                profanity_mode=profanity_mode,
            )
            prag = plan["pragmatics"]
            gram = plan["grammar_plan"]
            cue_obj: dict[str, Any] = {
                "index": cue.index,
                "start": cue.start,
                "end": cue.end,
                "source_en": cue.raw_text,
                "pragmatics_hint": {
                    "intentions": prag["intentions"][:3],
                    "emotions": [e["emotion"] for e in prag["emotions"][:3]],
                    "register": prag["social_register"],
                    "honorific": gram["honorific_pronoun"],
                    "aggression": prag["aggression"],
                    "profanity_level": prag["profanity_level"],
                },
            }
            if cue.scene_break_before:
                cue_obj["scene_break_before"] = True
            if speaker:
                cue_obj["speaker"] = speaker
                cue_obj["speaker_gender"] = spk_gender_str
            keep_en = plan["code_switching_plan"]["keep_english_terms"][:5]
            if keep_en:
                cue_obj["keep_english"] = keep_en
            enriched_cues.append(cue_obj)
    finally:
        kb.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    batches: list[dict[str, Any]] = []
    for b_idx in range(0, len(enriched_cues), batch_size):
        chunk = enriched_cues[b_idx : b_idx + batch_size]
        batch_num = (b_idx // batch_size) + 1
        prev_tail = enriched_cues[max(0, b_idx - 4) : b_idx]
        prev_context_lines = [
            f"  #{c['index']}{(' (' + c['speaker'] + ')') if c.get('speaker') else ''}: {c['source_en']}"
            for c in prev_tail
        ]

        prompt_lines = [
            system_prompt,
            "",
            f"Series: {series_title} | {episode_label} | Batch {batch_num} (cues {chunk[0]['index']}..{chunk[-1]['index']})",
        ]
        if cast_entries:
            prompt_lines.append("Episode Cast & Locked Genders (use dialogue context when speaker is unlabeled):")
            prompt_lines.append(json.dumps(cast_entries, ensure_ascii=False))
        if prev_context_lines:
            prompt_lines.append("Previous Dialogue Context (for continuity only — do NOT re-translate):")
            prompt_lines.extend(prev_context_lines)
        prompt_lines.append("")
        prompt_lines.append("Translate these cues into natural Roman Hinglish JSON array:")
        prompt_lines.append(json.dumps(chunk, indent=2, ensure_ascii=False))

        prompt_text = "\n".join(prompt_lines) + "\n"
        prompt_file = out_dir / f"batch_{batch_num:02d}_prompt.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")

        batches.append(
            {
                "batch_number": batch_num,
                "cue_start": chunk[0]["index"],
                "cue_end": chunk[-1]["index"],
                "cue_count": len(chunk),
                "prompt_file": str(prompt_file),
                "approx_chars": len(prompt_text),
            }
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_subtitle": str(subtitle_path),
        "series_title": series_title,
        "episode_label": episode_label,
        "style_profile": style_profile.get("profile_name", "default"),
        "cast_entries_count": len(cast_entries),
        "total_cues": len(enriched_cues),
        "batch_size": batch_size,
        "total_batches": len(batches),
        "estimated_free_api_requests": len(batches),
        "batches": batches,
    }
    manifest_path = out_dir / "batches_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def assemble_and_audit_subtitles(
    subtitle_path: Path,
    translations_json_path: Path,
    output_srt_path: Path,
    *,
    character_genders: dict[str, Any] | None = None,
    cast_sheet: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild .srt from translated cue JSON and strictly audit Roman purity & gender grammar."""
    cues = list(iter_subtitle_cues(subtitle_path.read_text(encoding="utf-8-sig")))
    raw_items = json.loads(translations_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("translations_json must be a JSON array of {index, hinglish} objects")

    by_index: dict[int, str] = {}
    for item in raw_items:
        idx = int(item["index"])
        by_index[idx] = str(item.get("hinglish", "")).strip()

    genders, _ = _normalize_cast_sheet(character_genders, cast_sheet)
    romanizer = RomanizationEngine()
    grammar_auditor = GenderGrammarAnalyzer()

    srt_blocks: list[str] = []
    missing_indices: list[int] = []
    purity_failures: list[dict[str, Any]] = []
    gender_warnings: list[dict[str, Any]] = []

    for cue in cues:
        tr = by_index.get(cue.index, "")
        if not tr:
            missing_indices.append(cue.index)
            tr = f"[MISSING TRANSLATION] {cue.raw_text}"
        else:
            purity = romanizer.validate_roman_only(tr)
            if not purity["valid"]:
                purity_failures.append(
                    {"index": cue.index, "text": tr, "issues": purity["issues"]}
                )
            speaker = cue.segments[0].speaker_name if cue.segments else None
            spk_gender = _to_gender_state(genders.get(speaker.lower()) if speaker else None)
            if spk_gender in (GenderState.MALE, GenderState.FEMALE):
                audit = grammar_auditor.audit_agreement(
                    tr,
                    expected_speaker_gender=spk_gender,
                )
                if audit.status == "mismatch":
                    gender_warnings.append(
                        {
                            "index": cue.index,
                            "speaker": speaker,
                            "expected_gender": spk_gender.value,
                            "text": tr,
                            "details": audit.details,
                        }
                    )

        srt_blocks.append(format_srt_cue(cue.index, cue.start, cue.end, tr))

    output_srt_path.parent.mkdir(parents=True, exist_ok=True)
    output_srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

    return {
        "output_srt": str(output_srt_path),
        "total_cues": len(cues),
        "translated_cues": len(cues) - len(missing_indices),
        "missing_indices": missing_indices,
        "roman_purity_failures": purity_failures,
        "gender_grammar_warnings": gender_warnings,
        "all_qa_checks_passed": (
            len(missing_indices) == 0
            and len(purity_failures) == 0
            and len(gender_warnings) == 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Android-friendly English -> Roman Hinglish anime subtitle workflow.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile", help="Inspect alignment, purity & style fingerprint of an En+Hinglish .srt pair")
    p_prof.add_argument("en_subtitle", type=Path)
    p_prof.add_argument("hi_subtitle", type=Path)

    p_prep = sub.add_parser("prepare", help="Prepare context/cast/style/pragmatics-conditioned prompt batches from .srt/.vtt")
    p_prep.add_argument("subtitle_file", type=Path)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--series", default="Untitled Anime")
    p_prep.add_argument("--episode", default="Episode 1")
    p_prep.add_argument("--batch-size", type=int, default=25)
    p_prep.add_argument("--profanity-mode", default="preserve", choices=["preserve", "soften", "clean"])
    p_prep.add_argument("--characters-json", type=Path, default=None)
    p_prep.add_argument("--cast-json", type=Path, default=None)
    p_prep.add_argument("--style-profile", type=Path, default=DEFAULT_STYLE_PROFILE_PATH)

    p_asm = sub.add_parser("assemble", help="Validate Roman purity & gender grammar and rebuild Hinglish .srt")
    p_asm.add_argument("subtitle_file", type=Path)
    p_asm.add_argument("translations_json", type=Path)
    p_asm.add_argument("--out-srt", type=Path, required=True)
    p_asm.add_argument("--characters-json", type=Path, default=None)
    p_asm.add_argument("--cast-json", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "profile":
        res = profile_parallel_subtitles(args.en_subtitle, args.hi_subtitle)
    elif args.cmd == "prepare":
        res = prepare_subtitle_batches(
            args.subtitle_file,
            args.out_dir,
            series_title=args.series,
            episode_label=args.episode,
            batch_size=args.batch_size,
            profanity_mode=args.profanity_mode,
            character_genders=_load_json_optional(args.characters_json),
            cast_sheet=_load_json_optional(args.cast_json),
            style_profile_path=args.style_profile,
        )
    else:
        res = assemble_and_audit_subtitles(
            args.subtitle_file,
            args.translations_json,
            args.out_srt,
            character_genders=_load_json_optional(args.characters_json),
            cast_sheet=_load_json_optional(args.cast_json),
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
