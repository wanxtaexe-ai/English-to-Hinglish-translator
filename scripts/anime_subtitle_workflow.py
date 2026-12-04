#!/usr/bin/env python3
"""Android-friendly, stdlib-only Anime Subtitle Translation Workflow (Prepare -> External Free LLM -> Assemble & QA).

100% executable inside the zero-dependency Arena sandbox (and on Android Termux or Kaggle)
without requiring a laptop, local GPU, or paid services.

Workflow:
  1. `prepare`: Reads an English .srt/.vtt episode, runs our connected SQLite LinguisticTranslationPlanner
     + optional locked character gender map, and exports compact 25-cue prompt batches ready for free
     Google AI Studio (browser copy/paste) or free Gemini / Groq / OpenRouter API calls.
  2. `assemble`: Reads the returned JSON translations, strictly enforces 100% Roman-only (`hi-Latn`)
     purity, runs Hindi/Hinglish gender grammar auditing on locked speakers, checks cue alignment,
     and outputs a ready-to-watch Roman Hinglish `.srt` file + QA report.
"""

from __future__ import annotations

import argparse
import json
import sys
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

SYSTEM_INSTRUCTIONS = (
    "You are an expert English -> natural Roman Hinglish anime subtitle translator.\n"
    "Hard rules:\n"
    "1. Output ONLY Roman script (Latin alphabet A-Z, digits, standard punctuation). NEVER use Devanagari or Urdu script.\n"
    "2. Preserve natural Indian urban/anime code-mixing (keep natural English words like phone, sorry, mission, deadline where natural).\n"
    "3. Strictly obey each cue's locked speaker_gender and addressee_gender for Hindi/Hinglish verbs/adjectives. "
    "If gender is 'unknown', avoid unsupported gender assumptions (prefer gender-neutral phrasing when natural).\n"
    "4. Match each cue's pragmatic tone (playful vs hostile, formal aap vs informal tum/tu, profanity calibration).\n"
    "5. Return ONLY a valid JSON array with exact objects: [{\"index\": <int>, \"hinglish\": \"<roman hinglish>\"}]."
)


def _load_character_genders(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in raw.items()}


def _to_gender_state(val: str | None) -> GenderState:
    if not val:
        return GenderState.UNKNOWN
    try:
        return GenderState(val.strip().lower())
    except ValueError:
        return GenderState.UNKNOWN


def prepare_subtitle_batches(
    subtitle_path: Path,
    out_dir: Path,
    *,
    series_title: str = "Untitled Anime",
    episode_label: str = "Episode 1",
    batch_size: int = 25,
    profanity_mode: str = "preserve",
    character_genders: dict[str, str] | None = None,
    knowledge_db: str | Path | None = None,
) -> dict[str, Any]:
    """Generate context- & pragmatics-conditioned subtitle translation prompt batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    text = subtitle_path.read_text(encoding="utf-8")
    cues = list(iter_subtitle_cues(text))
    if not cues:
        raise ValueError(f"No subtitle cues found in {subtitle_path}")

    genders = {k.lower(): v.lower() for k, v in (character_genders or {}).items()}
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
            enriched_cues.append(
                {
                    "index": cue.index,
                    "start": cue.start,
                    "end": cue.end,
                    "scene_break_before": cue.scene_break_before,
                    "speaker": speaker or "unknown",
                    "speaker_gender": spk_gender_str,
                    "source_en": cue.raw_text,
                    "pragmatics_hint": {
                        "intentions": prag["intentions"][:3],
                        "emotions": [e["emotion"] for e in prag["emotions"][:3]],
                        "register": prag["social_register"],
                        "honorific": gram["honorific_pronoun"],
                        "aggression": prag["aggression"],
                        "profanity_level": prag["profanity_level"],
                    },
                    "keep_english": plan["code_switching_plan"]["keep_english_terms"][:5],
                }
            )
    finally:
        kb.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    batches: list[dict[str, Any]] = []
    for b_idx in range(0, len(enriched_cues), batch_size):
        chunk = enriched_cues[b_idx : b_idx + batch_size]
        batch_num = (b_idx // batch_size) + 1
        prev_tail = enriched_cues[max(0, b_idx - 3) : b_idx]
        prev_context_lines = [
            f"  #{c['index']} ({c['speaker']}): {c['source_en']}" for c in prev_tail
        ]

        prompt_lines = [
            SYSTEM_INSTRUCTIONS,
            "",
            f"Series: {series_title} | {episode_label} | Batch {batch_num} (cues {chunk[0]['index']}..{chunk[-1]['index']})",
        ]
        if genders:
            prompt_lines.append("Locked Character Genders: " + json.dumps(genders, ensure_ascii=False))
        if prev_context_lines:
            prompt_lines.append("Previous Dialogue Context (do NOT re-translate):")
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
    character_genders: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Rebuild .srt from translated cue JSON and strictly audit Roman purity & gender grammar."""
    cues = list(iter_subtitle_cues(subtitle_path.read_text(encoding="utf-8")))
    raw_items = json.loads(translations_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("translations_json must be a JSON array of {index, hinglish} objects")

    by_index: dict[int, str] = {}
    for item in raw_items:
        idx = int(item["index"])
        by_index[idx] = str(item.get("hinglish", "")).strip()

    genders = {k.lower(): v.lower() for k, v in (character_genders or {}).items()}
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

    p_prep = sub.add_parser("prepare", help="Prepare context/pragmatics-conditioned prompt batches from .srt/.vtt")
    p_prep.add_argument("subtitle_file", type=Path)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--series", default="Untitled Anime")
    p_prep.add_argument("--episode", default="Episode 1")
    p_prep.add_argument("--batch-size", type=int, default=25)
    p_prep.add_argument("--profanity-mode", default="preserve", choices=["preserve", "soften", "clean"])
    p_prep.add_argument("--characters-json", type=Path, default=None)

    p_asm = sub.add_parser("assemble", help="Validate Roman purity & gender grammar and rebuild Hinglish .srt")
    p_asm.add_argument("subtitle_file", type=Path)
    p_asm.add_argument("translations_json", type=Path)
    p_asm.add_argument("--out-srt", type=Path, required=True)
    p_asm.add_argument("--characters-json", type=Path, default=None)

    args = parser.parse_args()
    genders = _load_character_genders(args.characters_json)

    if args.cmd == "prepare":
        res = prepare_subtitle_batches(
            args.subtitle_file,
            args.out_dir,
            series_title=args.series,
            episode_label=args.episode,
            batch_size=args.batch_size,
            profanity_mode=args.profanity_mode,
            character_genders=genders,
        )
    else:
        res = assemble_and_audit_subtitles(
            args.subtitle_file,
            args.translations_json,
            args.out_srt,
            character_genders=genders,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
