"""Unified CLI for the English -> Roman Hinglish translator foundation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hinglish.data import load_jsonl, validate_records
from hinglish.evaluation import evaluate_predictions
from hinglish.subtitles import iter_subtitle_cues
from hinglish.training import dry_run_training
from hinglish.web import create_server


def _cmd_serve(args: argparse.Namespace) -> int:
    server = create_server(host=args.host, port=args.port, db_path=args.db)
    print(f"Hinglish PWA & API listening on http://{args.host}:{args.port} (db={args.db})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_validate_data(args: argparse.Namespace) -> int:
    records = load_jsonl(args.dataset)
    report = validate_records(records)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.invalid_records == 0 else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    records = load_jsonl(args.gold)
    preds = [
        line.strip()
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = evaluate_predictions(records, preds)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_parse_subtitles(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8")
    cues = list(iter_subtitle_cues(text, scene_gap_ms=args.scene_gap_ms))
    summary = {
        "file": args.file,
        "total_cues": len(cues),
        "scene_breaks": sum(1 for c in cues if c.scene_break_before),
        "sample_cues": [c.to_dict() for c in cues[: args.limit]],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_dry_run_train(args: argparse.Namespace) -> int:
    report = dry_run_training(args.config, args.dataset)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hinglish",
        description="Lightweight English -> Roman Hinglish Translator foundation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the lightweight mobile-first PWA and REST API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_serve.add_argument("--db", default="data/hinglish_memory.sqlite3", help="SQLite database path")
    p_serve.set_defaults(func=_cmd_serve)

    p_val = sub.add_parser("validate-data", help="Validate an English -> Roman Hinglish JSONL dataset")
    p_val.add_argument("dataset", help="Path to JSONL dataset file")
    p_val.set_defaults(func=_cmd_validate_data)

    p_eval = sub.add_parser("evaluate", help="Evaluate predictions against a gold JSONL dataset")
    p_eval.add_argument("--gold", required=True, help="Path to gold JSONL dataset")
    p_eval.add_argument("--predictions", required=True, help="Path to newline-delimited predictions file")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_sub = sub.add_parser("parse-subtitles", help="Stream-parse an SRT/VTT file and inspect cues/speakers")
    p_sub.add_argument("file", help="Path to .srt or .vtt file")
    p_sub.add_argument("--scene-gap-ms", type=int, default=15000)
    p_sub.add_argument("--limit", type=int, default=10)
    p_sub.set_defaults(func=_cmd_parse_subtitles)

    p_train = sub.add_parser("dry-run-train", help="Validate training config & dataset readiness (no GPU needed)")
    p_train.add_argument("--config", required=True, help="Path to JSON training config")
    p_train.add_argument("--dataset", default=None, help="Optional JSONL dataset path to validate")
    p_train.set_defaults(func=_cmd_dry_run_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
