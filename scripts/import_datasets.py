#!/usr/bin/env python3
"""Resumable, license-gated dataset importer converting raw sources to canonical JSONL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.schema import (
    AuditStatus,
    CanonicalRecord,
    ContextType,
    DATASET_REGISTRY,
    OriginStage,
    Provenance,
    QualityStatus,
    SourceType,
    make_deterministic_id,
    write_canonical_jsonl,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hinglish_top_human(raw_dir: Path) -> dict[str, Path]:
    """Download ONLY the ~3.15 MB Human Annotated Data + LICENSE.md via git sparse-checkout."""
    target_dir = raw_dir / "hinglish_top_human"
    expected_files = {
        "train": target_dir / "train.tsv",
        "validation": target_dir / "validation.tsv",
        "test": target_dir / "test.tsv",
        "license": target_dir / "LICENSE.md",
    }
    if all(p.exists() and p.stat().st_size > 0 for p in expected_files.values()):
        print(f"[resume] All Hinglish-TOP human files already present in {target_dir}")
        return expected_files

    target_dir.mkdir(parents=True, exist_ok=True)
    repo_url = "https://github.com/google-research-datasets/Hinglish-TOP-Dataset.git"

    with tempfile.TemporaryDirectory() as tmp:
        clone_dir = Path(tmp) / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                repo_url,
                str(clone_dir),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(clone_dir),
                "sparse-checkout",
                "set",
                "--no-cone",
                "/LICENSE.md",
                "/README.md",
                "/Dataset/Human Annotated Data/*",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(clone_dir), "checkout"], check=True)

        src_human = clone_dir / "Dataset" / "Human Annotated Data"
        for name, dst in (
            ("train.tsv", expected_files["train"]),
            ("validation.tsv", expected_files["validation"]),
            ("test.tsv", expected_files["test"]),
        ):
            src = src_human / name
            if not src.exists():
                raise FileNotFoundError(f"Expected file missing in cloned repo: {src}")
            dst.write_bytes(src.read_bytes())

        for doc in ("LICENSE.md", "README.md"):
            src = clone_dir / doc
            if src.exists():
                (target_dir / doc).write_bytes(src.read_bytes())

    return expected_files


def convert_hinglish_top_human(files: dict[str, Path]) -> list[CanonicalRecord]:
    records: list[CanonicalRecord] = []
    source_url = DATASET_REGISTRY["hinglish_top_human"].source_url
    for split_name in ("train", "validation", "test"):
        tsv_path = files[split_name]
        with tsv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for idx, row in enumerate(reader, start=1):
                en_q = (row.get("en_query") or "").strip()
                cs_q = (row.get("cs_query") or "").strip()
                domain = (row.get("domain") or "").strip() or None
                orig_id = f"{split_name}:{idx}"
                records.append(
                    CanonicalRecord(
                        id=make_deterministic_id("hinglish_top_human", orig_id),
                        source_text=en_q,
                        target_text=cs_q,
                        source_language="en",
                        target_language="hi-Latn",
                        source_dataset="hinglish_top_human",
                        source_type=SourceType.HUMAN.value,
                        context_type=ContextType.QUERY.value,
                        speaker=None,
                        addressee=None,
                        emotion=None,
                        tone=None,
                        license="Apache-2.0",
                        quality_status=QualityStatus.UNREVIEWED.value,
                        split=None,
                        provenance=Provenance(
                            original_id=orig_id,
                            original_split=split_name,
                            source_url=source_url,
                            origin_stage=OriginStage.ORIGINAL.value,
                            group_id=f"hinglish_top_human:{orig_id}",
                            domain=domain,
                            category_tags=[f"domain:{domain}"] if domain else [],
                        ),
                    )
                )
    return records


def convert_local_cmu_hinglish_dog(local_path: Path) -> list[CanonicalRecord]:
    """Import externally downloaded CMU Hinglish DoG JSONL rows preserving dialogue context."""
    records: list[CanonicalRecord] = []
    source_url = DATASET_REGISTRY["cmu_hinglish_dog"].source_url
    with local_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            tr = obj.get("translation") or {}
            en_text = str(tr.get("en") or obj.get("en") or "").strip()
            hi_text = str(tr.get("hi_en") or obj.get("hi_en") or "").strip()
            wiki_doc = obj.get("wikiDocumentIdx")
            date_str = str(obj.get("date") or "")
            uid = obj.get("uid")
            conv_group = f"cmu_dog:doc{wiki_doc}:{date_str}" if wiki_doc is not None else f"cmu_dog:row_{idx}"
            orig_id = f"cmu_{idx}"
            records.append(
                CanonicalRecord(
                    id=make_deterministic_id("cmu_hinglish_dog", orig_id),
                    source_text=en_text,
                    target_text=hi_text,
                    source_language="en",
                    target_language="hi-Latn",
                    source_dataset="cmu_hinglish_dog",
                    source_type=SourceType.HUMAN.value,
                    context_type=ContextType.DIALOGUE.value,
                    speaker=str(uid) if uid else None,
                    addressee=None,
                    emotion=None,
                    tone=None,
                    license="CC-BY-SA-3.0; GFDL",
                    quality_status=QualityStatus.UNREVIEWED.value,
                    split=None,
                    provenance=Provenance(
                        original_id=orig_id,
                        original_split=obj.get("split"),
                        source_url=source_url,
                        origin_stage=OriginStage.ORIGINAL.value,
                        group_id=conv_group,
                        domain="movie_conversation",
                        sequence_index=idx,
                        timestamp_start=obj.get("utcTimestamp"),
                    ),
                )
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="License-gated dataset importer converting approved raw sources into canonical JSONL."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASET_REGISTRY.keys()),
        help="Dataset key from DATASET_REGISTRY.",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory for unmodified raw downloads (default: data/raw).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output canonical JSONL path (default: data/processed/imported_<dataset>.jsonl).",
    )
    parser.add_argument(
        "--local-file",
        default=None,
        help="Optional local JSONL path for datasets downloaded outside the sandbox (e.g., cmu_hinglish_dog).",
    )
    args = parser.parse_args()

    meta = DATASET_REGISTRY[args.dataset]
    if not meta.import_allowed_by_default or meta.audit_status in (
        AuditStatus.REJECTED,
        AuditStatus.RESEARCH_ONLY,
        AuditStatus.UNVERIFIED,
    ):
        print(
            f"ERROR: Dataset '{args.dataset}' has audit status '{meta.audit_status.value}' "
            f"and is NOT approved for default training import.\n"
            f"License/Notes: {meta.license} | {meta.notes}\n"
            f"See docs/DATASET_AUDIT.md for details.",
            file=sys.stderr,
        )
        return 2

    raw_dir = Path(args.raw_dir)
    out_path = Path(args.output or f"data/processed/imported_{args.dataset}.jsonl")
    manifest_dir = Path("data/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset": args.dataset,
        "audit_status": meta.audit_status.value,
        "license": meta.license,
        "source_url": meta.source_url,
        "files": {},
    }

    if args.dataset == "hinglish_top_human":
        files = download_hinglish_top_human(raw_dir)
        for label, fpath in files.items():
            manifest["files"][label] = {
                "path": str(fpath),
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
        records = convert_hinglish_top_human(files)
    elif args.dataset == "cmu_hinglish_dog":
        if not args.local_file:
            print(
                "ERROR: cmu_hinglish_dog cannot be downloaded directly from Hugging Face inside "
                "this sandbox. Download externally and pass --local-file <path.jsonl>.",
                file=sys.stderr,
            )
            return 3
        src = Path(args.local_file)
        if not src.exists():
            print(f"ERROR: Local file not found: {src}", file=sys.stderr)
            return 3
        manifest["files"]["local"] = {
            "path": str(src),
            "size_bytes": src.stat().st_size,
            "sha256": sha256_file(src),
        }
        records = convert_local_cmu_hinglish_dog(src)
    else:
        print(
            f"ERROR: No automated importer configured for '{args.dataset}'. "
            f"Use scripts/generate_synthetic.py for synthetic batches.",
            file=sys.stderr,
        )
        return 2

    written = write_canonical_jsonl(records, out_path)
    manifest["imported_rows"] = written
    manifest["output_path"] = str(out_path)
    manifest_path = manifest_dir / f"import_{args.dataset}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Imported {written} canonical rows for '{args.dataset}' -> {out_path}")
    print(f"Saved checksum manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
