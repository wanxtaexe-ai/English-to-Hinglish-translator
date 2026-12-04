"""Memory-efficient SQLite-backed exact and near-duplicate detection for datasets."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from hinglish.data.schema import CanonicalRecord, QualityStatus

_NORM_KEY_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def canonical_key_text(text: str) -> str:
    return _NORM_KEY_RE.sub(" ", text.lower()).strip()


def _shingles(text: str, k: int = 3) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def token_jaccard(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall(a.lower()))
    tb = set(_TOKEN_RE.findall(b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def simhash64(text: str) -> int:
    """Compute a deterministic 64-bit SimHash over token & 3-gram shingles."""
    features = _shingles(text, k=2) | set(_TOKEN_RE.findall(text.lower()))
    if not features:
        return 0
    weights = [0] * 64
    for feat in features:
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    out = 0
    for bit, w in enumerate(weights):
        if w > 0:
            out |= 1 << bit
    return out


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _simhash_bands(h: int) -> tuple[int, int, int, int]:
    """Split 64-bit SimHash into 4 x 16-bit LSH bands (guarantees catch for hamming <= 3)."""
    return (
        (h >> 48) & 0xFFFF,
        (h >> 32) & 0xFFFF,
        (h >> 16) & 0xFFFF,
        h & 0xFFFF,
    )


@dataclass(slots=True)
class DeduplicationReport:
    input_rows: int
    kept_rows: int
    exact_duplicates: int
    near_duplicates: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prefix_tokens(norm_text: str, threshold: float) -> list[str]:
    """Exact prefix-filtering keys: any two sets with Jaccard >= threshold MUST share >= 1 key."""
    toks = sorted(set(_TOKEN_RE.findall(norm_text)))
    if not toks:
        return []
    prefix_len = max(1, len(toks) - int(len(toks) * threshold) + 1)
    return toks[:prefix_len]


def deduplicate_records(
    records: Iterable[CanonicalRecord],
    near_dup_jaccard: float = 0.85,
    max_hamming: int = 4,
    sqlite_work_path: str | Path = ":memory:",
) -> tuple[list[CanonicalRecord], list[dict[str, Any]], DeduplicationReport]:
    """Detect exact & near-duplicates using bounded SQLite prefix-filtering indexing.

    Never deletes duplicates silently — returns `(kept, quarantined, report)`.
    """
    conn = sqlite3.connect(str(sqlite_work_path))
    conn.executescript(
        """
        CREATE TABLE seen_exact (
            pair_hash TEXT PRIMARY KEY,
            kept_id TEXT NOT NULL
        );
        CREATE TABLE seen_docs (
            doc_idx INTEGER PRIMARY KEY AUTOINCREMENT,
            kept_id TEXT NOT NULL,
            source_norm TEXT NOT NULL,
            target_norm TEXT NOT NULL,
            token_count INTEGER NOT NULL
        );
        CREATE TABLE prefix_index (
            token TEXT NOT NULL,
            doc_idx INTEGER NOT NULL
        );
        CREATE INDEX idx_prefix_tok ON prefix_index(token);
        """
    )

    kept: list[CanonicalRecord] = []
    quarantined: list[dict[str, Any]] = []
    input_rows = 0
    exact_dups = 0
    near_dups = 0

    try:
        for rec in records:
            input_rows += 1
            src_norm = canonical_key_text(rec.source_text)
            tgt_norm = canonical_key_text(rec.target_text)
            pair_hash = hashlib.sha256(
                f"{src_norm}\t{tgt_norm}\t{rec.provenance.speaker_gender or ''}".encode("utf-8")
            ).hexdigest()

            row = conn.execute(
                "SELECT kept_id FROM seen_exact WHERE pair_hash = ?", (pair_hash,)
            ).fetchone()
            if row is not None:
                exact_dups += 1
                q_rec = rec.to_dict()
                q_rec["quality_status"] = QualityStatus.QUARANTINED.value
                quarantined.append(
                    {
                        "quarantine_stage": "deduplicate",
                        "rejection_reasons": ["exact_duplicate"],
                        "duplicate_of_id": row[0],
                        "similarity": 1.0,
                        "record": q_rec,
                    }
                )
                continue

            # Exact prefix-filtering candidate lookup for Jaccard >= near_dup_jaccard
            src_toks = set(_TOKEN_RE.findall(src_norm))
            tok_count = len(src_toks)
            prefixes = _prefix_tokens(src_norm, near_dup_jaccard)
            matched_near: tuple[str, float] | None = None

            if tok_count >= 3 and prefixes:
                min_len = int(tok_count * near_dup_jaccard)
                max_len = int(tok_count / max(0.01, near_dup_jaccard)) + 1
                placeholders = ",".join("?" for _ in prefixes)
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT d.kept_id, d.source_norm, d.target_norm
                    FROM prefix_index p
                    JOIN seen_docs d ON d.doc_idx = p.doc_idx
                    WHERE p.token IN ({placeholders})
                      AND d.token_count BETWEEN ? AND ?
                    """,
                    (*prefixes, min_len, max_len),
                ).fetchall()
                for kept_id, prev_src, prev_tgt in rows:
                    src_sim = token_jaccard(src_norm, prev_src)
                    if src_sim >= near_dup_jaccard:
                        tgt_sim = token_jaccard(tgt_norm, prev_tgt)
                        # Only flag as near-duplicate when BOTH source and target are near-identical
                        # (preserves legitimate multiple distinct Hinglish translations for the same English!)
                        if tgt_sim >= near_dup_jaccard:
                            matched_near = (kept_id, round(min(src_sim, tgt_sim), 3))
                            break

            if matched_near is not None:
                near_dups += 1
                q_rec = rec.to_dict()
                q_rec["quality_status"] = QualityStatus.QUARANTINED.value
                quarantined.append(
                    {
                        "quarantine_stage": "deduplicate",
                        "rejection_reasons": ["near_duplicate"],
                        "duplicate_of_id": matched_near[0],
                        "similarity": matched_near[1],
                        "record": q_rec,
                    }
                )
                continue

            # Record kept item in SQLite index
            conn.execute(
                "INSERT INTO seen_exact (pair_hash, kept_id) VALUES (?, ?)",
                (pair_hash, rec.id),
            )
            cur = conn.execute(
                "INSERT INTO seen_docs (kept_id, source_norm, target_norm, token_count) VALUES (?, ?, ?, ?)",
                (rec.id, src_norm, tgt_norm, tok_count),
            )
            doc_idx = int(cur.lastrowid)
            if tok_count >= 3 and prefixes:
                conn.executemany(
                    "INSERT INTO prefix_index (token, doc_idx) VALUES (?, ?)",
                    [(tok, doc_idx) for tok in prefixes],
                )
            kept.append(rec)
    finally:
        conn.close()

    report = DeduplicationReport(
        input_rows=input_rows,
        kept_rows=len(kept),
        exact_duplicates=exact_dups,
        near_duplicates=near_dups,
    )
    return kept, quarantined, report
