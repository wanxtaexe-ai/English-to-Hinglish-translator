"""Leak-free reproducible train/validation/test splitting with near-duplicate clustering."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from hinglish.data.deduplicate import (
    _prefix_tokens,
    canonical_key_text,
    token_jaccard,
)
from hinglish.data.schema import CanonicalRecord


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass(slots=True)
class SplitReport:
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    total_records: int
    total_clusters: int
    split_counts: dict[str, int]
    exact_source_leaks: int
    group_id_leaks: int
    near_duplicate_source_leaks: int
    integrity_passed: bool
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_canonical_dataset(
    records: Sequence[CanonicalRecord],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    near_dup_jaccard: float = 0.85,
    max_hamming: int = 4,
) -> tuple[dict[str, list[CanonicalRecord]], SplitReport]:
    """Deterministically split records with zero group, exact, or near-duplicate leakage."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")

    n = len(records)
    uf = _UnionFind(n)

    # 1. Union all records sharing the same provenance.group_id (conversation / episode / doc)
    group_first: dict[str, int] = {}
    # 2. Union all records sharing identical normalized source_text (e.g., multiple translations/genders)
    src_first: dict[str, int] = {}
    # 3. Union near-duplicate source_text clusters via exact Prefix-Filtering Jaccard index
    prefix_buckets: dict[str, list[int]] = defaultdict(list)
    norms: list[str] = []
    tok_counts: list[int] = []

    for idx, rec in enumerate(records):
        gid = (rec.provenance.group_id or "").strip()
        if gid:
            if gid in group_first:
                uf.union(group_first[gid], idx)
            else:
                group_first[gid] = idx

        src_norm = canonical_key_text(rec.source_text)
        norms.append(src_norm)
        t_cnt = len(set(src_norm.split()))
        tok_counts.append(t_cnt)
        if src_norm in src_first:
            uf.union(src_first[src_norm], idx)
        else:
            src_first[src_norm] = idx

        if t_cnt >= 3:
            prefixes = _prefix_tokens(src_norm, near_dup_jaccard)
            min_len = int(t_cnt * near_dup_jaccard)
            max_len = int(t_cnt / max(0.01, near_dup_jaccard)) + 1
            candidates: set[int] = set()
            for tok in prefixes:
                for prev_idx in prefix_buckets.get(tok, ()):
                    if min_len <= tok_counts[prev_idx] <= max_len:
                        candidates.add(prev_idx)
            for prev_idx in candidates:
                if token_jaccard(src_norm, norms[prev_idx]) >= near_dup_jaccard:
                    uf.union(prev_idx, idx)
            for tok in prefixes:
                prefix_buckets[tok].append(idx)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    # Deterministic cluster ordering by seeded hash of cluster key
    cluster_items: list[tuple[str, list[int]]] = []
    for root, idxs in clusters.items():
        rep_key = records[idxs[0]].provenance.group_id or norms[idxs[0]] or records[idxs[0]].id
        h = hashlib.sha256(f"{seed}:{rep_key}".encode("utf-8")).hexdigest()
        cluster_items.append((h, idxs))
    cluster_items.sort(key=lambda x: x[0])

    # Assign clusters greedily toward target record ratios so small datasets hit balanced sizes
    target_test = round(n * test_ratio)
    target_val = round(n * val_ratio)
    splits: dict[str, list[CanonicalRecord]] = {"train": [], "validation": [], "test": []}

    for _, idxs in cluster_items:
        if len(splits["test"]) < target_test:
            target_split = "test"
        elif len(splits["validation"]) < target_val:
            target_split = "validation"
        else:
            target_split = "train"
        for i in idxs:
            rec = records[i]
            rec.split = target_split
            splits[target_split].append(rec)

    report = verify_split_integrity(
        splits=splits,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        total_clusters=len(clusters),
        near_dup_jaccard=near_dup_jaccard,
        max_hamming=max_hamming,
    )
    return splits, report


def verify_split_integrity(
    splits: dict[str, list[CanonicalRecord]],
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    total_clusters: int = 0,
    near_dup_jaccard: float = 0.85,
    max_hamming: int = 4,
) -> SplitReport:
    """Audit splits to guarantee zero exact, group, or near-duplicate cross-split leakage."""
    split_names = ("train", "validation", "test")
    src_sets = {s: {canonical_key_text(r.source_text) for r in splits.get(s, [])} for s in split_names}
    gid_sets = {
        s: {r.provenance.group_id for r in splits.get(s, []) if r.provenance.group_id}
        for s in split_names
    }

    exact_leaks = 0
    gid_leaks = 0
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for a, b in pairs:
        exact_leaks += len(src_sets[a] & src_sets[b])
        gid_leaks += len(gid_sets[a] & gid_sets[b])

    # Check near-duplicate leaks across train vs eval splits via exact prefix-filtering index on train
    train_prefix_idx: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for src_norm in src_sets["train"]:
        t_cnt = len(set(src_norm.split()))
        if t_cnt >= 3:
            for tok in _prefix_tokens(src_norm, near_dup_jaccard):
                train_prefix_idx[tok].append((src_norm, t_cnt))

    near_leaks = 0
    for eval_split in ("validation", "test"):
        for src_norm in src_sets[eval_split]:
            t_cnt = len(set(src_norm.split()))
            if t_cnt < 3:
                continue
            min_len = int(t_cnt * near_dup_jaccard)
            max_len = int(t_cnt / max(0.01, near_dup_jaccard)) + 1
            seen_cand: set[str] = set()
            leaked = False
            for tok in _prefix_tokens(src_norm, near_dup_jaccard):
                for cand_src, cand_cnt in train_prefix_idx.get(tok, ()):
                    if cand_src in seen_cand or not (min_len <= cand_cnt <= max_len):
                        continue
                    seen_cand.add(cand_src)
                    if token_jaccard(src_norm, cand_src) >= near_dup_jaccard:
                        leaked = True
                        break
                if leaked:
                    break
            if leaked:
                near_leaks += 1

    total_records = sum(len(splits.get(s, [])) for s in split_names)
    return SplitReport(
        seed=seed,
        train_ratio=round(1.0 - val_ratio - test_ratio, 4),
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        total_records=total_records,
        total_clusters=total_clusters,
        split_counts={s: len(splits.get(s, [])) for s in split_names},
        exact_source_leaks=exact_leaks,
        group_id_leaks=gid_leaks,
        near_duplicate_source_leaks=near_leaks,
        integrity_passed=(exact_leaks == 0 and gid_leaks == 0 and near_leaks == 0),
        limitations=[
            "Single-turn voice-assistant queries without conversation IDs are grouped by source text & near-duplicate clusters; semantically distinct queries from the same intent domain may appear across splits.",
            "Future multi-turn subtitle episodes must assign a shared episode/movie group_id to guarantee scene-level separation.",
        ],
    )
