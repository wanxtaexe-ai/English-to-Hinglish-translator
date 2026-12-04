"""Pure-Python evaluation metrics tailored to Roman Hinglish translation quality."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from hinglish.data.pipeline import DatasetRecord, is_roman_script_pure
from hinglish.domain.models import GenderState
from hinglish.gender.grammar import GenderGrammarAnalyzer

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _tokenize_words(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(text.lower())


def _ngrams(seq: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def corpus_bleu(
    hypotheses: Sequence[str],
    references: Sequence[str],
    max_n: int = 4,
) -> float:
    """Compute smoothed corpus BLEU score (0.0 to 100.0)."""
    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("hypotheses and references must have equal non-zero length")

    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        h_toks = _tokenize_words(hyp)
        r_toks = _tokenize_words(ref)
        hyp_len += len(h_toks)
        ref_len += len(r_toks)
        for n in range(1, max_n + 1):
            h_ng = _ngrams(h_toks, n)
            r_ng = _ngrams(r_toks, n)
            total_counts[n - 1] += sum(h_ng.values())
            for gram, cnt in h_ng.items():
                clipped_counts[n - 1] += min(cnt, r_ng.get(gram, 0))

    if hyp_len == 0:
        return 0.0

    # Add-1 smoothing for n >= 2 so short test corpora remain informative
    log_prec_sum = 0.0
    for idx in range(max_n):
        c = clipped_counts[idx]
        t = total_counts[idx]
        if idx == 0:
            p = (c / t) if t > 0 else 0.0
        else:
            p = (c + 1.0) / (t + 1.0)
        if p <= 0.0:
            return 0.0
        log_prec_sum += math.log(p) / max_n

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / max(1, hyp_len)))
    return round(100.0 * bp * math.exp(log_prec_sum), 2)


def corpus_chrf_pp(
    hypotheses: Sequence[str],
    references: Sequence[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Compute corpus chrF++ score (0.0 to 100.0).

    chrF++ is preferred for Roman Hinglish because valid transliteration variants
    (e.g., 'nahi' vs 'nahin', 'main' vs 'mein') share strong character n-gram overlap.
    """
    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("hypotheses and references must have equal non-zero length")

    precisions: list[float] = []
    recalls: list[float] = []

    # Character n-grams (strip spaces per standard chrF)
    for n in range(1, char_order + 1):
        match_c = hyp_c = ref_c = 0
        for hyp, ref in zip(hypotheses, references):
            hc = "".join(hyp.lower().split())
            rc = "".join(ref.lower().split())
            h_ng = _ngrams(list(hc), n)
            r_ng = _ngrams(list(rc), n)
            hyp_c += sum(h_ng.values())
            ref_c += sum(r_ng.values())
            for g, cnt in h_ng.items():
                match_c += min(cnt, r_ng.get(g, 0))
        if hyp_c > 0 and ref_c > 0:
            precisions.append(match_c / hyp_c)
            recalls.append(match_c / ref_c)

    # Word n-grams (the '++' extension)
    for n in range(1, word_order + 1):
        match_w = hyp_w = ref_w = 0
        for hyp, ref in zip(hypotheses, references):
            h_ng = _ngrams(_tokenize_words(hyp), n)
            r_ng = _ngrams(_tokenize_words(ref), n)
            hyp_w += sum(h_ng.values())
            ref_w += sum(r_ng.values())
            for g, cnt in h_ng.items():
                match_w += min(cnt, r_ng.get(g, 0))
        if hyp_w > 0 and ref_w > 0:
            precisions.append(match_w / hyp_w)
            recalls.append(match_w / ref_w)

    if not precisions or not recalls:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    beta2 = beta * beta
    denom = beta2 * avg_p + avg_r
    if denom == 0.0:
        return 0.0
    return round(100.0 * (1.0 + beta2) * avg_p * avg_r / denom, 2)


def script_purity_rate(hypotheses: Sequence[str]) -> float:
    if not hypotheses:
        return 0.0
    pure = sum(1 for h in hypotheses if is_roman_script_pure(h))
    return round(100.0 * pure / len(hypotheses), 2)


def gender_agreement_score(
    hypotheses: Sequence[str],
    expected_genders: Sequence[GenderState],
) -> dict[str, Any]:
    if len(hypotheses) != len(expected_genders):
        raise ValueError("hypotheses and expected_genders must match in length")
    analyzer = GenderGrammarAnalyzer()
    counts = {
        "consistent": 0,
        "mismatch": 0,
        "neutral_or_unmarked": 0,
        "unverified_unknown_gender": 0,
    }
    gendered_total = 0
    gendered_non_mismatch = 0

    for hyp, exp in zip(hypotheses, expected_genders):
        rep = analyzer.audit_agreement(hyp, exp)
        counts[rep.status] = counts.get(rep.status, 0) + 1
        if exp in (GenderState.MALE, GenderState.FEMALE):
            gendered_total += 1
            if rep.status != "mismatch":
                gendered_non_mismatch += 1

    accuracy = round(100.0 * gendered_non_mismatch / gendered_total, 2) if gendered_total else 100.0
    return {
        "gendered_examples": gendered_total,
        "agreement_pass_rate": accuracy,
        "breakdown": counts,
    }


def english_retention_score(
    hypotheses: Sequence[str],
    expected_terms_per_example: Sequence[Sequence[str]],
) -> float:
    total_terms = 0
    retained = 0
    for hyp, terms in zip(hypotheses, expected_terms_per_example):
        lowered = hyp.lower()
        for term in terms:
            t = term.strip().lower()
            if not t:
                continue
            total_terms += 1
            if re.search(rf"\b{re.escape(t)}\b", lowered):
                retained += 1
    if total_terms == 0:
        return 100.0
    return round(100.0 * retained / total_terms, 2)


@dataclass(slots=True)
class EvaluationReport:
    num_examples: int
    chrf_pp: float
    bleu: float
    script_purity_pct: float
    english_retention_pct: float
    gender_agreement: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_predictions(
    records: Sequence[DatasetRecord],
    predictions: Sequence[str],
) -> EvaluationReport:
    if len(records) != len(predictions) or not records:
        raise ValueError("records and predictions must have equal non-zero length")
    refs = [r.target_hinglish for r in records]
    genders = [GenderState(r.speaker_gender) for r in records]
    terms = [r.keep_english_terms for r in records]
    return EvaluationReport(
        num_examples=len(records),
        chrf_pp=corpus_chrf_pp(predictions, refs),
        bleu=corpus_bleu(predictions, refs),
        script_purity_pct=script_purity_rate(predictions),
        english_retention_pct=english_retention_score(predictions, terms),
        gender_agreement=gender_agreement_score(predictions, genders),
    )
