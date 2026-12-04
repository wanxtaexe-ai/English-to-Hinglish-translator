"""Lightweight, zero-LLM extractive memory compression for mobile devices."""

from __future__ import annotations

import re
from collections import Counter

from hinglish.domain.models import ContextNode, DialogueTurn

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9']{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
        "were", "have", "has", "had", "not", "but", "what", "when", "where", "who",
        "why", "how", "can", "will", "just", "from", "they", "them", "their", "then",
        "than", "into", "about", "there", "here", "been", "being", "some", "more",
        "very", "too", "also", "all", "any", "one", "two", "out", "now", "well",
        "really", "actually", "literally", "going", "know", "think", "want", "need",
        "like", "dont", "don't", "cant", "can't", "wont", "won't", "didnt", "didn't",
    }
)


def clip_text(text: str, max_chars: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3].rstrip() + "..."


class MemoryCompressor:
    """Compresses turns and child summaries into bounded hierarchical summaries."""

    def summarize_turns(
        self,
        turns: list[DialogueTurn],
        max_chars: int = 400,
        existing_summary: str = "",
    ) -> str:
        if not turns:
            return clip_text(existing_summary, max_chars)

        # Collect speakers and term frequencies for fast salience scoring
        speakers: list[str] = []
        seen_speakers: set[str] = set()
        term_counts: Counter[str] = Counter()
        for t in turns:
            if t.speaker_name and t.speaker_name not in seen_speakers:
                seen_speakers.add(t.speaker_name)
                speakers.append(t.speaker_name)
            for tok in _WORD_RE.findall(t.source_text.lower()):
                if tok not in _STOPWORDS:
                    term_counts[tok] += 1

        top_topics = [w for w, _ in term_counts.most_common(5)]

        # Score turns by salience: topic overlap + emotional/punctuation markers + recency
        scored: list[tuple[float, int, DialogueTurn]] = []
        n = len(turns)
        for idx, t in enumerate(turns):
            tokens = {w for w in _WORD_RE.findall(t.source_text.lower()) if w not in _STOPWORDS}
            score = sum(term_counts[w] for w in tokens) / (len(tokens) + 1.0)
            if t.emotion:
                score += 1.5
            if "!" in t.source_text or "?" in t.source_text:
                score += 0.5
            # Slight preference for opening + closing beats of a scene
            if idx == 0 or idx == n - 1:
                score += 0.8
            scored.append((score, idx, t))

        # Select top 3 salient turns, preserving chronological order
        chosen = sorted(
            sorted(scored, key=lambda x: x[0], reverse=True)[:3],
            key=lambda x: x[1],
        )

        parts: list[str] = []
        if speakers:
            parts.append(f"Speakers: {', '.join(speakers[:5])}.")
        if top_topics:
            parts.append(f"Topics: {', '.join(top_topics)}.")
        beats = []
        for _, _, t in chosen:
            prefix = f"{t.speaker_name}: " if t.speaker_name else ""
            beats.append(f"{prefix}{clip_text(t.source_text, 90)}")
        if beats:
            parts.append("Key beats: " + " | ".join(beats))

        return clip_text(" ".join(parts), max_chars)

    def rollup_child_summaries(
        self,
        parent: ContextNode,
        children: list[ContextNode],
        max_chars: int = 320,
    ) -> str:
        """Roll up scene summaries into an episode summary, or episodes into a series summary."""
        snippets: list[str] = []
        if parent.summary and not children:
            return clip_text(parent.summary, max_chars)
        for child in children[-5:]:  # Keep most recent arcs bounded
            if child.summary:
                snippets.append(f"[{child.title}] {clip_text(child.summary, 110)}")
            else:
                snippets.append(f"[{child.title}]")
        combined = " ; ".join(snippets) if snippets else parent.summary
        return clip_text(combined, max_chars)
