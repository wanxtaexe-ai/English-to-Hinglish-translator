"""Six-level hierarchical context manager with strict token/character budget control.

Hierarchy levels supported:
1. Immediate dialogue context
2. Scene context
3. Episode context
4. Movie context
5. Series-level context
6. Conversation-level context

Guarantees that full series histories are NEVER dumped into a single request.
"""

from __future__ import annotations

import re
from typing import Any

from hinglish.context.compressor import MemoryCompressor, clip_text
from hinglish.domain.models import (
    CompressedContextPacket,
    ContextBudget,
    ContextLevel,
    ContextNode,
)
from hinglish.storage.sqlite_store import SQLiteMemoryStore


def _estimate_tokens(char_count: int) -> int:
    # Conservative approximation (~4 chars per token)
    return max(0, (char_count + 3) // 4)


class HierarchicalContextManager:
    """Manages hierarchical memory creation, rolling compression, and bounded retrieval."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        compressor: MemoryCompressor | None = None,
        default_budget: ContextBudget | None = None,
    ) -> None:
        self.store = store
        self.compressor = compressor or MemoryCompressor()
        self.default_budget = default_budget or ContextBudget()

    def create_node(
        self,
        level: ContextLevel,
        title: str,
        parent_id: str | None = None,
        summary: str = "",
        tone: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ContextNode:
        return self.store.create_context_node(
            level=level,
            title=title,
            parent_id=parent_id,
            summary=summary,
            tone=tone,
            metadata=metadata,
        )

    def compress_and_rollup(self, node_id: str) -> dict[str, str]:
        """Update compressed summary for `node_id` and roll up summaries to ancestors."""
        lineage = self.store.get_lineage(node_id)
        if not lineage:
            return {}

        updated: dict[str, str] = {}
        active = lineage[-1]
        recent_turns = self.store.get_recent_turns(active.node_id, limit=50)
        if recent_turns:
            level_limit = self._budget_for_level(active.level, self.default_budget)
            new_summary = self.compressor.summarize_turns(
                recent_turns, max_chars=level_limit, existing_summary=active.summary
            )
            self.store.update_context_summary(active.node_id, new_summary)
            updated[active.node_id] = new_summary

        # Roll up bottom-to-top to parent nodes (e.g., scene -> episode -> series)
        for parent in reversed(lineage[:-1]):
            children = self.store.list_context_nodes(parent_id=parent.node_id)
            level_limit = self._budget_for_level(parent.level, self.default_budget)
            rolled = self.compressor.rollup_child_summaries(
                parent, children, max_chars=level_limit
            )
            if rolled:
                self.store.update_context_summary(parent.node_id, rolled)
                updated[parent.node_id] = rolled
        return updated

    def build_packet(
        self,
        source_text: str,
        context_node_id: str | None = None,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
        addressee_id: str | None = None,
        addressee_name: str | None = None,
        budget: ContextBudget | None = None,
    ) -> CompressedContextPacket:
        """Assemble a strictly bounded hierarchical context packet for one translation request."""
        b = budget or self.default_budget
        if not context_node_id:
            return CompressedContextPacket(
                active_node_id=None,
                scope_id=None,
                budget_limit_chars=b.max_total_chars,
                budget_respected=True,
            )

        lineage = self.store.get_lineage(context_node_id)
        if not lineage:
            return CompressedContextPacket(
                active_node_id=context_node_id,
                scope_id=None,
                budget_limit_chars=b.max_total_chars,
                budget_respected=True,
            )

        scope_id = lineage[0].node_id

        # 1. Hierarchy summaries (clipped per level)
        hierarchy_summaries: dict[str, str] = {}
        for node in lineage:
            cap = self._budget_for_level(node.level, b)
            text = node.summary.strip()
            if node.tone:
                text = f"(Tone: {node.tone}) {text}".strip()
            if text:
                hierarchy_summaries[f"{node.level.value}:{node.title}"] = clip_text(text, cap)

        # 2. Immediate dialogue turns (bounded window)
        recent = self.store.get_recent_turns(context_node_id, limit=b.max_immediate_turns)
        immediate_turns = [
            {
                "turn_id": t.turn_id,
                "speaker": t.speaker_name or t.speaker_id or "Unknown",
                "addressee": t.addressee_name or t.addressee_id,
                "source_text": clip_text(t.source_text, 140),
                "translated_text": clip_text(t.translated_text, 140) if t.translated_text else None,
                "emotion": t.emotion,
            }
            for t in recent
        ]

        # 3. FTS5-recalled turns from earlier scenes/episodes in the same scope
        recalled_raw = self.store.search_recalled_turns(
            scope_id=scope_id,
            query_text=source_text,
            exclude_node_id=context_node_id,
            limit=b.max_recalled_turns,
        )
        recalled_turns = [
            {
                "turn_id": t.turn_id,
                "speaker": t.speaker_name or t.speaker_id or "Unknown",
                "source_text": clip_text(t.source_text, 120),
                "translated_text": clip_text(t.translated_text, 120) if t.translated_text else None,
            }
            for t in recalled_raw
        ]

        # 4. Active characters (current speaker, addressee, and recent scene speakers ONLY)
        active_names_or_ids: set[str] = set()
        for val in (speaker_id, speaker_name, addressee_id, addressee_name):
            if val:
                active_names_or_ids.add(val.strip().lower())
        for t in recent:
            if t.speaker_id:
                active_names_or_ids.add(t.speaker_id.strip().lower())
            if t.speaker_name:
                active_names_or_ids.add(t.speaker_name.strip().lower())

        all_chars = self.store.list_characters(scope_id)
        active_char_objs = []
        for c in all_chars:
            keys = {c.character_id.lower(), c.name.lower()} | {a.lower() for a in c.aliases}
            if keys & active_names_or_ids:
                active_char_objs.append(c)

        active_characters = [
            {
                "character_id": c.character_id,
                "name": c.name,
                "grammatical_gender": c.grammatical_gender.value,
                "personality": clip_text(c.personality, 80),
                "speech_style": clip_text(c.speech_style, 80),
                "development": clip_text("; ".join(c.development_notes[-2:]), 100),
            }
            for c in active_char_objs[:6]
        ]

        # 5. Relevant relationships between active characters
        active_char_ids = {c.character_id for c in active_char_objs}
        rels = self.store.list_relationships(scope_id, active_char_ids) if active_char_ids else []
        relevant_relationships = [
            {
                "speaker_a_id": r.speaker_a_id,
                "speaker_b_id": r.speaker_b_id,
                "relation_type": r.relation_type,
                "address_form": r.address_form,
                "tone_notes": clip_text(r.tone_notes, 80),
            }
            for r in rels[:6]
        ]

        # 6. Matched glossary terms (only terms appearing in source_text)
        lowered = source_text.lower()
        matched_glossary = []
        for g in self.store.list_glossary(scope_id):
            term = g.source_term.strip()
            if term and re.search(rf"\b{re.escape(term.lower())}\b", lowered):
                matched_glossary.append(
                    {
                        "source_term": g.source_term,
                        "preferred_hinglish": g.preferred_hinglish,
                        "keep_english": g.keep_english,
                        "notes": clip_text(g.notes, 60),
                    }
                )
            if len(matched_glossary) >= b.max_glossary_items:
                break

        # 7. Matched recurring expressions / callbacks
        matched_callbacks = []
        for expr in self.store.list_recurring_expressions(scope_id):
            pat = expr.english_pattern.strip().lower()
            is_match = bool(pat and pat in lowered)
            is_speaker_catchphrase = bool(
                expr.character_id and speaker_id and expr.character_id == speaker_id
            )
            if is_match or is_speaker_catchphrase:
                matched_callbacks.append(
                    {
                        "english_pattern": expr.english_pattern,
                        "hinglish_callback": expr.hinglish_callback,
                        "character_id": expr.character_id,
                        "notes": clip_text(expr.notes, 60),
                    }
                )
            if len(matched_callbacks) >= b.max_callbacks:
                break

        packet = CompressedContextPacket(
            active_node_id=context_node_id,
            scope_id=scope_id,
            hierarchy_summaries=hierarchy_summaries,
            immediate_turns=immediate_turns,
            recalled_turns=recalled_turns,
            active_characters=active_characters,
            relevant_relationships=relevant_relationships,
            matched_glossary=matched_glossary,
            matched_callbacks=matched_callbacks,
            budget_limit_chars=b.max_total_chars,
        )
        self._enforce_budget(packet, b.max_total_chars)
        return packet

    @staticmethod
    def _budget_for_level(level: ContextLevel, b: ContextBudget) -> int:
        return {
            ContextLevel.IMMEDIATE: b.max_scene_chars,
            ContextLevel.SCENE: b.max_scene_chars,
            ContextLevel.EPISODE: b.max_episode_chars,
            ContextLevel.MOVIE: b.max_movie_chars,
            ContextLevel.SERIES: b.max_series_chars,
            ContextLevel.CONVERSATION: b.max_conversation_chars,
        }[level]

    @staticmethod
    def _measure_packet_chars(packet: CompressedContextPacket) -> int:
        total = 0
        for k, v in packet.hierarchy_summaries.items():
            total += len(k) + len(v)
        for item in packet.immediate_turns:
            total += len(str(item.get("speaker", ""))) + len(str(item.get("source_text", "")))
            if item.get("translated_text"):
                total += len(str(item["translated_text"]))
        for item in packet.recalled_turns:
            total += len(str(item.get("speaker", ""))) + len(str(item.get("source_text", "")))
        for item in packet.active_characters:
            total += (
                len(str(item.get("name", "")))
                + len(str(item.get("grammatical_gender", "")))
                + len(str(item.get("personality", "")))
                + len(str(item.get("speech_style", "")))
                + len(str(item.get("development", "")))
            )
        for item in packet.relevant_relationships:
            total += len(str(item.get("relation_type", ""))) + len(str(item.get("address_form", ""))) + len(str(item.get("tone_notes", "")))
        for item in packet.matched_glossary:
            total += len(str(item.get("source_term", ""))) + len(str(item.get("preferred_hinglish", "")))
        for item in packet.matched_callbacks:
            total += len(str(item.get("english_pattern", ""))) + len(str(item.get("hinglish_callback", "")))
        return total

    def _enforce_budget(self, packet: CompressedContextPacket, max_chars: int) -> None:
        """Trim lowest-priority slices first so packet NEVER exceeds `max_chars`."""
        while self._measure_packet_chars(packet) > max_chars:
            if len(packet.recalled_turns) > 1:
                packet.recalled_turns.pop()
                continue
            if len(packet.immediate_turns) > 2:
                packet.immediate_turns.pop(0)  # Drop oldest immediate turn first
                continue
            if packet.hierarchy_summaries:
                longest_key = max(
                    packet.hierarchy_summaries, key=lambda k: len(packet.hierarchy_summaries[k])
                )
                cur = packet.hierarchy_summaries[longest_key]
                if len(cur) > 80:
                    packet.hierarchy_summaries[longest_key] = clip_text(cur, len(cur) // 2)
                    continue
            if packet.recalled_turns:
                packet.recalled_turns.pop()
                continue
            if packet.relevant_relationships:
                packet.relevant_relationships.pop()
                continue
            if packet.matched_callbacks:
                packet.matched_callbacks.pop()
                continue
            if packet.hierarchy_summaries:
                longest_key = max(
                    packet.hierarchy_summaries, key=lambda k: len(packet.hierarchy_summaries[k])
                )
                del packet.hierarchy_summaries[longest_key]
                continue
            if packet.immediate_turns:
                packet.immediate_turns.pop(0)
                continue
            if packet.active_characters:
                packet.active_characters.pop()
                continue
            if packet.matched_glossary:
                packet.matched_glossary.pop()
                continue
            break

        total = self._measure_packet_chars(packet)
        packet.total_chars = total
        packet.estimated_tokens = _estimate_tokens(total)
        packet.budget_respected = total <= max_chars
