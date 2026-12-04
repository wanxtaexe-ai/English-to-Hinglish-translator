import unittest

from hinglish.context import HierarchicalContextManager
from hinglish.domain.models import (
    CharacterProfile,
    ContextBudget,
    ContextLevel,
    GenderSource,
    GenderState,
    GlossaryEntry,
    RecurringExpression,
    Relationship,
)
from hinglish.storage import SQLiteMemoryStore


class TestHierarchicalContext(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")
        self.ctx = HierarchicalContextManager(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_large_series_stays_strictly_within_budget_and_recalls_callbacks(self) -> None:
        series = self.ctx.create_node(
            ContextLevel.SERIES,
            "Neo Tokyo Drift",
            summary="A long-running racing drama about rivals who become allies.",
            tone="intense, witty",
        )
        # Seed 5 episodes x 40 turns = 200 turns + glossary + characters
        self.store.upsert_character(
            CharacterProfile(
                character_id="c_ren",
                scope_id=series.node_id,
                name="Ren",
                grammatical_gender=GenderState.MALE,
                gender_source=GenderSource.EXPLICIT_USER,
                gender_confidence=1.0,
                personality="calm, sarcastic",
                speech_style="dry humor",
                development_notes=["Learns to trust teammates in Ep 4"],
            )
        )
        self.store.upsert_character(
            CharacterProfile(
                character_id="c_hana",
                scope_id=series.node_id,
                name="Hana",
                grammatical_gender=GenderState.FEMALE,
                gender_source=GenderSource.EXPLICIT_USER,
                gender_confidence=1.0,
                personality="energetic, sharp",
            )
        )
        self.store.add_relationship(
            Relationship("rel1", series.node_id, "c_ren", "c_hana", "rivals_to_friends", address_form="tum")
        )
        self.store.add_glossary_entry(
            GlossaryEntry("g1", series.node_id, "overdrive", "overdrive", keep_english=True, notes="Racing mode")
        )
        self.store.add_glossary_entry(
            GlossaryEntry("g2", series.node_id, "unrelatedterm", "foo", keep_english=False)
        )
        self.store.add_recurring_expression(
            RecurringExpression("e1", series.node_id, "no brakes", "koi brake nahi", character_id="c_ren")
        )

        last_scene_id = ""
        for ep_idx in range(1, 6):
            ep = self.ctx.create_node(ContextLevel.EPISODE, f"Episode {ep_idx}", parent_id=series.node_id)
            sc = self.ctx.create_node(ContextLevel.SCENE, f"Track {ep_idx}", parent_id=ep.node_id)
            last_scene_id = sc.node_id
            for line_idx in range(40):
                text = (
                    "Remember the midnight hairpin promise from the old garage!"
                    if (ep_idx == 1 and line_idx == 5)
                    else f"Standard racing telemetry line number {line_idx} in episode {ep_idx}."
                )
                self.store.add_dialogue_turn(
                    sc.node_id,
                    text,
                    speaker_id="c_ren" if line_idx % 2 == 0 else "c_hana",
                    speaker_name="Ren" if line_idx % 2 == 0 else "Hana",
                )
            self.ctx.compress_and_rollup(sc.node_id)

        budget = ContextBudget(max_total_chars=1400, max_immediate_turns=4)
        packet = self.ctx.build_packet(
            source_text="Engage overdrive — no brakes, just like our midnight hairpin promise!",
            context_node_id=last_scene_id,
            speaker_id="c_ren",
            speaker_name="Ren",
            addressee_id="c_hana",
            addressee_name="Hana",
            budget=budget,
        )

        self.assertTrue(packet.budget_respected)
        self.assertLessEqual(packet.total_chars, 1400)
        self.assertLessEqual(len(packet.immediate_turns), 4)
        # Only matched glossary term ('overdrive') is included, not 'unrelatedterm'
        self.assertEqual([g["source_term"] for g in packet.matched_glossary], ["overdrive"])
        # Recurring callback matched
        self.assertEqual(len(packet.matched_callbacks), 1)
        # Historical FTS5 callback from Episode 1 recalled without loading all 200 turns!
        self.assertTrue(any("midnight hairpin" in r["source_text"] for r in packet.recalled_turns))

    def test_movie_and_conversation_levels_supported(self) -> None:
        movie = self.ctx.create_node(ContextLevel.MOVIE, "Monsoon Train", summary="Two strangers talk overnight.")
        scene = self.ctx.create_node(ContextLevel.SCENE, "Platform 4", parent_id=movie.node_id, tone="nostalgic")
        self.store.add_dialogue_turn(scene.node_id, "The train is delayed again.", speaker_name="Dev")
        self.ctx.compress_and_rollup(scene.node_id)

        pkt = self.ctx.build_packet("Shall we grab chai?", context_node_id=scene.node_id)
        self.assertTrue(any(k.startswith("movie:") for k in pkt.hierarchy_summaries))
        self.assertTrue(any(k.startswith("scene:") for k in pkt.hierarchy_summaries))

        conv = self.ctx.create_node(ContextLevel.CONVERSATION, "Office Slack", summary="Casual dev chat")
        self.store.add_dialogue_turn(conv.node_id, "Deploying the hotfix now.", speaker_name="Ananya")
        pkt_conv = self.ctx.build_packet("Looks clean!", context_node_id=conv.node_id)
        self.assertTrue(any(k.startswith("conversation:") for k in pkt_conv.hierarchy_summaries))


if __name__ == "__main__":
    unittest.main()
