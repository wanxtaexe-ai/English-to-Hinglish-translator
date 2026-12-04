import unittest

from hinglish.domain.models import (
    CharacterProfile,
    ContextLevel,
    GenderEvidence,
    GenderSource,
    GenderState,
    GlossaryEntry,
    RecurringExpression,
    Relationship,
)
from hinglish.storage import SQLiteMemoryStore


class TestDomainAndStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_hierarchy_lineage_and_scope_resolution(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "Campus Chronicles", summary="College drama")
        episode = self.store.create_context_node(ContextLevel.EPISODE, "Episode 1", parent_id=series.node_id)
        scene = self.store.create_context_node(ContextLevel.SCENE, "Canteen Argument", parent_id=episode.node_id)

        lineage = self.store.get_lineage(scene.node_id)
        self.assertEqual([n.level for n in lineage], [ContextLevel.SERIES, ContextLevel.EPISODE, ContextLevel.SCENE])
        self.assertEqual(self.store.resolve_scope_id(scene.node_id), series.node_id)

    def test_dialogue_turns_and_fts_recall(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "SciFi Show")
        ep1 = self.store.create_context_node(ContextLevel.EPISODE, "Ep 1", parent_id=series.node_id)
        sc1 = self.store.create_context_node(ContextLevel.SCENE, "Lab", parent_id=ep1.node_id)
        ep2 = self.store.create_context_node(ContextLevel.EPISODE, "Ep 2", parent_id=series.node_id)
        sc2 = self.store.create_context_node(ContextLevel.SCENE, "Roof", parent_id=ep2.node_id)

        self.store.add_dialogue_turn(
            sc1.node_id,
            "Never open the quantum vault without the override code.",
            speaker_id="c1",
            speaker_name="Meera",
        )
        self.store.add_dialogue_turn(
            sc2.node_id,
            "Did you bring the snacks?",
            speaker_id="c2",
            speaker_name="Aarav",
        )

        recalled = self.store.search_recalled_turns(
            series.node_id,
            "We need the quantum vault override right now!",
            exclude_node_id=sc2.node_id,
            limit=3,
        )
        self.assertEqual(len(recalled), 1)
        self.assertIn("quantum vault", recalled[0].source_text)

    def test_character_gender_evidence_and_metadata(self) -> None:
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Friend Chat")
        char = CharacterProfile(
            character_id="char_a",
            scope_id=conv.node_id,
            name="Riya",
            aliases=["Ri"],
            grammatical_gender=GenderState.FEMALE,
            gender_source=GenderSource.EXPLICIT_USER,
            gender_confidence=1.0,
            gender_locked_by_user=True,
        )
        self.store.upsert_character(char)
        self.store.record_gender_evidence(
            char.character_id,
            conv.node_id,
            GenderEvidence(
                state=GenderState.FEMALE,
                source=GenderSource.EXPLICIT_USER,
                confidence=1.0,
                reason="Manually set by user",
            ),
        )

        found = self.store.find_character_by_name(conv.node_id, "ri")
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.grammatical_gender, GenderState.FEMALE)
        self.assertTrue(found.gender_locked_by_user)

        ev = self.store.get_gender_evidence(char.character_id)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].source, GenderSource.EXPLICIT_USER)

    def test_relationships_glossary_and_callbacks(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "Show")
        self.store.add_relationship(
            Relationship("r1", series.node_id, "a", "b", "best_friends", address_form="tu")
        )
        self.store.add_glossary_entry(
            GlossaryEntry("g1", series.node_id, "deadline", "deadline", keep_english=True)
        )
        self.store.add_recurring_expression(
            RecurringExpression("e1", series.node_id, "believe it", "yaqeen maan", character_id="a")
        )
        self.assertEqual(len(self.store.list_relationships(series.node_id, {"a"})), 1)
        self.assertEqual(self.store.list_glossary(series.node_id)[0].keep_english, True)
        self.assertEqual(self.store.list_recurring_expressions(series.node_id)[0].hinglish_callback, "yaqeen maan")


if __name__ == "__main__":
    unittest.main()
