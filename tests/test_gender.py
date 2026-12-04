import unittest

from hinglish.domain.models import ContextLevel, GenderSource, GenderState
from hinglish.gender import GenderGrammarAnalyzer, GenderResolver
from hinglish.storage import SQLiteMemoryStore


class TestGenderSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")
        self.resolver = GenderResolver(self.store)
        self.grammar = GenderGrammarAnalyzer()

    def tearDown(self) -> None:
        self.store.close()

    def test_never_guesses_from_name_alone(self) -> None:
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Chat")
        bundle = self.resolver.resolve(
            source_text="I am tired.",
            context_node_id=conv.node_id,
            speaker_name="Priya",
        )
        self.assertEqual(bundle.speaker.grammatical_gender, GenderState.UNKNOWN)
        self.assertTrue(bundle.speaker.neutral_preferred)
        self.assertTrue(bundle.speaker.clarification_needed)
        self.assertIsNotNone(bundle.speaker.clarification_prompt)

    def test_distinguishes_speaker_from_addressee(self) -> None:
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Chat")
        bundle = self.resolver.resolve(
            source_text="Listen bro, I am tired.",
            context_node_id=conv.node_id,
            speaker_name="SpeakerA",
            addressee_name="SpeakerB",
        )
        # "bro" addresses SpeakerB, NOT SpeakerA
        self.assertEqual(bundle.speaker.grammatical_gender, GenderState.UNKNOWN)
        self.assertEqual(bundle.addressee.grammatical_gender, GenderState.MALE)

    def test_infers_from_context_and_persists_across_episodes(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "AnimeX")
        ep1 = self.store.create_context_node(ContextLevel.EPISODE, "Ep 1", parent_id=series.node_id)
        ep2 = self.store.create_context_node(ContextLevel.EPISODE, "Ep 2", parent_id=series.node_id)

        self.store.add_dialogue_turn(
            ep1.node_id,
            "As a sister, I will protect everyone.",
            speaker_id="char_kaori",
            speaker_name="Kaori",
        )
        # Episode 1 resolves & persists Kaori's grammatical gender
        res1 = self.resolver.resolve(
            source_text="I am ready.",
            context_node_id=ep1.node_id,
            speaker_id="char_kaori",
            speaker_name="Kaori",
        )
        self.assertEqual(res1.speaker.grammatical_gender, GenderState.FEMALE)

        # Episode 2 retains established grammatical gender even without repeating cues
        res2 = self.resolver.resolve(
            source_text="I was thinking about tomorrow.",
            context_node_id=ep2.node_id,
            speaker_id="char_kaori",
            speaker_name="Kaori",
        )
        self.assertEqual(res2.speaker.grammatical_gender, GenderState.FEMALE)
        self.assertEqual(res2.speaker.source, GenderSource.CHARACTER_PROFILE)

    def test_manual_override_locked_and_not_silently_flipped(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "MovieY")
        self.resolver.set_manual_gender(
            scope_id=series.node_id,
            gender=GenderState.MALE,
            character_id="char_sam",
            name="Sam",
            reason="User confirmed masculine grammatical gender",
        )
        bundle = self.resolver.resolve(
            source_text="As a mother in this play, I am tired.",
            context_node_id=series.node_id,
            speaker_id="char_sam",
            speaker_name="Sam",
        )
        self.assertEqual(bundle.speaker.grammatical_gender, GenderState.MALE)
        self.assertTrue(any("Preserved established grammatical gender" in n for n in bundle.notes))

    def test_ambiguous_conflicting_evidence(self) -> None:
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Roleplay")
        self.store.add_dialogue_turn(conv.node_id, "I am a guy.", speaker_id="u1", speaker_name="Alex")
        self.store.add_dialogue_turn(conv.node_id, "I am a girl.", speaker_id="u1", speaker_name="Alex")
        bundle = self.resolver.resolve(
            source_text="I will do it.",
            context_node_id=conv.node_id,
            speaker_id="u1",
            speaker_name="Alex",
        )
        self.assertEqual(bundle.speaker.grammatical_gender, GenderState.AMBIGUOUS)
        self.assertTrue(bundle.speaker.neutral_preferred)

    def test_third_person_and_character_profile_references(self) -> None:
        series = self.store.create_context_node(ContextLevel.SERIES, "Drama")
        self.resolver.set_manual_gender(series.node_id, GenderState.FEMALE, character_id="c_mira", name="Mira")
        bundle = self.resolver.resolve(
            source_text="He told Mira that she should rest.",
            context_node_id=series.node_id,
        )
        genders = {(r["referent"], r["grammatical_gender"]) for r in bundle.third_person_refs}
        self.assertIn(("third_person_pronoun_he", "male"), genders)
        self.assertIn(("third_person_pronoun_she", "female"), genders)
        self.assertIn(("Mira", "female"), genders)

    def test_gender_grammar_auditor(self) -> None:
        self.assertEqual(
            self.grammar.audit_agreement("Main thak gaya hoon.", GenderState.MALE).status,
            "consistent",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main thak gayi hoon.", GenderState.FEMALE).status,
            "consistent",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main soch raha tha.", GenderState.FEMALE).status,
            "mismatch",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main soch rahi thi.", GenderState.FEMALE).status,
            "consistent",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main kar dunga.", GenderState.MALE).status,
            "consistent",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main kar dungi.", GenderState.MALE).status,
            "mismatch",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Bohot tiredness lag rahi hai.", GenderState.UNKNOWN).status,
            "neutral_or_unmarked",
        )
        self.assertEqual(
            self.grammar.audit_agreement("Main thak gaya hoon.", GenderState.UNKNOWN).status,
            "unverified_unknown_gender",
        )


if __name__ == "__main__":
    unittest.main()
