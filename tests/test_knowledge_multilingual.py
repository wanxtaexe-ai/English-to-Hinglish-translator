"""Tests for connected SQLite knowledge store, multilingual En/Hi/Ur separation, lang ID, phonology & morphology."""

from __future__ import annotations

import unittest

from hinglish.knowledge import (
    KnowledgeStore,
    MorphologyEngine,
    MultiLevelLanguageIdentifier,
    RomanizationEngine,
    populate_knowledge_store,
)


class TestKnowledgeMultilingual(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = KnowledgeStore(":memory:")
        populate_knowledge_store(cls.store, include_synthetic_pilot=True)
        cls.lang_id = MultiLevelLanguageIdentifier(cls.store)
        cls.romanizer = RomanizationEngine(cls.store)
        cls.morph = MorphologyEngine(cls.store)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store.close()

    def test_24_connected_tables_populated(self) -> None:
        counts = self.store.table_counts()
        self.assertEqual(len(counts), 24)
        for tbl, cnt in counts.items():
            self.assertGreater(cnt, 0, f"Table {tbl} must be populated")

    def test_hindi_urdu_shared_separation_and_origin_vs_usage(self) -> None:
        hi = self.store.lookup_word("samay")
        ur = self.store.lookup_word("mohabbat")
        sh = self.store.lookup_word("waqt")
        self.assertTrue(hi and hi[0]["language_id"] == "hi")
        self.assertTrue(ur and ur[0]["language_id"] == "ur")
        self.assertTrue(sh and sh[0]["is_shared_hi_ur"])
        self.assertEqual(str(sh[0]["historical_origin"]).lower(), "arabic")
        self.assertIn("hi-Latn", sh[0]["usage_languages"])

    def test_polysemous_entries_have_distinct_senses(self) -> None:
        light = self.store.lookup_word("light")
        self.assertTrue(light)
        self.assertGreaterEqual(len(light[0]["senses"]), 5)
        charge = self.store.lookup_word("charge")
        self.assertTrue(charge)
        self.assertGreaterEqual(len(charge[0]["senses"]), 4)

    def test_keep_english_preferred_entries(self) -> None:
        deadline = self.store.lookup_word("deadline")
        self.assertTrue(deadline)
        self.assertTrue(deadline[0]["keep_english_preferred"])

    def test_multilevel_language_identifier(self) -> None:
        mixed = self.lang_id.analyze_sentence("Yaar please kal subah office mein meeting reschedule kar do.")
        self.assertEqual(mixed["sentence_profile"], "code_mixed")
        self.assertGreater(mixed["code_mixing_index"], 15.0)
        self.assertGreaterEqual(len(mixed["phrase_spans"]), 2)

        en_only = self.lang_id.analyze_sentence("Please send the report before tomorrow.")
        self.assertEqual(en_only["sentence_profile"], "english")
        self.assertEqual(en_only["code_mixing_index"], 0.0)

        dlg = self.lang_id.analyze_dialogue([
            "Hey bro, ready for the match?",
            "Haan yaar, bas 5 minute mein nikal raha hoon.",
            "Awesome, milte hain ground pe!",
        ])
        self.assertEqual(dlg["turn_count"], 3)
        self.assertGreaterEqual(dlg["code_mixed_turns"], 2)

    def test_romanization_engine_variants_and_strict_purity(self) -> None:
        self.assertTrue(self.romanizer.are_variants_equivalent("nahin", "nhi"))
        self.assertTrue(self.romanizer.are_variants_equivalent("kyun", "kyo"))
        self.assertTrue(self.romanizer.validate_roman_output("Kal milte hain bhai!")["valid"])
        self.assertFalse(self.romanizer.validate_roman_output("Kal मिलते hain")["valid"])
        self.assertFalse(self.romanizer.validate_roman_output("Kal ملتے hain")["valid"])

    def test_morphology_conjugation_and_light_verbs(self) -> None:
        self.assertEqual(self.morph.conjugate_verb("ja", "future", person="1sg", gender="female")["form"], "jaungi")
        self.assertEqual(self.morph.conjugate_verb("ja", "future", person="1sg", gender="male")["form"], "jaunga")
        self.assertEqual(self.morph.conjugate_verb("kar", "imperative", honorific="aap")["form"], "kijiye")
        self.assertEqual(self.morph.conjugate_verb("kar", "imperative", honorific="tu")["form"], "kar")
        self.assertEqual(self.morph.conjugate_verb("bol", "imperative", honorific="tum", negated=True)["form"], "mat bolo")
        lv = self.morph.build_light_verb("cancel", light_verb="kar", tense_aspect="progressive_present", person="1sg", gender="female")
        self.assertEqual(lv["hinglish_phrase"], "cancel kar rahi hoon")
        self.assertEqual(self.morph.inflect_adjective("achha", gender="female"), "achhi")
        self.assertEqual(self.morph.echo_reduplicate("chai"), "chai-wai")


if __name__ == "__main__":
    unittest.main()
