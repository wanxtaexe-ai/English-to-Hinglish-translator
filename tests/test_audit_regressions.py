"""Regression tests for every defect discovered during the Post-Build Deep Engineering Audit."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from hinglish.engine import TranslationPipeline, UnconfiguredNeuralBackend
from hinglish.knowledge import (
    KnowledgeStore,
    KnowledgeValidator,
    LinguisticTranslationPlanner,
    MorphologyEngine,
    MultiLevelLanguageIdentifier,
    RomanizationEngine,
    populate_knowledge_store,
)
from hinglish.storage import SQLiteMemoryStore
from hinglish.web.server import HinglishAppServer


class TestPostBuildAuditRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeStore(":memory:")
        populate_knowledge_store(cls.kb, include_synthetic_pilot=True)
        # Re-seed a second time to assert FTS5 idempotency!
        populate_knowledge_store(cls.kb, include_synthetic_pilot=True)
        cls.planner = LinguisticTranslationPlanner(cls.kb)
        cls.lid = MultiLevelLanguageIdentifier(cls.kb)
        cls.rom = RomanizationEngine(cls.kb)
        cls.morph = MorphologyEngine(cls.kb)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kb.close()

    def test_fts5_idempotency_and_graph_connectedness_12_checks(self) -> None:
        audit = KnowledgeValidator(self.kb).audit_database()
        self.assertTrue(audit["all_passed"], f"Audit failed: {audit}")
        self.assertGreaterEqual(audit["checks_total"], 12)
        self.assertTrue(audit["checks"]["fts5_index_sync"]["passed"])
        self.assertTrue(audit["checks"]["graph_connectedness"]["passed"])
        self.assertTrue(audit["checks"]["json_cross_reference_integrity"]["passed"])

    def test_pilot_typos_and_swapped_charge_senses_fixed(self) -> None:
        rows = {
            r["example_id"]: r
            for r in self.kb.query_all("SELECT example_id, linked_sense_ids_json, hinglish_alternatives_json FROM contextual_examples WHERE source_type='synthetic'")
        }
        self.assertIn("sense_en_charge_1", json.loads(rows["syn_pilot_06_charge_battery"]["linked_sense_ids_json"]))
        self.assertIn("sense_en_charge_2", json.loads(rows["syn_pilot_07_charge_price"]["linked_sense_ids_json"]))
        self.assertNotIn("casi", rows["syn_pilot_06_charge_battery"]["hinglish_alternatives_json"])

    def test_devanagari_unnukta_lookup_finds_waqt(self) -> None:
        res = self.kb.lookup_word("वक्त")
        self.assertTrue(res, "Devanagari without nukta (वक्त) must resolve shared waqt entry")
        self.assertEqual(res[0]["preferred_form"], "waqt")

    def test_english_homographs_not_misclassified_as_hindi(self) -> None:
        r = self.lid.analyze_sentence("Tell me what to do on the main road near par.")
        self.assertEqual(r["sentence_profile"], "english")
        self.assertEqual(r["code_mixing_index"], 0.0)

        r_mix = self.lid.analyze_sentence("Bro sach mein, is waqt office mein deadline ka bahut khauf hai.")
        is_tok = next(t["lang"] for t in r_mix["tokens"] if t["token"].lower() == "is")
        self.assertEqual(is_tok, "hi_ur_shared")

        plan = self.planner.analyze("Don't mess with me.")
        self.assertFalse(any(s["selected_sense_id"] == "sense_hi_mein_1" for s in plan["disambiguated_senses"]))

    def test_romanizer_does_not_corrupt_english_me_or_return_empty_issues(self) -> None:
        out = self.rom.normalize_roman_hinglish("Call me yaar, main ghar pe hoon.")
        self.assertEqual(out["normalized"], "Call me yaar, main ghar pe hoon.")
        empty = self.rom.validate_roman_output("   ")
        self.assertFalse(empty["valid"])
        self.assertIn("empty_output", empty["issues"])

    def test_irregular_morphology_and_unknown_gender_honesty(self) -> None:
        self.assertEqual(self.morph.conjugate_verb("de", "future", "1sg", "male")["form"], "dunga")
        self.assertEqual(self.morph.conjugate_verb("le", "future", "1sg", "female")["form"], "lungi")
        self.assertEqual(self.morph.conjugate_verb("ho", "future", "3sg", "male")["form"], "hoga")
        self.assertEqual(self.morph.conjugate_verb("ho", "imperative", honorific="aap")["form"], "ho jaiye")
        self.assertEqual(self.morph.conjugate_verb("kha", "perfective", "3sg", "male")["form"], "khaya")
        unk = self.morph.conjugate_verb("ja", "future", "1sg", "unknown")
        self.assertTrue(unk["gender_uncertain"])
        self.assertEqual(unk["masculine_form"], "jaunga")
        self.assertEqual(unk["feminine_form"], "jaungi")

    def test_intensity_preference_and_dual_expression_context_filtering(self) -> None:
        soft = self.planner.analyze("Shut up right now!", situation_hint="confronting_enemy", intensity_preference="softer")
        pres = self.planner.analyze("Shut up right now!", situation_hint="confronting_enemy", intensity_preference="preserve")
        stro = self.planner.analyze("Shut up right now!", situation_hint="confronting_enemy", intensity_preference="stronger")
        self.assertLess(soft["effective_controls"]["target_emotional_intensity"], pres["effective_controls"]["target_emotional_intensity"])
        self.assertLess(pres["effective_controls"]["target_emotional_intensity"], stro["effective_controls"]["target_emotional_intensity"])
        self.assertLess(soft["calibrated_ladders"][0]["calibrated_level"], stro["calibrated_ladders"][0]["calibrated_level"])

        # Dual-use 'Shut up' must NOT leak happiness into rage or anger into laughing banter
        play = self.planner.analyze("Shut up haha bro!", situation_hint="friends_joking")
        host = self.planner.analyze("Shut up, traitor!", situation_hint="confronting_enemy")
        self.assertNotIn("anger", [e["emotion"] for e in play["pragmatics"]["emotions"]])
        self.assertNotIn("happiness", [e["emotion"] for e in host["pragmatics"]["emotions"]])
        self.assertNotIn("banter", host["pragmatics"]["intentions"])

    def test_api_rejects_invalid_advanced_controls_and_oversized_text(self) -> None:
        mem = SQLiteMemoryStore(":memory:")
        pipeline = TranslationPipeline(store=mem, backend=UnconfiguredNeuralBackend(), knowledge_store=self.kb)
        srv = HinglishAppServer(("127.0.0.1", 0), pipeline=pipeline)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            for path, payload in (
                ("/api/knowledge/analyze", {"text": "Hi", "profanity_mode": "invalid"}),
                ("/api/knowledge/analyze", {"text": "Hi", "intensity_preference": "invalid"}),
                ("/api/knowledge/analyze", {"text": "Hi", "register_override": "invalid"}),
                ("/api/knowledge/analyze", {"text": "x" * 10001}),
                ("/api/translate", {"source_text": "Hi", "profanity_mode": "invalid"}),
            ):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()
            mem.close()


if __name__ == "__main__":
    unittest.main()
