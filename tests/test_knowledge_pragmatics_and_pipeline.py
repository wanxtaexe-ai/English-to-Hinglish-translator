"""Tests for 7-axis pragmatics, uncertainty preservation, TranslationPipeline integration, and PWA Knowledge API."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from hinglish.domain.models import GenderState, TranslationRequest
from hinglish.engine import TranslationPipeline, UnconfiguredNeuralBackend
from hinglish.knowledge import KnowledgeStore, LinguisticTranslationPlanner, populate_knowledge_store
from hinglish.storage import SQLiteMemoryStore
from hinglish.web.server import HinglishAppServer


class TestPragmaticsAndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeStore(":memory:")
        populate_knowledge_store(cls.kb, include_synthetic_pilot=True)
        cls.planner = LinguisticTranslationPlanner(cls.kb)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kb.close()

    def test_independent_pragmatic_axes_not_collapsed(self) -> None:
        # Case A: High profanity (3), ZERO aggression (0), positive admiration
        hype = self.planner.analyze("Bro, this track is fucking awesome!", situation_hint="friends_joking")
        self.assertEqual(hype["pragmatics"]["profanity_level"], 3)
        self.assertEqual(hype["pragmatics"]["aggression"], 0)
        self.assertEqual(hype["pragmatics"]["profanity_function"], "intensified_compliment")

        # Case B: High emotional intensity (>=4), high aggression (>=4), ZERO profanity (0)
        fury = self.planner.analyze("How dare you betray me! I will destroy you!", situation_hint="confronting_enemy")
        self.assertGreaterEqual(fury["pragmatics"]["emotional_intensity"], 4)
        self.assertGreaterEqual(fury["pragmatics"]["aggression"], 4)
        self.assertEqual(fury["pragmatics"]["profanity_level"], 0)

        # Case C: Romantic affection vs explicit adult separation
        rom = self.planner.analyze("You look gorgeous tonight.", situation_hint="confessing_feelings")
        exp = self.planner.analyze("You turn me on so much.", situation_hint="intimate_moment")
        self.assertEqual(rom["pragmatics"]["sexual_explicitness"], 0)
        self.assertGreaterEqual(exp["pragmatics"]["sexual_explicitness"], 3)

    def test_unknown_context_never_fabricated(self) -> None:
        res = self.planner.analyze("It happened yesterday.")
        self.assertEqual(res["context_environment"]["situation"]["state"], "unknown")
        self.assertIsNone(res["context_environment"]["situation"]["value"])
        self.assertEqual(res["context_environment"]["environments"]["physical"]["state"], "unknown")
        self.assertIsNone(res["context_environment"]["environments"]["physical"]["value"])

    def test_pipeline_integration_preserves_honest_unconfigured_backend(self) -> None:
        mem = SQLiteMemoryStore(":memory:")
        try:
            pipeline = TranslationPipeline(
                store=mem,
                backend=UnconfiguredNeuralBackend(),
                knowledge_store=self.kb,
            )
            resp = pipeline.translate(
                TranslationRequest(
                    source_text="Could you please review this report before the deadline, sir?",
                    explicit_speaker_gender=GenderState.UNKNOWN,
                )
            )
            self.assertFalse(resp.model_available)
            self.assertIsNone(resp.translation)
            self.assertEqual(resp.status, "model_unavailable")
            self.assertIn("pragmatics", resp.linguistic_analysis)
            self.assertEqual(resp.linguistic_analysis["grammar_plan"]["honorific_pronoun"], "aap")
            self.assertIn("[PRAGMATICS]", resp.model_input_preview)
            self.assertIn("[GRAMMAR_PLAN]", resp.model_input_preview)
        finally:
            mem.close()

    def test_web_api_knowledge_endpoints(self) -> None:
        mem = SQLiteMemoryStore(":memory:")
        pipeline = TranslationPipeline(store=mem, backend=UnconfiguredNeuralBackend(), knowledge_store=self.kb)
        srv = HinglishAppServer(("127.0.0.1", 0), pipeline=pipeline)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/knowledge/summary") as r:
                summary = json.loads(r.read().decode("utf-8"))
            self.assertTrue(summary["audit_all_passed"])
            self.assertGreater(summary["table_counts"]["lexical_entries"], 100)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/knowledge/lookup?q=light") as r:
                lookup = json.loads(r.read().decode("utf-8"))
            self.assertTrue(lookup["lexical_entries"])

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/knowledge/analyze",
                data=json.dumps({"text": "Fuck off!", "profanity_mode": "clean"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                analyzed = json.loads(r.read().decode("utf-8"))
            self.assertEqual(analyzed["calibrated_ladders"][0]["calibrated_level"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            mem.close()


if __name__ == "__main__":
    unittest.main()
