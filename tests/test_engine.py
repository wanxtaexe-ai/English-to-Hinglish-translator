import unittest

from hinglish.domain.models import (
    CompressedContextPacket,
    ContextLevel,
    EngineCapabilities,
    EngineStatus,
    GenderConditioning,
    GenderState,
    StyleConfig,
    TranslationRequest,
)
from hinglish.engine import ModelBackend, TranslationPipeline, UnconfiguredNeuralBackend
from hinglish.storage import SQLiteMemoryStore


class _TestOnlyStubBackend(ModelBackend):
    """Test-only fixture verifying pipeline wiring when a real backend is attached."""

    def __init__(self, fixed_output: str) -> None:
        self.fixed_output = fixed_output

    def status(self) -> EngineStatus:
        return EngineStatus(
            available=True,
            status_code="ready",
            message="test fixture",
            capabilities=EngineCapabilities(
                supports_translation=True,
                supports_batch=False,
                supports_alternatives=False,
                supports_context_conditioning=True,
                supports_gender_conditioning=True,
                model_name="test-only-stub",
                backend_type="test_fixture",
            ),
        )

    def generate(
        self,
        source_text: str,
        context_packet: CompressedContextPacket,
        gender_conditioning: GenderConditioning,
        style: StyleConfig,
        num_alternatives: int = 1,
    ) -> list[str]:
        return [self.fixed_output]


class TestTranslationEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_unconfigured_backend_never_fakes_translation(self) -> None:
        pipeline = TranslationPipeline(self.store, UnconfiguredNeuralBackend())
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Daily Chat")
        resp = pipeline.translate(
            TranslationRequest(
                source_text="I am tired.",
                context_node_id=conv.node_id,
                speaker_name="Asha",
                explicit_speaker_gender=GenderState.FEMALE,
                record_turn=True,
            )
        )
        self.assertEqual(resp.status, "model_unavailable")
        self.assertFalse(resp.model_available)
        self.assertIsNone(resp.translation)
        self.assertEqual(resp.alternatives, [])
        self.assertEqual(resp.gender_resolution.speaker.grammatical_gender, GenderState.FEMALE)
        self.assertEqual(resp.gender_conditioning.speaker_gender, GenderState.FEMALE)
        self.assertIn("speaker_gender=female", resp.model_input_preview)
        self.assertIn("[SOURCE_EN] I am tired.", resp.model_input_preview)

    def test_pipeline_with_attached_backend_runs_grammar_audit(self) -> None:
        pipeline = TranslationPipeline(self.store, _TestOnlyStubBackend("Main thak gayi hoon."))
        conv = self.store.create_context_node(ContextLevel.CONVERSATION, "Chat")
        resp = pipeline.translate(
            TranslationRequest(
                source_text="I am tired.",
                context_node_id=conv.node_id,
                speaker_name="Asha",
                explicit_speaker_gender=GenderState.FEMALE,
                record_turn=True,
            )
        )
        self.assertEqual(resp.status, "ok")
        self.assertTrue(resp.model_available)
        self.assertEqual(resp.translation, "Main thak gayi hoon.")
        self.assertEqual(resp.grammar_audit["status"], "consistent")

    def test_empty_source_text_rejected(self) -> None:
        pipeline = TranslationPipeline(self.store, UnconfiguredNeuralBackend())
        with self.assertRaises(ValueError):
            pipeline.translate(TranslationRequest(source_text="   "))


if __name__ == "__main__":
    unittest.main()
