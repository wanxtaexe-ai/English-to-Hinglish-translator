"""Honest placeholder backend when no trained neural translation model is loaded."""

from __future__ import annotations

from hinglish.domain.models import (
    CompressedContextPacket,
    EngineCapabilities,
    EngineStatus,
    GenderConditioning,
    StyleConfig,
)
from hinglish.engine.base import ModelBackend


class UnconfiguredNeuralBackend(ModelBackend):
    """Explicitly reports that no trained English -> Roman Hinglish model is loaded.

    Never fabricates or hardcodes translations. Context compression, gender
    resolution, and prompt assembly still execute fully so the foundation can
    be inspected and tested end-to-end.
    """

    def __init__(self, reason: str | None = None) -> None:
        self._reason = reason or (
            "No trained English -> Roman Hinglish neural model is loaded yet. "
            "Training requires GPU compute not currently available in this environment. "
            "Context retrieval, gender detection, and grammar conditioning executed normally."
        )

    def status(self) -> EngineStatus:
        return EngineStatus(
            available=False,
            status_code="model_unavailable",
            message=self._reason,
            capabilities=EngineCapabilities(
                supports_translation=False,
                supports_batch=False,
                supports_alternatives=False,
                supports_context_conditioning=True,
                supports_gender_conditioning=True,
                model_name="none (untrained)",
                backend_type="unconfigured_neural_placeholder",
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
        raise RuntimeError(self._reason)
