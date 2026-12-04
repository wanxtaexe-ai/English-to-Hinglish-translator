"""Model-independent translation engine interface and orchestration pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from hinglish.context.manager import HierarchicalContextManager
from hinglish.domain.models import (
    CompressedContextPacket,
    ContextBudget,
    EngineStatus,
    GenderConditioning,
    StyleConfig,
    TranslationRequest,
    TranslationResponse,
)
from hinglish.gender.grammar import GenderGrammarAnalyzer
from hinglish.gender.resolver import GenderResolver
from hinglish.knowledge.bootstrap import open_knowledge_store
from hinglish.knowledge.planner import LinguisticTranslationPlanner
from hinglish.knowledge.store import KnowledgeStore
from hinglish.storage.sqlite_store import SQLiteMemoryStore


class ModelBackend(ABC):
    """Abstract interface for future trained English -> Roman Hinglish models.

    Future quantized local runtimes (CTranslate2, ONNX Runtime, llama.cpp, PyTorch)
    implement this interface without requiring changes to context, gender, storage, or UI.
    """

    @abstractmethod
    def status(self) -> EngineStatus:
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        source_text: str,
        context_packet: CompressedContextPacket,
        gender_conditioning: GenderConditioning,
        style: StyleConfig,
        num_alternatives: int = 1,
    ) -> list[str]:
        raise NotImplementedError


def format_model_input(
    source_text: str,
    context_packet: CompressedContextPacket,
    gender_conditioning: GenderConditioning,
    style: StyleConfig,
    emotion_hint: str = "",
    linguistic_analysis: dict[str, Any] | None = None,
) -> str:
    """Serialize bounded context + gender + style + linguistic plan into a compact model input string."""
    lines: list[str] = [
        "[TASK] Translate English to natural Roman Hinglish (Latin script only).",
        (
            f"[CONTROLS] style={style.style.value} script={style.script.value} "
            f"slang={style.slang.value} preserve_english={str(style.preserve_natural_english).lower()} "
            f"speaker_gender={gender_conditioning.speaker_gender.value} "
            f"addressee_gender={gender_conditioning.addressee_gender.value} "
            f"neutral_preferred={str(gender_conditioning.neutral_preferred).lower()}"
        ),
    ]
    if emotion_hint:
        lines.append(f"[EMOTION] {emotion_hint}")
    if linguistic_analysis:
        for cond_line in linguistic_analysis.get("prompt_conditioning_lines", []):
            lines.append(cond_line)
    if gender_conditioning.agreement_hints:
        lines.append("[GENDER_GUIDE] " + " ".join(gender_conditioning.agreement_hints))
    if context_packet.hierarchy_summaries:
        lines.append("[HIERARCHY]")
        for k, v in context_packet.hierarchy_summaries.items():
            lines.append(f"  - {k}: {v}")
    if context_packet.active_characters:
        lines.append("[CHARACTERS]")
        for c in context_packet.active_characters:
            meta = f"{c['name']} (grammatical_gender={c['grammatical_gender']})"
            if c.get("personality"):
                meta += f" personality={c['personality']}"
            if c.get("speech_style"):
                meta += f" style={c['speech_style']}"
            lines.append(f"  - {meta}")
    if context_packet.relevant_relationships:
        lines.append("[RELATIONSHIPS]")
        for r in context_packet.relevant_relationships:
            lines.append(
                f"  - {r['speaker_a_id']}<->{r['speaker_b_id']}: {r['relation_type']} "
                f"(address={r.get('address_form', '')})"
            )
    if context_packet.matched_glossary:
        lines.append("[GLOSSARY]")
        for g in context_packet.matched_glossary:
            mode = "keep_english" if g["keep_english"] else f"use '{g['preferred_hinglish']}'"
            lines.append(f"  - {g['source_term']} -> {mode}")
    if context_packet.matched_callbacks:
        lines.append("[CALLBACKS]")
        for cb in context_packet.matched_callbacks:
            lines.append(f"  - '{cb['english_pattern']}' -> '{cb['hinglish_callback']}'")
    if context_packet.recalled_turns:
        lines.append("[RECALLED_MEMORY]")
        for t in context_packet.recalled_turns:
            lines.append(f"  - {t['speaker']}: {t['source_text']}")
    if context_packet.immediate_turns:
        lines.append("[IMMEDIATE_DIALOGUE]")
        for t in context_packet.immediate_turns:
            lines.append(f"  - {t['speaker']}: {t['source_text']}")
    lines.append(f"[SOURCE_EN] {source_text.strip()}")
    return "\n".join(lines)


class TranslationPipeline:
    """End-to-end orchestrator uniting context, gender, linguistic knowledge, storage, and pluggable backend."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        backend: ModelBackend,
        context_manager: HierarchicalContextManager | None = None,
        gender_resolver: GenderResolver | None = None,
        grammar_analyzer: GenderGrammarAnalyzer | None = None,
        budget: ContextBudget | None = None,
        knowledge_store: KnowledgeStore | None = None,
        linguistic_planner: LinguisticTranslationPlanner | None = None,
    ) -> None:
        self.store = store
        self.backend = backend
        self.context_manager = context_manager or HierarchicalContextManager(store, default_budget=budget)
        self.gender_resolver = gender_resolver or GenderResolver(store)
        self.grammar_analyzer = grammar_analyzer or GenderGrammarAnalyzer()
        self.budget = budget or ContextBudget()
        self.knowledge_store = knowledge_store or open_knowledge_store()
        self.linguistic_planner = linguistic_planner or LinguisticTranslationPlanner(self.knowledge_store)

    def health(self) -> dict[str, Any]:
        st = self.backend.status()
        return {
            "pipeline_ready": True,
            "translation_model": st.to_dict(),
            "subsystems": {
                "storage": "ready",
                "hierarchical_context": "ready",
                "gender_detection": "ready",
                "linguistic_knowledge_base": "ready",
                "subtitle_streaming": "ready",
                "dataset_pipeline": "ready",
                "evaluation_suite": "ready",
            },
            "knowledge_summary": self.knowledge_store.summary_counts(),
        }

    def translate(self, req: TranslationRequest) -> TranslationResponse:
        text = req.source_text.strip()
        if not text:
            raise ValueError("source_text must not be empty")

        # 1. Resolve hierarchical context packet (bounded budget)
        packet = self.context_manager.build_packet(
            source_text=text,
            context_node_id=req.context_node_id,
            speaker_id=req.speaker_id,
            speaker_name=req.speaker_name,
            addressee_id=req.addressee_id,
            addressee_name=req.addressee_name,
            budget=self.budget,
        )

        # 2. Resolve speaker, addressee, and third-person grammatical gender
        gender_bundle = self.gender_resolver.resolve(
            source_text=text,
            scope_id=packet.scope_id,
            context_node_id=req.context_node_id,
            speaker_id=req.speaker_id,
            speaker_name=req.speaker_name,
            addressee_id=req.addressee_id,
            addressee_name=req.addressee_name,
            explicit_speaker_gender=req.explicit_speaker_gender,
            explicit_addressee_gender=req.explicit_addressee_gender,
            persist_inference=True,
        )

        # 3. Build gender grammar conditioning + full connected linguistic/pragmatic plan
        conditioning = self.grammar_analyzer.build_conditioning(gender_bundle)
        linguistic_analysis = self.linguistic_planner.analyze(
            source_text=text,
            context_packet=packet,
            gender_conditioning=conditioning,
            style=req.style,
            emotion_hint=req.emotion_hint,
            situation_hint=req.situation_hint,
            environment_hint=req.environment_hint,
            profanity_mode=req.profanity_mode,
            intensity_preference=req.intensity_preference,
            register_override=req.register_override,
        )
        model_input_preview = format_model_input(
            source_text=text,
            context_packet=packet,
            gender_conditioning=conditioning,
            style=req.style,
            emotion_hint=req.emotion_hint,
            linguistic_analysis=linguistic_analysis,
        )

        # 4. Check backend availability (NEVER fake translation when model is unavailable)
        st = self.backend.status()
        if not st.available:
            if req.record_turn and req.context_node_id:
                self._record_and_maybe_compress(req, translated_text=None)
            return TranslationResponse(
                status="model_unavailable",
                source_text=text,
                translation=None,
                alternatives=[],
                model_available=False,
                notice=st.message,
                gender_resolution=gender_bundle,
                gender_conditioning=conditioning,
                context_packet=packet,
                style=req.style,
                model_input_preview=model_input_preview,
                grammar_audit={},
                linguistic_analysis=linguistic_analysis,
            )

        # 5. Run real backend generation, audit grammatical gender agreement & strict Roman-only script purity
        outputs = self.backend.generate(
            source_text=text,
            context_packet=packet,
            gender_conditioning=conditioning,
            style=req.style,
            num_alternatives=max(1, req.num_alternatives),
        )
        primary = outputs[0] if outputs else None
        alternatives = outputs[1:] if len(outputs) > 1 else []
        audit = (
            self.grammar_analyzer.audit_agreement(
                primary, gender_bundle.speaker.grammatical_gender
            ).to_dict()
            if primary
            else {}
        )
        if primary:
            audit["romanization_purity"] = self.linguistic_planner.romanizer.validate_roman_output(primary)

        if req.record_turn and req.context_node_id:
            self._record_and_maybe_compress(req, translated_text=primary)

        return TranslationResponse(
            status="ok",
            source_text=text,
            translation=primary,
            alternatives=alternatives,
            model_available=True,
            notice="",
            gender_resolution=gender_bundle,
            gender_conditioning=conditioning,
            context_packet=packet,
            style=req.style,
            model_input_preview=model_input_preview,
            grammar_audit=audit,
            linguistic_analysis=linguistic_analysis,
        )

    def _record_and_maybe_compress(
        self, req: TranslationRequest, translated_text: str | None
    ) -> None:
        assert req.context_node_id is not None
        self.store.add_dialogue_turn(
            context_node_id=req.context_node_id,
            source_text=req.source_text.strip(),
            speaker_id=req.speaker_id,
            speaker_name=req.speaker_name,
            addressee_id=req.addressee_id,
            addressee_name=req.addressee_name,
            translated_text=translated_text,
            emotion=req.emotion_hint,
        )
        # Periodically roll up summaries without heavy overhead on every single line
        count = self.store.count_turns(req.context_node_id)
        if count % 6 == 0:
            self.context_manager.compress_and_rollup(req.context_node_id)
