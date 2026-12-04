"""Lightweight stdlib HTTP server serving the mobile-first PWA and JSON REST API."""

from __future__ import annotations

import json
import mimetypes
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from hinglish.domain.models import (
    ContextLevel,
    GenderState,
    GlossaryEntry,
    RecurringExpression,
    SlangLevel,
    StyleConfig,
    StyleMode,
    TranslationRequest,
)
from hinglish.engine import TranslationPipeline, UnconfiguredNeuralBackend
from hinglish.storage import SQLiteMemoryStore
from hinglish.subtitles import iter_subtitle_cues

STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB hard limit for low-RAM mobile safety
MAX_ANALYSIS_CHARS = 10_000
VALID_PROFANITY_MODES = frozenset({"preserve", "soften", "clean"})
VALID_INTENSITY_PREFS = frozenset({"preserve", "softer", "stronger"})
VALID_REGISTER_OVERRIDES = frozenset({"auto", "casual", "polite", "formal", "dramatic", "poetic", "neutral", "slang", "romantic"})


def _validate_advanced_controls(body: dict[str, Any]) -> tuple[str, str, str]:
    prof = str(body.get("profanity_mode", "preserve")).strip().lower()
    inten = str(body.get("intensity_preference", "preserve")).strip().lower()
    reg = str(body.get("register_override", "auto")).strip().lower()
    if prof not in VALID_PROFANITY_MODES:
        raise ValueError(f"Invalid profanity_mode '{prof}'. Allowed: {sorted(VALID_PROFANITY_MODES)}")
    if inten not in VALID_INTENSITY_PREFS:
        raise ValueError(f"Invalid intensity_preference '{inten}'. Allowed: {sorted(VALID_INTENSITY_PREFS)}")
    if reg not in VALID_REGISTER_OVERRIDES:
        raise ValueError(f"Invalid register_override '{reg}'. Allowed: {sorted(VALID_REGISTER_OVERRIDES)}")
    return prof, inten, reg

mimetypes.add_type("application/manifest+json", ".webmanifest")


class HinglishAppServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: TranslationPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, _RequestHandler)


class _RequestHandler(BaseHTTPRequestHandler):
    server: HinglishAppServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep logs concise and clean
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"error": message}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > MAX_BODY_BYTES:
            raise ValueError(f"Request body exceeds limit of {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _serve_static(self, rel_path: str, head_only: bool = False) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        else:
            rel_path = rel_path.lstrip("/")

        target = (STATIC_DIR / rel_path).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_error_json("Not found", HTTPStatus.NOT_FOUND)
            return

        data = target.read_bytes()
        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript") or content_type.endswith("json"):
            content_type = f"{content_type}; charset=utf-8"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/api/"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        self._serve_static(parsed.path, head_only=True)

    # ------------------------------------------------------------------
    # GET routes
    # ------------------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        pipeline = self.server.pipeline

        if path == "/api/health":
            self._send_json(pipeline.health())
            return

        if path == "/api/knowledge/summary":
            from hinglish.knowledge.validator import KnowledgeValidator

            kb = pipeline.knowledge_store
            lang_counts = {
                r["language_id"]: r["cnt"]
                for r in kb.query_all("SELECT language_id, COUNT(*) AS cnt FROM lexical_entries GROUP BY language_id")
            }
            audit = KnowledgeValidator(kb).audit_database()
            self._send_json(
                {
                    "table_counts": kb.summary_counts(),
                    "lexicon_by_language": lang_counts,
                    "audit_all_passed": audit["all_passed"],
                    "audit_checks": f"{audit['checks_passed']}/{audit['checks_total']}",
                }
            )
            return

        if path == "/api/knowledge/lookup":
            query = str((qs.get("q") or [""])[0]).strip()
            if not query:
                self._send_error_json("q query parameter is required")
                return
            kb = pipeline.knowledge_store
            self._send_json(
                {
                    "query": query,
                    "lexical_entries": kb.lookup_word(query),
                    "matched_expressions": kb.match_expressions(query, limit=6),
                    "contextual_examples": kb.search_contextual_examples(query, limit=4),
                }
            )
            return

        if path == "/api/contexts":
            level_raw = (qs.get("level") or [None])[0]
            parent_id = (qs.get("parent_id") or [None])[0]
            level = ContextLevel(level_raw) if level_raw else None
            nodes = pipeline.store.list_context_nodes(level=level, parent_id=parent_id)
            self._send_json({"contexts": [n.to_dict() for n in nodes]})
            return

        if path == "/api/characters":
            scope_id = (qs.get("scope_id") or [None])[0]
            if not scope_id:
                self._send_error_json("scope_id query parameter is required")
                return
            chars = pipeline.store.list_characters(scope_id)
            self._send_json({"characters": [c.to_dict() for c in chars]})
            return

        if path == "/api/scope-details":
            scope_id = (qs.get("scope_id") or [None])[0]
            if not scope_id:
                self._send_error_json("scope_id query parameter is required")
                return
            self._send_json(
                {
                    "scope_id": scope_id,
                    "characters": [c.to_dict() for c in pipeline.store.list_characters(scope_id)],
                    "glossary": [g.to_dict() for g in pipeline.store.list_glossary(scope_id)],
                    "callbacks": [e.to_dict() for e in pipeline.store.list_recurring_expressions(scope_id)],
                }
            )
            return

        self._serve_static(path)

    # ------------------------------------------------------------------
    # POST routes
    # ------------------------------------------------------------------
    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        pipeline = self.server.pipeline

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(f"Invalid request body: {exc}")
            return

        try:
            if path == "/api/translate":
                self._handle_translate(body)
                return

            if path == "/api/contexts":
                level = ContextLevel(body.get("level", "conversation"))
                title = str(body.get("title", "")).strip()
                if not title:
                    self._send_error_json("title is required")
                    return
                node = pipeline.context_manager.create_node(
                    level=level,
                    title=title,
                    parent_id=body.get("parent_id") or None,
                    summary=str(body.get("summary", "")).strip(),
                    tone=str(body.get("tone", "")).strip(),
                )
                self._send_json({"context": node.to_dict()}, status=HTTPStatus.CREATED)
                return

            if path.startswith("/api/contexts/") and path.endswith("/compress"):
                node_id = path.split("/")[3]
                updated = pipeline.context_manager.compress_and_rollup(node_id)
                self._send_json({"updated_summaries": updated})
                return

            if path == "/api/characters/gender":
                scope_id = str(body.get("scope_id", "")).strip()
                name = str(body.get("name", "")).strip()
                char_id = body.get("character_id") or None
                gender = GenderState(str(body.get("grammatical_gender", "unknown")).lower())
                if not scope_id or (not name and not char_id):
                    self._send_error_json("scope_id and character name (or character_id) are required")
                    return
                profile = pipeline.gender_resolver.set_manual_gender(
                    scope_id=scope_id,
                    gender=gender,
                    character_id=char_id,
                    name=name,
                    reason=str(body.get("reason", "Manually set in UI")),
                    lock=bool(body.get("lock", True)),
                )
                self._send_json({"character": profile.to_dict()})
                return

            if path == "/api/glossary":
                scope_id = str(body.get("scope_id", "")).strip()
                term = str(body.get("source_term", "")).strip()
                pref = str(body.get("preferred_hinglish", term)).strip()
                if not scope_id or not term:
                    self._send_error_json("scope_id and source_term are required")
                    return
                entry = pipeline.store.add_glossary_entry(
                    GlossaryEntry(
                        entry_id=f"gloss_{uuid.uuid4().hex[:8]}",
                        scope_id=scope_id,
                        source_term=term,
                        preferred_hinglish=pref,
                        keep_english=bool(body.get("keep_english", False)),
                        notes=str(body.get("notes", "")).strip(),
                    )
                )
                self._send_json({"entry": entry.to_dict()}, status=HTTPStatus.CREATED)
                return

            if path == "/api/callbacks":
                scope_id = str(body.get("scope_id", "")).strip()
                pattern = str(body.get("english_pattern", "")).strip()
                cb = str(body.get("hinglish_callback", "")).strip()
                if not scope_id or not pattern or not cb:
                    self._send_error_json("scope_id, english_pattern, and hinglish_callback are required")
                    return
                expr = pipeline.store.add_recurring_expression(
                    RecurringExpression(
                        expression_id=f"cb_{uuid.uuid4().hex[:8]}",
                        scope_id=scope_id,
                        english_pattern=pattern,
                        hinglish_callback=cb,
                        character_id=body.get("character_id") or None,
                        notes=str(body.get("notes", "")).strip(),
                    )
                )
                self._send_json({"callback": expr.to_dict()}, status=HTTPStatus.CREATED)
                return

            if path == "/api/subtitles/analyze":
                self._handle_subtitle_analyze(body)
                return

            if path == "/api/knowledge/analyze":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_error_json("text is required")
                    return
                if len(text) > MAX_ANALYSIS_CHARS:
                    self._send_error_json(f"text exceeds maximum length of {MAX_ANALYSIS_CHARS} characters")
                    return
                prof_mode, inten_pref, reg_over = _validate_advanced_controls(body)
                plan = pipeline.linguistic_planner.analyze(
                    source_text=text,
                    emotion_hint=str(body.get("emotion_hint", "")).strip(),
                    situation_hint=(str(body.get("situation_hint", "")).strip() or None),
                    environment_hint=(str(body.get("environment_hint", "")).strip() or None),
                    profanity_mode=prof_mode,
                    intensity_preference=inten_pref,
                    register_override=reg_over,
                )
                self._send_json(plan)
                return

            self._send_error_json("Unknown API endpoint", HTTPStatus.NOT_FOUND)
        except (ValueError, KeyError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)

    def _handle_translate(self, body: dict[str, Any]) -> None:
        source_text = str(body.get("source_text", "")).strip()
        if not source_text:
            self._send_error_json("source_text is required")
            return
        if len(source_text) > MAX_ANALYSIS_CHARS:
            self._send_error_json(f"source_text exceeds maximum length of {MAX_ANALYSIS_CHARS} characters")
            return
        prof_mode, inten_pref, reg_over = _validate_advanced_controls(body)

        exp_spk_raw = body.get("explicit_speaker_gender")
        exp_addr_raw = body.get("explicit_addressee_gender")
        exp_spk = GenderState(exp_spk_raw.lower()) if exp_spk_raw and exp_spk_raw != "auto" else None
        exp_addr = GenderState(exp_addr_raw.lower()) if exp_addr_raw and exp_addr_raw != "auto" else None

        style = StyleConfig(
            style=StyleMode(str(body.get("style", "adaptive")).lower()),
            slang=SlangLevel(str(body.get("slang", "balanced")).lower()),
            preserve_natural_english=bool(body.get("preserve_natural_english", True)),
        )
        req = TranslationRequest(
            source_text=source_text,
            context_node_id=body.get("context_node_id") or None,
            speaker_id=body.get("speaker_id") or None,
            speaker_name=(str(body.get("speaker_name", "")).strip() or None),
            addressee_id=body.get("addressee_id") or None,
            addressee_name=(str(body.get("addressee_name", "")).strip() or None),
            explicit_speaker_gender=exp_spk,
            explicit_addressee_gender=exp_addr,
            emotion_hint=str(body.get("emotion_hint", "")).strip(),
            style=style,
            record_turn=bool(body.get("record_turn", False)),
            profanity_mode=prof_mode,
            intensity_preference=inten_pref,
            register_override=reg_over,
            situation_hint=(str(body.get("situation_hint", "")).strip() or None),
            environment_hint=(str(body.get("environment_hint", "")).strip() or None),
        )
        resp = self.server.pipeline.translate(req)
        self._send_json(resp.to_dict())

    def _handle_subtitle_analyze(self, body: dict[str, Any]) -> None:
        content = str(body.get("content", ""))
        if not content.strip():
            self._send_error_json("Subtitle content is required")
            return
        context_node_id = body.get("context_node_id") or None
        scope_id = (
            self.server.pipeline.store.resolve_scope_id(context_node_id)
            if context_node_id
            else None
        )
        max_preview = min(int(body.get("max_preview", 50)), 200)
        scene_gap_ms = int(body.get("scene_gap_ms", 15000))

        total_cues = 0
        scene_breaks = 0
        speakers_seen: dict[str, str] = {}
        preview: list[dict[str, Any]] = []

        for cue in iter_subtitle_cues(content, scene_gap_ms=scene_gap_ms):
            total_cues += 1
            if cue.scene_break_before:
                scene_breaks += 1
            seg_previews = []
            for seg in cue.segments:
                bundle = self.server.pipeline.gender_resolver.resolve(
                    source_text=seg.text,
                    scope_id=scope_id,
                    context_node_id=context_node_id,
                    speaker_name=seg.speaker_name,
                    persist_inference=bool(scope_id and seg.speaker_name),
                )
                g_val = bundle.speaker.grammatical_gender.value
                if seg.speaker_name:
                    speakers_seen[seg.speaker_name] = g_val
                if len(preview) < max_preview:
                    seg_previews.append(
                        {
                            "speaker_name": seg.speaker_name,
                            "text": seg.text,
                            "resolved_gender": g_val,
                            "clarification_needed": bundle.speaker.clarification_needed,
                        }
                    )
            if len(preview) < max_preview:
                preview.append(
                    {
                        "index": cue.index,
                        "start": cue.start,
                        "end": cue.end,
                        "scene_break_before": cue.scene_break_before,
                        "segments": seg_previews,
                    }
                )

        st = self.server.pipeline.backend.status()
        self._send_json(
            {
                "model_available": st.available,
                "notice": st.message,
                "total_cues": total_cues,
                "detected_scene_breaks": scene_breaks,
                "speakers": speakers_seen,
                "preview_cues": preview,
            }
        )


def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    db_path: str | Path = "data/hinglish_memory.sqlite3",
    pipeline: TranslationPipeline | None = None,
) -> HinglishAppServer:
    if pipeline is None:
        store = SQLiteMemoryStore(db_path)
        pipeline = TranslationPipeline(store=store, backend=UnconfiguredNeuralBackend())
    return HinglishAppServer((host, port), pipeline=pipeline)
