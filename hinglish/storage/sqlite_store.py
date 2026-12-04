"""Lightweight, mobile-friendly SQLite + FTS5 storage for hierarchical memory."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from hinglish.domain.models import (
    CharacterProfile,
    ContextLevel,
    ContextNode,
    DialogueTurn,
    GenderEvidence,
    GenderSource,
    GenderState,
    GlossaryEntry,
    RecurringExpression,
    Relationship,
    utc_now_iso,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]{3,}")
_FTS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
        "were", "have", "has", "had", "not", "but", "what", "when", "where", "who",
        "why", "how", "can", "will", "just", "from", "they", "them", "their", "then",
        "than", "into", "about", "there", "here", "our", "like", "all", "any", "one",
    }
)


class SQLiteMemoryStore:
    """Disk-backed, bounded-RAM persistent store for context, characters, and turns.

    Uses SQLite WAL mode with a 2 MB page cache and an FTS5 index so retrieval
    remains fast and constant-memory even across multi-season series.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._init_schema()

    def _configure(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode = WAL;")
                cur.execute("PRAGMA synchronous = NORMAL;")
            # Cap SQLite page cache at ~2 MB for low-end mobile devices
            cur.execute("PRAGMA cache_size = -2000;")
            cur.execute("PRAGMA temp_store = MEMORY;")
            self._conn.commit()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS context_nodes (
                    node_id TEXT PRIMARY KEY,
                    level TEXT NOT NULL,
                    parent_id TEXT REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    tone TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_context_nodes_parent
                    ON context_nodes(parent_id);
                CREATE INDEX IF NOT EXISTS idx_context_nodes_level
                    ON context_nodes(level);

                CREATE TABLE IF NOT EXISTS dialogue_turns (
                    turn_id TEXT PRIMARY KEY,
                    context_node_id TEXT NOT NULL REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    scope_id TEXT NOT NULL,
                    sequence_index INTEGER NOT NULL,
                    speaker_id TEXT,
                    speaker_name TEXT,
                    addressee_id TEXT,
                    addressee_name TEXT,
                    source_text TEXT NOT NULL,
                    translated_text TEXT,
                    emotion TEXT NOT NULL DEFAULT '',
                    timestamp_start TEXT,
                    timestamp_end TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_node_seq
                    ON dialogue_turns(context_node_id, sequence_index);
                CREATE INDEX IF NOT EXISTS idx_turns_scope_speaker
                    ON dialogue_turns(scope_id, speaker_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS dialogue_turns_fts USING fts5(
                    turn_id UNINDEXED,
                    scope_id UNINDEXED,
                    speaker_name,
                    source_text,
                    translated_text
                );

                CREATE TABLE IF NOT EXISTS characters (
                    character_id TEXT PRIMARY KEY,
                    scope_id TEXT NOT NULL REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    grammatical_gender TEXT NOT NULL DEFAULT 'unknown',
                    gender_source TEXT NOT NULL DEFAULT 'none',
                    gender_confidence REAL NOT NULL DEFAULT 0.0,
                    gender_locked_by_user INTEGER NOT NULL DEFAULT 0,
                    gender_notes TEXT NOT NULL DEFAULT '',
                    personality TEXT NOT NULL DEFAULT '',
                    speech_style TEXT NOT NULL DEFAULT '',
                    development_notes_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_characters_scope_name
                    ON characters(scope_id, name);

                CREATE TABLE IF NOT EXISTS gender_evidence_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    character_id TEXT NOT NULL REFERENCES characters(character_id) ON DELETE CASCADE,
                    scope_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    reason TEXT NOT NULL,
                    turn_id TEXT,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gender_evidence_char
                    ON gender_evidence_log(character_id, id DESC);

                CREATE TABLE IF NOT EXISTS relationships (
                    relationship_id TEXT PRIMARY KEY,
                    scope_id TEXT NOT NULL REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    speaker_a_id TEXT NOT NULL,
                    speaker_b_id TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    address_form TEXT NOT NULL DEFAULT '',
                    tone_notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_relationships_scope
                    ON relationships(scope_id, speaker_a_id, speaker_b_id);

                CREATE TABLE IF NOT EXISTS glossary (
                    entry_id TEXT PRIMARY KEY,
                    scope_id TEXT NOT NULL REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    source_term TEXT NOT NULL,
                    preferred_hinglish TEXT NOT NULL,
                    keep_english INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_glossary_scope
                    ON glossary(scope_id, source_term);

                CREATE TABLE IF NOT EXISTS recurring_expressions (
                    expression_id TEXT PRIMARY KEY,
                    scope_id TEXT NOT NULL REFERENCES context_nodes(node_id) ON DELETE CASCADE,
                    character_id TEXT,
                    english_pattern TEXT NOT NULL,
                    hinglish_callback TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_recurring_scope
                    ON recurring_expressions(scope_id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Context Nodes
    # ------------------------------------------------------------------
    def create_context_node(
        self,
        level: ContextLevel,
        title: str,
        parent_id: str | None = None,
        summary: str = "",
        tone: str = "",
        metadata: dict[str, Any] | None = None,
        node_id: str | None = None,
    ) -> ContextNode:
        nid = node_id or f"{level.value}_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        meta = metadata or {}
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO context_nodes
                    (node_id, level, parent_id, title, summary, tone, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (nid, level.value, parent_id, title, summary, tone, json.dumps(meta), now, now),
            )
            self._conn.commit()
        return ContextNode(
            node_id=nid,
            level=level,
            title=title,
            parent_id=parent_id,
            summary=summary,
            tone=tone,
            metadata=meta,
            created_at=now,
            updated_at=now,
        )

    def get_context_node(self, node_id: str) -> ContextNode | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM context_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
        return self._row_to_context_node(row) if row else None

    def list_context_nodes(
        self, level: ContextLevel | None = None, parent_id: str | None = None
    ) -> list[ContextNode]:
        query = "SELECT * FROM context_nodes WHERE 1=1"
        params: list[Any] = []
        if level is not None:
            query += " AND level = ?"
            params.append(level.value)
        if parent_id is not None:
            query += " AND parent_id = ?"
            params.append(parent_id)
        query += " ORDER BY created_at ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_context_node(r) for r in rows]

    def update_context_summary(
        self, node_id: str, summary: str, tone: str | None = None
    ) -> ContextNode | None:
        now = utc_now_iso()
        with self._lock:
            if tone is not None:
                self._conn.execute(
                    "UPDATE context_nodes SET summary = ?, tone = ?, updated_at = ? WHERE node_id = ?",
                    (summary, tone, now, node_id),
                )
            else:
                self._conn.execute(
                    "UPDATE context_nodes SET summary = ?, updated_at = ? WHERE node_id = ?",
                    (summary, now, node_id),
                )
            self._conn.commit()
        return self.get_context_node(node_id)

    def get_lineage(self, node_id: str) -> list[ContextNode]:
        """Return ordered lineage from root scope down to `node_id`."""
        chain: list[ContextNode] = []
        visited: set[str] = set()
        curr_id: str | None = node_id
        while curr_id and curr_id not in visited:
            visited.add(curr_id)
            node = self.get_context_node(curr_id)
            if node is None:
                break
            chain.append(node)
            curr_id = node.parent_id
        chain.reverse()
        return chain

    def resolve_scope_id(self, node_id: str) -> str:
        """Resolve the top-level scope node (series, movie, or conversation)."""
        lineage = self.get_lineage(node_id)
        if not lineage:
            return node_id
        return lineage[0].node_id

    @staticmethod
    def _row_to_context_node(row: sqlite3.Row) -> ContextNode:
        return ContextNode(
            node_id=row["node_id"],
            level=ContextLevel(row["level"]),
            parent_id=row["parent_id"],
            title=row["title"],
            summary=row["summary"],
            tone=row["tone"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Dialogue Turns & FTS5 Recall
    # ------------------------------------------------------------------
    def add_dialogue_turn(
        self,
        context_node_id: str,
        source_text: str,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
        addressee_id: str | None = None,
        addressee_name: str | None = None,
        translated_text: str | None = None,
        emotion: str = "",
        timestamp_start: str | None = None,
        timestamp_end: str | None = None,
        metadata: dict[str, Any] | None = None,
        turn_id: str | None = None,
    ) -> DialogueTurn:
        tid = turn_id or f"turn_{uuid.uuid4().hex[:12]}"
        scope_id = self.resolve_scope_id(context_node_id)
        now = utc_now_iso()
        meta = metadata or {}
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(sequence_index), 0) AS max_seq FROM dialogue_turns WHERE context_node_id = ?",
                (context_node_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1
            self._conn.execute(
                """
                INSERT INTO dialogue_turns (
                    turn_id, context_node_id, scope_id, sequence_index,
                    speaker_id, speaker_name, addressee_id, addressee_name,
                    source_text, translated_text, emotion,
                    timestamp_start, timestamp_end, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    context_node_id,
                    scope_id,
                    next_seq,
                    speaker_id,
                    speaker_name,
                    addressee_id,
                    addressee_name,
                    source_text,
                    translated_text,
                    emotion,
                    timestamp_start,
                    timestamp_end,
                    json.dumps(meta),
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO dialogue_turns_fts (turn_id, scope_id, speaker_name, source_text, translated_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tid, scope_id, speaker_name or "", source_text, translated_text or ""),
            )
            self._conn.commit()
        return DialogueTurn(
            turn_id=tid,
            context_node_id=context_node_id,
            sequence_index=next_seq,
            source_text=source_text,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            addressee_id=addressee_id,
            addressee_name=addressee_name,
            translated_text=translated_text,
            emotion=emotion,
            timestamp_start=timestamp_start,
            timestamp_end=timestamp_end,
            metadata=meta,
            created_at=now,
        )

    def get_recent_turns(self, context_node_id: str, limit: int = 8) -> list[DialogueTurn]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM dialogue_turns
                WHERE context_node_id = ?
                ORDER BY sequence_index DESC
                LIMIT ?
                """,
                (context_node_id, limit),
            ).fetchall()
        turns = [self._row_to_turn(r) for r in rows]
        turns.reverse()
        return turns

    def get_speaker_recent_turns(
        self, scope_id: str, speaker_id: str, limit: int = 10
    ) -> list[DialogueTurn]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM dialogue_turns
                WHERE scope_id = ? AND speaker_id = ?
                ORDER BY created_at DESC, sequence_index DESC
                LIMIT ?
                """,
                (scope_id, speaker_id, limit),
            ).fetchall()
        turns = [self._row_to_turn(r) for r in rows]
        turns.reverse()
        return turns

    def count_turns(self, context_node_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM dialogue_turns WHERE context_node_id = ?",
                (context_node_id,),
            ).fetchone()
        return int(row["cnt"])

    def search_recalled_turns(
        self,
        scope_id: str,
        query_text: str,
        exclude_node_id: str | None = None,
        limit: int = 3,
    ) -> list[DialogueTurn]:
        """Use FTS5 to recall prior callbacks/turns without scanning full series into RAM."""
        tokens = [
            t.lower()
            for t in _FTS_TOKEN_RE.findall(query_text)
            if t.lower() not in _FTS_STOPWORDS
        ]
        if not tokens:
            return []
        # Deduplicate preserving order, prefer longer content tokens, cap at 10 terms
        seen: set[str] = set()
        unique_tokens: list[str] = []
        for tok in sorted(tokens, key=len, reverse=True):
            if tok not in seen:
                seen.add(tok)
                unique_tokens.append(tok)
            if len(unique_tokens) >= 10:
                break
        fts_query = " OR ".join(f'"{t}"' for t in unique_tokens)
        sql = """
            SELECT d.* FROM dialogue_turns_fts f
            JOIN dialogue_turns d ON d.turn_id = f.turn_id
            WHERE dialogue_turns_fts MATCH ? AND f.scope_id = ?
        """
        params: list[Any] = [fts_query, scope_id]
        if exclude_node_id is not None:
            sql += " AND d.context_node_id != ?"
            params.append(exclude_node_id)
        sql += " ORDER BY bm25(dialogue_turns_fts) LIMIT ?"
        params.append(limit)
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        return [self._row_to_turn(r) for r in rows]

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> DialogueTurn:
        return DialogueTurn(
            turn_id=row["turn_id"],
            context_node_id=row["context_node_id"],
            sequence_index=int(row["sequence_index"]),
            source_text=row["source_text"],
            speaker_id=row["speaker_id"],
            speaker_name=row["speaker_name"],
            addressee_id=row["addressee_id"],
            addressee_name=row["addressee_name"],
            translated_text=row["translated_text"],
            emotion=row["emotion"],
            timestamp_start=row["timestamp_start"],
            timestamp_end=row["timestamp_end"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Characters & Gender Evidence
    # ------------------------------------------------------------------
    def upsert_character(self, profile: CharacterProfile) -> CharacterProfile:
        now = utc_now_iso()
        profile.updated_at = now
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO characters (
                    character_id, scope_id, name, aliases_json,
                    grammatical_gender, gender_source, gender_confidence,
                    gender_locked_by_user, gender_notes, personality,
                    speech_style, development_notes_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(character_id) DO UPDATE SET
                    name = excluded.name,
                    aliases_json = excluded.aliases_json,
                    grammatical_gender = excluded.grammatical_gender,
                    gender_source = excluded.gender_source,
                    gender_confidence = excluded.gender_confidence,
                    gender_locked_by_user = excluded.gender_locked_by_user,
                    gender_notes = excluded.gender_notes,
                    personality = excluded.personality,
                    speech_style = excluded.speech_style,
                    development_notes_json = excluded.development_notes_json,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.character_id,
                    profile.scope_id,
                    profile.name,
                    json.dumps(profile.aliases),
                    profile.grammatical_gender.value,
                    profile.gender_source.value,
                    profile.gender_confidence,
                    int(profile.gender_locked_by_user),
                    profile.gender_notes,
                    profile.personality,
                    profile.speech_style,
                    json.dumps(profile.development_notes),
                    now,
                ),
            )
            self._conn.commit()
        return profile

    def get_character(self, character_id: str) -> CharacterProfile | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM characters WHERE character_id = ?", (character_id,)
            ).fetchone()
        return self._row_to_character(row) if row else None

    def find_character_by_name(self, scope_id: str, name: str) -> CharacterProfile | None:
        target = name.strip().lower()
        if not target:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM characters WHERE scope_id = ?", (scope_id,)
            ).fetchall()
        for row in rows:
            prof = self._row_to_character(row)
            if prof.name.strip().lower() == target:
                return prof
            if any(a.strip().lower() == target for a in prof.aliases):
                return prof
        return None

    def list_characters(self, scope_id: str) -> list[CharacterProfile]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM characters WHERE scope_id = ? ORDER BY name ASC",
                (scope_id,),
            ).fetchall()
        return [self._row_to_character(r) for r in rows]

    def record_gender_evidence(
        self, character_id: str, scope_id: str, evidence: GenderEvidence
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO gender_evidence_log
                    (character_id, scope_id, state, source, confidence, reason, turn_id, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    character_id,
                    scope_id,
                    evidence.state.value,
                    evidence.source.value,
                    evidence.confidence,
                    evidence.reason,
                    evidence.turn_id,
                    evidence.timestamp,
                ),
            )
            self._conn.commit()

    def get_gender_evidence(
        self, character_id: str, limit: int = 10
    ) -> list[GenderEvidence]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM gender_evidence_log
                WHERE character_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (character_id, limit),
            ).fetchall()
        return [
            GenderEvidence(
                state=GenderState(r["state"]),
                source=GenderSource(r["source"]),
                confidence=float(r["confidence"]),
                reason=r["reason"],
                turn_id=r["turn_id"],
                timestamp=r["timestamp"],
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_character(row: sqlite3.Row) -> CharacterProfile:
        return CharacterProfile(
            character_id=row["character_id"],
            scope_id=row["scope_id"],
            name=row["name"],
            aliases=json.loads(row["aliases_json"] or "[]"),
            grammatical_gender=GenderState(row["grammatical_gender"]),
            gender_source=GenderSource(row["gender_source"]),
            gender_confidence=float(row["gender_confidence"]),
            gender_locked_by_user=bool(row["gender_locked_by_user"]),
            gender_notes=row["gender_notes"],
            personality=row["personality"],
            speech_style=row["speech_style"],
            development_notes=json.loads(row["development_notes_json"] or "[]"),
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Relationships, Glossary & Recurring Expressions
    # ------------------------------------------------------------------
    def add_relationship(self, rel: Relationship) -> Relationship:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO relationships
                    (relationship_id, scope_id, speaker_a_id, speaker_b_id, relation_type, address_form, tone_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel.relationship_id,
                    rel.scope_id,
                    rel.speaker_a_id,
                    rel.speaker_b_id,
                    rel.relation_type,
                    rel.address_form,
                    rel.tone_notes,
                ),
            )
            self._conn.commit()
        return rel

    def list_relationships(
        self, scope_id: str, character_ids: set[str] | None = None
    ) -> list[Relationship]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM relationships WHERE scope_id = ?", (scope_id,)
            ).fetchall()
        rels = [
            Relationship(
                relationship_id=r["relationship_id"],
                scope_id=r["scope_id"],
                speaker_a_id=r["speaker_a_id"],
                speaker_b_id=r["speaker_b_id"],
                relation_type=r["relation_type"],
                address_form=r["address_form"],
                tone_notes=r["tone_notes"],
            )
            for r in rows
        ]
        if character_ids:
            rels = [
                r
                for r in rels
                if r.speaker_a_id in character_ids or r.speaker_b_id in character_ids
            ]
        return rels

    def add_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO glossary
                    (entry_id, scope_id, source_term, preferred_hinglish, keep_english, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.scope_id,
                    entry.source_term,
                    entry.preferred_hinglish,
                    int(entry.keep_english),
                    entry.notes,
                ),
            )
            self._conn.commit()
        return entry

    def list_glossary(self, scope_id: str) -> list[GlossaryEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM glossary WHERE scope_id = ? ORDER BY source_term ASC",
                (scope_id,),
            ).fetchall()
        return [
            GlossaryEntry(
                entry_id=r["entry_id"],
                scope_id=r["scope_id"],
                source_term=r["source_term"],
                preferred_hinglish=r["preferred_hinglish"],
                keep_english=bool(r["keep_english"]),
                notes=r["notes"],
            )
            for r in rows
        ]

    def add_recurring_expression(self, expr: RecurringExpression) -> RecurringExpression:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO recurring_expressions
                    (expression_id, scope_id, character_id, english_pattern, hinglish_callback, occurrence_count, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    expr.expression_id,
                    expr.scope_id,
                    expr.character_id,
                    expr.english_pattern,
                    expr.hinglish_callback,
                    expr.occurrence_count,
                    expr.notes,
                ),
            )
            self._conn.commit()
        return expr

    def list_recurring_expressions(self, scope_id: str) -> list[RecurringExpression]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recurring_expressions WHERE scope_id = ? ORDER BY occurrence_count DESC",
                (scope_id,),
            ).fetchall()
        return [
            RecurringExpression(
                expression_id=r["expression_id"],
                scope_id=r["scope_id"],
                character_id=r["character_id"],
                english_pattern=r["english_pattern"],
                hinglish_callback=r["hinglish_callback"],
                occurrence_count=int(r["occurrence_count"]),
                notes=r["notes"],
            )
            for r in rows
        ]
