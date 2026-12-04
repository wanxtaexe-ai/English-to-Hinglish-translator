"""Bootstrap helper to initialize and populate the connected SQLite knowledge base."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hinglish.knowledge.pilot_generator import run_synthetic_pilot
from hinglish.knowledge.seed_examples import seed_contextual_and_contrastive_examples
from hinglish.knowledge.seed_expressions import seed_expressions_and_ladders
from hinglish.knowledge.seed_lexicon import (
    seed_multilingual_lexicon,
    seed_provenance_and_domains,
)
from hinglish.knowledge.seed_linguistics import seed_linguistics
from hinglish.knowledge.seed_semantics import seed_semantics_and_context
from hinglish.knowledge.store import KnowledgeStore

DEFAULT_KNOWLEDGE_DB_PATH = Path("data/hinglish_knowledge.sqlite3")


def populate_knowledge_store(
    store: KnowledgeStore,
    include_synthetic_pilot: bool = True,
) -> dict[str, Any]:
    """Idempotently seed all 14 knowledge families (A-N) into `store`."""
    seed_provenance_and_domains(store)
    seed_multilingual_lexicon(store)
    seed_linguistics(store)
    seed_semantics_and_context(store)
    seed_expressions_and_ladders(store)
    seed_contextual_and_contrastive_examples(store)
    pilot_summary: dict[str, Any] | None = None
    if include_synthetic_pilot:
        pilot_summary = run_synthetic_pilot(store)
    store.set_meta("seeded", "true")
    return {
        "counts": store.summary_counts(),
        "pilot": pilot_summary,
    }


def open_knowledge_store(
    db_path: str | Path = DEFAULT_KNOWLEDGE_DB_PATH,
    auto_seed: bool = True,
) -> KnowledgeStore:
    """Open the SQLite knowledge base, auto-seeding if empty."""
    store = KnowledgeStore(db_path)
    if auto_seed and store.get_meta("seeded") != "true":
        populate_knowledge_store(store, include_synthetic_pilot=True)
    return store
