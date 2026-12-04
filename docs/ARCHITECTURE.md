# Architecture Overview

## Design Principles

1. **Translation quality & contextual correctness first** — Architecture centers on hierarchical narrative memory, character relationships, established terminology, and grammatical gender consistency.
2. **Mobile-first efficiency** — Built for low-end Android devices with tight RAM, CPU, and battery budgets.
3. **Zero runtime bloat** — The entire core package, storage engine, evaluation suite, and PWA server run on **Python 3.11 standard library only** (`sqlite3` + FTS5, `http.server`, `unittest`) and **vanilla HTML/CSS/ES Modules** on the frontend.
4. **Strict separation of concerns** — Model weights are isolated behind `ModelBackend` (`hinglish/engine/base.py`), keeping storage, context compression, gender resolution, subtitle streaming, evaluation, and UI completely independent of the underlying neural runtime.

## Module Breakdown

```text
hinglish/
├── domain/        Typed dataclasses & enums (GenderState, ContextLevel, StyleConfig, packets)
├── storage/       SQLite + FTS5 persistent store (WAL mode, 2 MB page cache cap)
├── context/       6-level hierarchical context manager, extractive compressor & budget enforcer
├── gender/        Evidence-based speaker/addressee/3rd-person resolver & Hinglish grammar auditor
├── subtitles/     Constant-memory streaming SRT/VTT parser with speaker & scene-break cues
├── engine/        ModelBackend ABC, TranslationPipeline orchestrator, UnconfiguredNeuralBackend
├── data/          JSONL validator, Roman script purity check, deduplicator, grouped splitter
├── evaluation/    Pure-Python chrF++, BLEU, script purity, gender agreement & English retention
├── training/      Future GPU training scaffold with runnable local --dry-run validation
├── web/           Lightweight stdlib HTTP server + mobile-first PWA static shell
└── cli.py         Unified CLI entrypoint
```

## Why This Is Lightweight and Mobile-Efficient

- **No frontend framework overhead**: Zero React/Angular/Vue bundle, zero external webfonts, zero decorative animations, and a tiny Service Worker shell cache. Cold startup and DOM updates remain minimal on low-end Android browsers.
- **Disk-backed bounded memory**: SQLite runs with `PRAGMA cache_size = -2000` (~2 MB cache) and an FTS5 inverted index (`dialogue_turns_fts`), so searching callbacks across a multi-season series does not load past episodes into RAM.
- **Strict per-request context budgeting**: `HierarchicalContextManager.build_packet()` enforces `ContextBudget.max_total_chars` (default `2400` chars ≈ `600` tokens), selectively pulling only matched glossary terms, active speakers, bounded immediate turns, rolled-up summaries, and top FTS5-recalled memories.
- **Streaming subtitle ingestion**: `iter_srt_cues()` and `iter_vtt_cues()` are Python generators yielding one cue at a time in O(1) memory.

## Hierarchical Memory Architecture (6 Levels)

```text
Series / Movie / Conversation (Top-level Scope: characters, relationships, glossary, callbacks)
  └── Episode (optional, under Series)
        └── Scene (rolled-up summary + tone)
              └── Immediate Dialogue Window (bounded recent turns)
```

When turns accumulate in a scene/conversation, `MemoryCompressor` extracts salient speakers, topics, and key dialogue beats and rolls summaries upward to parent episode/series nodes—without calling any LLM.

## Gender Detection & Grammatical Agreement Architecture

- **Explicit distinction**: `grammatical_gender` represents Hinglish grammatical agreement only and is never assumed identical to real-world gender identity.
- **Priority hierarchy**:
  1. Explicit user override (`EXPLICIT_USER`, locked by default — never silently overwritten).
  2. Established character profile (`CHARACTER_PROFILE`, persisted across scenes/episodes/series).
  3. Contextual dialogue cues (self-identification, prior Hinglish self-agreement markers, third-party references) — **never** blind guessing from names alone.
- **Speaker vs. Addressee isolation**: Addressee forms (e.g., `"bro"`, `"sir"`, `"didi"`) inform the addressee's grammatical gender, never the speaker's.
- **Safe fallback**: When `unknown` or `ambiguous`, the engine sets `neutral_preferred=True` and raises a clarification prompt if the English input contains first-person gender-sensitive phrasing.
