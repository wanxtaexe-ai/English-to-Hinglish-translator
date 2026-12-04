"""Reproducible coverage, provenance, governance, and gap reporting for the Knowledge System."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hinglish.knowledge.store import KnowledgeStore
from hinglish.knowledge.validator import KnowledgeValidator


def generate_coverage_report(
    store: KnowledgeStore,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> dict[str, Any]:
    """Compute exact counts, provenance breakdown, audit status, covered subcategories, and honest gaps."""
    counts = store.summary_counts()
    audit = KnowledgeValidator(store).audit_database()

    # Exact provenance breakdown
    provenance_rows = store.query_all("SELECT * FROM provenance_sources ORDER BY source_id")
    lang_breakdown = {
        r["language_id"]: r["cnt"]
        for r in store.query_all("SELECT language_id, COUNT(*) AS cnt FROM lexical_entries GROUP BY language_id ORDER BY language_id")
    }
    expr_types = {
        r["expr_type"]: r["cnt"]
        for r in store.query_all("SELECT expr_type, COUNT(*) AS cnt FROM expressions GROUP BY expr_type ORDER BY expr_type")
    }
    prof_levels = {
        str(r["profanity_level"]): r["cnt"]
        for r in store.query_all("SELECT profanity_level, COUNT(*) AS cnt FROM expressions GROUP BY profanity_level ORDER BY profanity_level")
    }
    ctx_by_source = store.query_all(
        """
        SELECT source_type, governance_status, review_status, COUNT(*) AS cnt
        FROM contextual_examples
        GROUP BY source_type, governance_status, review_status
        ORDER BY source_type, governance_status, review_status
        """
    )
    ctx_by_granularity = {
        r["granularity"]: r["cnt"]
        for r in store.query_all(
            "SELECT granularity, COUNT(*) AS cnt FROM contextual_examples WHERE governance_status = 'accepted' GROUP BY granularity ORDER BY granularity"
        )
    }
    contrastive_by_type = {
        r["error_type"]: r["cnt"]
        for r in store.query_all("SELECT error_type, COUNT(*) AS cnt FROM contrastive_examples GROUP BY error_type ORDER BY error_type")
    }
    env_by_type = {
        r["env_type"]: r["cnt"]
        for r in store.query_all("SELECT env_type, COUNT(*) AS cnt FROM environments GROUP BY env_type ORDER BY env_type")
    }
    int_by_family = {
        r["family"]: r["cnt"]
        for r in store.query_all("SELECT family, COUNT(*) AS cnt FROM intentions GROUP BY family ORDER BY family")
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database_path": str(store.db_path),
        "table_counts": counts,
        "audit": audit,
        "lexicon_by_language": lang_breakdown,
        "expressions_by_type": expr_types,
        "expressions_by_profanity_level": prof_levels,
        "environments_by_type": env_by_type,
        "intentions_by_family": int_by_family,
        "contextual_examples_by_granularity": ctx_by_granularity,
        "contextual_examples_provenance_matrix": ctx_by_source,
        "contrastive_examples_by_error_type": contrastive_by_type,
        "provenance_sources": provenance_rows,
        "honest_gaps_and_next_steps": [
            "Open-vocabulary lexical scale: Core curated multilingual lexicon demonstrates polysemy, Hindi/Urdu separation, and keep_english behavior, but needs bulk import of approved open datasets (OPUS Tatoeba en-hi, AI4Bharat BPCC-H-Daily, Google Dakshina Hindi Romanization lexicon) from an environment with external HF/OPUS egress.",
            "Human native-speaker review: Curated foundation examples are 'auto_validated' and pilot synthetic examples are 'unreviewed' (gold=False). Human bilingual review is still required before assigning human_reviewed or gold status.",
            "Neural MT backend: TranslationPipeline integrates the complete linguistic planner and prompt conditioning, while UnconfiguredNeuralBackend honestly reports available=False until a local/remote model checkpoint is trained or configured.",
            "Regional dialects & niche technical domains: Foundational Hindi-Urdu urban Hinglish is covered; regional sub-dialects (Bhojpuri/Punjabi/Dakhini-tinged Hinglish) and specialized legal/medical jargon remain light and extensible.",
        ],
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Hinglish Linguistic & Contextual Knowledge Base — Coverage & Provenance Report",
            "",
            f"- **Generated (UTC):** `{report['generated_at']}`",
            f"- **Database:** `{report['database_path']}`",
            f"- **Integrity & Governance Audit:** `{'PASS' if audit['all_passed'] else 'FAIL'}` (`{audit['checks_passed']}/{audit['checks_total']}` checks passed)",
            "",
            "## 1. Resource Family Counts (Exact SQLite Row Counts)",
            "",
            "| Table | Row Count |",
            "|---|---:|",
        ]
        for k, v in counts.items():
            lines.append(f"| `{k}` | {v} |")

        lines.extend([
            "",
            "## 2. Multilingual Lexicon Separation",
            "",
            "| Language Identity | Entries |",
            "|---|---:|",
        ])
        for k, v in lang_breakdown.items():
            lines.append(f"| `{k}` | {v} |")

        lines.extend([
            "",
            "## 3. Contextual Examples — Provenance & Review Matrix",
            "",
            "| Source Type | Governance Status | Review Status | Count |",
            "|---|---|---|---:|",
        ])
        for r in ctx_by_source:
            lines.append(
                f"| `{r['source_type']}` | `{r['governance_status']}` | `{r['review_status']}` | {r['cnt']} |"
            )

        lines.extend([
            "",
            "## 4. Expressions by Profanity Severity (Levels 0–5)",
            "",
            "| Profanity Level | Expression Count |",
            "|---|---:|",
        ])
        for k, v in prof_levels.items():
            lines.append(f"| Level {k} | {v} |")

        lines.extend([
            "",
            "## 5. Contrastive Negative Examples (11 Error Classes)",
            "",
            "| Error Class | Count |",
            "|---|---:|",
        ])
        for k, v in contrastive_by_type.items():
            lines.append(f"| `{k}` | {v} |")

        lines.extend([
            "",
            "## 6. Provenance & Governance Registry",
            "",
            "| Source ID | Origin Type | License | Commercial Allowed | Review Status | Permitted Use |",
            "|---|---|---|---|---|---|",
        ])
        for p in provenance_rows:
            lines.append(
                f"| `{p['source_id']}` | `{p['origin_type']}` | `{p['license']}` | `{bool(p['commercial_allowed'])}` | `{p['review_status']}` | {p['permitted_use'][:90]} |"
            )

        lines.extend([
            "",
            "## 7. Honest Gaps & Remaining Scale-Up Work",
            "",
        ])
        for g in report["honest_gaps_and_next_steps"]:
            lines.append(f"- {g}")

        md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report
