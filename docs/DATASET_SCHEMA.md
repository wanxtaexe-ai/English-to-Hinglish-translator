# Canonical Dataset Schema (`en → hi-Latn`)

Every dataset imported, normalized, generated, or evaluated by this pipeline conforms to a single reproducible **JSON Lines (`.jsonl`)** schema implemented in `hinglish/data/schema.py`.

## Canonical JSONL Record Format

```json
{
  "id": "hinglish_top_human_train_000001",
  "source_text": "Don't mess with me.",
  "target_text": "Mere se panga mat lena.",
  "source_language": "en",
  "target_language": "hi-Latn",
  "source_dataset": "hinglish_top_human",
  "source_type": "human",
  "context_type": "dialogue",
  "speaker": null,
  "addressee": null,
  "emotion": null,
  "tone": null,
  "license": "Apache-2.0",
  "quality_status": "unreviewed",
  "split": null,
  "provenance": {
    "original_id": "train:1",
    "original_split": "train",
    "source_url": "https://github.com/google-research-datasets/Hinglish-TOP-Dataset",
    "origin_stage": "original",
    "group_id": "hinglish_top_human:alarm:000001",
    "domain": "alarm",
    "sequence_index": null,
    "timestamp_start": null,
    "timestamp_end": null,
    "context_before": [],
    "context_after": [],
    "speaker_gender": null,
    "addressee_gender": null,
    "alternatives": [],
    "category_tags": []
  }
}
```

## Field Definitions & Strict Rules

| Field | Type | Allowed Values / Rules |
|---|---|---|
| `id` | `string` | Globally unique deterministic ID (`<source_dataset>_<hash_or_seq>`). |
| `source_text` | `string` | Source English utterance (`en`). Never empty in accepted records. |
| `target_text` | `string` | Target Roman Hinglish utterance (`hi-Latn`). Must be Roman script (zero Devanagari). |
| `source_language` | `string` | Always `"en"`. |
| `target_language` | `string` | Always `"hi-Latn"` (BCP-47 tag for Latin-script Hindi / Roman Hinglish). |
| `source_dataset` | `string` | Canonical dataset identifier matching `DATASET_REGISTRY`. |
| `source_type` | `string` | `"human"` \| `"synthetic"` \| `"transformed"`. Synthetic rows may **never** be labeled `"human"`. |
| `context_type` | `string` | `"sentence"` \| `"dialogue"` \| `"subtitle"` \| `"query"`. |
| `speaker` | `string \| null` | Speaker name/ID if present in source metadata; otherwise **`null`** (never invented). |
| `addressee` | `string \| null` | Addressee name/ID if present in source metadata; otherwise **`null`**. |
| `emotion` | `string \| null` | Verified emotion label if available; otherwise **`null`**. |
| `tone` | `string \| null` | Verified tone/register label if available; otherwise **`null`**. |
| `license` | `string` | Verified SPDX or documented license string (e.g., `"Apache-2.0"`, `"CC-BY-SA-3.0"`, `"project-internal-synthetic"`). |
| `quality_status` | `string` | `"unreviewed"` \| `"cleaned"` \| `"human_reviewed"` \| `"gold"` \| `"quarantined"`. Never set `"human_reviewed"` or `"gold"` unless an actual human reviewed the row. |
| `split` | `string \| null` | `"train"` \| `"validation"` \| `"test"` \| `null`. Assigned only by `split_dataset.py`. |
| `provenance` | `object` | Preserves `original_id`, `original_split`, `source_url`, `origin_stage` (`"original"` \| `"transformed"` \| `"generated"`), `group_id` (for leak-free splitting), subtitle/dialogue order fields (`sequence_index`, `timestamp_start`, `timestamp_end`, `context_before`, `context_after`), optional `speaker_gender`/`addressee_gender` (`null` when unknown), `alternatives` (valid alternative Hinglish renderings), and `category_tags`. |

## Directory Separation

- `data/raw/` — Unmodified original upstream downloads + SHA-256 manifests. Never mutated in place.
- `data/processed/` — Normalized, deduplicated, validated, and split canonical JSONL files.
- `data/synthetic/` — Strictly isolated synthetic records (`source_type="synthetic"`, `origin_stage="generated"`).
- `data/gold/` — Strictly reserved for genuinely human-reviewed gold evaluation records (empty until human review is completed).
- `data/rejected/` — Quarantined records with explicit structured `rejection_reasons` (never silently deleted).
- `data/manifests/` — Reproducible reports, checksums, split manifests, and small representative samples.
