# Dataset & Evaluation Specification

## JSONL Record Schema

Each line in a dataset file (`train.jsonl`, `val.jsonl`, `test.jsonl`) is a JSON object matching `DatasetRecord`:

```json
{
  "record_id": "ep01_0042",
  "group_id": "series_alpha_ep01",
  "source_en": "I am tired after this meeting.",
  "target_hinglish": "Is meeting ke baad main thak gayi hoon.",
  "speaker_gender": "female",
  "addressee_gender": "male",
  "style": "adaptive",
  "slang": "balanced",
  "emotion": "tired",
  "context_summary": "Late evening office wrap-up between colleagues.",
  "previous_turns": [
    "Rohan: Are we done with the deck?",
    "Meera: Almost, just sending the final email."
  ],
  "keep_english_terms": ["meeting"],
  "source_attribution": "human_authored",
  "verified_by_human": true
}
```

## Quality Rules Enforced by `hinglish/data/pipeline.py`

1. **Strict Roman script purity**: Zero Devanagari (`\u0900-\u097F`) or other Indic script leakage in `target_hinglish`.
2. **Leak-free grouped splitting**: `grouped_split()` partitions strictly on `group_id` so dialogue from the same conversation, scene, or episode never spans train/val/test.
3. **Deduplication & sanity checks**: Removes duplicate `(source_en, target_hinglish, speaker_gender)` triples and flags extreme target/source length ratio anomalies.
4. **Natural code-mixing**: `keep_english_terms` tracks naturally English words (e.g., *meeting, deadline, laptop, server*) that should remain English rather than being artificially Hindi-ized.
5. **Gender annotation**: `speaker_gender` and `addressee_gender` must be one of `male`, `female`, `unknown`, or `ambiguous`.

## Evaluation Metrics (`hinglish/evaluation/metrics.py`)

- **chrF++**: Primary surface metric because valid Roman Hinglish spelling variants (`nahi`/`nahin`, `hoon`/`hun`, `main`/`mein`) preserve character n-gram overlap better than word-level BLEU.
- **Corpus BLEU**: Secondary reference metric.
- **Script Purity %**: Must stay at `100%` Roman/Latin script.
- **Gender Agreement Pass Rate %**: Automated audit checking first-person masculine/feminine verb and participle agreement against labeled speaker grammatical gender.
- **English Retention %**: Measures retention of terms listed in `keep_english_terms`.
