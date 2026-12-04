import tempfile
import unittest
from pathlib import Path

from hinglish.data.schema import (
    AuditStatus,
    CanonicalRecord,
    ContextType,
    DATASET_REGISTRY,
    OriginStage,
    Provenance,
    QualityStatus,
    SourceType,
    iter_canonical_jsonl,
    write_canonical_jsonl,
)
from hinglish.data.subtitles_bridge import subtitle_pairs_to_canonical_records


class TestDatasetSchema(unittest.TestCase):
    def test_canonical_record_roundtrip_and_unknown_nulls(self) -> None:
        rec = CanonicalRecord(
            id="test_001",
            source_text="Don't mess with me.",
            target_text="Mere se panga mat lena.",
            source_language="en",
            target_language="hi-Latn",
            source_dataset="hinglish_top_human",
            source_type=SourceType.HUMAN.value,
            context_type=ContextType.DIALOGUE.value,
            license="Apache-2.0",
            quality_status=QualityStatus.UNREVIEWED.value,
            split=None,
            provenance=Provenance(original_id="orig_1", group_id="g1"),
        )
        self.assertEqual(rec.validate_schema(), [])
        # Unknown metadata MUST remain None (null in JSON)
        self.assertIsNone(rec.speaker)
        self.assertIsNone(rec.addressee)
        self.assertIsNone(rec.emotion)
        self.assertIsNone(rec.tone)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "canonical.jsonl"
            write_canonical_jsonl([rec], p)
            loaded = list(iter_canonical_jsonl(p))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].target_language, "hi-Latn")
            self.assertEqual(loaded[0].provenance.original_id, "orig_1")
            self.assertIsNone(loaded[0].speaker)

    def test_rejects_synthetic_mislabeled_as_human_and_wrong_lang_code(self) -> None:
        bad = CanonicalRecord(
            id="bad_01",
            source_text="Hi",
            target_text="Namaste",
            source_language="en",
            target_language="hi",  # Must be hi-Latn
            source_dataset="synth",
            source_type=SourceType.HUMAN.value,
            license="project-internal-synthetic",
            provenance=Provenance(origin_stage=OriginStage.GENERATED.value),
        )
        issues = bad.validate_schema()
        self.assertIn("invalid_target_language:hi", issues)
        self.assertIn("synthetic_labeled_as_human", issues)

    def test_dataset_registry_license_gating(self) -> None:
        self.assertEqual(
            DATASET_REGISTRY["findnitai_english_to_hinglish"].audit_status,
            AuditStatus.REJECTED,
        )
        self.assertFalse(DATASET_REGISTRY["findnitai_english_to_hinglish"].import_allowed_by_default)
        self.assertEqual(
            DATASET_REGISTRY["hinglish_top_human"].audit_status,
            AuditStatus.APPROVED_WITH_RESTRICTIONS,
        )
        self.assertTrue(DATASET_REGISTRY["hinglish_top_human"].import_allowed_by_default)
        self.assertEqual(DATASET_REGISTRY["hinglish_top_human"].license, "Apache-2.0")
        self.assertEqual(DATASET_REGISTRY["phinc"].audit_status, AuditStatus.APPROVED_WITH_RESTRICTIONS)
        self.assertFalse(DATASET_REGISTRY["phinc"].import_allowed_by_default)
        # Addendum shortlist audit gates
        self.assertEqual(
            DATASET_REGISTRY["mendeley_hinglish_v3"].audit_status,
            AuditStatus.REJECTED,
        )
        self.assertFalse(DATASET_REGISTRY["mendeley_hinglish_v3"].import_allowed_by_default)
        for key in ("hinge", "calcs2021_lince", "wmt22_mixmt"):
            self.assertEqual(DATASET_REGISTRY[key].audit_status, AuditStatus.RESEARCH_ONLY)
            self.assertFalse(DATASET_REGISTRY[key].import_allowed_by_default)

    def test_subtitle_bridge_preserves_order_and_null_speaker_when_absent(self) -> None:
        srt = """1
00:00:01,000 --> 00:00:03,000
Meera: What are you doing?

2
00:00:04,000 --> 00:00:06,000
Just finishing the report.
"""
        recs = subtitle_pairs_to_canonical_records(
            source_subtitle_text=srt,
            target_translations=["Kya kar rahe ho?", "Bas report finish kar raha hoon."],
            source_dataset="test_subs",
            group_id="ep_01",
            license_id="Apache-2.0",
        )
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0].context_type, ContextType.SUBTITLE.value)
        self.assertEqual(recs[0].speaker, "Meera")
        self.assertIsNone(recs[1].speaker)  # Never fabricated
        self.assertEqual(recs[1].provenance.sequence_index, 2)
        self.assertEqual(recs[1].provenance.context_before, ["Meera: What are you doing?"])


if __name__ == "__main__":
    unittest.main()
