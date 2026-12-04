import unittest

from hinglish.data.deduplicate import deduplicate_records
from hinglish.data.schema import CanonicalRecord, Provenance


class TestDeduplication(unittest.TestCase):
    def _rec(self, rid: str, en: str, hi: str, gender: str | None = None) -> CanonicalRecord:
        return CanonicalRecord(
            id=rid,
            source_text=en,
            target_text=hi,
            source_dataset="test_ds",
            license="Apache-2.0",
            provenance=Provenance(speaker_gender=gender),
        )

    def test_exact_and_near_duplicates_quarantined_without_deleting_valid_alternatives(self) -> None:
        records = [
            self._rec("r1", "Set an alarm for 7 am tomorrow morning", "Kal subah 7 baje ka alarm set kardo"),
            # Exact duplicate (case/punct variation)
            self._rec("r2", "set an alarm for 7 am tomorrow morning!", "kal subah 7 baje ka alarm set kardo."),
            # Near-duplicate (almost identical source and target)
            self._rec("r3", "Set an alarm for 7 am tomorrow morning please", "Kal subah 7 baje ka alarm set kardo please"),
            # Legitimate distinct Hinglish translation for the SAME English source (MUST BE KEPT!)
            self._rec("r4", "What are you doing?", "Kya kar rahe ho?"),
            self._rec("r5", "What are you doing?", "Aaj kal kya chal raha hai yaar?"),
            # Distinct gender agreement pair for same English (MUST BE KEPT!)
            self._rec("r6", "I am tired.", "Main thak gaya hoon.", gender="male"),
            self._rec("r7", "I am tired.", "Main thak gayi hoon.", gender="female"),
        ]
        kept, quarantined, report = deduplicate_records(records, near_dup_jaccard=0.80)
        self.assertEqual(report.input_rows, 7)
        self.assertEqual(report.exact_duplicates, 1)
        self.assertEqual(report.near_duplicates, 1)
        self.assertEqual(report.kept_rows, 5)
        self.assertEqual(len(quarantined), 2)
        self.assertEqual({r.id for r in kept}, {"r1", "r4", "r5", "r6", "r7"})


if __name__ == "__main__":
    unittest.main()
