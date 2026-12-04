import unittest

from hinglish.data.schema import CanonicalRecord, Provenance
from hinglish.data.splitter import split_canonical_dataset, verify_split_integrity


class TestSplits(unittest.TestCase):
    def _rec(self, rid: str, gid: str, en: str, hi: str) -> CanonicalRecord:
        return CanonicalRecord(
            id=rid,
            source_text=en,
            target_text=hi,
            source_dataset="test",
            license="Apache-2.0",
            provenance=Provenance(group_id=gid),
        )

    def test_reproducible_zero_leakage_grouped_and_near_dup_splits(self) -> None:
        records = []
        # Create 30 distinct dialogue groups (2 lines each) + a near-duplicate across two groups
        for i in range(30):
            gid = f"ep_{i:02d}"
            records.append(self._rec(f"r_{i}_a", gid, f"Dialogue opening line number {i} in cafe", f"Cafe mein opening line {i} hai"))
            records.append(self._rec(f"r_{i}_b", gid, f"Response to line number {i} from friend", f"Dost ka jawab line {i} ke liye"))
        # Add a near-duplicate of group 0's first line with a DIFFERENT group_id
        records.append(
            self._rec("r_near", "ep_99", "Dialogue opening line number 0 in cafe please", "Cafe mein opening line 0 hai please")
        )

        splits1, rep1 = split_canonical_dataset(records, val_ratio=0.15, test_ratio=0.15, seed=123)
        self.assertTrue(rep1.integrity_passed)
        self.assertEqual(rep1.exact_source_leaks, 0)
        self.assertEqual(rep1.group_id_leaks, 0)
        self.assertEqual(rep1.near_duplicate_source_leaks, 0)

        # Verify r_near landed in the EXACT same split as r_0_a
        split_map = {r.id: s for s, lst in splits1.items() for r in lst}
        self.assertEqual(split_map["r_near"], split_map["r_0_a"])
        self.assertEqual(split_map["r_0_a"], split_map["r_0_b"])

        # Deterministic reproducibility with same seed
        splits2, _ = split_canonical_dataset(records, val_ratio=0.15, test_ratio=0.15, seed=123)
        self.assertEqual(
            [r.id for r in splits1["test"]],
            [r.id for r in splits2["test"]],
        )

    def test_integrity_checker_detects_leakage(self) -> None:
        leaked = {
            "train": [self._rec("a1", "g1", "Don't mess with me.", "Mere se panga mat lena.")],
            "validation": [self._rec("a2", "g1", "Don't mess with me.", "Mujhse panga mat le.")],
            "test": [],
        }
        rep = verify_split_integrity(leaked)
        self.assertFalse(rep.integrity_passed)
        self.assertEqual(rep.exact_source_leaks, 1)
        self.assertEqual(rep.group_id_leaks, 1)


if __name__ == "__main__":
    unittest.main()
