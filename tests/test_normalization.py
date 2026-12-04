import unittest

from hinglish.data.normalize import normalize_record, normalize_text
from hinglish.data.schema import CanonicalRecord, OriginStage, Provenance


class TestNormalization(unittest.TestCase):
    def test_unicode_whitespace_and_tokenized_punctuation_repair(self) -> None:
        raw = "Add  reminder  at 9 : 30 am ,  okay ?\u200b"
        self.assertEqual(normalize_text(raw), "Add reminder at 9:30 am, okay?")

    def test_preserves_multiline_dialogue_formatting(self) -> None:
        raw = "- Wait... really?\n- Yes, don\u2019t worry!"
        self.assertEqual(normalize_text(raw), "- Wait... really?\n- Yes, don't worry!")

    def test_record_normalization_tracks_origin_stage(self) -> None:
        rec = CanonicalRecord(
            id="n1",
            source_text="Are you kidding me ?",
            target_text="Mazaak kar rahe ho kya ?",
            source_dataset="ds",
            license="Apache-2.0",
            provenance=Provenance(origin_stage=OriginStage.ORIGINAL.value),
        )
        norm, changed = normalize_record(rec)
        self.assertTrue(changed)
        self.assertEqual(norm.source_text, "Are you kidding me?")
        self.assertEqual(norm.target_text, "Mazaak kar rahe ho kya?")
        self.assertEqual(norm.provenance.origin_stage, OriginStage.TRANSFORMED.value)

        # Unchanged record keeps ORIGINAL stage
        rec2 = CanonicalRecord(
            id="n2",
            source_text="I don't care.",
            target_text="Mujhe farak nahi padta.",
            source_dataset="ds",
            license="Apache-2.0",
            provenance=Provenance(origin_stage=OriginStage.ORIGINAL.value),
        )
        _, changed2 = normalize_record(rec2)
        self.assertFalse(changed2)


if __name__ == "__main__":
    unittest.main()
