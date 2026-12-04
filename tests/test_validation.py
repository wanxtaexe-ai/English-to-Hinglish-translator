import unittest

from hinglish.data.schema import CanonicalRecord, OriginStage, Provenance, SourceType
from hinglish.data.synthetic import generate_controlled_synthetic_batch, quality_check_synthetic_record
from hinglish.data.validate import validate_canonical_record


class TestValidation(unittest.TestCase):
    def _rec(self, en: str, hi: str) -> CanonicalRecord:
        return CanonicalRecord(
            id="v1",
            source_text=en,
            target_text=hi,
            source_dataset="test",
            license="Apache-2.0",
        )

    def test_accepts_natural_hinglish_predominantly_hindi_and_short_english(self) -> None:
        # Pure natural Roman Hindi (must NOT be rejected!)
        self.assertTrue(validate_canonical_record(self._rec("I don't care.", "Mujhe farak nahi padta.")).accepted)
        self.assertTrue(validate_canonical_record(self._rec("What are you doing?", "Kya kar rahe ho?")).accepted)
        # Natural code-mixed Hinglish
        self.assertTrue(
            validate_canonical_record(self._rec("You look beautiful.", "Tum bahut beautiful lag rahi ho.")).accepted
        )
        # Short naturally unchanged English phrase (allowed!)
        res_short = validate_canonical_record(self._rec("No way!", "No way!"))
        self.assertTrue(res_short.accepted)
        self.assertIn("short_unchanged_english_allowed", res_short.warnings)

    def test_quarantines_devanagari_danda_mojibake_allcaps_mt_and_reversed_direction(self) -> None:
        # Devanagari punctuation danda leak (observed in findnitai)
        r_deva = validate_canonical_record(self._rec("No, not yet.", "Nahi abhi tak nahi।"))
        self.assertFalse(r_deva.accepted)
        self.assertIn("devanagari_or_indic_in_target", r_deva.rejection_reasons)

        # Reversed direction (Hinglish in source, pure English in target)
        r_rev = validate_canonical_record(
            self._rec("Mujhe pata hai kya kar rahe ho tum", "I know what you are doing right now")
        )
        self.assertFalse(r_rev.accepted)
        self.assertIn("reversed_direction_suspected", r_rev.rejection_reasons)

        # Long identical English copy
        r_ident = validate_canonical_record(
            self._rec("Please remember to check the server logs before leaving.", "Please remember to check the server logs before leaving.")
        )
        self.assertFalse(r_ident.accepted)
        self.assertIn("identical_long_source_target", r_ident.rejection_reasons)

        # Literal MT transliteration artifact (observed in findnitai)
        r_mt = validate_canonical_record(
            self._rec("The rotten tomatoes score is great.", "Sada hua tomatoes score mahaan hai.")
        )
        self.assertFalse(r_mt.accepted)
        self.assertTrue(any(r.startswith("mt_transliteration_artifact") for r in r_mt.rejection_reasons))

        # Mojibake & ALL CAPS
        r_moji = validate_canonical_record(self._rec("Hello", "Jeet ka jashn â€” eating pakoda"))
        self.assertFalse(r_moji.accepted)
        self.assertIn("mojibake_detected", r_moji.rejection_reasons)

        r_caps = validate_canonical_record(self._rec("Do you want to see it?", "KYA AAP ISE DEKHNA CHAHTE HAIN?"))
        self.assertFalse(r_caps.accepted)
        self.assertIn("excessive_all_caps_target", r_caps.rejection_reasons)

    def test_synthetic_qc_catches_gender_agreement_mismatch(self) -> None:
        passed, quarantined, report = generate_controlled_synthetic_batch()
        self.assertGreater(report.passed_qc, 20)
        self.assertEqual(report.quarantined_qc, 0)
        self.assertTrue(all(r.source_type == SourceType.SYNTHETIC.value for r in passed))

        # Deliberate gender mismatch caught by synthetic QC
        bad_synth = CanonicalRecord(
            id="s_bad",
            source_text="I am tired.",
            target_text="Main thak gaya hoon.",  # masculine verb for female speaker!
            source_dataset="project_synthetic_v1",
            source_type=SourceType.SYNTHETIC.value,
            license="project-internal-synthetic",
            provenance=Provenance(origin_stage=OriginStage.GENERATED.value, speaker_gender="female"),
        )
        ok, flags, _ = quality_check_synthetic_record(bad_synth)
        self.assertFalse(ok)
        self.assertTrue(any(f.startswith("synthetic_gender_grammar_mismatch") for f in flags))


if __name__ == "__main__":
    unittest.main()
