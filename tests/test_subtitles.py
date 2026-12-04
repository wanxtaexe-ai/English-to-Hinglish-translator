import unittest

from hinglish.subtitles import (
    detect_subtitle_format,
    format_srt_cue,
    iter_srt_cues,
    iter_subtitle_cues,
    parse_timestamp_ms,
)


class TestSubtitleProcessor(unittest.TestCase):
    def test_streaming_srt_speaker_and_scene_break_detection(self) -> None:
        srt = """1
00:00:01,000 --> 00:00:03,500
MEERA: I am tired after that meeting.

2
00:00:04,000 --> 00:00:06,200
- [Rohan] Want some chai?
- [Meera] Yes, please!

3
00:00:30,000 --> 00:00:33,000
<i>Narrator:</i> The next morning arrived quickly.
"""
        cues = list(iter_subtitle_cues(srt, scene_gap_ms=15000))
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[0].segments[0].speaker_name, "MEERA")
        self.assertEqual(cues[0].segments[0].text, "I am tired after that meeting.")
        self.assertFalse(cues[0].scene_break_before)

        # Dual-speaker cue
        self.assertEqual(len(cues[1].segments), 2)
        self.assertEqual(cues[1].segments[0].speaker_name, "Rohan")
        self.assertEqual(cues[1].segments[1].speaker_name, "Meera")

        # 23.8s gap triggers scene break before cue 3
        self.assertTrue(cues[2].scene_break_before)
        self.assertEqual(cues[2].segments[0].speaker_name, "Narrator")
        self.assertNotIn("<i>", cues[2].segments[0].text)

    def test_vtt_parsing_and_formatting(self) -> None:
        vtt = """WEBVTT

NOTE Scene 1 opening

00:01.000 --> 00:03.500
Aarav: Did you finish the report?
"""
        self.assertEqual(detect_subtitle_format(vtt), "vtt")
        cues = list(iter_subtitle_cues(vtt))
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].start_ms, 1000)
        self.assertEqual(cues[0].segments[0].speaker_name, "Aarav")

        formatted = format_srt_cue(1, cues[0].start, cues[0].end, "Report complete kar liya?")
        self.assertIn("00:01,000 --> 00:03,500", formatted)

    def test_timestamp_parsing_and_streaming_generator(self) -> None:
        self.assertEqual(parse_timestamp_ms("01:02:03,450"), 3723450)
        # Verify generator handles 2,000 cues cleanly
        def gen_lines():
            for i in range(1, 2001):
                yield f"{i}\n"
                yield f"00:00:{(i % 50):02d},000 --> 00:00:{(i % 50) + 1:02d},000\n"
                yield f"Line number {i}\n"
                yield "\n"

        count = sum(1 for _ in iter_srt_cues(gen_lines()))
        self.assertEqual(count, 2000)


if __name__ == "__main__":
    unittest.main()
