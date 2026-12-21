import json
import tempfile
import unittest
from pathlib import Path
from audio_processing.ffmpeg_split import build_non_silent_segments
from evaluation.whisper_confidence import compute_confidence_for_segments
from llm.generate_article_simple import _simple_parse_output, _load_transcript_text_from_json

class CoreTests(unittest.TestCase):
    def test_silence_intervals(self):
        self.assertEqual(build_non_silent_segments([(1, 2), (3, None)], 4), [(0.0, 1.0), (2, 3)])

    def test_confidence_proxy(self):
        segments = [{"start_global": 0, "end_global": 1, "avg_logprob": -1, "no_speech_prob": 0.1},
                    {"start_global": 1, "end_global": 3, "avg_logprob": -4, "no_speech_prob": 0.5}]
        result = compute_confidence_for_segments(segments)
        self.assertAlmostEqual(result["mean_confidence"], (0.855 + 0.4) / 2, places=4)
        self.assertAlmostEqual(result["file_confidence"], (0.855 + 0.8) / 3, places=4)

    def test_transcript_and_article_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transcript.json"
            path.write_text(json.dumps([{"start_global": 65, "text": "Test completed."}]), encoding="utf-8")
            self.assertEqual(_load_transcript_text_from_json(str(path)), "[01:05] Test completed.")
        fixture = "Headline: Test completed\n\nSummary: The test ran. It passed.\n\nArticle: The test completed. [01:05]\n<END_OF_ARTICLE>"
        parsed = _simple_parse_output(fixture)
        self.assertEqual(parsed["headline"], "Test completed")
        self.assertEqual(parsed["summary"], "The test ran. It passed.")
        self.assertEqual(parsed["article"], "The test completed. [01:05]")

if __name__ == "__main__":
    unittest.main()
