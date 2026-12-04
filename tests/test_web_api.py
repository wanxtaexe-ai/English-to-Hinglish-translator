import json
import threading
import unittest
import urllib.error
import urllib.request

from hinglish.engine import TranslationPipeline, UnconfiguredNeuralBackend
from hinglish.storage import SQLiteMemoryStore
from hinglish.web import create_server


class TestWebAPIAndPWA(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")
        self.pipeline = TranslationPipeline(self.store, UnconfiguredNeuralBackend())
        self.server = create_server(host="127.0.0.1", port=0, pipeline=self.pipeline)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.store.close()

    def _get(self, path: str) -> tuple[int, bytes, str]:
        with urllib.request.urlopen(f"{self.base_url}{path}") as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_pwa_static_assets_served(self) -> None:
        for path, expected_ct in (
            ("/", "text/html"),
            ("/styles.css", "text/css"),
            ("/app.js", "javascript"),
            ("/manifest.webmanifest", "manifest+json"),
            ("/sw.js", "javascript"),
            ("/icon.svg", "image/svg+xml"),
        ):
            status, body, ct = self._get(path)
            self.assertEqual(status, 200)
            self.assertGreater(len(body), 0)
            self.assertIn(expected_ct, ct)

    def test_end_to_end_context_gender_translate_and_subtitles_flow(self) -> None:
        # 1. Health reports model unavailable honestly
        _, raw, _ = self._get("/api/health")
        health = json.loads(raw.decode("utf-8"))
        self.assertTrue(health["pipeline_ready"])
        self.assertFalse(health["translation_model"]["available"])

        # 2. Create Series -> Episode -> Scene hierarchy
        st, series_resp = self._post_json(
            "/api/contexts",
            {"level": "series", "title": "Night Shift", "summary": "Hospital drama"},
        )
        self.assertEqual(st, 201)
        series_id = series_resp["context"]["node_id"]

        _, ep_resp = self._post_json(
            "/api/contexts",
            {"level": "episode", "title": "Ep 1", "parent_id": series_id},
        )
        ep_id = ep_resp["context"]["node_id"]

        _, sc_resp = self._post_json(
            "/api/contexts",
            {"level": "scene", "title": "ER Breakroom", "parent_id": ep_id, "tone": "exhausted"},
        )
        scene_id = sc_resp["context"]["node_id"]

        # 3. Set manual character grammatical gender & glossary
        _, char_resp = self._post_json(
            "/api/characters/gender",
            {"scope_id": series_id, "name": "Naina", "grammatical_gender": "female"},
        )
        self.assertEqual(char_resp["character"]["grammatical_gender"], "female")

        _, gloss_resp = self._post_json(
            "/api/glossary",
            {"scope_id": series_id, "source_term": "shift", "preferred_hinglish": "shift", "keep_english": True},
        )
        self.assertTrue(gloss_resp["entry"]["keep_english"])

        # 4. Run translation pipeline -> honestly returns model_unavailable while resolving gender & context
        _, tr = self._post_json(
            "/api/translate",
            {
                "source_text": "I am tired after this long shift.",
                "context_node_id": scene_id,
                "speaker_name": "Naina",
                "record_turn": True,
            },
        )
        self.assertEqual(tr["status"], "model_unavailable")
        self.assertIsNone(tr["translation"])
        self.assertEqual(tr["gender_resolution"]["speaker"]["grammatical_gender"], "female")
        self.assertEqual(tr["context_packet"]["matched_glossary"][0]["source_term"], "shift")

        # 5. Compress context
        _, comp = self._post_json(f"/api/contexts/{scene_id}/compress", {})
        self.assertIn(scene_id, comp["updated_summaries"])

        # 6. Analyze SRT subtitles
        srt_text = (
            "1\n00:00:01,000 --> 00:00:03,000\nNaina: I am tired.\n\n"
            "2\n00:00:25,000 --> 00:00:28,000\nKabir: I will cover for you.\n"
        )
        _, sub = self._post_json(
            "/api/subtitles/analyze",
            {"content": srt_text, "context_node_id": scene_id},
        )
        self.assertEqual(sub["total_cues"], 2)
        self.assertEqual(sub["detected_scene_breaks"], 1)
        self.assertEqual(sub["speakers"]["Naina"], "female")
        self.assertEqual(sub["speakers"]["Kabir"], "unknown")

    def test_bad_request_returns_400_json(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/api/translate",
            data=json.dumps({"source_text": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
