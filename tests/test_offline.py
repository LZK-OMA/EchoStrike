"""Check offline replay against a temporary, entirely synthetic Studio library."""
from contextlib import closing, redirect_stderr
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from studio import offline, playback
from studio.storage import save


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.addCleanup(playback._view.cache_clear)
        offline.build_sample(self.root)

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes())
                for p in self.root.rglob("*") if p.is_file()}

    def serve_sample(self):
        library = offline.OfflineLibrary(self.root, sample=True)
        server = self.enterContext(offline.OfflineServer(0, library))
        worker = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 3)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, path, body=None, status=200):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            conn.request("GET" if body is None else "POST", path, body, {"X-EchoStrike": "1"})
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, path)
            return json.loads(data) if response.headers.get_content_type() == "application/json" else data

    def test_sample_playback_without_cached_counts(self):
        before = self.snapshot()
        self.serve_sample()
        library = self.request("/api/library")
        self.assertTrue(library["offline"])
        item, = library["items"]
        self.assertEqual((item["origin"], item["rounds"], item["calls"]), ("sample", 1, 2))
        self.assertTrue(self.request("/watch/m01/api/match")["sync"]["verified"])
        route = "/watch/m01/api/round/1"
        self.assertEqual(len(self.request(route)), 129)
        rows = self.request(route + "/verification")
        self.assertEqual([row["onset_ms"] for row in rows], [6200, 9200])
        self.assertFalse(rows[0]["verification"][0]["count_match"])
        for row in rows:
            self.assertTrue(row["audio_available"])
            wav = self.request("/watch/m01/audio/" + row["audio"])
            self.assertEqual(wav, (self.root / "m01" / row["audio"]).read_bytes())
        self.assertEqual(self.snapshot(), before)

    def test_upload_and_recognition_actions_denied(self):
        self.serve_sample()
        self.request("/api/upload?name=demo.dem", b"demo", status=403)
        for action in ("pause", "resume", "prioritize", "retry"):
            self.request("/api/library/m01/" + action, b'{"round":1}', status=403)
        self.assertEqual(self.request("/api/library/m01")["phase"], "complete")

    def test_saved_summary_avoids_recomputation_and_writes(self):
        save(self.root / "m01" / "counts.json", {"1": [2, 2]})
        before = self.snapshot()
        with patch.object(playback, "verified_counts", side_effect=AssertionError):
            item = offline.OfflineLibrary(self.root).item("m01")
        self.assertEqual((item["origin"], item["calls"], item["alerts"]), ("offline", 2, 2))
        self.assertEqual(self.snapshot(), before)

    def test_incomplete_folders_do_not_create_phantom_matches(self):
        (self.root / "m02").mkdir()
        with redirect_stderr(StringIO()):
            library = offline.OfflineLibrary(self.root)
        self.assertEqual(library.skipped, 1)
        self.assertEqual([item["id"] for item in library.items()], ["m01"])
        self.assertEqual(offline.OfflineLibrary(self.root / "missing").items(), [])


if __name__ == "__main__":
    unittest.main()
