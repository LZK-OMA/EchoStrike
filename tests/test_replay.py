import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from examples.replay.build_sample import build
from src.map import Regions, radar
from src.replay import Replay
from src.replay.__main__ import handler


class GeometryTests(unittest.TestCase):
    def test_axes_and_height(self):
        self.assertEqual(radar(-2400, 3200), (0, 0))
        self.assertEqual(radar(0, 0), (600, 800))
        regions = Regions.load()
        self.assertEqual(regions.locate(1400, 1500, 0), "long_a")
        self.assertEqual(regions.locate(-450, 1950, -115), "mid_doors")
        self.assertEqual(regions.locate(1000, 2600, 105), "site_a")
        self.assertIsNone(regions.locate(1000, 2600, -110))
        self.assertIsNone(regions.locate(None, 2600, 100))
        self.assertIsNone(regions.locate(0, 0, 0))

    def test_shared_boundary_overlap_and_vertical_layers(self):
        square = [[0, 0], [5, 0], [5, 5], [0, 5]]
        regions = Regions(
            {
                "map": "de_dust2",
                "locations": [
                    dict(id="empty", polygon=[]),
                    dict(id="below", polygon=square, z_min=None, z_max=1),
                    dict(id="above", polygon=square, z_min=1, z_max=4),
                    dict(
                        id="overlap", polygon=[[3, 0], [7, 0], [7, 5], [3, 5]], z_min=0, z_max=None
                    ),
                ],
            }
        )
        self.assertEqual(regions.locate(1, 2, 0), "below")
        self.assertEqual(regions.locate(1, 2, 1), "above")
        self.assertIsNone(regions.locate(1, 2, 4))
        self.assertIsNone(regions.locate(4, 2, 2))
        self.assertIsNone(regions.locate(3, 2, 2))
        self.assertIsNone(regions.locate(0, 0, 1))
        self.assertEqual(regions.locate(6, 2, 2), "overlap")


    def test_uses_canonical_asr_dictionary(self):
        path = Path(__file__).parents[1] / "data/dictionaries/de_dust2/locations.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], "1.0")
        ids = [item["id"] for item in data["locations"]]
        self.assertEqual(ids, ["long_a", "short_a", "long_doors", "site_a", "blue_car", "l_corner", "ninja", "mid", "mid_doors", "ct_spawn", "t_spawn", "b1", "b2", "short_b", "site_b"])
        self.assertTrue(all("aliases" in item and "pronunciations" in item for item in data["locations"]))
        self.assertEqual(Regions.load().locate(1400, 1500, 0), "long_a")
        self.assertIsNone(Regions.load().locate(0, 0, 0))

class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "sample"
        build(self.directory)
        self.source = self.directory / "states.jsonl"

    def test_round_and_missing_player(self):
        frames = Replay(self.directory).frames(1)
        self.assertEqual(len(frames), 129)
        self.assertEqual(frames[0]["time"], 0)
        self.assertNotIn("p03", frames[24]["players"])
        self.assertTrue(frames[32]["players"]["p03"]["alive"])
        self.assertEqual(frames[-1]["time"], 16000)
        self.assertFalse(frames[-1]["players"]["p08"]["alive"])
        self.assertEqual(frames[-1]["players"]["p02"]["hp"], 42)
        self.assertEqual(frames[-1]["players"]["p02"]["location"], "long_a")
        self.assertEqual(frames[-1]["players"]["p02"]["pos"], radar(1390, 1360))

    def test_export_preserves_source_and_replaces_stale_locations(self):
        before = self.source.read_bytes()
        temp = self.directory / "located.jsonl"
        replay = Replay(self.directory)
        replay.write_locations(temp)
        self.assertEqual(before, self.source.read_bytes())
        with self.assertRaises(FileExistsError):
            replay.write_locations(self.source)
        for original, updated in zip(
            before.splitlines(), temp.read_bytes().splitlines(), strict=True
        ):
            a, b = json.loads(original), json.loads(updated)
            self.assertEqual(b.pop("location"), replay.regions.locate(a["x"], a["y"], a["z"]))
            a.pop("location")
            self.assertEqual(a, b)

    def test_wrong_match_and_duplicate_player(self):
        lines = self.source.read_bytes().splitlines(keepends=True)
        self.source.write_bytes(lines[0].replace(b"sample01", b"other"))
        with self.assertRaises(ValueError):
            Replay(self.directory)
        self.source.write_bytes(lines[0] + lines[0])
        with self.assertRaises(ValueError):
            Replay(self.directory).frames(1)

    def test_server_does_not_publish_identity_files(self):
        private = self.directory / "private"
        private.mkdir()
        (private / "roster.json").write_text("private")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(Replay(self.directory)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base + "/api/round/1", timeout=5) as response:
            self.assertEqual(len(json.load(response)), 129)
        for path in ["/private/roster.json", "/states.jsonl", "/api/round/2"]:
            with self.assertRaises(HTTPError) as err:
                urlopen(base + path, timeout=5)
            self.assertEqual(err.exception.code, 404)

    def test_caption_and_verification_api(self):
        replay = Replay(self.directory)
        self.assertEqual([row["id"] for row in replay.utterances(1)], ["u01", "u02"])
        checks = replay.verification(1)
        self.assertEqual(checks[0]["verification"][0]["reason"], "sync_unverified")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(replay))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base + "/api/round/1/verification", timeout=5) as response:
            self.assertEqual(json.load(response)[0]["verification"][0]["reason"], "sync_unverified")
        with self.assertRaises(HTTPError) as err:
            urlopen(base + "/audio/../match.json", timeout=5)
        self.assertEqual(err.exception.code, 404)
