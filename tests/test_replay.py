import json
import tempfile
import threading
import unittest
import wave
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
        self.assertEqual(data["version"], "1.3")
        ids = [item["id"] for item in data["locations"]]
        self.assertEqual(ids, [
            "long_a", "short_a", "long_doors", "site_a", "blue_car", "l_corner", "ninja",
            "mid", "mid_doors", "ct_spawn", "t_spawn", "b1", "b2", "short_b", "site_b",
            "barrels", "sand", "b_tunnels", "b_doors", "x_box", "dog_hole", "under_platform",
            "a_ramp", "dark_path", "backyard", "a_platform", "pit", "blue_box", "big_box",
        ])
        regions = Regions.load()
        self.assertEqual({key for key in ids if regions.is_calibrated(key)}, {
            "long_a", "short_a", "long_doors", "site_a", "mid", "mid_doors", "ct_spawn",
            "t_spawn", "site_b",
        })
        self.assertFalse(regions.definitely_outside("x_box", (1400, 1500, 0)))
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

    def test_reference_fixture_keeps_current_count_without_history(self):
        replay = Replay(Path(__file__).resolve().parents[1] / "examples/replay")
        rows = replay.verification(3)
        result = rows[0]["verification"][0]
        self.assertEqual(result["current_count"], 2)
        self.assertTrue(result["position_match"])
        self.assertTrue(result["count_match"])
        self.assertEqual(result["reason"], "window_incomplete")
        self.assertIsNone(result["window_min"])
        self.assertEqual(rows[1]["verification"][0]["reason"], "frame_gap")
        self.assertFalse(rows[0]["audio_available"])

    def test_null_onset_keeps_caption_but_skips_verification(self):
        file = self.directory / "utterances.jsonl"
        rows = [json.loads(line) for line in file.read_bytes().splitlines()]
        rows[1]["onset_ms"] = None
        file.write_text("\n".join(map(json.dumps, reversed(rows))), encoding="utf-8")
        replay = Replay(self.directory)
        replay.match["sync"]["verified"] = True
        results = replay.verification(1)
        self.assertEqual([r["id"] for r in results], ["u01", "u02"])
        self.assertEqual(results[1]["verification"][0]["reason"], "unknown_onset")
        self.assertIsNone(results[1]["verification"][0]["current_count"])

    def test_generated_audio_matches_clip_times(self):
        folder = self.directory / "tones"
        build(folder, with_audio=True)
        replay = Replay(folder)
        for row in replay.verification(1):
            self.assertTrue(row["audio_available"])
            with wave.open(str(folder / row["audio"])) as clip:
                self.assertEqual(clip.getnframes(), 16 * (row["end_ms"] - row["start_ms"]))
                self.assertEqual(clip.readframes(3200), bytes(6400))
                self.assertNotEqual(clip.readframes(100), bytes(200))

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
        with urlopen(base + "/api/match", timeout=5) as response:
            info = json.load(response)
            self.assertEqual(info["location_names"]["x_box"], "X箱")
            self.assertNotIn("x_box", {region["id"] for region in info["regions"]})
        with urlopen(base + "/api/round/1", timeout=5) as response:
            self.assertEqual(len(json.load(response)), 129)
        for path in [
            "/private/roster.json", "/states.jsonl", "/api/round/2",
            "/api/round/X/verification", "/api/round//utterances",
            "/api/round/1/extra/verification", "/api/round/1/",
        ]:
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
