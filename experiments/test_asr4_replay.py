"""Offline, synthetic checks for the ASR-4 to Replay handoff."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.replay.build_sample import write_tone
from experiments.asr4_replay import export_round
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.replay import Replay


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


class ReplayExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.dataset = self.base / "dataset"
        self.replay = self.base / "replay"
        self.output = self.base / "viewer"
        self.predictions = self.base / "small-C.jsonl"
        (self.dataset / "audio").mkdir(parents=True)
        (self.replay / "private").mkdir(parents=True)
        self.match = dict(match="m01", map="de_dust2", teams=dict(alpha=["p01"], bravo=["p02"]),
                          sample_ms=125, sync=dict(verified=False, offset_ms=175),
                          rounds=[dict(round=i, start_ms=(i-1)*5000, end_ms=i*5000,
                                       start_tick=(i-1)*320, freeze_end_tick=(i-1)*320+64,
                                       end_tick=i*320) for i in range(1, 5)])
        save(self.dataset / "match.json", self.match)
        save(self.replay / "match.json", self.match)
        save(self.replay / "private" / "roster.json", {"p01": "not for playback"})
        self.rows, self.preds, self.states = [], [], []
        for i, (number, player) in enumerate([(2, "p01"), (2, "p02"), (4, "p02")]):
            uid, start = f"voice-{i}", (number-1)*5000 + 1000
            audio = f"audio/{uid}.wav"
            write_tone(self.dataset / audio, 440+i*50)
            digest = sha256(self.dataset / audio)
            self.rows.append(dict(match="m01", round=number, split="dev", id=uid, source="demo",
                                  pilot=False, team="alpha" if player == "p01" else "bravo",
                                  speaker=player, start_ms=start, onset_ms=start+200, end_ms=start+1000,
                                  audio=audio, sha256=digest))
            self.preds.append(dict(match="m01", id=uid, sha256=digest, duration_ms=1000,
                                   raw_text="钟门有人" if i == 0 else "", text="中门有人" if i == 0 else "",
                                   calls=[dict(location="mid_doors", count=None)] if i == 0 else [],
                                   decisions=[], audio="../ignored.wav", onset_ms=-1, transcript="ignored"))
            self.states.append(dict(match="m01", round=number, tick=start*64//1000,
                                    time_ms=start, player=player, side="CT" if player == "p01" else "T",
                                    alive=True, health=100, x=0, y=0, z=0, private="ignored"))
        self.preds.reverse()

    def build(self, number=2):
        manifest = self.dataset / "dev.jsonl"
        write_jsonl(manifest, self.rows)
        save(self.dataset / "summary.json", dict(dev=dict(sha256=sha256(manifest))))
        write_jsonl(self.replay / "states.jsonl", self.states)
        write_jsonl(self.predictions, self.preds)
        return export_round(self.dataset, self.replay, self.predictions, number, self.output)

    def test_replay_preserves_time_raw_text_and_unverified_sync(self):
        report = self.build()
        self.assertEqual((report["round"], report["clips"], report["calls"], report["frames"]),
                         (2, 2, 1, 1))
        viewer = Replay(self.output)
        self.assertEqual(viewer.match["rounds"], [self.match["rounds"][1]])
        self.assertEqual(viewer.match["sync"], self.match["sync"])
        first, second = viewer.verification(2)
        self.assertEqual(first["verification"][0]["reason"], "sync_unverified")
        self.assertEqual((first["raw_text"], first["text"]), ("钟门有人", "中门有人"))
        self.assertEqual(second["text"], "")
        for src, item in zip(self.rows[:2], (first, second), strict=True):
            for k in ("match", "round", "id", "speaker", "source", "audio", "start_ms", "onset_ms", "end_ms"):
                self.assertEqual(item[k], src[k])
            self.assertTrue(item["audio_available"])
            self.assertEqual(sha256(self.output / item["audio"]), src["sha256"])
            self.assertNotIn("transcript", item)
        self.assertNotIn("private", next(viewer.states(2)))
        self.assertFalse((self.output / "private").exists())
        self.assertFalse((self.output / self.rows[2]["audio"]).exists())
        self.assertEqual(read_json(self.output / "run.json"), report)
        with self.assertRaises(FileExistsError):
            export_round(self.dataset, self.replay, self.predictions, 2, self.output)
        self.assertEqual(sha256(self.output / first["audio"]), self.rows[0]["sha256"])

    def test_reject_mismatched_audio_identity(self):
        self.preds[-1]["sha256"] = self.preds[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "Prediction does not match"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_reject_duplicate_result(self):
        self.preds[0] = self.preds[-1]
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            self.build()

    def test_reject_partial_result_even_if_target_complete(self):
        self.preds.pop(0)
        with self.assertRaisesRegex(ValueError, "complete development"):
            self.build()

    def test_reject_unsafe_path(self):
        self.rows[0]["audio"] = "../other.wav"
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_reject_corrupt_wav_without_partial_output(self):
        (self.dataset / self.rows[1]["audio"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_reject_different_sync(self):
        self.match["sync"]["verified"] = True
        save(self.replay / "match.json", self.match)
        with self.assertRaisesRegex(ValueError, "metadata differ"):
            self.build()

    def test_reject_onset_outside_source_clip(self):
        self.rows[0]["onset_ms"] = self.rows[0]["end_ms"]
        with self.assertRaisesRegex(ValueError, "clip time"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_reject_state_time_outside_round(self):
        self.states[0]["time_ms"] = 5
        with self.assertRaisesRegex(ValueError, "state clock"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_unavailable_round_has_no_fallback(self):
        with self.assertRaisesRegex(ValueError, "development round"):
            self.build(3)
        self.assertFalse(self.output.exists())
