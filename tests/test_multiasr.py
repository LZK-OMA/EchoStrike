"""Exercise fresh, single-round recognition with fictional audio and local stand-ins."""
import tempfile
import unittest
import zipfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments.prepare_asr4 import write_jsonl
from src.multiasr import pipeline
from src.multiasr.recognize import recognize
from src.replay import Replay


class Models:
    retries = {}

    def __init__(self, texts):
        self.texts = texts

    def decode(self, waves, jobs, arm):
        return {source: [self.texts[i] for i in ids] for source, ids in jobs.items()}


def fake_parser(demo, output, match_id):
    if demo.read_bytes() != b"sample":
        raise ValueError("Wrong demo")
    (output / "private").mkdir(parents=True)
    pipeline._write(output / "private/roster.json", {"p01": "private", "p02": "private"})
    match = dict(match=match_id, map="de_dust2", teams=dict(alpha=["p01"], bravo=["p02"]),
                 rounds=[dict(round=i, start_ms=5000*(i-1), end_ms=5000*i) for i in (1, 2)],
                 sample_ms=125, sync=dict(verified=False, offset_ms=0))
    pipeline._write(output / "match.json", match)
    write_jsonl(output / "states.jsonl", [
        dict(match=match_id, round=i, tick=320*i, time_ms=i*5000-1000, player="p01",
             side="CT", alive=True, health=100, x=0, y=0, z=1, extra="private") for i in (1, 2)
    ])


class MultiASRTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.tracks = self.base / "tracks"
        self.tracks.mkdir()
        self.source = self.base / "input.zip"
        with zipfile.ZipFile(self.source, "x") as z:
            z.writestr("nested/sample.dem", b"sample")
        self.output = self.base / "result"
        self.enterContext(patch.object(pipeline, "parse_demo", fake_parser))

    def build(self, team="alpha"):
        return pipeline.build(self.source, self.output, team, 2, tracks=self.tracks, match_id="new01")

    def tone(self, speaker):
        wave = np.zeros(160000, dtype=np.float32)
        wave[16000:24000] = 0.2  # Other round.
        wave[96000:104000] = 0.2
        sf.write(self.tracks / f"{speaker}.wav", wave, 16000)

    def test_selected_team_round_and_map(self):
        for speaker in ("p01", "p02"):
            self.tone(speaker)
        with patch("src.multiasr.models.LocalModels", return_value=Models(["A大两名"])):
            report = self.build()
        self.assertEqual((report["clips"], report["frames"], report["calls"]), (1, 1, 1))
        self.assertEqual(report["requests"]["q06-terms"], 1)
        self.assertEqual(report["requests"]["q17-team"], 1)
        self.assertEqual(report["requests"]["small-E"], 0)
        replay = Replay(self.output)
        self.assertEqual(list(replay.rounds), [2])
        self.assertEqual(replay.rounds[2]["track_status"], {"ok": 1})
        row, = replay.verification(2)
        self.assertEqual((row["speaker"], row["onset_ms"], row["text"]), ("p01", 6000, "A大两名"))
        self.assertEqual(row["calls"], [dict(location="long_a", count=2)])
        self.assertEqual(row["verification"][0]["reason"], "sync_unverified")
        self.assertTrue(row["audio_available"])
        self.assertNotIn("private", str(report))
        self.assertFalse((self.output / "private").exists())
        self.assertNotIn("extra", next(replay.states(2)))
        with self.assertRaises(FileExistsError):
            self.build()

    def test_missing_and_silent_tracks_leave_map(self):
        sf.write(self.tracks / "p02.wav", np.zeros(160000), 16000)
        with patch.object(pipeline, "_infer") as infer:
            report = self.build("both")
        infer.assert_not_called()
        self.assertEqual([r["status"] for r in report["tracks"]], ["missing", "no_activity"])
        self.assertEqual(Replay(self.output).rounds[2]["track_status"], {"missing": 1, "no_activity": 1})
        self.assertEqual(Replay(self.output).verification(2), [])

    def test_two_voice_bursts_link_count_without_changing_timing(self):
        samples = np.zeros(160000, dtype=np.float32)
        samples[96000:104000] = 0.2
        samples[116800:124800] = 0.2
        sf.write(self.tracks / "p01.wav", samples, 16000)
        with patch("src.multiasr.models.LocalModels", return_value=Models(["中门", "两个"])):
            report = self.build()
        self.assertEqual((report["clips"], report["calls"], report["linked_counts"]), (2, 1, 1))
        place, count = pipeline.ReviewReplay(self.output).verification(2)
        self.assertEqual((place["onset_ms"], count["onset_ms"]), (6000, 7300))
        self.assertEqual(place["calls"], [dict(location="mid_doors", count=2)])
        self.assertEqual(place["before_calls"], [dict(location="mid_doors", count=None)])
        self.assertEqual(count["calls"], [])
        self.assertEqual(place["count_link"]["peer_id"], count["id"])
        self.assertEqual(count["count_link"]["gap_ms"], 380)
        self.assertEqual(place["verification"][0]["reason"], "sync_unverified")

    def test_demo_calibration_applies_offset_once_before_cutting(self):
        self.tone("p01")
        def tracks(*args):
            return nullcontext({"p01": self.tracks / "p01.wav"})
        def export(folder, anchors=None):
            with patch.object(pipeline, "demo_tracks", tracks), \
                    patch("src.multiasr.models.LocalModels", return_value=Models(["A大两名"])):
                return pipeline.build(self.source, folder, "alpha", 2, extractor=self.source,
                                      match_id="new01", anchors=anchors)
        self.assertFalse(export(self.output)["sync"]["verified"])
        template = self.output / "sync-template.json"
        payload = pipeline.read_json(template)
        with self.assertRaisesRegex(ValueError, "integer"):
            export(self.base / "blank", template)
        measured = self.base / "measured.json"
        for p, t in zip(payload["anchors"], [1000, 4500, 8000, 6100]):
            p.update(audio_ms=t, replay_ms=t+250, notes="private")
        pipeline._write(measured, payload)
        synced = self.base / "synced"
        report = export(synced, measured)
        self.assertTrue(report["sync"]["verified"])
        self.assertNotIn("private", str(report))
        row, = Replay(synced).verification(2)
        self.assertEqual(row["onset_ms"], 6250)
        self.assertNotEqual(row["verification"][0]["reason"], "sync_unverified")
        payload["anchors"][-1]["replay_ms"] += 1000
        pipeline._write(measured, payload)
        with self.assertRaisesRegex(ValueError, "residuals"):
            export(self.base / "bad", measured)
        payload["demo_sha256"] = "0"*64
        pipeline._write(measured, payload)
        with self.assertRaisesRegex(ValueError, "different"):
            export(self.base / "wrong", measured)
        self.assertFalse((self.base / "bad").exists())
        self.assertFalse((self.base / "wrong").exists())

    def test_misaligned_results_are_not_published(self):
        self.tone("p01")
        with patch.object(pipeline, "_infer", return_value=([{"match": "wrong"}], {}, {})):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.build()
        self.assertFalse(self.output.exists())

    def test_unsupported_round_fails_before_inference(self):
        with self.assertRaises(ValueError):
            pipeline.build(self.source, self.output, "alpha", 5, tracks=self.tracks)
        self.assertFalse(self.output.exists())

    def test_split_long_clip_without_inventing_onset(self):
        (self.base / "audio").mkdir()
        path = self.base / "audio/voice.wav"
        sf.write(path, np.ones(16000*31) * 0.1, 16000)
        row = dict(id="voice", audio="audio/voice.wav", start_ms=2000, onset_ms=2200, end_ms=33000)
        (first, x), (second, y) = list(pipeline._segments([row], self.base))
        self.assertEqual(len(x) + len(y), 16000*31)
        self.assertEqual(first["end_ms"], second["start_ms"])
        self.assertIsNone(second["onset_ms"])
        self.assertEqual(first["onset_ms"], 2200)

    def test_missing_model_output_is_rejected(self):
        row = dict(match="m", id="a", duration_ms=800, sha256="0"*64)
        with patch.object(Models, "decode", return_value={}):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                recognize([row], [np.zeros(12800)], Models([]))

    def test_distinct_clips_keep_their_own_count_and_question(self):
        clips = [dict(match="new", id=str(i), duration_ms=1200, sha256=str(i)*64) for i in range(2)]
        rows, _ = recognize(clips, [np.zeros(19200)]*2, Models(["中门有人", "A大有人吗？"]))
        self.assertEqual(rows[0]["calls"], [dict(location="mid_doors", count=None)])
        self.assertEqual(rows[1]["calls"], [])
        self.assertEqual(rows[1]["raw_text"], "A大有人吗？")

    def test_requirements_examples_after_live_refinement(self):
        texts = ["A大两名，中门还有一个", "中门有人", "B1 有人", "我去中门", "A大有人吗"]
        clips = [dict(match="example", id=str(i), duration_ms=1600, sha256=str(i)*64)
                 for i in range(len(texts))]
        rows, requests = recognize(clips, [np.zeros(25600)]*len(texts), Models(texts))
        self.assertEqual([r["calls"] for r in rows], [
            [dict(location="long_a", count=2), dict(location="mid_doors", count=1)],
            [dict(location="mid_doors", count=None)], [dict(location="b1", count=None)], [], [],
        ])
        self.assertEqual((requests["short-check"], requests["site-check"]), (0, 0))

    def test_quantity_and_floor_provenance(self):
        from experiments.test_asr4_fast_select import model

        class Probes(Models):
            def quantities(self, waves, indices):
                return [dict(q17=model(1, "B1个。"), q06=model(1, "B1个。")) for _ in indices]

            def panels(self, waves, jobs):
                return {k: [model(1, "B1壓了B1壓了" if task[0] == "phrase" else "B1，B")
                            for _, task in jobs] for k in ("medium", "small", "base")}

            def cpu(self, need_tiny, need_ctc):
                values = model(1, "BB")
                return (lambda x, n: values["scores"]["hanzi"], None,
                        lambda wave: (None, ["BB", "BB"])), {"2": values["prior"]["hanzi"]}

        clips = [dict(match="new", id=str(i), duration_ms=900, sha256=str(i)*64) for i in range(3)]
        rows, _ = recognize(clips, [np.zeros(14400)]*3, Probes(["big", "B压了，B压了", "BB"]))
        self.assertEqual([r["selected"] for r in rows], ["q17-free", "medium", "tiny-contrast"])
        self.assertEqual([r["raw_text"] for r in rows], ["B1个。", "B1壓了B1壓了", ""])
        self.assertEqual(rows[2]["raw_status"], "unavailable")
        self.assertTrue(all(r["calls"] == [dict(location="b1", count=None)] for r in rows))
