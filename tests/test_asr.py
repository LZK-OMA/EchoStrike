"""ASR-1 contract tests. No downloads, player data, GPU or real voice required."""
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from examples.asr1.build_sample import HERE, build
from src.asr.__main__ import main
from src.asr.pipeline import export_round
from src.asr.whisper import WhisperBaseline, excessive_prompt_text
from src.audio.extract import demo_tracks, read_json, select_round
from src.audio.segments import segments
from src.nlu.parser import DICTIONARY


class PromptGuardTests(unittest.TestCase):
    def test_guard_limits_and_fallback_word_timing(self):
        self.assertFalse(excessive_prompt_text("好，" * 24, 1000))
        self.assertFalse(excessive_prompt_text("好" * 48, 4000))
        self.assertTrue(excessive_prompt_text("好" * 25, 1000))
        decoder = WhisperBaseline(HERE, "cpu", initial_prompt="地名", guard_prompt=True)
        with patch.object(decoder, "model") as model:
            model.transcribe.side_effect = [
                {"text": "语音" * 60},
                {"text": "中门", "segments": [{"words": [{"word": "中门", "start": .1, "end": .8}]}]},
                {"text": "A小"},
            ]
            clip = np.zeros(16000)
            self.assertEqual(decoder.timed(clip), ("中门", [dict(word="中门", start_ms=100, end_ms=800)]))
            self.assertEqual(decoder(clip), "A小")
            self.assertEqual([c.kwargs["initial_prompt"] for c in model.transcribe.call_args_list],
                             ["地名", None, "地名"])
            self.assertEqual(decoder.retries, 1)


class RoundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result"
        self.match = read_json(HERE / "match.json")

    def rows(self):
        return [json.loads(s) for s in (self.out / "utterances.jsonl").read_text("utf-8").splitlines()]

    def tone(self):
        track = self.root / "test.wav"
        samples = np.zeros(16000 * 6)
        samples[16000 * 2:16000 * 3] = 0.2
        sf.write(track, samples, 16000)
        return track

    def test_fixture_overlap_and_empty_prediction(self):
        report = build(self.out)
        a, b, c = self.rows()
        self.assertLess(b["onset_ms"], a["end_ms"])
        self.assertEqual([a["speaker"], b["speaker"], c["speaker"]], ["p01", "p02", "p01"])
        self.assertEqual(a["onset_ms"], 1400 + 120)
        self.assertEqual((c["raw_text"], c["text"], c["calls"]), ("", "", []))
        self.assertEqual(report["empty_predictions"], 1)
        self.assertEqual([r["status"] for r in report["tracks"]],
                         ["ok", "ok", "no_activity", "missing"])
        for row in self.rows():
            info = sf.info(self.out / row["audio"])
            self.assertEqual((info.samplerate, info.channels), (16000, 1))
            self.assertEqual(info.frames, (row["end_ms"] - row["start_ms"]) * 16)
        self.assertEqual(sf.info(self.out / "tracks/p01.wav").duration, 4.0)

    def test_negative_offset_external_mix(self):
        self.match["sync"]["offset_ms"] = -300
        export_round(self.match, "alpha", 1, {None: self.tone()}, self.out,
                     lambda _: "test", "external")
        row, = self.rows()
        self.assertIsNone(row["speaker"])
        self.assertEqual(row["source"], "external")
        self.assertEqual((row["start_ms"], row["onset_ms"], row["end_ms"]), (1500, 1700, 2920))

    def test_calls_cli_preserves_raw_caption_and_records_dictionary(self):
        track = self.tone()
        track.rename(self.root / "p01.wav")
        weights = self.root / "dummy.pt"
        weights.touch()
        argv = ["asr", "--tracks", str(self.root), "--match", str(HERE / "match.json"),
                "--round", "1", "--team", "alpha", "--model", str(weights),
                "--output", str(self.out), "--calls"]
        text = "A大两名，中门有人"
        with patch("sys.argv", argv), patch("builtins.print"), \
                patch("src.asr.__main__.WhisperBaseline") as decoder:
            decoder.return_value.device = "cpu"
            decoder.return_value.return_value = text
            main()
        row, = self.rows()
        self.assertEqual((row["raw_text"], row["text"]), (text, text))
        self.assertEqual(row["calls"], [{"location": "long_a", "count": 2},
                                        {"location": "mid_doors", "count": None}])
        self.assertEqual(read_json(self.out / "run.json")["nlu"],
                         {"map": "de_dust2", "dictionary_version": read_json(DICTIONARY)["version"],
                          "calls": 2})

    def test_calls_reject_wrong_map_before_creating_output(self):
        self.match["map"] = "another_map"
        with self.assertRaisesRegex(ValueError, "de_dust2"):
            export_round(self.match, "alpha", 1, {}, self.out, None, with_calls=True)
        self.assertFalse(self.out.exists())

    def test_correction_precedes_nlu_and_preserves_original(self):
        report = export_round(self.match, "alpha", 1, {"p01": self.tone()}, self.out,
                              lambda _: "诶大两名", with_calls=True, with_correction=True)
        row, = self.rows()
        self.assertEqual((row["raw_text"], row["text"]), ("诶大两名", "A大两名"))
        self.assertEqual(row["calls"], [{"location": "long_a", "count": 2}])
        self.assertEqual(report["correction"]["changed_clips"], 1)
        log = read_json(self.out / "corrections.jsonl")
        self.assertEqual((log["match"], log["id"]), (row["match"], row["id"]))
        self.assertEqual(log["decisions"][0]["replacement"], "A大")
        self.assertNotIn("decisions", row)

    def test_offset_larger_than_round_start_and_clip_hard_stop(self):
        self.match["sync"]["offset_ms"] = 2500
        export_round(self.match, "alpha", 1, {"p01": self.tone()}, self.out, lambda _: "test")
        row, = self.rows()
        self.assertEqual(row["onset_ms"], 4500)
        self.assertEqual(row["end_ms"], 5000)

    def test_empty_round_does_not_invoke_model(self):
        blank = self.root / "empty.wav"
        sf.write(blank, np.zeros(0), 16000)
        report = export_round(self.match, "alpha", 1, {"p01": blank}, self.out,
                              lambda _: self.fail("Unexpected decode"))
        self.assertEqual(report["clips"], 0)
        self.assertEqual(report["tracks"][0]["status"], "no_coverage")
        self.assertEqual(self.rows(), [])

    def test_tracks_cli_missing_audio_preserves_match_without_loading_weights(self):
        tracks = self.root / "tracks"
        tracks.mkdir()
        weights = self.root / "dummy.pt"
        weights.touch()
        argv = ["asr", "--tracks", str(tracks), "--match", str(HERE / "match.json"),
                "--round", "1", "--team", "alpha", "--model", str(weights),
                "--output", str(self.out)]
        with patch("sys.argv", argv), patch("builtins.print"):
            main()
        self.assertEqual(read_json(self.out / "match.json"), self.match)
        report = read_json(self.out / "run.json")
        self.assertEqual([t["status"] for t in report["tracks"]], ["missing"] * 4)
        self.assertEqual(self.rows(), [])

    def test_switch_sides_keeps_roster(self):
        self.match["rounds"].append({"round": 13, "start_ms": 6000, "end_ms": 10000})
        self.assertEqual(select_round(self.match, "alpha", 1)[0],
                         select_round(self.match, "alpha", 13)[0])
        with self.assertRaises(ValueError):
            select_round(self.match, "CT", 1)

    def test_no_cross_team_aliases(self):
        self.match["teams"]["bravo"].append("p01")
        with self.assertRaises(ValueError):
            select_round(self.match, "alpha", 1)

    def test_short_noise_and_rate_conversion(self):
        samples = np.zeros(48000, dtype="float32")
        samples[:4800] = 0.2
        self.assertEqual(list(segments(samples, 48000)), [])
        samples[-9600:] = 0.3
        (start, onset, end, data), = segments(samples, 48000)
        self.assertEqual((start, onset, end, len(data)), (600, 800, 1000, 6400))

    def test_long_48khz_round(self):
        # On Windows with NumPy 1.x, milliseconds * 48000 overflows int32 at 44.74 s.
        samples = np.zeros(122047 * 48, dtype="float32")
        samples[100000 * 48:101000 * 48] = 0.2
        (start, onset, end, data), = segments(samples, 48000)
        self.assertEqual((start, onset, end), (99800, 100000, 101220))
        self.assertEqual(len(data), (end - start) * 16)

    def test_calibration_preserves_source_ids_and_clips(self):
        track = self.root / "tones.wav"
        # Exactly 500 ms of silence. Shifting the frame grid can merge these tones.
        samples = np.zeros(6 * 44100, dtype="float32")
        samples[88200:114660] = 0.2  # 2000–2600 ms
        samples[136710:163170] = 0.3  # 3100–3700 ms
        sf.write(track, samples, 44100)
        for offset in (0, 7, -13, 20):
            with self.subTest(offset=offset):
                self.match["sync"]["offset_ms"] = offset
                self.out = self.root / f"result-{offset}"
                export_round(self.match, "alpha", 1, {"p01": track}, self.out, lambda _: "test")
                rows = self.rows()
                self.assertEqual([r["id"] for r in rows],
                                 ["r01-p01-000002000", "r01-p01-000003100"])
                times = [(r["start_ms"] - offset, r["onset_ms"] - offset, r["end_ms"] - offset)
                         for r in rows]
                self.assertEqual(times, [(1800, 2000, 2820), (2900, 3100, 3920)])
                for row in rows:
                    reference = self.root / "result-0" / row["audio"]
                    self.assertEqual((self.out / row["audio"]).read_bytes(), reference.read_bytes())

    def test_partial_frames_stay_in_round(self):
        self.match["sync"]["offset_ms"] = 7
        track = self.root / "continuous.wav"
        sf.write(track, np.full(6 * 16000, 0.2), 16000)
        export_round(self.match, "alpha", 1, {None: track}, self.out, lambda _: "test", "external")
        row, = self.rows()
        self.assertEqual(row["id"], "r01-team-000000980")
        self.assertEqual((row["start_ms"], row["onset_ms"], row["end_ms"]), (1000, 1000, 5000))
        self.assertEqual(sf.info(self.out / row["audio"]).frames, 4000 * 16)

    def test_do_not_overwrite(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            export_round(self.match, "alpha", 1, {}, self.out, lambda _: "")


class ExtractionTests(unittest.TestCase):
    def test_zip_selected_members_and_private_names(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive = folder / "replay.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("folder/test.dem", b"sample")
            roster = {"p01": "1" * 17, "p02": "2" * 17, "p03": "3" * 17}

            def fake_extractor(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index("-mode") + 1], "split-full")
                self.assertEqual(cmd[cmd.index("-steam-ids") + 1],
                                 roster["p01"] + "," + roster["p02"])
                self.assertEqual(Path(cmd[-1]).read_bytes(), b"sample")
                out = Path(cmd[cmd.index("-output") + 1])
                (out / ("match_user_" + roster["p01"] + ".wav")).touch()
                (out / (roster["p03"] + ".wav")).touch()
                return subprocess.CompletedProcess(cmd, 0)

            with patch("src.audio.extract.subprocess.run", side_effect=fake_extractor):
                with demo_tracks(archive, archive, roster, ["p01", "p02"]) as result:
                    self.assertEqual(set(result), {"p01", "p02"})
                    self.assertTrue(result["p01"].exists())
                    self.assertIsNone(result["p02"])
                self.assertFalse(result["p01"].exists())

    def test_reject_ambiguous_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "replay.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("1.dem", b"first")
                z.writestr("2.dem", b"second")
            with self.assertRaises(ValueError):
                with demo_tracks(archive, archive, {"p01": "1" * 17}, ["p01"]):
                    self.fail("Unexpected extraction")
