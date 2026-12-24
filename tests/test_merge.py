"""No recorded voices or model weights are used in these tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from examples.asr1.build_sample import HERE
from src.asr.__main__ import main
from src.asr.merge import MergePolicy, align_words, plan_windows, window_audio
from src.asr.whisper import WhisperBaseline
from src.audio.extract import read_json


def clip(uid, start, length=800, **kwargs):
    row = dict(match="m01", round=1, speaker="p01", source="demo", id=uid,
               start_ms=start, onset_ms=start + 100, end_ms=start + length)
    return {**row, **kwargs}


def word(text, start, end):
    return dict(word=text, start_ms=start, end_ms=end)


def groups(rows):
    return [[row["id"] for row in window] for window in plan_windows(rows)]


class PlanningTests(unittest.TestCase):
    def test_interleaving_and_unsorted_input(self):
        rows = [clip("b", 1500), clip("c", 400, speaker="p02"), clip("a", 0)]
        self.assertEqual(groups(rows), [["a", "b"], ["c"]])
        self.assertEqual([r["id"] for r in rows], ["b", "c", "a"])

    def test_never_cross_boundaries_or_merge_unknown_speakers(self):
        for change in (dict(match="m02"), dict(round=2), dict(speaker="p02"),
                       dict(source="playback"), dict(speaker=None)):
            with self.subTest(change=change):
                self.assertEqual(groups([clip("a", 0), clip("b", 900, **change)]), [["a"], ["b"]])
        self.assertEqual(groups([clip("a", 0, speaker=None), clip("b", 900, speaker=None)]),
                         [["a"], ["b"]])

    def test_short_gap_and_total_duration_limits(self):
        self.assertEqual(groups([clip("a", 0, 1499), clip("b", 2999)]), [["a", "b"]])
        self.assertEqual(groups([clip("a", 0, 1499), clip("b", 3000)]), [["a"], ["b"]])
        self.assertEqual(groups([clip("a", 0), clip("b", 900, 1500), clip("c", 2500)]),
                         [["a"], ["b"], ["c"]])
        self.assertEqual(groups([clip("a", 0), clip("b", 799)]), [["a"], ["b"]])
        rows = [clip(str(i), i * 2200, 1400) for i in range(5)]
        self.assertEqual(groups(rows), [["0", "1", "2", "3"], ["4"]])
        rows[3]["end_ms"] += 1
        self.assertEqual(groups(rows), [["0", "1", "2"], ["3", "4"]])
        self.assertEqual(groups([]), [])

    def test_invalid_input(self):
        for rows in ([clip("a", 0), clip("a", 1000)], [clip("a", -1)], [clip("a", 0, 0)]):
            with self.assertRaises(ValueError):
                plan_windows(rows)
        with self.assertRaises(ValueError):
            MergePolicy(gap_ms=-1)


class WaveformTests(unittest.TestCase):
    def setUp(self):
        self.window = [clip("a", 1200), clip("b", 2500)]

    def test_true_gap_with_nonzero_origin_no_repeated_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "track.wav"
            clips = [np.full(12800, v, dtype="float32") for v in (0.3, 0.6)]
            for rate in (16000, 44100, 48000):
                track = np.zeros(rate * 3, dtype="float32")
                track[rate:rate * 3 // 2] = 0.001
                sf.write(path, track, rate, subtype="FLOAT")
                audio = window_audio(self.window, clips, path, 1000)
                self.assertEqual(len(audio), 2100 * 16)
                np.testing.assert_array_equal(audio[:12800], clips[0])
                np.testing.assert_array_equal(audio[20800:], clips[1])
                self.assertAlmostEqual(float(audio[16800]), 0.001, places=5)
            with self.assertRaises(ValueError):
                window_audio(self.window, clips, path, 2400)
            with self.assertRaises(ValueError):
                window_audio(self.window, [clips[0], clips[1][10:]], path, 1000)
            with self.assertRaises(ValueError):
                window_audio([self.window[0], clip("b", 2500, speaker="p02")], clips, path, 1000)

    def test_alignment_needs_every_word_and_every_clip(self):
        first, last = word("中门", 100, 600), word("有人", 1400, 1800)
        self.assertEqual(align_words(self.window, "中门有人", [first, last]), ["中门", "有人"])
        for words in ([], [first], [last, first], [first, word("有人", 900, 1000)],
                      [first, word("有人", 700, 1400)], [first, word("有人", 1300, 1300)],
                      [first, word("有人", 1200, 2300)], [first, word("两人", 1450, 1750)],
                      [word("中门", 1400, 1500), word("有人", 1500, 1800)]):
            with self.subTest(words=words):
                self.assertIsNone(align_words(self.window, "中门有人", words))

    def test_whisper_timing_is_opt_in(self):
        decoder = WhisperBaseline(Path(__file__), "cpu", initial_prompt="map")
        decoder.model = Mock()
        decoder.model.transcribe.return_value = {
            "text": " 你好 ", "segments": [{"words": [{"word": "你好", "start": 0.12, "end": 0.64}]}]
        }
        self.assertEqual(decoder([]), "你好")
        baseline = decoder.model.transcribe.call_args.kwargs
        self.assertNotIn("word_timestamps", baseline)
        self.assertEqual(decoder.timed([]), ("你好", [word("你好", 120, 640)]))
        self.assertEqual(decoder.model.transcribe.call_args.kwargs, {**baseline, "word_timestamps": True})


class PipelineTests(unittest.TestCase):
    def test_merged_export_matches_original_ids_audio_and_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            track = np.zeros(5 * 16000, dtype="float32")
            track[1400 * 16:2000 * 16] = 0.1
            track[3000 * 16:3400 * 16] = 0.2
            sf.write(root / "p01.wav", track, 16000)
            baseline = None
            for mode in ("off", "aligned", "review"):
                out = root / mode
                argv = ["asr", "--tracks", tmp, "--match", str(HERE / "match.json"),
                        "--round", "1", "--team", "alpha", "--model", str(HERE / "match.json"),
                        "--output", str(out), "--calls", "--correct"]
                if mode != "off":
                    argv.append("--merge-short")
                with patch("sys.argv", argv), patch("builtins.print"), \
                        patch("src.asr.__main__.WhisperBaseline") as model:
                    decoder = model.return_value
                    decoder.device = "cpu"
                    decoder.side_effect = ["中门有人", "聊天"]
                    words = [word("诶大两个", 100, 700), word("B1有人", 1750, 2150)]
                    decoder.timed.return_value = ("诶大两个B1有人", words if mode == "aligned" else [])
                    main()
                rows = [json.loads(s) for s in (out / "utterances.jsonl").read_text("utf-8").splitlines()]
                report = read_json(out / "run.json")
                if mode == "off":
                    baseline = rows
                    decoder.timed.assert_not_called()
                    self.assertNotIn("merge", report)
                    continue
                decoder.timed.assert_called_once()
                record = read_json(out / "merge_windows.jsonl")
                self.assertEqual(record["status"], mode)
                self.assertEqual(record["ids"], [r["id"] for r in baseline])
                self.assertEqual(record["gaps_ms"], [580])
                for before, after in zip(baseline, rows, strict=True):
                    for k in ("speaker", "audio", "id", "start_ms", "onset_ms", "end_ms"):
                        self.assertEqual(before[k], after[k])
                    self.assertEqual((root / "off" / before["audio"]).read_bytes(),
                                     (out / after["audio"]).read_bytes())
                if mode == "aligned":
                    decoder.assert_not_called()
                    self.assertEqual(rows[0]["raw_text"], "诶大两个")
                    self.assertEqual(rows[0]["text"], "A大两个")
                    self.assertEqual(rows[1]["calls"], [{"location": "b1", "count": None}])
                    self.assertEqual(report["merge"]["fallback_clips"], 0)
                else:
                    self.assertEqual(decoder.call_count, 2)
                    self.assertEqual(rows, baseline)
                    self.assertEqual(record["raw_text"], "诶大两个B1有人")
                    self.assertEqual(report["merge"]["fallback_clips"], 2)
