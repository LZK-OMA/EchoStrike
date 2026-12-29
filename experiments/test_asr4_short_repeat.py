"""Within-clip repetition checks with synthetic arrays and a stub recognizer."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from experiments import asr4_short_decode as short, asr4_short_repeat as trial
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


class RepeatTests(unittest.TestCase):
    def test_two_independent_copies_with_180_ms_silence(self):
        wave = np.linspace(-0.7, 0.7, 512, dtype=np.float32)
        pair = trial.repeated(wave)
        self.assertEqual((pair.shape, pair.dtype), ((2 * len(wave) + 2880,), wave.dtype))
        np.testing.assert_array_equal(pair[:len(wave)], wave)
        np.testing.assert_array_equal(pair[len(wave):-len(wave)], 0)
        np.testing.assert_array_equal(pair[-len(wave):], wave)
        pair[0] = 0
        np.testing.assert_array_equal(pair[-len(wave):], wave)

    def test_recover_preserves_the_original_multiple_calls_repeats_and_questions(self):
        for pair, unit in (("B1， b１。", "B1，"), ("B2？B2?", "B2？"),
                           ("B1、B2！B1，B2。", "B1、B2！"),
                           ("小道小道。小道小道。", "小道小道。")):
            with self.subTest(pair=pair):
                self.assertEqual(trial.recover(pair, "fallback", 900), (unit, True))

    def test_no_guess_for_unequal_undelimited_empty_or_echoed_units(self):
        for pair in ("", "，。", "B1B1", "B1。", "B1，B2", "B1？B1。", "B1，B1？",
                     "A小两个，A小一个", "A大A小警家B1B2。A大A小警家B1B2。",
                     "甲" * 25 + "，" + "甲" * 25):
            with self.subTest(pair=pair):
                self.assertEqual(trial.recover(pair, "fallback", 900), ("fallback", False))


class RepeatCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for module in (trial, short):
            self.enterContext(patch.object(module, "ROOT", self.root))
        self.name = "dev-short-fixture"
        self.folder = short.cache_dir(self.name)
        self.loader = self.enterContext(patch.object(trial.cn, "load_dev"))
        self.recognize = Mock()
        self.backend = self.enterContext(patch.object(trial.cn, "backend", return_value=(self.recognize, {}, None)))
        self.enterContext(patch("builtins.print"))

    def test_fallback_uses_the_same_original_digits_clip_and_records_provenance(self):
        rows = [dict(match="fixture", id=str(i), sha256=f"{i:064x}", start_ms=100, end_ms=100 + ms)
                for i, ms in enumerate((500, 800, 1000))]
        waves = [np.full((r["end_ms"] - 100) * 16, i / 4, dtype=np.float32) for i, r in enumerate(rows)]
        self.loader.return_value = rows, waves
        self.recognize.side_effect = [
            ["warmup"], ["A大", "B1"], ["B2"],
            ["warmup"], ["B", "中路"], ["A小"],
            ["warmup"], ["B1！B1！", "B2，B1"], ["A大 A小 B1 B2 B门"], ["A小A小"],
        ]
        trial.run(self.name, "q06", 2)
        self.loader.assert_called_once_with(self.root / "dataset")
        calls = self.recognize.call_args_list
        self.assertEqual([c.args[1] for c in calls], [trial.CONTRAST] * 3 + [trial.DIGITS] * 6 + [""])
        for j, indices in enumerate(([0], [0, 1], [2], [2])):
            for observed, i in zip(calls[j + 6].args[0], indices, strict=True):
                np.testing.assert_array_equal(observed, trial.repeated(waves[i]))
        saved = read_json(self.folder / "q06-repeat.json")
        info = saved["summary"]
        self.assertEqual((info["split"], info["recovered"], info["retries"]), ("dev", 1, 1))
        self.assertEqual(info["fallback_sha256"], sha256(self.folder / "q06-digits.json"))
        self.assertAlmostEqual(info["original_audio_s"], 2.3)
        self.assertAlmostEqual(info["audio_s"], 2 * 2.3 + 0.18 * len(rows))
        self.assertEqual([c["pair_text"] for c in saved["clips"]], ["B1！B1！", "B2，B1", "A小A小"])
        self.assertEqual([c["raw_text"] for c in saved["clips"]], ["B1！", "中路", "A小"])
        self.assertEqual([c["repeated"] for c in saved["clips"]], [True, False, False])
        for c, r in zip(saved["clips"], rows, strict=True):
            for k in ("match", "id", "sha256"):
                self.assertEqual(c[k], r[k])
            self.assertEqual(c["duration_ms"], r["end_ms"] - r["start_ms"])

    def test_invalid_settings_and_existing_final_cache_block_all_probes(self):
        for name, batch in (("test-v1", 1), (self.name, 0), (self.name, 33)):
            with self.assertRaises(ValueError):
                trial.run(name, "q06", batch)
        with patch.object(trial.cn, "DICTIONARY_SHA", "changed"), self.assertRaises(ValueError):
            trial.run(self.name, "q06", 1)
        self.folder.mkdir(parents=True)
        existing = self.folder / "q06-repeat.json"
        existing.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            trial.run(self.name, "q06", 2)
        self.loader.assert_not_called()
        self.backend.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
