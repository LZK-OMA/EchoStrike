"""Synthetic short-callout decoding tests. No recordings, model runtime or GPU."""
import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from experiments import asr4_short_decode as trial
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


class WaveformTests(unittest.TestCase):
    def test_padding_adds_silence_only_and_leaves_input_intact(self):
        wave = np.linspace(-0.75, 0.75, 113, dtype=np.float32)
        before = wave.copy()
        np.testing.assert_array_equal(trial.transform(wave, "original"), before)
        result = trial.transform(wave, "pad")
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result[:2560], 0)
        np.testing.assert_array_equal(result[2560:-3840], before)
        np.testing.assert_array_equal(result[-3840:], 0)
        np.testing.assert_array_equal(wave, before)
        with self.assertRaises(ValueError):
            trial.transform(wave, "merge")

    def test_slow_resampling_changes_duration_and_frequency_without_neighbours(self):
        # Resampling at a fixed playback rate decreases pitch as well as speed.
        wave = np.sin(np.arange(14400) * (2 * np.pi * 500 / 16000)).astype(np.float32)
        original = wave.copy()
        result = trial.transform(wave, "slow")
        self.assertEqual((result.dtype, result.shape), (np.float32, (16000 + 6400,)))
        np.testing.assert_array_equal(result[:2560], 0)
        np.testing.assert_array_equal(result[-3840:], 0)
        self.assertEqual(np.abs(np.fft.rfft(result[2560:-3840])).argmax(), 450)
        np.testing.assert_array_equal(wave, original)
        for mode in ("pad", "slow"):
            np.testing.assert_array_equal(trial.transform(np.zeros_like(wave), mode), 0)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(trial, "ROOT", self.root))
        self.enterContext(patch("builtins.print"))
        self.name = "dev-short-check"
        self.cache = self.root / "runs" / self.name / "cache"
        self.durations = [700, 999, 1000]
        self.rows = [dict(match="synthetic", id=f"clip-{i}", start_ms=i * 2000, end_ms=i * 2000 + ms,
                          sha256=f"{i:064x}", split="dev", batch="ignore", transcript="ignore")
                     for i, ms in enumerate(self.durations)]
        self.waves = [np.full(ms * 16, i / 4, dtype=np.float32) for i, ms in enumerate(self.durations)]
        self.loader = self.enterContext(patch.object(trial.cn, "load_dev", return_value=(self.rows, self.waves)))
        self.recognize = Mock(side_effect=lambda batch, prompt: ["占位"] * len(batch))
        self.backend = self.enterContext(patch.object(
            trial.cn, "backend", return_value=(self.recognize, {"device": "fake"}, None)))

    def test_same_vocabulary_across_batches_original_identity_and_duration(self):
        variants = ["compact", "spoken", "pad", "slow", "terms-pad", "team-pad"]
        trial.run(self.name, "q06", variants, 2)
        self.loader.assert_called_once_with(self.root / "dataset")
        model = trial.MODELS["q06"]
        self.backend.assert_called_once_with(model, self.root / "models" / model, 2)
        self.assertEqual(self.recognize.call_count, 3 * len(variants))
        for index, variant in enumerate(variants):
            vocab, mode = trial.SETTINGS[variant]
            prompt = trial.CONTEXTS[vocab]
            for word in ("B1", "B2"):
                self.assertIn(word, prompt)
            expected = [trial.transform(w, mode) for w in self.waves]
            # Warm-up, the two-clip batch and a final one-clip batch.
            for j, ids in enumerate(([0], [0, 1], [2])):
                batch, hint = self.recognize.call_args_list[index * 3 + j].args
                self.assertEqual(hint, prompt)
                for x, i in zip(batch, ids, strict=True):
                    np.testing.assert_array_equal(x, expected[i])
            cache = read_json(self.cache / f"q06-{variant}.json")
            info = cache["summary"]
            self.assertEqual((info["split"], info["manifest_sha256"]), ("dev", trial.cn.DEV_SHA))
            self.assertEqual((info["model"], info["variant"], info["context"], info["transform"]),
                             (model, variant, prompt, mode))
            self.assertEqual(info["decoder_sha256"], sha256(Path(trial.__file__)))
            self.assertAlmostEqual(info["original_audio_s"], sum(self.durations) / 1000)
            self.assertAlmostEqual(info["audio_s"], sum(map(len, expected)) / 16000)
            self.assertEqual(cache["clips"], [dict(match=r["match"], id=r["id"], sha256=r["sha256"],
                                                    duration_ms=ms, raw_text="占位")
                                               for r, ms in zip(self.rows, self.durations, strict=True)])

    def test_only_glossary_echo_is_retried_without_prompt(self):
        self.recognize.side_effect = [["warmup"], ["B1", "A大 A小 B1 B2 B门"], ["中门"], ["B2"]]
        trial.run(self.name, "q17", ["pad"], 2)
        batch, hint = self.recognize.call_args.args
        self.assertEqual((len(batch), hint), (1, ""))
        np.testing.assert_array_equal(batch[0], trial.transform(self.waves[1], "pad"))
        result = read_json(self.cache / "q17-pad.json")
        self.assertEqual(result["summary"]["retries"], 1)
        self.assertEqual([row["raw_text"] for row in result["clips"]], ["B1", "B2", "中门"])

    def test_invalid_name_batch_or_repeated_settings_stop_before_loading(self):
        for name in ("test-v1", "dev-team-v1", "dev-short-", "dev-short-a/../b", r"dev-short-a\b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                trial.run(name, "q17", ["pad"], 1)
        for variants, batch in (([], 1), (["pad", "pad"], 1), (["compact"], 0), (["slow"], 33)):
            with self.assertRaises(ValueError):
                trial.run(self.name, "q17", variants, batch)
        self.loader.assert_not_called()
        self.backend.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_cli_has_no_split_or_external_input_override(self):
        for option in ("--split", "--dataset", "--root", "--inputs", "--output"):
            argv = ["decoder", "--model", "q06", "--variants", "slow", option, "other"]
            with self.subTest(option=option), patch("sys.argv", argv), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                runpy.run_path(trial.__file__, run_name="__main__")
            self.assertEqual(error.exception.code, 2)
        self.loader.assert_not_called()
        self.backend.assert_not_called()

    def test_existing_later_output_keeps_the_entire_run_untouched(self):
        self.cache.mkdir(parents=True)
        saved = self.cache / "q17-slow.json"
        saved.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            trial.run(self.name, "q17", ["compact", "slow"], 1)
        self.assertEqual(list(self.cache.iterdir()), [saved])
        self.assertEqual(saved.read_bytes(), b"preserve")
        self.loader.assert_not_called()
        self.backend.assert_not_called()

    def test_changed_glossary_or_rejected_development_data_never_load_model(self):
        with patch.object(trial.cn, "DICTIONARY_SHA", "changed"), self.assertRaises(ValueError):
            trial.run(self.name, "q06", ["pad"], 1)
        self.loader.assert_not_called()
        self.loader.side_effect = ValueError("Unexpected development rounds")
        with self.assertRaisesRegex(ValueError, "development rounds"):
            trial.run(self.name, "q06", ["pad"], 1)
        self.backend.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_incomplete_batch_does_not_publish_a_cache(self):
        self.recognize.side_effect = [["warmup"], ["missing second result"]]
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            trial.run(self.name, "q06", ["spoken"], 2)
        self.assertFalse((self.cache / "q06-spoken.json").exists())


if __name__ == "__main__":
    unittest.main()
