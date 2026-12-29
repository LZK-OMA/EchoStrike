"""Synthetic Whisper tests with fake features, checkpoints and model runtimes."""
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments import asr4_short_decode as short, asr4_short_whisper as trial
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


class BatchTests(unittest.TestCase):
    def test_retry_only_echoes_and_overlong_clips_using_original_duration(self):
        features = np.arange(5)
        first = ["中门", "甲" * 25, "甲" * 25, "A大 A小 B1 B2 B门", "乙" * 24]
        decode = Mock(side_effect=[first.copy(), ["B2", "B1"]])
        texts, retries = trial._decode_batch(features, decode, "hint", [500, 750, 3000, 600, 500])
        self.assertEqual(texts, ["中门", "B2", first[2], "B1", first[4]])
        self.assertEqual((retries, decode.call_count), (2, 2))
        self.assertEqual([c.args[1] for c in decode.call_args_list], ["hint", ""])
        np.testing.assert_array_equal(decode.call_args.args[0], [1, 3])

    def test_first_pass_and_retry_must_match_batch_cardinality(self):
        for answers in ([[]], [["B1", "B2"]], [["甲" * 25], []], [["甲" * 25], ["B1", "B2"]]):
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                trial._decode_batch(np.arange(1), Mock(side_effect=answers), "hint", [900])


class WhisperTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for module in (trial, short):
            self.enterContext(patch.object(module, "ROOT", self.root))
        self.name = "dev-short-fake"
        self.folder = short.cache_dir(self.name)
        self.weights = self.root / "small.pt"
        self.weights.write_bytes(b"fixture")
        self.enterContext(patch.dict(trial.CHECKPOINTS, small=self.weights))
        self.plan = self.enterContext(patch.object(
            trial, "_frozen", return_value={"checkpoints": {"small": sha256(self.weights)}}))
        self.loader = self.enterContext(patch.object(trial.cn, "load_dev"))
        self.torch, self.whisper = Mock(__version__="fake"), Mock(__version__="fake")
        self.enterContext(patch.dict("sys.modules", torch=self.torch, whisper=self.whisper))
        self.enterContext(patch("builtins.print"))

    def test_invalid_directory_batch_and_existing_second_cache_prevent_loading(self):
        for name, batch in (("test-v1", 2), ("dev-short-x/../y", 2), (self.name, 0), (self.name, 17)):
            with self.subTest(name=name, batch=batch), self.assertRaises(ValueError):
                trial.run(name, "small", batch)
        self.folder.mkdir(parents=True)
        existing = self.folder / "small-floor.json"
        existing.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            trial.run(self.name, "small", 2)
        self.assertEqual(list(self.folder.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"keep")
        self.plan.assert_not_called()
        self.loader.assert_not_called()
        self.whisper.load_model.assert_not_called()

    def test_checkpoint_mismatch_precedes_data_and_model_loading(self):
        self.weights.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            trial.run(self.name, "small", 2)
        self.loader.assert_not_called()
        self.whisper.load_model.assert_not_called()

    def test_prompts_share_features_and_publish_separate_ordered_caches(self):
        rows = [dict(id=str(i), match="fixture", start_ms=50, end_ms=50 + ms, sha256=f"{i:064x}")
                for i, ms in enumerate((700, 999, 1000))]
        waves = [np.full((r["end_ms"] - 50) * 16, i, dtype=np.float32) for i, r in enumerate(rows)]
        self.loader.return_value = rows, waves
        self.torch.inference_mode.side_effect = nullcontext
        self.torch.cuda.get_device_name.return_value = "mock"
        self.torch.cuda.max_memory_allocated.return_value = 1024**2
        self.torch.stack.side_effect = lambda x: SimpleNamespace(half=lambda: np.array(x))
        self.whisper.pad_or_trim.side_effect = lambda wave: wave
        self.whisper.log_mel_spectrogram.side_effect = lambda wave, **kw: int(wave[0])
        model = self.whisper.load_model.return_value
        model.encoder.side_effect = lambda x: x
        self.whisper.DecodingOptions.side_effect = SimpleNamespace

        def decode(_, features, options):
            self.assertEqual((options.language, options.temperature, options.sample_len), ("zh", 0, 48))
            return [SimpleNamespace(text="甲" * 25 if i == 1 and options.prompt == trial.PROMPTS["floor"]
                                    else f" {i} ") for i in features]

        self.whisper.decode.side_effect = decode
        trial.run(self.name, "small", 2)
        self.plan.assert_called_once_with(self.root / "runs/dev-v4")
        self.loader.assert_called_once_with(self.root / "dataset")
        self.assertEqual(model.encoder.call_count, 3)  # Warm-up plus two batches.
        self.assertEqual(self.whisper.log_mel_spectrogram.call_count, 4)
        self.assertEqual([c.args[2].prompt for c in self.whisper.decode.call_args_list],
                         [trial.PROMPTS[k] if k else None for k in ("map", "map", "floor", "", "map", "floor")])
        for key, retries in (("map", 0), ("floor", 1)):
            saved = read_json(self.folder / f"small-{key}.json")
            info = saved["summary"]
            self.assertEqual((info["split"], info["context"], info["retries"]), ("dev", trial.PROMPTS[key], retries))
            self.assertAlmostEqual(info["original_audio_s"], 2.699)
            self.assertEqual(saved["clips"], [dict(match=r["match"], id=r["id"], sha256=r["sha256"],
                                                    duration_ms=r["end_ms"] - 50, raw_text=r["id"]) for r in rows])


if __name__ == "__main__":
    unittest.main()
