"""Synthetic, CPU-only measurements for the routed Whisper benchmark."""
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments import asr4_route_whisper as target


class WhisperRouteTests(unittest.TestCase):
    def setUp(self):
        self.waves = [np.full(16000, i, np.float32) for i in range(10)]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = {"turbo": folder / "large-v3-turbo.pt", "small": folder / "small.pt"}
        for path in paths.values():
            path.write_bytes(path.stem.encode())
        self.enterContext(patch.dict(target.CHECKPOINTS, paths))
        digests = {path.stem: target.sha256(path) for path in paths.values()}
        self.plan = self.enterContext(patch.object(target, "_frozen", return_value={
            "checkpoints": digests, "prompt": "fixed E"}))
        self.torch = Mock(__version__="fake")
        self.torch.inference_mode.side_effect = nullcontext
        self.torch.stack.side_effect = lambda x: SimpleNamespace(half=lambda: np.array(x))
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.get_device_name.return_value = "test"
        self.torch.cuda.max_memory_allocated.return_value = 2 * 1024**2
        releases = {k: f"local/{v}/{k}.pt" for k, v in digests.items()}
        self.whisper = Mock(__version__="fake", _MODELS=releases)
        self.whisper.pad_or_trim.side_effect = lambda wave: wave
        self.whisper.log_mel_spectrogram.side_effect = lambda wave, **kw: int(wave[0])
        self.whisper.DecodingOptions.side_effect = SimpleNamespace
        self.model = self.whisper.load_model.return_value
        self.enterContext(patch.dict("sys.modules", torch=self.torch, whisper=self.whisper))
        self.enterContext(patch("builtins.print"))
        self.time = 0
        self.enterContext(patch.object(target, "perf_counter", side_effect=lambda: self.time))
        self.results = {}

        def load(*args, **kwargs):
            self.time += 10
            return self.model

        def transcribe(wave, **options):
            self.time += 2
            self.assertFalse(options["condition_on_previous_text"])
            self.assertEqual((options["language"], options["temperature"], options["fp16"]), ("zh", 0, True))
            value = int(wave[0])
            return {"text": "甲" * 25 if value == 1 and options["initial_prompt"] else f" {value} "}

        def encode(features):
            self.time += 5
            return features

        def decode(model, features, options):
            self.assertEqual((options.sample_len, options.without_timestamps, options.temperature), (48, True, 0))
            self.time += 1
            return [SimpleNamespace(text="乙" * 25 if i == 1 and options.prompt == target.PROMPTS["floor"]
                                    else f" {i} ") for i in features]

        self.whisper.load_model.side_effect = load
        self.model.transcribe.side_effect = transcribe
        self.model.encoder.side_effect = encode
        self.whisper.decode.side_effect = decode

    def emit(self, arm, group, outputs, info):
        self.time += 100  # Publishing must be outside the timer.
        self.assertNotIn((arm, group), self.results)
        self.results[arm, group] = (outputs, info)

    def test_native_e_interleaving_and_shared_prompt_encoder(self):
        requested = {
            "full": {"turbo": [0, 1, 2], "turbo-map": list(range(10)), "turbo-floor": list(range(10))},
            "routed": {"turbo": [1], "turbo-map": [7, 1, 3], "turbo-floor": [3, 1]},
        }
        target.measure("turbo", self.waves, requested, self.emit)
        self.assertEqual(list(self.results), [("routed", "turbo"), ("full", "turbo"),
                                               ("full", "turbo-pair"), ("routed", "turbo-pair")])
        self.assertEqual(self.whisper.load_model.call_count, 1)
        for (arm, _), (outputs, info) in self.results.items():
            self.assertEqual(info["load_s"], 10)
            self.assertEqual(info["retries"], 1)
            for source, texts in outputs.items():
                self.assertEqual(texts, [str(i) for i in requested[arm][source]])
        # Time includes prompted retries but excludes loading and warmup, including warmup retries.
        self.assertEqual(self.results["routed", "turbo"][1]["elapsed_s"], 4)
        self.assertEqual(self.results["full", "turbo"][1]["elapsed_s"], 8)
        full = self.results["full", "turbo-pair"][1]
        self.assertEqual((full["calls"], full["encoded_clips"], full["elapsed_s"]), (20, 10, 15))
        subset = self.results["routed", "turbo-pair"][1]
        self.assertEqual((subset["calls"], subset["encoded_clips"], subset["elapsed_s"]), (5, 3, 8))
        self.assertEqual(subset["retries_by_source"], {"turbo-map": 0, "turbo-floor": 1})
        self.assertEqual(subset["decoder_s"], {"turbo-map": 1, "turbo-floor": 2})
        self.assertEqual(self.model.encoder.call_count, 5)  # Two warmups and three measured batches.

    def test_small_common_and_empty_routed_branch(self):
        target.measure("small", self.waves, {
            "common": {"small-E": [1, 3]}, "full": {"small-floor": [3, 2]}, "routed": {"small-floor": []}
        }, self.emit)
        self.assertEqual(list(self.results), [("common", "small-E"), ("routed", "small-floor"),
                                               ("full", "small-floor")])
        self.assertEqual(self.results["common", "small-E"][1]["elapsed_s"], 6)
        self.assertEqual(self.results["routed", "small-floor"][1]["elapsed_s"], 0)
        self.assertEqual(self.results["routed", "small-floor"][0]["small-floor"], [])
        self.assertEqual(self.results["full", "small-floor"][0]["small-floor"], ["3", "2"])
        self.assertEqual(self.model.encoder.call_count, 2)
        self.assertEqual(self.whisper.load_model.call_count, 1)

    def test_prompts_with_partially_overlapping_requests(self):
        target.measure("turbo", self.waves, {"routed": {"turbo-map": [3, 7], "turbo-floor": [7, 2]}}, self.emit)
        results, info = self.results["routed", "turbo-pair"]
        self.assertEqual(results, {"turbo-map": ["3", "7"], "turbo-floor": ["7", "2"]})
        self.assertEqual((info["calls"], info["encoded_clips"]), (4, 3))
        self.assertEqual(info["elapsed_s"], 7)

    def test_reject_bad_or_duplicate_indices_before_loading(self):
        for indices in ([-1], [0, 10], [0, 0], [True], ["1"]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                target.measure("turbo", self.waves, {"full": {"turbo": indices}}, self.emit)
        self.plan.assert_not_called()
        self.whisper.load_model.assert_not_called()

    def test_checkpoint_drift_prevents_loading(self):
        target.CHECKPOINTS["small"].write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            target.measure("small", self.waves, {"common": {"small-E": [0]}}, self.emit)
        self.whisper.load_model.assert_not_called()
        self.assertFalse(self.results)


if __name__ == "__main__":
    unittest.main()
