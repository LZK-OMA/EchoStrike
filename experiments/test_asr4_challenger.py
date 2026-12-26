"""Development-only decoding with artificial PCM, a fake GPU and local stubs."""
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from experiments import asr4_challenger as trial
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.prompt import map_prompt
from src.audio.extract import read_json


class DevelopmentAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.data = Path(temp.name)
        (cls.data / "audio").mkdir()
        rounds = [dict(round=i, start_ms=(i - 1) * 30000, end_ms=i * 30000) for i in range(1, 5)]
        (cls.data / "match.json").write_text(json.dumps(dict(
            match="fiction", map="de_dust2", teams=["alpha", "bravo"], rounds=rounds)), encoding="utf8")
        # The pilot waveform and all other manifests are intentionally absent.
        sample = cls.data / "prototype.wav"
        sf.write(sample, np.full(160, 0.25, dtype=np.float32), 16000)
        pcm, digest = sample.read_bytes(), sha256(sample)
        cls.rows = []
        for i in range(436):
            number = 1 if i == 0 else 2 if i < 250 else 4
            uid = f"r{number:02d}-mock-{i}"
            audio = f"audio/{uid}.wav"
            if i:
                (cls.data / audio).write_bytes(pcm)
            start = (number - 1) * 30000 + i * 20
            cls.rows.append(dict(id=uid, match="fiction", source="demo", split="dev", pilot=not i,
                                 round=number, start_ms=start, end_ms=start + 10, audio=audio, sha256=digest))
        manifest = cls.data / "dev.jsonl"
        write_jsonl(manifest, cls.rows)
        cls.digest = sha256(manifest)
        (cls.data / "summary.json").write_text(json.dumps(dict(dev=dict(sha256=cls.digest))), encoding="utf8")

    def test_load_only_development_and_skip_exposed_pilot(self):
        with patch.object(trial, "DEV_SHA", self.digest):
            rows, waves = trial.load_dev(self.data)
        self.assertEqual(rows, self.rows[1:])
        self.assertEqual(len(waves), 435)
        self.assertTrue(all(w.dtype == np.float32 and w.shape == (160,) and np.all(w == 0.25) for w in waves))

    def test_reject_unsealed_manifest_bad_rounds_or_incomplete_split(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            trial.load_dev(self.data)
        valid = self.rows[1:]
        invalid = [valid[1:], self.rows[:-1], [dict(valid[0], round=3), *valid[1:]],
                   [dict(valid[0], split="other"), *valid[1:]]]
        for rows in invalid:
            with patch.object(trial, "DEV_SHA", self.digest), patch.object(
                    trial, "split_rows", return_value=rows) as split_rows, self.assertRaises(ValueError):
                trial.load_dev(self.data)
            split_rows.assert_called_once_with(self.data, "dev")

    def test_reject_changed_audio_wrong_shape_rate_duration_and_nan(self):
        with patch.object(trial, "DEV_SHA", self.digest):
            first = dict(self.rows[1], sha256="0" * 64)
            with patch.object(trial, "split_rows", return_value=[first, *self.rows[2:]]):
                with self.assertRaisesRegex(ValueError, "Changed"):
                    trial.load_dev(self.data)
            for signal in [(np.zeros(160), 8000), (np.zeros((160, 2)), 16000),
                           (np.zeros(200), 16000), (np.full(160, np.nan), 16000)]:
                with patch.object(trial.sf, "read", return_value=signal), self.assertRaisesRegex(ValueError, "Invalid"):
                    trial.load_dev(self.data)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "predictions"
        self.model = trial.QWEN[0]
        self.directory = self.root / self.model
        self.directory.mkdir()
        (self.directory / "mock.safetensors").write_bytes(b"fiction")
        self.enterContext(patch.dict(trial.WEIGHTS, {
            self.model: {"mock.safetensors": sha256(self.directory / "mock.safetensors")},
        }))
        self.rows = [dict(id=f"clip-{i}", match="mock", sha256=f"{i:064x}", start_ms=0, end_ms=10)
                     for i in range(5)]
        self.waves = [np.full(160, i / 8, dtype=np.float32) for i in range(5)]
        self.loader = self.enterContext(patch.object(trial, "load_dev", return_value=(self.rows, self.waves)))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(trial, "version", return_value="fixture"))
        self.enterContext(patch.dict(os.environ))
        self.cuda = Mock()
        self.cuda.is_available.return_value = self.cuda.is_bf16_supported.return_value = True
        self.cuda.get_device_name.return_value = "fake GPU"
        self.cuda.max_memory_allocated.return_value = 7 * 1024**2
        torch = SimpleNamespace(cuda=self.cuda, bfloat16="bf16", __version__="mock", inference_mode=nullcontext)
        self.qwen = Mock()
        self.sense = Mock()
        self.enterContext(patch.dict("sys.modules", torch=torch, qwen_asr=self.qwen, sherpa_onnx=self.sense))

    def decode(self, variants, batch_size=2, model=None):
        trial.run(self.root, model or self.model, self.directory, variants, batch_size, self.output)

    def test_qwen_offline_fixed_hints_order_warmup_and_incomplete_batch(self):
        calls = []

        def predict(*, audio, context, language, return_time_stamps):
            self.assertEqual(language, "Chinese")
            self.assertFalse(return_time_stamps)
            self.assertTrue(all(rate == 16000 for _, rate in audio))
            ids = [int(w[0] * 8) for w, _ in audio]
            calls.append((context, ids))
            return [SimpleNamespace(text=f"  语音{i} " if i else " ") for i in ids]

        constructor = self.qwen.Qwen3ASRModel.from_pretrained
        constructor.return_value.transcribe.side_effect = predict
        self.decode(["plain", "map", "terms"])
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        constructor.assert_called_once()
        self.assertTrue(constructor.call_args.kwargs["local_files_only"])
        self.assertTrue(constructor.call_args.kwargs["use_safetensors"])
        self.assertEqual(constructor.call_args.kwargs["max_inference_batch_size"], 2)
        self.assertEqual(self.cuda.reset_peak_memory_stats.call_count, 3)
        names = [p["name"] for p in read_json(trial.DICTIONARY)["locations"]]
        hints = dict(plain="", map=map_prompt(trial.DICTIONARY), terms=" ".join(names))
        self.assertEqual(calls, [(prompt, ids) for prompt in hints.values()
                                 for ids in ([0], [0, 1], [2, 3], [4])])
        for variant, hint in hints.items():
            result = read_json(self.output / f"{self.model}-{variant}.json")
            info, clips = result["summary"], result["clips"]
            self.assertEqual((info["split"], info["manifest_sha256"]), ("dev", trial.DEV_SHA))
            self.assertEqual((info["context"], info["variant"]), (hint, variant))
            self.assertEqual((info["empty"], info["peak_allocated_mib"], info["batch_size"]), (1, 7, 2))
            self.assertAlmostEqual(info["audio_s"], 0.05)
            self.assertEqual([c["id"] for c in clips], [r["id"] for r in self.rows])
            self.assertEqual([c["raw_text"] for c in clips], ["", "语音1", "语音2", "语音3", "语音4"])
            self.assertEqual([c["duration_ms"] for c in clips], [10] * 5)

    def test_sense_cpu_in_order_without_prompt_or_itn(self):
        for filename in ("model.int8.onnx", "tokens.txt"):
            (self.directory / filename).write_bytes(b"fixture")
        self.enterContext(patch.dict(trial.WEIGHTS, {
            trial.SENSE: {k: sha256(self.directory / k) for k in ("model.int8.onnx", "tokens.txt")},
        }))
        constructor = self.sense.OfflineRecognizer.from_sense_voice
        recognizer = constructor.return_value
        recognizer.create_stream.side_effect = Mock

        def decode_streams(streams):
            for stream in streams:
                rate, wave = stream.accept_waveform.call_args.args
                self.assertEqual(rate, 16000)
                stream.result.text = str(int(wave[0] * 8))

        recognizer.decode_streams.side_effect = decode_streams
        self.decode(["plain"], model=trial.SENSE)
        self.assertFalse(constructor.call_args.kwargs["use_itn"])
        self.assertEqual(constructor.call_args.kwargs["provider"], "cpu")
        result = read_json(self.output / f"{trial.SENSE}-plain.json")
        self.assertEqual([c["raw_text"] for c in result["clips"]], list("01234"))
        self.assertIsNone(result["summary"]["peak_allocated_mib"])
        self.cuda.synchronize.assert_not_called()

    def test_only_excessive_or_copied_hints_retry_without_context(self):
        self.assertFalse(trial.echo("A小狙，A小狙，A小狙", 950))
        self.assertFalse(trial.echo("小道 B洞 匪口 B通 A小", 1000))
        self.assertTrue(trial.echo("A大 A小 B1 B2 B门", 900))
        self.assertTrue(trial.echo("重复" * 20, 900))
        self.assertIn("小道", trial.context("team"))
        self.assertIn("B洞", trial.context("team"))
        fallback = []

        def recognize(batch, hint):
            ids = [int(w[0] * 8) for w in batch]
            if not hint:
                fallback.extend(ids)
                return [str(i) for i in ids]
            return [["A大", "A大 A小 B1 B2 B门", "甲"*26, "小道", "乙"*26][i] for i in ids]

        out, stats = trial.measure(self.waves, recognize, "terms", 2, None, True)
        self.assertEqual(out, ["A大", "1", "2", "小道", "4"])
        self.assertEqual(fallback, [1, 2, 4])
        self.assertEqual(stats["retries"], 3)

    def test_invalid_inputs_fail_before_loading(self):
        for variants, batch, model in [([], 1, None), (["plain"], 0, None), (["plain", "plain"], 1, None),
                                       (["unknown"], 1, None), (["map"], 1, trial.SENSE)]:
            with self.assertRaises(ValueError):
                self.decode(variants, batch, model)
        with patch.object(trial, "DICTIONARY_SHA", "other"), self.assertRaises(ValueError):
            self.decode(["map"])
        self.loader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_mislabeled_checkpoint_is_never_loaded(self):
        (self.directory / "mock.safetensors").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.decode(["plain"])
        self.qwen.Qwen3ASRModel.from_pretrained.assert_not_called()

    def test_existing_later_variant_prevents_all_decoding(self):
        self.output.mkdir()
        existing = self.output / f"{self.model}-map.json"
        existing.write_bytes(b"keep this")
        with self.assertRaises(FileExistsError):
            self.decode(["plain", "map"])
        self.loader.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"keep this")

    def test_missing_or_malformed_text_never_publishes(self):
        for answer in (["one"], ["one", None]):
            with patch.object(trial, "backend", return_value=(Mock(return_value=answer), {}, None)):
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    self.decode(["plain"])
            self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
