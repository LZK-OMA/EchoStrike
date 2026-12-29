"""本地领域参数与批处理的边界测试。使用随机张量和临时文件。"""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
import soundfile as sf

from experiments.fit_callouts import dataset
from experiments.prepare_asr4 import sha256
from src.multiasr.domain_profile import (
    Evidence, check_profile, finish_domain, finish_profile, speech_views, variation,
)
from src.multiasr.domain_score import Reading


class ProfileTests(TestCase):
    def test_integrity_and_expected_filenames(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            counts = dict(q06=2, q17=4, sense=2, encoder=2)
            for key, n in counts.items():
                for i in range(n):
                    (folder / f"{key}.{i}.safetensors").write_bytes(f"{i}{key}".encode())
            files, digest = finish_profile(folder, counts)
            index = folder / "profile.json"
            self.assertEqual(sha256(index), digest)
            self.assertEqual(len(files["q17"]), 4)
            self.assertNotIn(str(folder), index.read_text(encoding="utf8"))
            with self.assertRaises(FileExistsError):
                finish_profile(folder, counts)
            original = files["sense"][0].read_bytes()
            files["sense"][0].write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_profile(folder)
            files["sense"][0].write_bytes(original)
            meta = json.loads(index.read_text(encoding="utf8"))
            meta["weights"]["../other"] = []
            index.write_text(json.dumps(meta), encoding="utf8")
            with self.assertRaises(ValueError):
                check_profile(folder)
            index.unlink()
            with self.assertRaises(ValueError):
                check_profile(folder)

    def test_training_accepts_only_verified_development_or_synthetic_audio(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "unit.wav"
            sf.write(path, np.linspace(-.35, .4, 8400), 16000)
            index = root / "train.jsonl"
            row = dict(split="dev", audio=path.name, sha256=sha256(path), transcript="B1 一个",
                       calls=[dict(location="b1", count=1)])
            def prepare(*rows):
                index.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
                return dataset(index)

            records, waves = prepare(dict(row, match="dummy", speaker="player"))
            self.assertEqual(records, [dict(split="dev", transcript="B一一个", calls=row["calls"])])
            self.assertEqual(len(waves[0]), 8400)
            for change in (dict(split="test"), dict(split="synthetic"), dict(status="review"),
                           dict(sha256="bad"), dict(audio="../unit.wav"), dict(transcript=""),
                           dict(calls=row["calls"]*2), dict(calls=[dict(location="b1", count=True)])):
                with self.assertRaises(ValueError):
                    prepare(dict(row, **change))
            with self.assertRaises(ValueError):
                prepare(row, row)
            sf.write(path, np.ones((8400, 2)), 16000)
            with self.assertRaises(ValueError):
                prepare(dict(row, sha256=sha256(path)))

    def test_only_selected_waves_go_to_second_pass(self):
        contact = dict(location="sand", count=2)
        base = dict(text="未确定", raw_text="原句", calls=[])
        rows = [dict(base, calls=[contact]), dict(base, id="two", speaker="unknown", round=12)]
        locations = {"mid_doors": .97}
        reads = tuple(Reading(k, "中门一个") for k in ("q06", "q17"))
        obs = Evidence(reads, locations, locations)
        calls = []
        class OnlyAudio:
            def domain_evidence(self, waveforms):
                calls.append(waveforms)
                return [obs]

        requests = {}
        out = finish_domain(rows, [{}, {}], OnlyAudio(), ["first", "second"], requests)
        self.assertEqual(calls, [["second"]])
        self.assertEqual(requests, {"domain-check": 1})
        self.assertEqual(out[0], rows[0])
        self.assertEqual(rows[1]["calls"], [])
        self.assertEqual(out[1]["calls"], [dict(location="mid_doors", count=1)])
        self.assertEqual(out[1]["id"], "two")
        self.assertNotIn("speaker", out[1]["domain"])
        with self.assertRaises(ValueError):
            finish_domain([base]*2, [{}, {}], OnlyAudio(), ["a", "b"], {})

    def test_speeds_keep_original_samples(self):
        wave = np.linspace(-.1, .1, 9600).astype(np.float32)
        before = wave.copy()
        self.assertIs(variation(wave, 0), wave)
        self.assertGreater(len(variation(wave, 1)), len(wave))
        self.assertLess(len(variation(wave, 2)), len(wave))
        self.assertTrue(np.isfinite(variation(wave, 3)).all())
        np.testing.assert_array_equal(wave, before)
        with self.assertRaises(ValueError):
            variation(wave, 4)

    @skipUnless(importlib.util.find_spec("torch"), "可选的领域训练依赖")
    def test_synthetic_reference_is_reused_and_real_audio_is_resampled(self):
        class Voice:
            def hidden_frames(self, samples):
                return str(len(samples)), np.ones((3, 2, 4), dtype=np.float32)
        waves = [np.linspace(-.1, .1, n, dtype=np.float32) for n in (7400, 9600)]
        readings, features = speech_views(Voice(), waves, augment=[0])
        self.assertEqual([len(r) for r in readings], [4, 1])
        self.assertEqual(len(features), 4)
        self.assertTrue(all(v[1] is features[0][1] for v in features))

    @skipUnless(importlib.util.find_spec("torch"), "可选的领域训练依赖")
    def test_short_clip_limit_is_independent_of_neighbour_length(self):
        import torch
        from types import SimpleNamespace
        from src.multiasr.domain_adapter import SpeechAdapter

        class Reader(SpeechAdapter):
            def __init__(self):
                self.device = "cpu"
                self.left = self.right = []
                self.end, self.audio = 0, 1
                self.model = self.step
                self.thinker = SimpleNamespace(
                    lm_head=lambda x: x,
                    get_input_embeddings=lambda: lambda x: x[:, :, None].float())
                self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "词"*len(ids))

            def _embeddings(self, frames, ids):
                return torch.tensor(ids)[:, :, None].float()

            def step(self, inputs_embeds, past_key_values, **kwargs):
                index = (past_key_values or 0) + 1
                scores = torch.zeros(len(inputs_embeds), 1, 2)
                scores[:, :, int(index < 11)] = 8
                return SimpleNamespace(last_hidden_state=scores, past_key_values=index)

        short, long = torch.zeros(6, 2), torch.zeros(14, 2)
        reader = Reader()
        self.assertEqual(list(reader._decode([short], "q06")), [None])
        pair = list(reader._decode([short, long], "q06"))
        self.assertIsNone(pair[0])
        self.assertEqual(pair[1].text, "词"*10)

    @skipUnless(importlib.util.find_spec("torch"), "可选的领域训练依赖")
    def test_adjacent_frames_or_padding_cannot_establish_repetition(self):
        import torch
        from src.multiasr.domain_frames import landmark_peaks

        frames = torch.zeros(2, 20, 2)
        frames[:, 0, 0], frames[:, 1, 0] = .7, .6
        frames[:, 3, 0], frames[:, 18, 0] = .4, .3
        frames[:, 2, 1], frames[:, 19, 1] = .5, .9
        top, second = landmark_peaks(frames, torch.tensor([7, 20]))
        torch.testing.assert_close(top, torch.tensor([[.7, .5], [.7, .9]]))
        torch.testing.assert_close(second, torch.tensor([[.4, 0.], [.3, .5]]))

    @skipUnless(importlib.util.find_spec("torch"), "可选的领域训练依赖")
    def test_same_utterance_alone_and_padded_with_a_longer_one(self):
        import torch
        from src.multiasr.domain_frames import PlaceHead, PLACES

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(33)
            net = PlaceHead(6, len(PLACES)+5, d=12)
            short, long = torch.randn(5, 6), torch.randn(53, 6)
            alone = net.measure([[short]])[0]
            together = net.measure([[long, short]])[1]
            np.testing.assert_allclose(alone, together, atol=2e-6, rtol=2e-5)
