"""Offline checks for the pilot scoring protocol."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from experiments.compare_models import load_clips, normalize, score
from src.asr.prompt import map_prompt
from src.asr.whisper import WhisperBaseline


class PromptTests(unittest.TestCase):
    def test_dust2_prompt_uses_only_canonical_names(self):
        root = Path(__file__).resolve().parents[1] / "data" / "dictionaries"
        path = root / "de_dust2" / "locations.json"
        locations = json.loads(path.read_text(encoding="utf-8"))["locations"]
        terms = json.loads((root / "terms.json").read_text(encoding="utf-8"))["terms"]
        entries = locations + terms
        self.assertEqual(len({item["id"] for item in entries}), len(entries))
        self.assertTrue(all(item["pronunciations"] for item in entries))
        self.assertTrue(all(item["name"] in item["aliases"] for item in locations))
        prompt = map_prompt(path)
        self.assertEqual(prompt, "这是CS2沙二的中文队内语音。常用点位有"
                         + "、".join(item["name"] for item in locations) + "。")
        self.assertFalse(any(item["name"] in prompt for item in terms))

    def test_reject_unusable_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "locations.json"
            for names in ([], [" "], ["A大", " A大"]):
                data = {"map": "de_dust2", "locations": [{"name": n} for n in names]}
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    map_prompt(path)

    def test_only_initial_prompt_changes(self):
        options = []
        for kwargs in ({}, {"initial_prompt": "中门、B1"}):
            decoder = WhisperBaseline(Path(__file__), "cpu", **kwargs)
            decoder.model = Mock()
            decoder.model.transcribe.return_value = {"text": " test "}
            self.assertEqual(decoder([]), "test")
            options.append(decoder.model.transcribe.call_args.kwargs.copy())
        self.assertIsNone(options[0].pop("initial_prompt"))
        self.assertEqual(options[1].pop("initial_prompt"), "中门、B1")
        self.assertFalse(options[0]["condition_on_previous_text"])
        self.assertEqual(*options)


class PilotTests(unittest.TestCase):
    def test_normalization_keeps_numeric_spelling_and_repetition(self):
        self.assertEqual(normalize("Ａ大，兩個！ A大 2個"), "a大两个a大2个")
        self.assertNotEqual(normalize("B1"), normalize("B一"))

    def test_weighted_cer_includes_empty_predictions_but_not_review(self):
        rows = [
            {"reference": "测试", "edits": 2, "review": False},
            {"reference": "一二三四", "edits": 0, "review": False},
            {"reference": "存疑", "edits": None, "review": True},
        ]
        result = score(rows)
        self.assertEqual((result["n"], result["exact"], result["chars"]), (2, 1, 6))
        self.assertAlmostEqual(result["cer"], 2 / 6)
        self.assertIsNone(score(rows[2:])["cer"])

    def test_join_by_speaker_and_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index, annotations = root / "clips.json", root / "review.jsonl"
            clips, refs = [], []
            for i in (1, 2):
                speaker = f"p{i}"
                sf.write(root / f"{speaker}.wav", np.zeros(1600), 16000)
                clips.append(dict(player=speaker, side="CT", file=f"{speaker}.wav",
                                  start_ms=0, onset_ms=10, end_ms=100))
                refs.append(json.dumps(dict(id=f"u{i}", speaker=speaker, side="CT",
                                            start_ms=0, end_ms=100, transcript="test")))
            index.write_text(json.dumps(clips))
            annotations.write_text("\n".join(reversed(refs)))
            rows, waves = load_clips(index, annotations)
            self.assertEqual([r["file"] for r in rows], ["p2.wav", "p1.wav"])
            self.assertEqual(len(waves), 2)
            annotations.write_text(refs[0])
            with self.assertRaises(ValueError):
                load_clips(index, annotations)
            annotations.write_text("\n".join([refs[0], refs[0]]))
            with self.assertRaises(ValueError):
                load_clips(index, annotations)
