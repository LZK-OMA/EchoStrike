"""Synthetic speaker tracks and offline caches. No GPU, DEMO or real labels."""
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from experiments.asr4_windows import _load_windows, _pair, compare, prepare
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.pipeline import cut_round
from src.asr.prompt import map_prompt
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


class WindowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.dataset = self.base / "dataset"
        self.replay = self.base / "replay"
        self.windows = self.base / "windows"
        (self.dataset / "audio").mkdir(parents=True)
        (self.replay / "private").mkdir(parents=True)
        match = dict(match="match", map="de_dust2", teams={"alpha": ["p01"], "bravo": ["p02"]},
                     sync={"offset_ms": 37, "verified": False},
                     rounds=[dict(round=i+1, start_ms=i*5000, end_ms=(i+1)*5000) for i in range(3)])
        for root in (self.replay, self.dataset):
            save(root / "match.json", match)
        save(self.replay / "private/roster.json", {})
        self.track = self.base / "track.wav"
        # A quiet nonzero pause distinguishes genuine audio from inserted silence.
        sound = np.full(160000, 0.001, dtype="float32")
        for t in (5400, 6600, 9200):
            sound[16*t:16*(t+300)] = 0.25
        sf.write(self.track, sound, 16000, subtype="PCM_16")
        self.rows, _ = cut_round(match, "alpha", 2, {"p01": self.track}, self.dataset,
                                 save_tracks=False)
        self.assertEqual(len(self.rows), 3)
        for row in self.rows:
            row.update(split="dev", team="alpha", pilot=False, sha256=sha256(self.dataset / row["audio"]))
        manifest = self.dataset / "dev.jsonl"
        write_jsonl(manifest, self.rows)
        self.demo, self.extractor = self.base / "fake.dem", self.base / "fake.exe"
        self.demo.write_bytes(b"source")
        self.extractor.write_bytes(b"extractor")
        save(self.dataset / "summary.json", dict(dev=dict(sha256=sha256(manifest)),
                                                input_sha256=sha256(self.demo),
                                                extractor_sha256=sha256(self.extractor)))

    def restore(self, missing=False):
        tracks = {"p01": None if missing else self.track}
        with patch("experiments.asr4_windows.demo_tracks", return_value=nullcontext(tracks)):
            return prepare(self.dataset, "dev", self.demo, self.extractor, self.replay, self.windows)

    def test_real_gap_and_tamper_detection(self):
        stats = self.restore()
        self.assertEqual((stats["windows"], stats["merged_clips"]), (2, 2))
        _, _, waves = _load_windows(self.dataset, "dev", self.windows)
        a, b, _ = self.rows
        left, right = a["end_ms"], b["start_ms"]
        self.assertEqual(stats["gap_ms"], right - left)
        samples = sf.read(self.track, dtype="float32")[0]
        merged = waves[a["id"]]
        gap = merged[16*(left-a["start_ms"]):16*(right-a["start_ms"])]
        np.testing.assert_array_equal(gap, samples[(left-37)*16:(right-37)*16])
        self.assertTrue(np.all(gap > 0))
        merged[0] += 0.2
        path = self.windows / a["audio"]
        sf.write(path, merged, 16000, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "Window file changed"):
            _load_windows(self.dataset, "dev", self.windows)
        meta = read_json(self.windows / "inputs.json")
        meta["merged_sha256"][a["id"]] = sha256(path)
        save(self.windows / "inputs.json", meta)
        with self.assertRaisesRegex(ValueError, "Window PCM"):
            _load_windows(self.dataset, "dev", self.windows)

    def test_missing_track_changed_source_and_changed_clip_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "No original track"):
            self.restore(missing=True)
        sf.write(self.track, np.zeros(160000), 16000)
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.restore()
        self.demo.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "DEMO or extractor"):
            self.restore()
        (self.dataset / self.rows[0]["audio"]).write_bytes(b"not original")
        with self.assertRaisesRegex(ValueError, "Frozen clip changed"):
            self.restore()
        self.assertFalse(self.windows.exists())

    def cache(self, review=False):
        self.model = self.base / "small.pt"
        self.model.write_bytes(b"mock")
        self.refs = self.base / "references.jsonl"
        self.cache_path = self.base / "small.json"
        metadata = dict(split="dev", manifest_sha256=sha256(self.dataset / "dev.jsonl"),
                        dictionary_sha256=sha256(DICTIONARY))
        config = dict(**metadata, model="small", sha256=sha256(self.model), precision="fp16",
                      batch_size=1, language="zh", history=False, temperature=0,
                      initial_prompt=None, torch="t", whisper="w", gpu="fake")
        clips, labels = [], []
        for i, (r, text) in enumerate(zip(self.rows, ["中门", "有人", "好"], strict=True)):
            identity = dict(match=r["match"], id=r["id"])
            clips.append(dict(**identity, sha256=r["sha256"], duration_ms=r["end_ms"]-r["start_ms"],
                              raw_text=text if i != 1 else ""))
            labels.append(dict(**identity, transcript=text, split="dev", source="demo", calls=[],
                               status="review" if review and i == 1 else "ok", has_location=i == 0))
        save(self.cache_path, dict(summary=config, clips=clips))
        write_jsonl(self.refs, labels)
        save(self.base / "snapshot.json", dict(**metadata, references_sha256=sha256(self.refs)))

    def test_cache_validation_precedes_inference(self):
        self.cache()
        args = (self.rows, self.dataset, "dev", self.cache_path, self.refs, self.model, DICTIONARY)
        with self.assertRaisesRegex(ValueError, "initial_prompt"):
            _pair(*args, True)
        self.model.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "sha256"):
            _pair(*args, False)
        self.model.write_bytes(b"mock")
        cache = read_json(self.cache_path)
        cache["clips"].reverse()
        save(self.cache_path, cache)
        with self.assertRaisesRegex(ValueError, "Baseline audio or ID"):
            _pair(*args, False)
        cache["clips"].reverse()
        save(self.cache_path, cache)
        self.refs.write_text("[]", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "reference snapshot"):
            _pair(*args, False)

    def test_old_dictionary_reused_only_for_unprompted_cache(self):
        self.cache()
        args = (self.rows, self.dataset, "dev", self.cache_path, self.refs, self.model, DICTIONARY)
        cache = read_json(self.cache_path)
        cache["summary"]["dictionary_sha256"] = "old-version"
        save(self.cache_path, cache)
        _pair(*args, False)
        cache["summary"]["initial_prompt"] = map_prompt(DICTIONARY)
        save(self.cache_path, cache)
        with self.assertRaisesRegex(ValueError, "dictionary_sha256"):
            _pair(*args, True)
        cache["summary"]["initial_prompt"] = None
        save(self.cache_path, cache)
        snapshot = read_json(self.base / "snapshot.json")
        snapshot["dictionary_sha256"] = "old-version"
        save(self.base / "snapshot.json", snapshot)
        with self.assertRaisesRegex(ValueError, "reference snapshot"):
            _pair(*args, False)

    def run_pair(self, words):
        self.restore()
        output = self.base / "results.json"
        cuda = Mock()
        cuda.get_device_name.return_value = "fake"
        deps = dict(torch=SimpleNamespace(__version__="t", cuda=cuda),
                    whisper=SimpleNamespace(__version__="w",
                                            _MODELS={"small": f"mock/{sha256(self.model)}/small.pt"}))
        with patch.dict(sys.modules, deps), patch("experiments.asr4_windows.WhisperBaseline") as model:
            model.return_value.timed.return_value = ("中门有人", words)
            report = compare(self.dataset, "dev", self.windows, self.cache_path,
                             self.refs, self.model, output)
            model.return_value.timed.assert_called_once()
            model.return_value.assert_not_called()
        saved = read_json(output)
        self.assertEqual(report, saved["summary"])
        self.assertEqual(saved["dictionary_sha256"], sha256(DICTIONARY))
        return report, saved["predictions"]["merged"][0]

    def test_unassigned_joint_output_is_scored_even_if_playback_falls_back(self):
        self.cache()
        report, joint = self.run_pair([])
        self.assertEqual((report["unassigned_windows"], report["unassigned_clips"]), (1, 2))
        self.assertIsNone(joint["mapped"])
        self.assertEqual(joint["raw"], "中门有人")
        self.assertEqual(report["merged"]["raw"]["merged_only"]["edits"], 0)
        self.assertEqual(report["independent"]["raw"]["merged_only"]["edits"], 2)
        self.assertEqual(report["merged"]["playback"]["raw"]["edits"], 2)
        self.assertEqual(report["merged"]["raw"]["short"]["n"], 1)

    def test_review_excludes_entire_window_equally_without_using_labels_to_decode(self):
        self.cache(review=True)
        report, joint = self.run_pair([dict(word="中门", start_ms=200, end_ms=400),
                                       dict(word="有人", start_ms=1400, end_ms=1600)])
        self.assertEqual(joint["mapped"], ["中门", "有人"])
        self.assertEqual(report["unassigned_clips"], 0)
        for arm in ("independent", "merged"):
            self.assertEqual(report[arm]["raw"]["all"]["n"], 1)
            self.assertEqual(report[arm]["corrected"]["merged_only"]["n"], 0)
            self.assertEqual(report[arm]["playback"]["raw"]["n"], 2)
