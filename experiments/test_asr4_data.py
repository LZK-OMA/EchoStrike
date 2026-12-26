"""Synthetic solo exports and mocked ASR-4 decoding. No DEMO, GPU or model."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments.asr4_data import seal
from experiments.asr4_decode import decode
from experiments.blind_pages import RATERS, build, read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.prompt import map_prompt
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.test_blind import BlindTests

        # Build the nine synthetic rounds once. Mutation tests use private copies.
        fixture = BlindTests()
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.fixture()
        cls.data, cls.pages = fixture.data, fixture.pages
        build(cls.data, cls.pages, solo=RATERS[0])
        cls.exports = {}
        for task in read_lines(cls.pages / "tasks.jsonl"):
            batch = task["batch"]
            rows = [dict(batch=batch, task=task["task"], rater=task["rater"], token=token,
                         status="ok", transcript="好", has_location=False, calls=[], note="")
                    for token in task["tokens"]]
            rows[0].update(transcript="中路两个", has_location=True,
                           calls=[dict(location="mid", count=2)])
            rows[1].update(transcript="中门有人", has_location=True,
                           calls=[dict(location="mid_doors", count=None)])
            rows[2].update(transcript="去中路", has_location=True, mentioned_locations=["mid"])
            rows[3].update(status="review", note="存疑", transcript="中路一个", has_location=True,
                           calls=[dict(location="mid", count=1)])
            rows[4].update(status="exclude", note="噪声", transcript="", has_location=None)
            cls.exports[batch] = fixture.root / f"solo-{batch}.jsonl"
            write_jsonl(cls.exports[batch], rows)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dev = [self.exports[b] for b in ("01", "02", "04")]
        self.model = self.root / "small.pt"  # Deliberately absent.
        self.cache = self.root / "cache.json"

    def test_seal_split_order_status_counts_and_hashes(self):
        for split, batches in (("dev", ["01", "02", "04"]), ("test", ["03", "05"])):
            with self.subTest(split=split):
                output = self.root / split
                inputs = [self.exports[b] for b in batches]
                report = seal(self.data, self.pages, split, inputs, output)
                manifest = self.data / f"{split}.jsonl"
                source = [r for r in read_lines(manifest) if not r["pilot"]]
                path = output / "references.jsonl"
                refs = read_lines(path)
                self.assertEqual([r["id"] for r in refs], [r["id"] for r in source])
                self.assertTrue(all(r["split"] == split and r["annotation_mode"] == "solo"
                                    for r in refs))
                self.assertEqual(read_json(output / "snapshot.json"), report)
                self.assertEqual(report["manifest_sha256"], sha256(manifest))
                self.assertEqual(report["dictionary_sha256"], sha256(DICTIONARY))
                self.assertEqual(report["references_sha256"], sha256(path))
                self.assertEqual(list(report["files"]), batches)
                for batch in batches:
                    self.assertEqual(report["files"][batch]["sha256"], sha256(self.exports[batch]))
                n = len(batches)
                self.assertEqual(report["status"], dict(ok=len(source) - 2 * n, review=n, exclude=n))
                self.assertEqual(report["all"]["clips"], len(source))
                self.assertEqual(report["usable"]["clips"], len(source) - 2 * n)
                self.assertEqual((report["calls"], report["with_count"]), (2 * n, n))
                self.assertEqual(report["without_calls"], len(source) - 4 * n)
                self.assertEqual(report["with_location"], 3 * n)
                with self.assertRaises(FileExistsError):
                    seal(self.data, self.pages, split, inputs, output)
                self.assertEqual(sha256(path), report["references_sha256"])

    def test_wrong_batch_count_split_or_token_order_leaves_no_snapshot(self):
        one, two, four = self.dev
        reversed_two = self.root / "wrong-order.jsonl"
        write_jsonl(reversed_two, reversed(read_lines(two)))
        output = self.root / "snapshot"
        for inputs in ([one, two], [one, two, four, one], [two, one, four], [one, two, two],
                       [one, two, self.exports["05"]], [one, reversed_two, four]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                seal(self.data, self.pages, "dev", inputs, output)
            self.assertFalse(output.exists())

    @patch("experiments.asr4_decode.benchmark", autospec=True)
    def test_decode_cache_alignment_prompt_and_empty_prediction(self, benchmark):
        for split, prompt in (("dev", False), ("test", True)):
            with self.subTest(split=split):
                manifest = self.data / f"{split}.jsonl"
                rows = [r for r in read_lines(manifest) if not r["pilot"]]
                texts = [""] + [f"片段{i}" for i in range(1, len(rows))]
                benchmark.reset_mock()
                benchmark.return_value = texts, dict(model="small", empty=1)
                output = self.root / split / "cache.json"
                stats = decode(self.data, split, self.model, output, prompt=prompt, repeats=2)
                benchmark.assert_called_once()
                checkpoint, waves, repeats, hint = benchmark.call_args.args
                self.assertEqual((checkpoint, repeats), (self.model, 2))
                self.assertEqual(hint, map_prompt(DICTIONARY) if prompt else None)
                cache = read_json(output)
                self.assertEqual(cache["summary"], stats)
                self.assertEqual(stats["split"], split)
                self.assertEqual(stats["manifest_sha256"], sha256(manifest))
                self.assertEqual(stats["dictionary_sha256"], sha256(DICTIONARY))
                for wave, row, text, clip in zip(waves, rows, texts, cache["clips"], strict=True):
                    np.testing.assert_array_equal(wave, sf.read(self.data / row["audio"], dtype="float32")[0])
                    self.assertEqual(clip, dict(id=row["id"], match=row["match"], sha256=row["sha256"],
                                                duration_ms=row["end_ms"] - row["start_ms"], raw_text=text))
                digest = sha256(output)
                with self.assertRaises(ValueError):
                    decode(self.data, split, self.model, output)
                self.assertEqual(sha256(output), digest)
                benchmark.assert_called_once()

    @patch("experiments.asr4_decode.benchmark", autospec=True)
    def test_decode_rejects_zero_passes_and_truncated_predictions(self, benchmark):
        with self.assertRaises(ValueError):
            decode(self.data, "dev", self.model, self.cache, repeats=0)
        benchmark.assert_not_called()
        benchmark.return_value = [""], {}
        with self.assertRaises(ValueError):
            decode(self.data, "dev", self.model, self.cache)
        benchmark.assert_called_once()
        self.assertFalse(self.cache.exists())

    @patch("experiments.asr4_decode.benchmark", autospec=True)
    def test_tampered_manifest_or_wave_blocks_sealing_and_inference(self, benchmark):
        data = shutil.copytree(self.data, self.root / "copy")
        manifest = data / "dev.jsonl"
        original = manifest.read_bytes()
        row = next(r for r in read_lines(manifest) if not r["pilot"])
        output = self.root / "snapshot"
        for path in (manifest, data / row["audio"]):
            with self.subTest(path=path.name):
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaises(ValueError):
                    seal(data, self.pages, "dev", self.dev, output)
                with self.assertRaises(ValueError):
                    decode(data, "dev", self.model, self.cache)
                benchmark.assert_not_called()
                self.assertFalse(output.exists())
                self.assertFalse(self.cache.exists())
                manifest.write_bytes(original)

    @patch("experiments.asr4_decode.benchmark", autospec=True)
    def test_updated_hash_cannot_move_a_held_out_round_into_dev(self, benchmark):
        data = self.root / "copy"
        data.mkdir()
        shutil.copyfile(self.data / "match.json", data / "match.json")
        row = read_lines(self.data / "test.jsonl")[0]
        path = data / "dev.jsonl"
        write_jsonl(path, [dict(row, split="dev")])
        (data / "summary.json").write_text(json.dumps({"dev": {"sha256": sha256(path)}}),
                                           encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Invalid split entry"):
            decode(data, "dev", self.model, self.cache)
        benchmark.assert_not_called()
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
