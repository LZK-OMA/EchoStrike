"""Exercise the ASR-4 scorer with invented references and paired offline caches."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.asr4_score import evaluate, validate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.prompt import map_prompt
from src.audio.extract import read_json


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    return path


class ScoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "dataset"
        self.labels = self.root / "labels"
        self.output = self.root / "scores"
        self.dataset.mkdir()
        self.labels.mkdir()
        self.dictionary = save(self.root / "locations.json", dict(
            map="de_dust2", version="fixture",
            locations=[dict(id=uid, name=name, aliases=[name], pronunciations=[])
                       for uid, name in (("mid_doors", "中门"), ("blue_car", "蓝车"), ("b_doors", "B门"))]))
        save(self.dataset / "match.json", dict(
            match="m", map="de_dust2", teams=dict(alpha=["p01"], bravo=["p02"]),
            rounds=[dict(round=i + 1, start_ms=i * 5000, end_ms=(i + 1) * 5000) for i in range(3)]))
        self.manifest = self.dataset / "dev.jsonl"
        self.reference = self.labels / "references.jsonl"
        self.rows, refs = [], []
        labels = [("中门两名", "mid_doors", 2), ("蓝车一个", "blue_car", 1),
                  ("好", None, None), ("", None, None)]
        for i, (text, place, count) in enumerate(labels):
            uid = f"u{i}"
            identity = dict(match="m", id=uid, source="demo", split="dev")
            self.rows.append(dict(**identity, round=2, pilot=False, audio=f"audio/{uid}.wav",
                                  sha256=str(i) * 64, start_ms=5000 + i * 1000, end_ms=6000 + i * 1000))
            refs.append(dict(**identity, status="ok" if text else "review", transcript=text,
                             has_location=bool(place), calls=[dict(location=place, count=count)] if place else []))
        write_jsonl(self.manifest, self.rows)
        write_jsonl(self.reference, refs)
        self.snapshot = dict(split="dev", manifest_sha256=sha256(self.manifest),
                             dictionary_sha256=sha256(self.dictionary), references_sha256=sha256(self.reference))
        save(self.dataset / "summary.json", dict(dev=dict(sha256=sha256(self.manifest))))
        save(self.labels / "snapshot.json", self.snapshot)
        self.base = self.cache("base")
        self.prompt = self.cache("prompt", prompted=True)

    def cache(self, name, prompted=False, **changes):
        # Clip 4 is pending review. Keep its prediction but never count its false alarm.
        raw = (["中门两名", "拦车一个", "B门有人", "B门有人"] if prompted else
               ["钟门两名", "蓝车一个", "", "B门有人"])
        clips = [dict(match=r["match"], id=r["id"], sha256=r["sha256"], duration_ms=1000, raw_text=text)
                 for r, text in zip(self.rows, raw, strict=True)]
        duration = 3 if prompted else 2
        info = dict(model="small", sha256="a" * 64, torch="mock", whisper="mock", gpu="mock",
                    initial_prompt=map_prompt(self.dictionary) if prompted else None,
                    dictionary_sha256=self.snapshot["dictionary_sha256"], split="dev",
                    manifest_sha256=self.snapshot["manifest_sha256"], precision="fp16", batch_size=1,
                    language="zh", history=False, temperature=0, peak_allocated_mib=100, load_s=5,
                    audio_s=4, median_s=duration, passes_s=[duration + 1, duration - 1, duration],
                    empty=raw.count(""), rtf=duration / 4)
        info.update(changes)
        return save(self.root / f"{name}.json", dict(summary=info, clips=clips))

    def run_scores(self, *paths):
        return evaluate(self.dataset, self.labels, paths, self.output, self.dictionary)

    def test_guard_uses_paired_unprompted_clip_then_corrects_once(self):
        source = read_json(self.prompt)
        source["clips"][0]["raw_text"] = "胡" * 25
        save(self.prompt, source)
        results = evaluate(self.dataset, self.labels, [self.prompt, self.base], self.output,
                           self.dictionary, guard_prompt=True)
        e = next(r for r in results if r["group"] == "E")
        self.assertEqual((e["retries"], e["tp"], e["fp"]), (1, 2, 1))
        self.assertIsNone(e["rtf"])
        predicted = read_lines(self.output / "small-E.jsonl")
        self.assertEqual([r["prompt_retry"] for r in predicted], [True, False, False, False])
        self.assertEqual(predicted[0]["raw_text"], "钟门两名")
        self.assertEqual(predicted[0]["text"], "中门两名")
        self.assertEqual(read_lines(self.output / "small-B.jsonl")[0]["text"], "胡" * 25)

    def test_only_attach_measured_guard_time_after_matching_direct_decode(self):
        direct = self.cache("direct", prompted=True, prompt_guard="length-v1", retry_counts=[0, 0, 0])
        cfg = dict(dictionary=self.dictionary, guard_prompt=True, guard_caches=[direct])
        source = read_json(direct)
        source["clips"][1]["raw_text"] = "不同"
        save(direct, source)
        with self.assertRaisesRegex(ValueError, "differ"):
            evaluate(self.dataset, self.labels, [self.base, self.prompt], self.output, **cfg)
        self.assertFalse(self.output.exists())
        self.cache("direct", prompted=True, prompt_guard="length-v1", retry_counts=[0, 0, 0])
        results = evaluate(self.dataset, self.labels, [self.base, self.prompt], self.output, **cfg)
        e = next(r for r in results if r["group"] == "E")
        self.assertEqual(e["cache_sha256"], sha256(direct))
        self.assertAlmostEqual(e["rtf"], (3 + e["post_s"]) / 4)
        self.assertAlmostEqual(e["delta_rtf"], e["rtf"] - results[0]["rtf"])

    def test_paired_raw_text_correction_metrics_and_exports(self):
        # The prompt can arrive first. Each corrected arm must reuse its own raw cache.
        results = self.run_scores(self.prompt, self.base)
        report = read_json(self.output / "summary.json")
        self.assertEqual(report["results"], results)
        self.assertEqual(report["parser_on_transcripts"]["tp"], 2)
        self.assertEqual(report["snapshot"], self.snapshot)
        self.assertEqual(report["checkpoints"], {"small": "a" * 64})
        self.assertEqual(report["correction"]["dictionary_sha256"], sha256(self.dictionary))
        scores = {r["group"]: r for r in results}
        self.assertEqual(set(scores), set("ABCD"))
        expected = {"A": (1, 0, 1, 2), "B": (1, 1, 1, 5),
                    "C": (2, 0, 0, 1), "D": (2, 1, 0, 4)}
        for group, result in scores.items():
            with self.subTest(group=group):
                cache = self.base if group in "AC" else self.prompt
                source = read_json(cache)
                preds = read_lines(self.output / f"small-{group}.jsonl")
                self.assertEqual([p["raw_text"] for p in preds], [p["raw_text"] for p in source["clips"]])
                self.assertEqual(result["cache_sha256"], sha256(cache))
                self.assertEqual((result["n"], result["chars"], result["negatives"]), (3, 9, 1))
                self.assertEqual((result["tp"], result["fp"], result["fn"], result["edits"]),
                                 expected[group])
                self.assertEqual(result["joint_accuracy"], result["tp"] / 2)
                self.assertEqual(result["false_alarm_rate"], result["fp"])
                self.assertEqual(result["empty"], int(group in "AC"))
                self.assertEqual(result["changed"], int(group in "CD"))
                if group in "CD":
                    self.assertEqual([p["text"] for p in preds[:2]], ["中门两名", "蓝车一个"])
                    changed = preds[0 if group == "C" else 1]
                    self.assertEqual(changed["decisions"][0]["reason"], "report_match")
                else:
                    self.assertTrue(all(p["raw_text"] == p["text"] and not p["decisions"] for p in preds))
                self.assertEqual(result["decode_s"], source["summary"]["median_s"])
                self.assertAlmostEqual(result["rtf"], (result["decode_s"] + result["post_s"]) / 4)
                for metric in ("cer", "f1", "joint_accuracy", "false_alarm_rate", "rtf"):
                    self.assertAlmostEqual(result[f"delta_{metric}"], result[metric] - scores["A"][metric])
        with (self.output / "summary.csv").open(encoding="utf8", newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertCountEqual([r["group"] for r in table], list("ABCD"))
        for row in table:
            self.assertAlmostEqual(float(row["f1"]), scores[row["group"]]["f1"])
        with self.assertRaises(FileExistsError):
            self.run_scores(self.base)
        self.assertEqual(read_json(self.output / "summary.json"), report)

    def test_unprompted_only_and_per_model_baselines(self):
        other = self.cache("other", model="medium", sha256="b" * 64)
        data = read_json(other)
        data["clips"][0]["raw_text"] = "中门两名"
        save(other, data)
        results = self.run_scores(self.base, other)
        deltas = {(r["model"], r["group"]): r["delta_f1"] for r in results}
        self.assertEqual(deltas.keys(), {("small", "A"), ("small", "C"), ("medium", "A"), ("medium", "C")})
        self.assertGreater(deltas["small", "C"], 0)
        self.assertEqual(deltas["medium", "A"], 0)
        self.assertEqual(deltas["medium", "C"], 0)

    def test_no_known_count_keeps_joint_accuracy_and_delta_undefined(self):
        refs = read_lines(self.reference)
        for ref in refs[:2]:
            ref["transcript"] = ref["transcript"][:2] + "有人"
            ref["calls"][0]["count"] = None
        self.reference.write_text("".join(json.dumps(row) + "\n" for row in refs), encoding="utf8")
        self.snapshot["references_sha256"] = sha256(self.reference)
        save(self.labels / "snapshot.json", self.snapshot)
        for result in self.run_scores(self.base, self.prompt):
            self.assertEqual(result["joint_total"], 0)
            self.assertIsNone(result["joint_accuracy"])
            self.assertIsNone(result["delta_joint_accuracy"])

    def test_invalid_cache_pairs_publish_nothing(self):
        cases = [(), (self.prompt,), (self.base, self.base), (self.cache("bad", model="unknown"),),
                 (self.base, self.cache("missing", True, model="medium", sha256="b" * 64)),
                 (self.base, self.cache("checkpoint", True, sha256="b" * 64)),
                 (self.base, self.cache("gpu", True, gpu="other")),
                 (self.base, self.cache("library", True, whisper="other"))]
        for paths in cases:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                self.run_scores(*paths)
            self.assertFalse(self.output.exists())

    def test_wrong_decode_options_prompt_or_timing(self):
        for change in (dict(split="test"), dict(manifest_sha256="wrong"), dict(language="en"),
                       dict(temperature=0.2), dict(history=True), dict(batch_size=2), dict(precision="fp32"),
                       dict(initial_prompt="wrong"), dict(dictionary_sha256="wrong"), dict(audio_s=3),
                       dict(passes_s=[]), dict(passes_s=[0, 3, 4]), dict(median_s=5),
                       dict(load_s=-1), dict(peak_allocated_mib=-1), dict(passes_s=[3, 3, float("inf")]),
                       dict(prompt_guard="length-v1")):
            cache = read_json(self.prompt)
            cache["summary"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(self.rows, cache, self.snapshot, self.dictionary)

    def test_missing_extra_reordered_or_mismatched_predictions(self):
        cache = read_json(self.base)
        clips = cache["clips"]
        invalid = [clips[:-1], clips + clips[:1], list(reversed(clips))]
        for change in (dict(id="other"), dict(match="other"), dict(sha256="wrong"),
                       dict(duration_ms=999), dict(raw_text=None)):
            invalid.append([clips[0] | change, *clips[1:]])
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate(self.rows, dict(cache, clips=rows), self.snapshot, self.dictionary)

    def test_changed_inputs_and_misaligned_references(self):
        for path in (self.reference, self.manifest, self.dictionary):
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.run_scores(self.base)
            self.assertFalse(self.output.exists())
            path.write_bytes(original)
        lines = self.reference.read_bytes().splitlines(keepends=True)
        self.reference.write_bytes(b"".join(reversed(lines)))
        self.snapshot["references_sha256"] = sha256(self.reference)
        save(self.labels / "snapshot.json", self.snapshot)
        with self.assertRaises(ValueError):
            self.run_scores(self.base)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
