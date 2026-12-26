"""Exercise development comparisons on a self-contained synthetic snapshot."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_challenger_score as trial
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    return path


class DevelopmentComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.dev = cls.base / "dev"
        labels, verified = cls.dev / "labels", cls.dev / "verified"
        labels.mkdir(parents=True)
        verified.mkdir()
        engine = Corrector()
        refs, clips = [], []
        for i, (number, text, status) in enumerate([
            (2, "A大两名", "ok"), (4, "沙地一把狙", "ok"), (5, "收到", "ok"),
            (5, "B", "ok"), (5, "私人话语", "review"), (5, "", "exclude")
        ]):
            identity = dict(match="private01", id=f"r{number:02d}-private-{i}")
            refs.append(dict(**identity, status=status, split="dev", has_location=i in (0, 1, 3),
                             transcript=text, calls=engine.parser.parse(text)))
            clips.append(dict(**identity, duration_ms=600 if i == 0 else 1200,
                              raw_text=text if i != 1 else "", sha256=f"{i:064x}"))
        source = labels / "references.jsonl"
        write_jsonl(source, refs)
        snap = dict(split="dev", files={"01": {}, "02": {}, "04": {}}, rounds=[2, 4, 5],
                    references_sha256=sha256(source), manifest_sha256="a" * 64,
                    all=dict(clips=len(refs)), usable=dict(clips=4))
        save(labels / "snapshot.json", snap)
        records, digests = [], {}
        for model, group in trial.WHISPER:
            pred, _ = trial._process(clips, engine, "raw", None)
            for c, p in zip(clips, pred):
                p.update(c)
            out = verified / f"{model}-{group}.jsonl"
            write_jsonl(out, pred)
            digests[model, group] = sha256(out)
            records.append(dict(model=model, group=group, **trial.score(refs, pred), post_s=0.1,
                                audio_s=6.6, decode_s=0.56, load_s=2, peak_mib=1234))
        summary = save(verified / "summary.json", dict(correction=engine.config, snapshot=snap, results=records))
        cls.enterClassContext(patch.object(trial, "DEV_SUMMARY", sha256(summary)))
        cls.enterClassContext(patch.object(trial, "WHISPER", digests))
        # Challenger recovers the second call, but misses the first one.
        clips[0]["raw_text"] = ""
        clips[1]["raw_text"] = "沙地一把狙"
        cls.cache = save(cls.base / "challenger.json", dict(
            summary=dict(split="dev", model="Model-1.7B", variant="plain", audio_s=6.6,
                         manifest_sha256=snap["manifest_sha256"], batch_size=8, median_s=1.32,
                         peak_allocated_mib=None, load_s=3.4, private="HIDDEN"),
            clips=clips,
        ))

    def test_all_conditions_paired_gains_and_leave_one_round_out(self):
        result = trial.compare(self.dev, [self.cache])
        self.assertEqual(len(result["rows"]), 10)
        raw = result["rows"][-2]
        self.assertEqual((raw["gained"], raw["lost"], raw["tp"]), (1, 1, 1))
        self.assertEqual((raw["loo_f1_wins"], raw["loo_f1_n"]), (1, 3))
        self.assertLess(raw["loo_f1_delta_min"], 0)
        self.assertGreater(raw["loo_f1_delta_max"], 0)
        self.assertEqual((raw["n"], raw["location_n"], raw["short_n"]), (4, 3, 1))
        self.assertEqual((raw["mixed_n"], raw["han_n"], raw["mixed_cer"]), (1, 2, 1))
        self.assertEqual((raw["joint_correct"], raw["joint_total"]), (0, 1))
        self.assertEqual((raw["presence_hits"], raw["presence_total"], raw["numbered_location_hits"]),
                         (1, 1, 0))
        self.assertEqual(raw["delta_f1_vs_E"], 0)
        self.assertAlmostEqual(raw["decode_rtf"], 0.2)
        self.assertGreaterEqual(raw["rtf"], raw["decode_rtf"])

    def test_candidate_uses_only_text_and_does_not_change_cer(self):
        consumed = []
        def candidate(text):
            consumed.append(text)
            return []
        result = trial.compare(self.dev, [self.cache], candidate)
        self.assertEqual(len(consumed), 36)
        self.assertTrue(all(isinstance(t, str) for t in consumed))
        corrected, revised = result["rows"][-2:]
        self.assertEqual(corrected["cer"], revised["cer"])
        self.assertEqual((revised["stage"], revised["tp"], revised["precision"]), ("candidate", 0, None))

    def test_aggregate_artifacts_only_and_no_overwrite(self):
        output = self.base / "report"
        data = trial.compare(self.dev, [self.cache])
        trial.publish(data, output)
        self.assertEqual({p.name for p in output.iterdir()}, {"summary.json", "results.md", "conditions.csv"})
        for path in output.iterdir():
            content = path.read_text(encoding="utf8")
            for private in ("private", "HIDDEN", "A大两名", "沙地", "私人", "sha256", "raw_text"):
                self.assertNotIn(private, content)
        with (output / "conditions.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[-1]["peak_mib"], "")
        with self.assertRaises(FileExistsError):
            trial.publish(data, output)

    def test_conflicting_and_malformed_challengers(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            trial.compare(self.dev, [self.cache, self.cache])
        for key, bad in [("split", "other"), ("manifest_sha256", "bad"), ("model", "../private"),
                         ("variant", "=formula"), ("audio_s", 4.2), ("median_s", 0),
                         ("load_s", False), ("peak_allocated_mib", "secret"), ("batch_size", 0)]:
            with self.subTest(key=key):
                cache = read_json(self.cache)
                cache["summary"][key] = bad
                with self.assertRaises(ValueError):
                    trial.compare(self.dev, [save(self.base / "faulty.json", cache)])

    def test_alignment_and_omitted_rows(self):
        for key, bad in [("id", "duplicate"), ("duration_ms", 100), ("sha256", "bad"), ("raw_text", 2)]:
            cache = read_json(self.cache)
            cache["clips"][0][key] = bad
            with self.assertRaises(ValueError):
                trial.compare(self.dev, [save(self.base / "faulty.json", cache)])
        cache = read_json(self.cache)
        cache["clips"].pop()  # Even the excluded clip is required for timing.
        with self.assertRaises(ValueError):
            trial.compare(self.dev, [save(self.base / "faulty.json", cache)])

    def test_reject_changed_baselines(self):
        with patch.object(trial, "DEV_SUMMARY", "changed"), self.assertRaises(ValueError):
            trial.compare(self.dev, [self.cache])
        with patch.dict(trial.WHISPER, {("small", "E"): "changed"}), self.assertRaises(ValueError):
            trial.compare(self.dev, [self.cache])


if __name__ == "__main__":
    unittest.main()
