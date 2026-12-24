"""Pairing and scoring checks using a tiny synthetic pilot cache."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments.compare_correction import MODELS, edits, load_runs, run
from experiments.compare_models import score
from src.asr.prompt import map_prompt
from src.correction import Corrector
from src.nlu.parser import DICTIONARY


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b, self.out = [Path(tmp.name) / name for name in ("a", "b", "results")]
        for root in (self.a, self.b):
            root.mkdir()
            for model in MODELS:
                clips = []
                for i, (raw, ref) in enumerate([
                    ("诶大两个" if root == self.a else "钟门有人", "A大两个"),
                    ("", "小心"), ("拦车两人", "存疑"),
                ]):
                    clips.append(dict(id=str(i), speaker="p01", side="T", onset_ms=i * 1000,
                                      sha256=str(i), reference=ref, review=i == 2, location=i == 0,
                                      duration_ms=900, prediction=raw,
                                      edits=None if i == 2 else edits(ref, raw)))
                summary = dict(model=model, sha256=model, torch="test", whisper="test", gpu="cpu",
                               audio_s=2.7, median_s=1.35, all=score(clips))
                if root == self.b:
                    summary["initial_prompt"] = map_prompt(DICTIONARY)
                    clips.reverse()
                (root / f"{model}.json").write_text(json.dumps(dict(summary=summary, clips=clips)),
                                                    encoding="utf-8")

    def test_paired_reuse_review_empty_and_runtime(self):
        rows = run(self.a, self.b, self.out, Corrector())
        self.assertEqual(len(rows), 12)
        a, b, c, d = rows[:4]
        self.assertEqual((a["changed"], b["changed"], c["improved"]), (0, 0, 1))
        self.assertEqual((c["total"], c["all_n"], c["empty"], c["all_edits"]), (3, 2, 1, 2))
        self.assertEqual((c["replacements"], c["calls"]), (1, 1))
        self.assertAlmostEqual(d["rtf"], (1.35 + d["post_s"]) / 2.7)
        for name, text in (("C", "A大两个"), ("D", "中门有人")):
            result = json.loads((self.out / name / "small.json").read_text(encoding="utf-8"))
            by_id = {r["id"]: r for r in result["clips"]}
            self.assertEqual(by_id["0"]["text"], text)
            self.assertIsNone(by_id["2"]["edits"])
            self.assertEqual(by_id["2"]["text"], "蓝车两人")
        with self.assertRaises(FileExistsError):
            run(self.a, self.b, self.out, Corrector())

    def test_invalid_pair_or_score_rejected(self):
        path = self.b / "medium.json"
        original = path.read_text(encoding="utf-8")
        for field, value in (("sha256", "other"), ("id", "2"), ("review", True),
                             ("reference", "changed"), ("edits", 99), ("location", True)):
            with self.subTest(field=field):
                data = json.loads(original)
                data["clips"][1][field] = value
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_runs(self.a, self.b)
        for field in ("model", "initial_prompt", "sha256", "whisper", "gpu", "audio_s"):
            with self.subTest(field=field):
                data = json.loads(original)
                data["summary"][field] = "wrong"
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_runs(self.a, self.b)
        data = json.loads(original)
        data["clips"].pop()
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            run(self.a, self.b, self.out, Corrector())
        self.assertFalse(self.out.exists())
