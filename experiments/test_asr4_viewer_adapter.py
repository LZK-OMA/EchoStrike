"""Synthetic regression tests for the development viewer adapter."""
import unittest
from unittest.mock import patch

from experiments import asr4_viewer_adapter as viewer
from experiments import test_asr4_replay as fixture
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.replay import Replay


class ViewerAdapterTests(unittest.TestCase):
    def setUp(self):
        # Reuse the anonymous two-round WAV fixture from the frozen exporter tests.
        data = fixture.ReplayExportTests()
        data.setUp()
        self.addCleanup(data.doCleanups)
        self.root = data.base
        manifest = data.dataset / "dev.jsonl"
        write_jsonl(manifest, data.rows)
        fixture.save(data.dataset / "summary.json", dict(dev=dict(sha256=sha256(manifest))))
        write_jsonl(data.replay / "states.jsonl", data.states)
        self.name = "dev-viewer-unit"
        self.output = self.root / "runs" / self.name
        self.cache = self.root / "runs/dev-fast-v1"
        self.plan = self.root / "plan.json"
        self.enterContext(patch.object(viewer, "PLAN", self.plan))
        self.predictions = data.preds
        other, scored, free = self.predictions
        other.update(selected="small-E")
        scored.pop("raw_text")
        scored.update(selected="tiny-contrast", reason="site-repeat", text="B一B一",
                      calls=[dict(location="b1", count=None)])
        free.pop("raw_text")
        free.update(selected="q06-free", reason="quantity-contrast")
        self.other = other.copy()
        self.free = dict(free, q06=dict(free=[free["text"], "other"]), q17=dict(free=["wrong", "wrong"]))

    def prepare(self):
        for name, rows in [(viewer.RECOMMENDED, self.predictions),
                           ("results/private/probes.jsonl", []),
                           ("quantity/private/raw.jsonl", [self.free]),
                           ("probe-medium/private/raw.jsonl", [])]:
            path = self.cache / name
            path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(path, rows)
        fixture.save(self.cache / "common-small-E.json", {"clips": {"small-E": [self.other]}})
        files = {p.relative_to(self.cache).as_posix(): sha256(p) for p in self.cache.rglob("*") if p.is_file()}
        fixture.save(self.plan, dict(name="dev-fast-v1", split="dev", batches=["01", "02", "04"], files=files))

    def test_whole_split_and_private_round(self):
        self.prepare()
        original = sha256(self.cache / viewer.RECOMMENDED)
        report = viewer.build(self.root, self.name, [2, 4])
        self.assertEqual(report["raw_status"], dict(original=1, recovered=1, unavailable=1))
        self.assertEqual(sha256(self.cache / viewer.RECOMMENDED), original)
        rows = read_lines(self.output / "compatible.jsonl")
        for pred, row in zip(self.predictions, rows, strict=True):
            self.assertEqual({k: row[k] for k in pred}, pred)
        first, second = Replay(self.output / "replay-r02").verification(2)
        self.assertEqual((first["raw_text"], first["selected"]), ("中门有人", "q06-free"))
        self.assertEqual(first["onset_ms"], 6200)
        self.assertNotIn("transcript", first)
        self.assertEqual((second["raw_text"], second["raw_status"], second["reason"]),
                         ("", "unavailable", "site-repeat"))
        self.assertEqual(second["verification"][0]["reason"], "sync_unverified")
        empty, = Replay(self.output / "replay-r04").utterances(4)
        self.assertEqual((empty["raw_text"], empty["raw_status"]), ("", "original"))
        with self.assertRaises(FileExistsError):
            viewer.build(self.root, self.name, [2])

    def test_reject_partial_even_when_selected_round_complete(self):
        self.predictions.pop(0)
        self.prepare()
        with self.assertRaisesRegex(ValueError, "complete development"):
            viewer.build(self.root, self.name, [2])
        self.assertFalse(self.output.exists())

    def test_reject_duplicate(self):
        self.predictions.append(self.predictions[0])
        self.prepare()
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            viewer.build(self.root, self.name, [2])

    def test_reject_wrong_candidate(self):
        self.prepare()
        index = viewer.candidates(self.cache, viewer.read_json(self.plan)["files"])
        for changes in (dict(sha256="wrong"), dict(duration_ms=999), dict(selected="unknown"),
                        dict(text="wrong"), dict(raw_text="wrong"), dict(match="wrong")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                list(viewer.adapt([dict(self.predictions[-1], **changes)], index))

    def test_restore_matching_probe_only(self):
        self.prepare()
        row = self.predictions[-1]
        path = self.cache / "results/private/probes.jsonl"
        fixture.save(path, dict(row, ctc={"ctc-94": "沙地", "ctc-100": "wrong"}, free=["wrong", "中门"]))
        files = viewer.read_json(self.plan)["files"]
        with self.assertRaisesRegex(ValueError, "Changed development cache"):
            viewer.candidates(self.cache, files)
        files["results/private/probes.jsonl"] = sha256(path)
        index = viewer.candidates(self.cache, files)
        for source, text in [("ctc-94", "沙地"), ("tiny-1", "中门")]:
            result, = viewer.adapt([dict(row, selected=source, text=text)], index)
            self.assertEqual(result["raw_text"], text)

    def test_no_partial_output_or_held_out_round(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "development round"):
            viewer.build(self.root, self.name, [2, 3])
        self.assertFalse(self.output.exists())
