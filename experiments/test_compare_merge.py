"""Window-level comparisons with synthetic predictions and clocks."""
import unittest
from unittest.mock import Mock

from experiments.compare_merge import evaluate, infer
from experiments.score_merge import playback
from src.correction import Corrector


class MergeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        def row(uid, start):
            return dict(match="m", round=1, source="demo", speaker="p01", id=uid,
                        start_ms=start, end_ms=start + 800, onset_ms=start + 200)
        self.windows = [[row("x", 0), row("y", 1500)], [row("z", 9000)]]
        self.refs = {"x": dict(status="ok", transcript="中门"),
                     "y": dict(status="ok", transcript="有人", alternative="有人了"),
                     "z": dict(status="ok", transcript="好")}

    def test_misaligned_window_stays_in_both_arms(self):
        clips = dict(x="first", y="second", z="third")
        decoder = Mock()
        decoder.timed.side_effect = [("中门", []), ("", []), ("好", []),
                                     ("中门有人", []), ("好", [])]
        arms = [infer(self.windows, clips, {"x": "with pause"}, decoder, Corrector(), merge)
                for merge in (False, True)]
        self.assertEqual([c.args[0] for c in decoder.timed.call_args_list],
                         ["first", "second", "third", "with pause", "third"])
        self.assertEqual(arms[0][0]["mapped"], ["中门", ""])
        self.assertIsNone(arms[1][0]["mapped"])
        self.assertEqual(arms[1][0]["alignment"]["status"], "review")
        before, after = [evaluate(self.windows, self.refs, arm, "corrected") for arm in arms]
        self.assertEqual(before["all"]["edits"], 2)
        self.assertEqual(after["all"]["edits"], 0)
        self.assertEqual(before["all"]["chars"], after["all"]["chars"])
        self.assertEqual(after["merged_only"]["chars"], 4)
        self.assertEqual(after["short"]["chars"], 1)
        variant = evaluate(self.windows, self.refs, arms[1], "raw", "alternative")
        self.assertEqual(variant["all"]["chars"], 6)
        self.assertEqual(variant["all"]["edits"], 1)
        captions = playback(self.windows, arms[0], arms[1], Corrector())
        self.assertEqual([r["corrected"] for r in captions], ["中门", "", "好"])
        self.assertEqual(arms[1][0]["raw"], "中门有人")

    def test_review_and_identical_window_keys(self):
        predictions = [dict(ids=["x", "y"], raw="中门"), dict(ids=["z"], raw="好")]
        self.refs["y"]["status"] = "review"
        stats = evaluate(self.windows, self.refs, predictions, "raw")
        self.assertEqual(stats["all"]["n"], 1)
        self.assertIsNone(stats["merged_only"]["cer"])
        with self.assertRaises(ValueError):
            evaluate(self.windows, self.refs, predictions[::-1], "raw")
        with self.assertRaises(ValueError):
            evaluate(self.windows, self.refs, predictions[:1], "raw")
