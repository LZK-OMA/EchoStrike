"""Exercise the offline review with invented development examples."""
import json
import unittest

from experiments.asr4_dev_review import review


def call(place, count=None):
    return dict(location=place, count=count)


class DevelopmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.clips, self.refs, self.preds = [], [], []
        for i, (truth, text, calls, found) in enumerate([
            ("中门两名", "中门", [call("mid_doors", 2)], []),
            ("A大", "好", [call("long_a")], []),
            ("小道", "收到", [call("short_a")], []),
            ("中门两名", "中门", [call("mid_doors", 2)], [call("mid_doors")]),
            ("A大", "A大两名", [call("long_a")], [call("long_a", 2)]),
            ("收到", "收到", [], []),
            ("好", "", [], [call("mid_doors")]),
        ]):
            key = dict(match="synthetic", id=str(i))
            self.clips.append(dict(key, split="dev", round=2 if i < 3 else 4, pilot=False,
                                   sha256=str(i), start_ms=0, end_ms=1000))
            self.refs.append(dict(key, split="dev", status="ok" if i < 6 else "exclude",
                                  transcript=truth, has_location=bool(calls), calls=calls))
            self.preds.append(dict(key, text=text, calls=found, sha256=str(i), duration_ms=1000))
        self.raw = {("model", "synthetic", "1"): ("1", 1000, "A大")}

    def result(self):
        return review(self.clips, self.refs, self.preds, self.raw, 3.5)

    def test_misses_counts_and_timing_use_different_denominators(self):
        self.preds.reverse()
        result = self.result()
        self.assertEqual(result["missed_mentions"], dict(selected=1, raw_only=1, absent=1))
        self.assertEqual(result["counts"], dict(exact=0, different=0, omitted=1, missed_location=1,
                                                unsupported=1))
        self.assertEqual(result["metrics"]["n"], 6)
        self.assertEqual(result["metrics"]["false_alarms"], 0)
        self.assertEqual(result["rtf"], 0.5)
        self.assertEqual(result["f1_without_one_round"], [0, 1])
        self.assertNotIn("synthetic", json.dumps(result))

    def test_reject_wrong_clip_even_when_excluded(self):
        for changes in (dict(split="test"), dict(sha256="bad"), dict(duration_ms=2000), dict(id="0")):
            old = self.preds[-1]
            self.preds[-1] = dict(old, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.result()
            self.preds[-1] = old

    def test_reject_unpaired_candidate(self):
        self.raw["model", "synthetic", "2"] = ("1", 1000, "小道")
        with self.assertRaisesRegex(ValueError, "Candidate identity"):
            self.result()

    def test_reject_repeated_location(self):
        self.refs[0]["calls"].append(call("mid_doors"))
        with self.assertRaisesRegex(ValueError, "unique locations"):
            self.result()

    def test_no_defined_omission(self):
        for clip in self.clips:
            clip["round"] = 2
        self.assertIsNone(self.result()["f1_without_one_round"])
