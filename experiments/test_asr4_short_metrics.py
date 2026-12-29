"""Synthetic development fixtures for the short-clip and floor comparisons."""
import copy
import json
import unittest

from experiments.asr4_metrics import score
from experiments.asr4_short_metrics import evaluate
from experiments.test_asr4_metrics import call, pred, ref


class ShortMetricsTests(unittest.TestCase):
    def setUp(self):
        self.refs, self.baseline, self.predictions = [], [], []

    def add(self, truth, original, replacement, *, ms=800, status="ok"):
        uid = f"x{len(self.refs)}"
        self.refs.append(dict(ref(uid, *truth, status=status), split="dev"))
        for rows, data in ((self.baseline, original), (self.predictions, replacement)):
            rows.append(dict(pred(uid, *data, ms=ms), sha256="a" * 64))

    def evaluate(self):
        return evaluate(self.refs, self.baseline, self.predictions)

    def test_projection_keeps_unrelated_clips_and_original_cer(self):
        self.add(("B1两个", call("b1", 2)), ("B",), ("B1两个", call("b1", 2)), ms=999)
        self.add(("中路", call("mid")), ("中路", call("mid")),
                 ("中路B2", call("mid"), call("b2")), ms=1000)
        self.add(("你好",), ("你好",), ("你好！",))
        self.add(("跳过",), ("B1",), ("B2", call("b2")), status="review")
        self.add(("跳过",), ("B2",), ("B1", call("b1")), status="exclude")
        saved = copy.deepcopy((self.refs, self.baseline, self.predictions))
        result = self.evaluate()
        self.assertEqual(set(result), {"overall", "short", "long", "floors", "short_floors", "b1", "b2"})
        self.assertEqual(saved, (self.refs, self.baseline, self.predictions))
        overall, floor = result["overall"], result["floors"]
        raw = score(self.refs, self.predictions)
        for k, v in raw.items():
            if not isinstance(v, dict):
                self.assertEqual(overall[k], v)
        self.assertEqual([result[g]["n"] for g in ("short", "long", "short_floors")], [2, 1, 2])
        self.assertEqual((overall["tp"], overall["fp"], overall["false_alarms"]), (2, 1, 0))
        self.assertEqual((floor["tp"], floor["fp"], floor["negatives"], floor["false_alarms"]), (1, 1, 2, 1))
        self.assertEqual((floor["changed"], floor["improved"], floor["worsened"]), (3, 1, 1))
        self.assertEqual(result["b2"]["false_alarm_rate"], 1 / 3)
        self.assertEqual(result["b1"]["false_alarm_rate"], 0)
        self.assertEqual(result["long"]["worsened"], 1)
        self.assertEqual(result["short_floors"]["joint_gained"], 1)
        for key in ("floors", "b1", "b2"):
            self.assertEqual(result[key]["cer"], overall["cer"])
        self.assertTrue(all(not isinstance(v, dict) for row in result.values() for v in row.values()))

    def test_pairing_counts_locations_joint_and_presence_separately(self):
        self.add(("B1两个", call("b1", 2)), ("B1两个", call("b1", 2)), ("B1一个", call("b1", 1)))
        self.add(("B2", call("b2")), ("B",), ("B2两个", call("b2", 2)))
        self.add(("B2一人", call("b2", 1)), ("B2", call("b2")), ("B2一人", call("b2", 1)))
        self.add(("B1", call("b1")), ("B1", call("b1")), ("A小", call("short_a", 1)))
        self.add(("中门", call("mid_doors")), ("中门",), ("中门两人", call("mid_doors", 2)))
        result = self.evaluate()
        floor = result["floors"]
        self.assertEqual((floor["tp"], floor["gained"], floor["lost"]), (3, 1, 1))
        self.assertEqual((floor["joint_correct"], floor["joint_gained"], floor["joint_lost"]), (1, 1, 1))
        self.assertEqual((floor["unsupported_counts"], result["overall"]["unsupported_counts"]), (1, 2))
        self.assertEqual((floor["mention_gained"], floor["mention_lost"]), (1, 1))

    def test_literal_mentions_ignore_intent_and_do_not_infer_floors(self):
        for phrase in ("我去Ｂ １", "B二层，B2没人", "B一 B2，B一 B二？", "B二有烟"):
            self.add((phrase,), ("没听清",), (phrase,))
        for phrase in ("B", "BB", "B一个", "B一把狙", "B12", "B层"):
            self.add((phrase,), (phrase,), (phrase,))
        group = self.evaluate()["floors"]
        self.assertEqual((group["tp"], group["fp"], group["fn"]), (0, 0, 0))
        self.assertEqual((group["mention_tp"], group["mention_fp"], group["mention_fn"]), (5, 0, 0))
        self.assertEqual(group["mention_f1"], 1.0)
        self.assertIsNone(group["f1"])

    def test_swaps_require_a_missing_floor_and_a_spurious_opposite_floor(self):
        self.add(("B1", call("b1")), ("B1",), ("B2", call("b2")))
        self.add(("B2", call("b2")), ("B2",), ("B1", call("b1")))
        self.add(("B1 B2", call("b1"), call("b2")), ("B1 B2",), ("B1", call("b1")))
        self.add(("B1", call("b1")), ("B1",), ("B1 B2", call("b1"), call("b2")))
        self.add(("去B2",), ("",), ("去B1",))
        result = self.evaluate()
        floor = result["floors"]
        self.assertEqual((floor["b1_as_b2"], floor["b2_as_b1"]), (1, 1))
        self.assertEqual((floor["mention_b1_as_b2"], floor["mention_b2_as_b1"]), (1, 2))
        self.assertEqual((result["b1"]["b1_as_b2"], result["b1"]["b2_as_b1"]), (1, 0))
        self.assertEqual((result["b2"]["mention_b1_as_b2"], result["b2"]["mention_b2_as_b1"]), (0, 2))

    def test_absent_subset_and_zero_denominators(self):
        self.add(("B1", call("b1")), ("B1",), ("",))
        result = self.evaluate()
        empty = result["long"]
        self.assertEqual((empty["n"], empty["changed"], empty["mention_tp"]), (0, 0, 0))
        for key in ("mention_f1", "mention_recall", "mention_precision", "f1", "cer", "false_alarm_rate"):
            self.assertIsNone(empty[key])
        self.assertEqual(result["floors"]["mention_recall"], 0)
        self.assertEqual(result["floors"]["empty"], 1)
        json.dumps(result, allow_nan=False)

    def test_full_alignment_before_filtering(self):
        self.add(("B1", call("b1")), ("B1",), ("",))
        self.add(("未知",), ("",), ("",), status="exclude")
        for field, bad in (("id", "other"), ("match", "new"), ("sha256", "0" * 64),
                           ("duration_ms", 999), ("duration_ms", 800.0), ("split", "test")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(self.refs, self.baseline, [self.predictions[0], dict(self.predictions[1], **{field: bad})])
        for rows in (self.predictions[:1], self.predictions[::-1]):
            with self.assertRaises(ValueError):
                evaluate(self.refs, self.baseline, rows)
        with self.assertRaises(ValueError):
            evaluate(self.refs * 2, self.baseline * 2, self.predictions * 2)
        with self.assertRaises(ValueError):
            evaluate(self.refs, self.baseline[:-1], self.predictions)
        for split in ("test", None):
            with self.assertRaises(ValueError):
                evaluate([self.refs[0], dict(self.refs[1], split=split)], self.baseline, self.predictions)
        self.predictions[0].pop("sha256")
        self.baseline[0].pop("sha256")
        with self.assertRaises(ValueError):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
