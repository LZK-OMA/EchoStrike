"""Synthetic clip-level checks for the scoring rules in docs/04-evaluation.md."""
import json
import unittest

from experiments.asr4_metrics import score


def ref(uid, text, *calls, match="m1", mention=False, status="ok"):
    return dict(match=match, id=uid, status=status, transcript=text,
                has_location=mention or bool(calls), calls=list(calls))


def pred(uid, text, *calls, match="m1", ms=1000):
    return dict(match=match, id=uid, text=text, duration_ms=ms, calls=list(calls))


def call(place, count=None):
    return dict(location=place, count=count)


class MetricsTests(unittest.TestCase):
    def test_hand_example_no_cross_clip_credit(self):
        refs = [ref("u1", "A大 两个，中门一个", call("long_a", 2), call("mid_doors", 1)),
                ref("u2", "好啊")]
        preds = [pred("u2", "中门一个", call("mid_doors", 1)),
                 pred("u1", "A大 三个", call("long_a", 3))]
        result = score(refs, preds)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        for key in ("precision", "recall", "f1"):
            self.assertEqual(result[key], 0.5)
        self.assertEqual((result["false_alarms"], result["negatives"]), (1, 1))
        self.assertEqual(result["false_alarm_rate"], 1)
        self.assertEqual((result["joint_correct"], result["joint_total"]), (0, 2))
        self.assertEqual(result["joint_accuracy"], 0)

    def test_multisets_and_unknown_count(self):
        refs = [ref("u1", "中门一个，中门两个，A小有人",
                    call("mid_doors", 1), call("mid_doors", 2), call("short_a"))]
        preds = [pred("u1", "中门两个，中门两个，中门两个，A小有人",
                      *[call("mid_doors", 2)] * 3, call("short_a"))]
        result = score(refs, preds)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (3, 1, 0))
        self.assertEqual((result["joint_correct"], result["joint_total"]), (1, 2))
        self.assertEqual(result["joint_accuracy"], 0.5)
        self.assertIsNone(result["false_alarm_rate"])

    def test_mention_counts_as_negative_and_alarms_count_clips(self):
        refs = [ref("u1", "我去中门", mention=True), ref("u2", "走")]
        preds = [pred("u1", "中门一个，中路一个", call("mid_doors", 1), call("mid", 1)),
                 pred("u2", "走")]
        result = score(refs, preds)
        self.assertEqual(result["fp"], 2)
        self.assertEqual(result["false_alarms"], 1)
        self.assertEqual(result["false_alarm_rate"], 0.5)
        self.assertEqual(result["location"]["n"], 1)
        self.assertIsNone(result["recall"])
        self.assertEqual(result["f1"], 0)

    def test_cer_micro_average_short_boundary_empty_output_and_match_key(self):
        refs = [ref("u1", "Ａ 大，兩個！", call("long_a", 2)),
                ref("u1", "好", match="m2"), ref("u3", "二")]
        preds = [pred("u1", "", match="m2", ms=999), pred("u1", "a大两个", call("long_a", 2)),
                 pred("u3", "2", ms=1200)]
        result = score(refs, preds)
        self.assertEqual(result["location"], dict(n=1, edits=0, chars=4, cer=0))
        self.assertEqual(result["other"], dict(n=2, edits=2, chars=2, cer=1))
        self.assertEqual(result["short"], dict(n=1, edits=1, chars=1, cer=1))
        self.assertEqual((result["n"], result["empty"]), (3, 1))
        self.assertEqual((result["edits"], result["chars"], result["cer"]), (2, 6, 2 / 6))

    def test_skips_review_exclude_and_handles_undefined_denominators(self):
        refs = [ref("u1", "听不清", status="review"), ref("u2", "", status="exclude")]
        preds = [pred("u1", "中路", call("mid")), pred("u2", "")]
        result = score(refs, preds)
        self.assertEqual((result["n"], result["empty"], result["fp"]), (0, 0, 0))
        for metric in ("precision", "recall", "f1", "false_alarm_rate", "joint_accuracy", "cer"):
            self.assertIsNone(result[metric])
        for group in ("short", "location", "other"):
            self.assertEqual(result[group], dict(n=0, edits=0, chars=0, cer=None))
        json.dumps(result, allow_nan=False)

    def test_missing_empty_prediction_is_not_a_silent_deletion(self):
        refs = [ref("u1", "中路有人", call("mid"))]
        with self.assertRaises(ValueError):
            score(refs, [])
        result = score(refs, [pred("u1", "")])
        self.assertEqual((result["fn"], result["empty"], result["cer"]), (1, 1, 1))
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertIsNone(result["joint_accuracy"])

    def test_strict_full_join_before_status_filter(self):
        r, p = ref("u", "啊"), pred("u", "啊")
        for refs, preds in (([r, r], [p]), ([r], [p, p]), ([r], [dict(p, match="m2")]),
                            ([r], [p, dict(p, id="extra")]), ([dict(r, status="review")], [])):
            with self.subTest(refs=refs, preds=preds), self.assertRaises(ValueError):
                score(refs, preds)


if __name__ == "__main__":
    unittest.main()
