import unittest

from src.multiasr.clip_metrics import compare, score_clips


def clip(index, *pairs, status="ok"):
    return dict(match="m", id=str(index), status=status,
                calls=[dict(location=key, count=n) for key, n in pairs])


class ClipMetricsTests(unittest.TestCase):
    def test_disjoint_denominators(self):
        a, b = ("short_a", 1), ("mid", None)
        refs = [clip(1, a, b), clip(2, a, b), clip(3, b), clip(4), clip(5),
                clip(6, b, status="review"), clip(7, status="exclude")]
        preds = [clip(1, b, a), clip(2, a), clip(3, ("mid", 3)), clip(4), clip(5, b),
                 clip(6, b), clip(7, a)]
        scores = score_clips(refs, list(reversed(preds)))
        self.assertEqual(scores["accepted"], 5)
        self.assertEqual(scores["positives"], 3)
        self.assertEqual(scores["locations"], 2)
        self.assertEqual(scores["explicit"], 2)
        self.assertEqual(scores["exact"], 1)
        self.assertEqual(scores["accuracy"], 1/3)
        self.assertEqual(scores["extra_counts"], 1)
        self.assertEqual(scores["false_alarm_rate"], .5)
        self.assertEqual((scores["tp"], scores["fn"], scores["fp"]), (4, 1, 1))

    def test_no_compensation_by_adjacent_clip_or_other_place(self):
        a, b = ("short_a", 1), ("mid", 2)
        refs = [clip(1, a), clip(2, b), clip(3, a, b)]
        preds = [clip(1, a, b), clip(2), clip(3, ("mid", 1), ("short_a", 2))]
        self.assertEqual(score_clips(refs, preds)["exact"], 0)
        self.assertFalse(compare(clip(1, a, a)["calls"], clip(2, a)["calls"])["locations"])

    def test_empty_groups_and_identity_guards(self):
        self.assertIsNone(score_clips([clip(1)], [clip(1)])["accuracy"])
        for refs, preds in [([clip(1)], []), ([clip(1)], [clip(1)]*2),
                             ([dict(clip(1), sha256="x")], [dict(clip(1), sha256="y")]),
                             ([clip(1, status="pending")], [clip(1)])]:
            with self.assertRaises(ValueError):
                score_clips(refs, preds)

    def test_paired_changes_and_duration_boundaries(self):
        from experiments.callout_score import evaluate
        a, b = ("short_a", None), ("b2", 1)
        refs = [clip(1, a), clip(2, a, b), clip(3), clip(4), clip(5, b, status="review")]

        def timed(*items):
            return [dict(r, duration_ms=n) for r, n in zip(items, (999, 1000, 2000, 2500, 900), strict=True)]

        before = timed(clip(1, a), clip(2, b), clip(3, a), clip(4), clip(5))
        after = timed(clip(1), clip(2, b, a), clip(3), clip(4, b), clip(5))
        result = evaluate(refs, after[::-1], before)
        self.assertEqual(result["changes"], dict(recovered=1, lost=1, new_false_alarms=1,
                                                 removed_false_alarms=1))
        self.assertEqual(result["under_1s"]["accuracy"], 0)
        self.assertEqual(result["at_least_1s"]["accuracy"], 1)
        self.assertIsNone(result["at_least_2s"]["accuracy"])
        self.assertEqual(result["multi"]["exact"], 1)
        for field in ({"duration_ms": 998}, {"sha256": "a"}):
            with self.assertRaises(ValueError):
                evaluate(refs, after, [dict(before[0], **field), *before[1:]])
