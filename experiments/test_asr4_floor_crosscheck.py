"""Cross-check schedule, word sets and decisions on synthetic data."""
import unittest

import numpy as np

from experiments.asr4_floor_crosscheck import trial, vocabulary, preference, schedules


class CrosscheckTests(unittest.TestCase):
    def test_only_the_complete_utterance(self):
        self.assertEqual(trial("比比", 760), ("repeat", 2))
        self.assertEqual(trial("BB，B", 1200), ("repeat", 3))
        self.assertEqual(trial("B一个", 850), ("quantity", 1))
        self.assertEqual(trial("逼一个，逼一个。", 1200), ("quantity", 2))
        for text in ("B", "别过来", "我去B", "BB？", "不要", "比一个？", "B2来了"):
            self.assertIsNone(trial(text, 800))
        self.assertIsNone(trial("BBB", 1801))
        rows = [dict(text=t, duration_ms=900) for t in ("B", "别别", "B一个", "我去B")]
        self.assertEqual(list(schedules(rows)), [(1, ("repeat", 2)), (2, ("quantity", 1))])

    def test_order_and_length(self):
        for kind, n in (("repeat", 3), ("quantity", 1)):
            a, b = (vocabulary(kind, n, d) for d in (False, True))
            self.assertEqual(len(set(a)), 10)
            self.assertEqual(a[2:], b[2:])
            self.assertEqual(a[0].count("B一"), n)
            self.assertEqual(b[1].count("B2"), n)
        self.assertEqual(vocabulary("quantity", 1, True)[1], "B2一个")
        for args in (("repeat", 1), ("other", 2), ("quantity", 3)):
            with self.assertRaises(ValueError):
                vocabulary(*args, True)

    def test_pair_and_broader_votes_are_distinct(self):
        prior = np.full((2, 10), -8.)
        scores = prior.copy()
        scores[:, 1] = -4.
        scores[:, 4] = -2.
        self.assertEqual(preference(scores, prior, 2), {"two": "b2", "ten": ""})
        scores[:, 4] = -6.
        self.assertEqual(preference(scores, prior, 1), {"two": "b2", "ten": "b2"})
        scores[1, 0] = -1.
        self.assertEqual(preference(scores, prior, 3), {"two": "", "ten": ""})
