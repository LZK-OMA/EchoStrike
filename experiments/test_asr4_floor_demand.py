"""Synthetic demand routing checks. Neither torch nor saved recordings are needed."""
import unittest

import numpy as np

from experiments.asr4_floor_demand import route, response, assemble, restore
from experiments.asr4_floor_probe import WORDS
from experiments.asr4_floor_select import contrast
from src.correction import Corrector


class DemandTests(unittest.TestCase):
    def test_matches_are_resolved_before_decode(self):
        self.assertEqual(route("BB一BB一", "BB一BB一", 1200), ("ctc",))
        self.assertEqual(route("比一个比一个", "比一个比一个", 1300), ("free",))
        self.assertEqual(route("比比", "比比", 850), ("free", "pair"))
        self.assertEqual(route("比比", "B一", 850), ())
        self.assertEqual(route("B", "B", 850), ())
        self.assertEqual(route("BB", "BB", 900), ())

    def test_unrelated_or_blocked(self):
        for a, b in (("我去", "比比"), ("逼一个逼一个", "逼一个逼一个？"),
                     ("别过来", "别过来"), ("A小", "A小"), ("不要不要", "不要不要"),
                     ("B通B通", "B通B通"), ("B点", ""), ("B1 B2", "B1 B2")):
            self.assertEqual(route(a, b, 980), ())
        self.assertEqual(route("比比", "比比", 1801), ())
        with self.assertRaises(ValueError):
            route("你", "你", 0)

    def test_shared_features_and_only_requested_calls(self):
        called = []
        def classify(wave):
            called.append("ctc")
            return "B1B2B1B2"
        def free(wave):
            called.append("free")
            return 91, ["B1", "B1"]
        def pair(features, n):
            self.assertEqual((features, n), (91, 2))
            called.append("pair")
            return [[0.] * len(WORDS)] * 2

        waves = [np.zeros(8000, np.float32) for _ in range(4)]
        schedule = [((), 0), (("free", "pair"), 2), (("ctc",), 2), (("free",), 2)]
        items = response(waves, schedule, pair, classify, free)
        self.assertEqual(items[0], {})
        self.assertEqual(called.count("ctc"), 5)
        self.assertEqual(called.count("free"), 2)
        self.assertEqual(called.count("pair"), 1)
        inputs = list(assemble(items, {"2": [[0.] * len(WORDS)] * 2}, Corrector()))
        self.assertEqual(len(inputs[1][1]), 2)
        self.assertEqual(len(inputs[2][0]), 5)
        self.assertIsNone(inputs[3][2])
        with self.assertRaises(ValueError):
            response(waves[:1], schedule, pair, classify, free)

    def test_ten_way_check_can_override_two_floor_preference(self):
        scores = np.full((2, len(WORDS)), -9.)
        silence = scores.copy()
        scores[:, 1] = -4.
        scores[:, 3] = -2.
        self.assertEqual(contrast(scores, silence, 2).text, "B二B二")
        self.assertIsNone(contrast(scores, silence, 2, all_words=True))
        scores[:, 3] = -8.
        self.assertEqual(contrast(scores, silence, 2, all_words=True).text, "B二B二")

    def test_sparse_replay_checks_order_and_requested_work(self):
        base = [dict(match="m", id=str(i), duration_ms=800, sha256=str(i)*64) for i in range(3)]
        schedule = [((), 0), (("free", "pair"), 2), (("ctc",), 2)]
        pair = dict(n=2, scores=[[0.] * len(WORDS)] * 2, free=["a", "b"])
        frame = dict(ctc={f"ctc-{s}": "" for s in (100, 94, 106, 80, 125)})
        stored = [dict(**base[1], **pair), dict(**base[2], **frame)]
        self.assertEqual(restore(base, schedule, stored), [{}, pair, frame])
        for bad in (stored[:1], stored[::-1], stored + stored[:1],
                    [dict(stored[0], n=3), stored[1]], [dict(stored[0], free=["a"]), stored[1]],
                    [stored[0], dict(stored[1], ctc={})], [stored[0], dict(stored[1], n=2)]):
            with self.assertRaises(ValueError):
                restore(base, schedule, bad)
