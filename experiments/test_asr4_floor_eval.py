"""Exercise dangerous confusions without labels, caches or a model."""
import unittest

import numpy as np

from experiments import asr4_floor_eval as ev, asr4_floor_stress as stress
from experiments.asr4_floor_select import Alternative, choose
from experiments.asr4_short_parse import parse_short


def caption(text):
    return dict(id="x", match="example", duration_ms=940, sha256="0" * 64, text=text,
                calls=parse_short(text), selected="guarded")


class FloorAuditTests(unittest.TestCase):
    def test_order_and_duplicates(self):
        old, other = caption("旧"), dict(caption("新"), id="y")
        self.assertEqual(len(ev._indexed([old, other], [old, other])), 2)
        for wrong in ([other, old], [old], [dict(old, duration_ms=999), other]):
            with self.assertRaises(ValueError):
                ev._indexed(wrong, [old, other])
        with self.assertRaises(ValueError):
            ev._indexed([old, old], [old, old])

    def test_pair_selection_preserves_first_location(self):
        old = caption("BB一BB一")
        self.assertEqual(old["calls"], [{"location": "b1", "count": None}])
        pair = Alternative("ctc", "B2B1，B2B1")
        items = list(ev.select_floor([old], [[]], [([pair], [], None)]))
        self.assertEqual(items[0]["text"], pair.text)
        self.assertEqual({a["location"] for a in items[0]["calls"]}, {"b1", "b2"})
        self.assertEqual(items[0]["reason"], "mixed")
        self.assertEqual(list(ev.select_floor([old], [[]], [([pair], [], None)], mixed=False)), [old])

    def test_two_floor_scores_cannot_supply_their_own_b_cue(self):
        forced = Alternative("contrast", "B二B二")
        first = Alternative("one", "B B")
        second = Alternative("two", "BB。")
        for missing in ([], [first], [first, first], [first, Alternative("two", "不")],
                        [first, Alternative("two", "BB？")]):
            self.assertIsNone(choose("比比", 820, [], [], missing, forced))
        self.assertEqual(choose("比比", 820, [], [], [first, second], forced)[1], forced)
        for text in ("比比？", "别冲别冲", "不要不要", "B", "BB", "给烟给烟", "别，B点"):
            self.assertIsNone(choose(text, 820, [], [], [first, second], forced))

    def test_no_cross_clip_fallback(self):
        old = caption("比比")
        with self.assertRaises(ValueError):
            list(ev.select_floor([old, old], [[]], [([], [], None)]))

    def test_augmentation_preserves_input(self):
        x = np.linspace(-1, 1, 16000, dtype=np.float32)
        original = x.copy()
        for k in stress.TESTS:
            y = stress.modify(x, k)
            np.testing.assert_array_equal(x, original)
            self.assertEqual(y.ndim, 1)
            self.assertTrue(np.isfinite(y).all())
        self.assertEqual(len(stress.modify(x, "pad")), len(x) + 2560)
        self.assertGreater(len(stress.modify(x, "slower")), len(x))
        self.assertLess(len(stress.modify(x, "faster")), len(x))
        with self.assertRaises(ValueError):
            stress.modify(x, "unknown")
