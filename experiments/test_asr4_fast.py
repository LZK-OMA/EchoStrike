"""Synthetic checks for development identity, timing and acoustic abstention."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments import asr4_fast_decode as fast, asr4_fast_eval as ev, asr4_fast_stress as stress


def view(floor, cue=True):
    x = [-10.] * 10
    if floor:
        x[floor - 1] = -1.
    return dict(scores=[x, x], free=["B", "B" if cue else "别"])


def vote(a, b, c):
    return stress.vote(dict(zip(stress.VIEWS, [a, b, c])), [[-20.] * 10] * 2, 2)["choice"]


class SpeedTest(unittest.TestCase):
    def test_dev_only(self):
        for name in ("test-v1", "dev-fast-", "dev-fast-../test", "dev-cascade-v1", "../dev-fast-1", "dev-fast-C"):
            with self.assertRaises(ValueError):
                fast.root(name)

    def test_early_reject(self):
        self.assertEqual(fast.early_flags(["B1，B1", "一" * 25, "一" * 25, "A大 A小 中路 中门 警家"],
                                          [700, 700, 3000, 2000]), [False, True, False, True])
        with self.assertRaises(ValueError):
            fast.early_flags(["B"], [])

    def test_whole_batch_restoration(self):
        rows = [dict(text=s, duration_ms=800) for s in ("B", "B1", "BB", "今天", "别别")]
        plan = {"sources": ["q17-terms", "q06-slow", "turbo-map"]}
        self.assertEqual(fast.extra_jobs(rows, plan)["q17-terms"], [2, 3, 4])

    def test_reject_changed_interval(self):
        with patch.object(fast.bench, "blocks", return_value=({}, {}, {"block": "sha"})), \
             patch("src.audio.extract.read_json", return_value={
                 "summary": {"fast_sha256": ev.sha256(ev.Path(fast.__file__)), "echo_interval": 36},
                 "group": "q17-team"}):
            with self.assertRaisesRegex(ValueError, "Changed decoder"):
                fast.read(ev.Path("."), [], {})

    def test_sum_each_stage_once(self):
        result = ev.measure({"x": dict(seconds=3., requested=4, retries=2)}, {"route": 1., "cpu": 2.}, 8.)
        self.assertEqual((result["rtf"], result["requests"], result["retries"]), (.75, 4, 2))

    def test_bad_clock(self):
        for bad in (0, -2, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ev.measure({}, {"cpu": bad}, 3.)
            with self.assertRaises(ValueError):
                ev.measure({}, {}, bad)


class StressTest(unittest.TestCase):
    def test_constrained_trigger(self):
        for text in ("B", "B1", "B1B1", "别去别去", "别别？", "不要不要", "BB?", "B一个", "BBB门"):
            self.assertFalse(stress.trigger(text, 900), text)
        self.assertEqual(stress.trigger("别，别", 800), 2)
        self.assertEqual(stress.trigger("ＢＢＢ", 1800), 3)
        self.assertFalse(stress.trigger("BB", 1801))

    def test_two_matching_cues_with_original_preference(self):
        self.assertEqual(vote(view(2, False), view(2), view(2)), "B二B二")
        self.assertEqual(vote(view(1), view(None), view(1)), "B一B一")

    def test_opposition_abstains(self):
        self.assertFalse(vote(view(1), view(2), view(2)))
        self.assertFalse(vote(view(2), view(2), view(1, False)))

    def test_missing_or_insufficient_cues(self):
        self.assertFalse(vote(view(None), view(1), view(1)))
        self.assertFalse(vote(view(2), view(2, False), view(2, False)))
        self.assertFalse(vote(view(2), view(2, False), view(None)))
        self.assertFalse(vote(view(1), dict(view(1), free=["别去B"] * 2), view(None)))

    def test_missing_view(self):
        with self.assertRaises(ValueError):
            stress.vote({}, [], 2)

    def test_noise_and_padding(self):
        wave = np.ones(2400, dtype=np.float32) * .2
        for level in (20, 30):
            noisy = stress.variant(wave, f"noise{level}")
            np.testing.assert_array_equal(noisy, stress.variant(wave, f"noise{level}"))
            self.assertAlmostEqual(20 * np.log10(np.linalg.norm(wave) / np.linalg.norm(noisy - wave)), level, 3)
        np.testing.assert_array_equal(stress.variant(wave, "lead")[2560:], wave)
        np.testing.assert_array_equal(stress.variant(wave, "tail")[:-2560], wave)
        with self.assertRaises(ValueError):
            stress.variant(wave, "unrecognized")
