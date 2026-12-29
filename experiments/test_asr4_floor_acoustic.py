"""No model or real data is needed for these speech and selection checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import asr4_floor_ctc as ctc, asr4_floor_probe as probe
from experiments.asr4_floor_select import Alternative, choose, contrast
from experiments.asr4_short_parse import parse_short


def views(*texts):
    return [Alternative(f"model-{i}", text) for i, text in enumerate(texts)]


class FrameTests(unittest.TestCase):
    def test_onset_trigger_alone_never_decides_intent(self):
        self.assertTrue(ctc.eligible("你在 B 门吗？"))
        self.assertTrue(ctc.eligible("不要！"))
        self.assertFalse(ctc.eligible("我们走吧"))

    def test_log_features_are_finite_on_silence(self):
        a = ctc.features(np.zeros(16000, dtype=np.float32), np.zeros(560, np.float32), np.ones(560, np.float32))
        self.assertEqual(a.shape, (17, 560))
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a.dtype, np.float32)

    def test_blank_separates_real_repeats(self):
        tokens = {0: "<unk>", 1: "▁B", 2: "二"}
        matrix = np.eye(3)[[0, 1, 1, 0, 1, 2, 2, 0, 2]]
        self.assertEqual(ctc.greedy(matrix, tokens), "B B二二")

    def test_refuse_existing_file(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "one.json"
            ctc.publish(path, [], speed=100)
            with self.assertRaises(FileExistsError):
                ctc.publish(path, [], speed=100)

    def test_detect_repetition_without_clip_keys(self):
        self.assertEqual(probe.units("A大，A大。", 1800), 2)
        self.assertEqual(probe.units("A大，A大。", 1801), 0)
        self.assertEqual(probe.units("去去去", 870), 3)
        self.assertEqual(probe.units("B1，B2。", 870), 0)
        self.assertEqual(probe.units("", 800), 0)


class FloorGateTests(unittest.TestCase):
    def test_mixed_pair_requires_intact_repeat(self):
        hit = choose("B B一 B B一", 1250, [], views("B二B一，B二B一"), [])
        self.assertEqual(hit[0], "mixed")
        self.assertEqual([r["location"] for r in parse_short(hit[1].text)], ["b2", "b1"])
        for text in ("B一B一B一B一", "B二B一", "B二B一B一B二", "B2B1B2B1？"):
            self.assertIsNone(choose("B B一 B B一", 1250, [], views(text), []))
        self.assertIsNone(choose("BB", 800, [], views("B1B2B1B2"), []))

    def test_movement_requires_matching_hypotheses_and_payload(self):
        primary = "别过去两个"
        alts = views("B1，过去两个", "B1过去两个")
        self.assertIsNone(choose("别下来两个", 1200, views("B1下来两个", "B1下来两个"), [], []))
        hit = choose(primary, 1200, alts, [], [])
        self.assertEqual(hit[0], "motion")
        self.assertEqual(hit[1], alts[1])
        self.assertEqual(parse_short(hit[1].text), [{"location": "b1", "count": 2}])
        for others in (alts[:1], alts[1:] * 2, views("B1过去两个", "B2过去两个"),
                       views("B1过去一个", "B1过去一个"), views("B1过去两个？", "B1过去两个")):
            self.assertIsNone(choose(primary, 1200, others, [], []))

    def test_explicit_negative_and_actions_are_preserved(self):
        for primary in ("你别过来两个", "别过来", "别过来两个？", "不要过来两个", "我去B2过来两个",
                        "B1没有人", "B2有烟", "别掉别掉", "给B1闪"):
            self.assertIsNone(choose(primary, 900, views("B2过来两个", "B2过来两个"), [], [],
                                     Alternative("test", "B二B二")))

    def test_classifier_must_have_separate_floor_decode(self):
        primary = "比一个，比一个"
        alt = views("B1个B1个")
        self.assertIsNone(choose(primary, 950, alt, [], []))
        self.assertIsNone(choose(primary, 950, alt, [], views("B2 B2")))
        self.assertIsNone(choose(primary, 950, alt, [], views("B1 B1 B1 B1")))
        self.assertIsNone(choose("B一个", 950, alt, [], views("B1 B1")))
        hit = choose(primary, 950, alt, [], views("B1 B1"))
        self.assertEqual(parse_short(hit[1].text), [{"location": "b1", "count": None}])

    def test_bad_scores_and_conflicting_prompts(self):
        s = np.full((2, len(probe.WORDS)), -10.)
        baseline = s.copy()
        self.assertIsNone(contrast(s, baseline, 2))
        s[0, 0] = -2
        s[1, 1] = -2
        self.assertIsNone(contrast(s, baseline, 2))
        s[:, 0] = -10
        s[:, 1] = -2
        self.assertEqual(contrast(s, baseline, 2).text, "B二B二")
        for invalid in (s[:1], np.full_like(s, np.nan)):
            with self.assertRaises(ValueError):
                contrast(invalid, baseline, 2)

    def test_bare_site_never_becomes_a_floor(self):
        for text in ("B", "BB", "B包", "B包点", "B一把狙", "B一个"):
            self.assertIsNone(choose(text, 870, views("B1", "B1"), [], views("B1 B1"),
                                     Alternative("test", "B一B一")))
