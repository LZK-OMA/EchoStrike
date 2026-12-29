import unittest
import numpy as np

from experiments import asr4_fast_control as control, asr4_fast_padding as pad
from experiments import asr4_fast_select as rules, asr4_fast_quantity as q
from experiments.asr4_fast_stress import VIEWS


def model(floor, free):
    x = [-10.] * 10
    x[floor - 1] = -1.
    return dict(scores={m: [x, x] for m in rules.MODES}, prior={m: [[-20.] * 10] * 2 for m in rules.MODES},
                free=[free, free])


def speed(floor):
    m = model(floor, "BB")
    return dict(views={k: dict(scores=m["scores"]["hanzi"], free=m["free"]) for k in VIEWS},
                prior=m["prior"]["hanzi"])


class SelectionTest(unittest.TestCase):
    def test_only_complete_action(self):
        a = model(1, "B1壓了B1壓了")
        b = model(1, "")
        data = dict(small=b, medium=a)
        pick = rules.recover("B压了，B压了", 1200, [], data)
        self.assertEqual(pick, ("motion", a["free"][0], [{"location": "b1", "count": None}]))
        for phrase in ("B压了？B压了", "B压了", "B压了B来了", "别B压了B压了", "去B去B", "B来了B来了"):
            self.assertIsNone(rules.recover(phrase, 1200, [], data))
        a["free"][1] += "？"
        self.assertIsNone(rules.recover("B压了B压了", 1200, [], data))

    def test_cross_check_and_count(self):
        for other in (1, 2):
            data = dict(medium=model(1, "B1来了B1来了"), small=model(other, ""))
            self.assertEqual(bool(rules.recover("B来了B来了", 900, [], data)), other == 1)
            self.assertIsNone(rules.recover("B来了B来了", 900, [{"location": "b1", "count": 1}], data))
        data["small"]["scores"]["digits"] = model(1, "")["scores"]["digits"]
        self.assertIsNone(rules.recover("B来了B来了", 900, [], data))

    def test_site_replacement_is_narrow(self):
        data = dict(medium=model(2, "BB"), small=model(2, "BB"), base=model(2, "B2，B"))
        site = [{"location": "site_b", "count": None}]
        pick = rules.recover("BB", 1000, site, data, speed(2))
        self.assertEqual(pick, ("site-repeat", "B二B二", [{"location": "b2", "count": None}]))
        for calls in ([], [{"location": "site_b", "count": 1}], site * 2):
            self.assertIsNone(rules.recover("BB", 1000, calls, data, speed(2)))
        self.assertIsNone(rules.recover("B", 1000, site, data, speed(2)))
        self.assertIsNone(rules.recover("BB", 1000, site, data, speed(1)))
        data["base"]["free"][0] = "B1，B"
        self.assertIsNone(rules.recover("BB", 1000, site, data, speed(2)))

    def test_mono_is_sensitivity_only(self):
        self.assertIsNone(rules.recover("别别", 800, [], {}, speed(2)))
        self.assertEqual(rules.recover("别别", 800, [], {}, speed(2), True)[1], "B二B二")
        for text in ("别别？", "别去别去", "不要不要", "BB", "B"):
            self.assertIsNone(rules.recover(text, 800, [], {}, speed(2), True))
        self.assertIsNone(rules.recover("别别", 1000, [], {}, speed(2), True))

    def test_trim_requires_zero_run_and_support(self):
        first = dict(labels=["B", "B", ""], choice="")
        wave = np.r_[np.zeros(640), np.ones(3000)]
        self.assertEqual(pad.retry(wave, first), 640)
        for x in (wave[1:], wave + 1e-9, wave[:700], wave * 0):
            self.assertFalse(pad.retry(x, first))
        self.assertFalse(pad.retry(wave, dict(first, choice="B")))
        self.assertFalse(pad.retry(wave, dict(first, labels=["B", "B", "A"])))
        self.assertFalse(pad.resolve(first, dict(choice="A")))
        self.assertEqual(pad.resolve(first, dict(choice="B")), "B")

    def test_classifier_and_control(self):
        self.assertTrue(q.eligible("big", 999))
        for text in ("big?", "B", "B1", "没一个", "买一个"):
            self.assertFalse(q.eligible(text, 800))
        self.assertFalse(q.eligible("big", 1000))
        self.assertEqual(control.sample(56), [list(range(12))])
        self.assertEqual(control.sample(60)[1], list(range(48, 60)))
        self.assertEqual(control.checked(["", "一"*30], [dict(duration_ms=900)] * 2), ["", None])
