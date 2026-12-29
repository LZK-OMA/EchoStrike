"""Keep classifier ambiguity outside the default grammar."""
from copy import deepcopy
import unittest

from experiments.asr4_cascade_quantity import proposal, apply


def support(number=1):
    prior = [-8.] * 10
    scores = prior.copy()
    scores[number-1] = -4.
    return dict(free=[f"B{number}个。", f"B{number}个。"],
                scores={k: [scores, scores] for k in ("hanzi", "digits")},
                prior={k: [prior, prior] for k in ("hanzi", "digits")})


class QuantityTests(unittest.TestCase):
    def test_no_invented_count(self):
        for number in (1, 2):
            a = support(number)
            b = deepcopy(a)
            b["scores"]["digits"][0][5] = -1.
            key, text, calls = proposal("比个", 850, dict(q17=b, q06=a))
            self.assertEqual((key, text, calls), ("q06", a["free"][0], [{"location": f"b{number}", "count": None}]))

    def test_no_conflicting_order_model_or_weak_evidence(self):
        a = support()
        for models in (dict(q06=a), dict(q06=a, q17=support(2))):
            self.assertIsNone(proposal("比个", 900, models))
        for index in (0, 1):
            bad = deepcopy(a)
            bad["free"][index] = "B1个？"
            self.assertIsNone(proposal("比个", 900, dict(q06=bad, q17=bad)))
        a["scores"]["hanzi"][0][6] = -1.
        self.assertIsNone(proposal("比个", 900, dict(q06=a, q17=a)))

    def test_site_action_and_qualifier_exclusions(self):
        for caption in ("B", "BB", "B一个", "B点", "B区", "别去", "我去B", "比个？", "不要", "比个比个"):
            self.assertIsNone(proposal(caption, 750, dict(q06=support(), q17=support())))
        self.assertIsNone(proposal("比个", 1000, dict(q06=support(), q17=support())))

    def test_requires_requested_row_identity_and_no_leftovers(self):
        head = dict(match="m", id="a", sha256="e"*64, duration_ms=700)
        main = dict(head, text="比个", calls=[])
        probe = dict(head, **support(), task=["quantity", 1, "", ""])
        for bad in ([], [dict(probe, id="b")], [probe, probe]):
            with self.assertRaises(ValueError):
                apply([main], [main], {"q06": bad, "q17": [probe]})
        prior = dict(main, calls=[dict(location="mid", count=1)])
        self.assertEqual(apply([prior], [main], {"q06": [probe], "q17": [probe]}), [prior])
