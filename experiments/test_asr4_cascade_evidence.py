"""Synthetic examples for optional post-selection location recovery."""
import unittest

from experiments.asr4_cascade_evidence import refine


class EvidenceTests(unittest.TestCase):
    def test_qualified_pair_preserves_count_and_text(self):
        text = "中路区，A小俩。"
        views = {"q17-team": text, "small-E": "中路局，A小俩。"}
        self.assertEqual(refine(text, 1350, views), ("zone", "primary", text, [
            {"location": "mid", "count": None}, {"location": "short_a", "count": 2}]))
        views["small-E"] = "中路局，A小一个。"
        self.assertIsNone(refine(text, 1350, views))

    def test_whole_zone_agreement(self):
        views = {"q06-terms": "沙地区。", "q17-team": "沙地区"}
        why, key, text, calls = refine("伤地区。", 1200, views)
        self.assertEqual(why, "zone-agreement")
        self.assertEqual(text, views[key])
        self.assertEqual(calls, [{"location": "sand", "count": None}])

    def test_one_checkpoint_cannot_outvote(self):
        views = {k: "沙地区" for k in ("q06-terms", "q06-map", "q06-pad", "q06-slow",
                                     "small-floor", "turbo-floor")}
        self.assertIsNone(refine("伤地区。", 850, views))
        views["small-E"] = "沙地区？"
        self.assertIsNone(refine("伤地区。", 850, views))

    def test_short_bare_view_needs_other_models(self):
        views = {"q17-team": "岩中路", "q06-terms": "小中路", "small-E": "中路。"}
        self.assertEqual(refine("岩中路", 890, views),
                         ("bare-view", "small-E", "中路。", [{"location": "mid", "count": None}]))
        del views["small-E"]
        self.assertIsNone(refine("岩中路", 890, views))
        views["q06-map"] = "中路"
        self.assertIsNone(refine("岩中路", 890, views))

    def test_shortening_cannot_erase_intent(self):
        for word in "我你给别没去走封看守扔绕向盯下过两烟包":
            text = word + "中路"
            views = {"q17-team": text, "q06-terms": "小中路", "small-E": "中路"}
            self.assertIsNone(refine(text, 850, views), text)
        views = {"q17-team": "岩中路", "q06-terms": "小中路", "small-E": "中路"}
        self.assertIsNone(refine("岩中路？", 850, views))

    def test_repeated_arrival_keeps_literal_candidate(self):
        text = "小的来了，小的来了。"
        views = {"q06-pad": "小道来了，小道来了。", "turbo-map": "小道来了小道来了"}
        why, key, caption, calls = refine(text, 1550, views)
        self.assertEqual((why, caption), ("arrival-agreement", views[key]))
        self.assertEqual(calls, [{"location": "short_a", "count": None}])
        for protected in ("小的来了", "小的上了，小的上了", "小的来了？小的来了？", "你们来了你们来了"):
            self.assertIsNone(refine(protected, 1400, views))

    def test_no_site_or_floor_inference(self):
        for original in ("B", "BB", "比一区", "B一把狙", "B一个", "B2有人", "B1层"):
            views = {"q17-team": "B1区", "small-E": "B1区", "q06-pad": "B1区"}
            self.assertIsNone(refine(original, 900, views), original)

    def test_never_replace_prior_report(self):
        for original in ("A小两个", "沙地一个", "小道小道", "B通，A小"):
            views = {"q06-terms": "沙地区", "q17-team": "沙地区"}
            self.assertIsNone(refine(original, 960, views))

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            refine("中路区", 0, {})
