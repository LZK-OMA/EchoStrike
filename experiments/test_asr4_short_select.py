"""Synthetic regression cases for complete captions, no real recordings."""
import unittest

from experiments.asr4_short_parse import parse_short
from experiments.asr4_short_select import choose_index, recurring
from experiments.asr4_team import parse_team


def locations(text):
    return [(c["location"], c["count"]) for c in parse_short(text)]


class ShortParsingTests(unittest.TestCase):
    def test_qualified_places(self):
        for text, location in (("B一区", "b1"), ("B2区！", "b2"), ("小道上", "short_a"),
                               ("平台上", "a_platform"), ("斜坡上", "a_ramp")):
            with self.subTest(text=text):
                self.assertEqual(locations(text), [(location, None)])

    def test_player_description_needs_repeated_floor_after_negation(self):
        self.assertEqual(locations("B二没见B二有个背包的"), [("b2", None)])
        self.assertEqual(locations("B一没看到B1有个架枪的"), [("b1", None)])
        for text in ("B1没见B2有个拿狙的", "B2没见", "B1没见有个拿狙的", "B1没见B1有个丢包的？"):
            self.assertEqual(locations(text), [], text)

    def test_repeated_presence_is_scoped(self):
        self.assertEqual(locations("B二有，B二有，"), [("b2", None)])
        self.assertEqual(locations("B1有B1有"), [("b1", None)])
        for text in ("B1有", "B1有？B1有？", "B2有B1有", "B2有烟B2有烟", "好像B1有B1有"):
            self.assertEqual(locations(text), [], text)

    def test_classifier_is_not_a_floor(self):
        self.assertEqual(locations("B一个"), [("site_b", 1)])
        self.assertEqual(locations("B一把狙"), [("site_b", None)])
        self.assertEqual(locations("B"), [("site_b", None)])
        self.assertEqual(locations("B1个B1个"), [])

    def test_do_not_override_team_reports(self):
        for text in ("B2层，B1层", "B洞小道", "B一一个", "B进了", "沙地一把狙", "中路俩", "A小一个B1一个"):
            self.assertEqual(parse_short(text), parse_team(text))

    def test_tactics_and_questions(self):
        for text in ("我去B1区", "B1区吗", "B2区？", "别去B1区", "小道上没见", "给我B2区烟",
                     "平台上没人", "可能B1区", "我在B1区", "B1区或者B2区", "小道上？"):
            self.assertEqual(locations(text), [], text)


class ShortSelectionTests(unittest.TestCase):
    def test_floor_word_requires_two_matching_views(self):
        self.assertTrue(recurring("B层B层", "B2，B2"))
        self.assertFalse(recurring("BB", "B1B1"))
        self.assertEqual(choose_index("B层B层", ["B2，B2"], 1000), -1)
        self.assertEqual(choose_index("B层B层", ["B2B2", "B2，B2"], 1000), 0)
        self.assertEqual(choose_index("B层B层", ["B2B2", "B2B2", "B1B1"], 1000), -1)

    def test_repetition_in_primary_and_alternative(self):
        self.assertTrue(recurring("标有，标有", "B2有，B2有"))
        self.assertFalse(recurring("标有", "B2有B2有"))
        self.assertFalse(recurring("标有标有", "B2有B2有？"))
        self.assertEqual(choose_index("标有标有", ["B2有，B2有"], 1200), 0)

    def test_keep_letter_and_ambiguous_classifiers(self):
        for old, candidate in (("B", "B1"), ("B", "B2层"), ("BB", "B1个B1个"),
                               ("比一个", "B1个"), ("比一把狙", "B1把狙"), ("", "B1层")):
            self.assertEqual(choose_index(old, [candidate] * 3, 800, limit=1), -1)
        self.assertEqual(choose_index("BB", ["B1"], 850), 0)

    def test_never_switch_floors_or_lose_a_count(self):
        for old, candidate in (("B1", "B2"), ("B2有人", "B1有人"), ("A小一个", "A小两个B1"),
                               ("A小一个", "B1"), ("A小", "A大B2")):
            self.assertEqual(choose_index(old, [candidate] * 2, 900, limit=1), -1)
        self.assertEqual(choose_index("A小一个", ["A小一个B1"], 900), 0)

    def test_no_unsafe_override(self):
        for old in ("B在哪？", "我去B", "给我闪", "别上来一个", "好像是", "没有", "自己人", "去守"):
            self.assertEqual(choose_index(old, ["B2层", "B2层", "小道", "小道"], 900, limit=1), -1)
        self.assertEqual(choose_index("我去没见", ["B二没见B二有个背包的"], 850, limit=1), -1)

    def test_short_consensus_boundary_and_order(self):
        self.assertEqual(choose_index("来VD", ["L位的"], 999), -1)
        self.assertEqual(choose_index("来VD", ["L位的", "L位的。"], 999), 0)
        self.assertEqual(choose_index("来VD", ["L位的"] * 2, 1000), -1)
        self.assertEqual(choose_index("来VD", ["L位的"] * 2, 999, agreement_limit=.35), -1)
        self.assertEqual(choose_index("小大，小大", ["小道，小道"], 950), 0)

    def test_disable_each_route(self):
        self.assertEqual(choose_index("BB", ["B1"], 850, floors=False), -1)
        self.assertEqual(choose_index("小大，小大", ["小道，小道"], 850, short=False), -1)
        self.assertEqual(choose_index("有假吗？", ["有甲吗？"], 850), 0)
        self.assertEqual(choose_index("有假吗？", ["有甲吗？"], 850, spelling=False), -1)

    def test_prompt_loops_and_damaged_text(self):
        for value in ("B1" * 5, "B1�", "B1B2中路警家沙地", "B2" * 40):
            self.assertEqual(choose_index("比比", [value], 850, limit=1), -1)

    def test_invalid_arguments(self):
        for options in ({"limit": -1}, {"agreement_limit": 1.1}):
            with self.assertRaises(ValueError):
                choose_index("B", ["B1"], 500, **options)
        with self.assertRaises(ValueError):
            choose_index("", [], 0)
