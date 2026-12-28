"""Synthetic text-only regression cases for the supplementary team convention."""
import unittest

from experiments.asr4_team import mentions, parse_team, visible_locations
from src.nlu.parser import CallParser


class TeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aliases = CallParser().aliases

    def check(self, text, *pairs):
        expected = [{"location": loc, "count": count} for loc, count in pairs]
        self.assertEqual(parse_team(text), expected, text)

    def test_every_alias_in_report_and_non_report_contexts(self):
        for name, loc in self.aliases.items():
            self.check(name, (loc, None))
            self.check(name + "两个", (loc, 2))
            self.check(name + "一把狙", (loc, None))
            for phrase in (name + "吗", name + "没抢", name + "一个烟", "我去" + name,
                           name + "，来颗烟", "可能，" + name + "有人", "看" + name):
                self.check(phrase)

    def test_adjacent_different_aliases_in_both_orders(self):
        for first, a in self.aliases.items():
            for second, b in self.aliases.items():
                if a != b:
                    self.check(first + second, (a, None), (b, None))

    def test_mentions_keep_order_repeats_and_non_report_names(self):
        text = "A大没抢，帮我看B洞，B通有人吗？"
        self.assertEqual(list(mentions(text)), ["long_a", "b_tunnels", "b_tunnels"])
        self.assertEqual(visible_locations(text), {"long_a", "b_tunnels"})
        self.check(text)
        self.assertEqual(list(mentions("B进了，B，小道包点")), ["site_b", "site_b", "short_a", "site_a"])
        self.assertEqual(visible_locations("B12有人"), set())

    def test_repeats_collapse_by_location_across_aliases(self):
        self.check("B洞小道匪口平台，B通A小中路A平台", ("b_tunnels", None),
                   ("short_a", None), ("mid", None), ("a_platform", None))
        self.check("B1 B2，B1 B2", ("b1", None), ("b2", None))
        self.check("沙地警家，砂地", ("sand", None), ("ct_spawn", None))
        self.check("B包，额，B2B2，B通！", ("site_b", None), ("b2", None), ("b_tunnels", None))
        self.check("Ａ 大 門、Ａ大！Ａ大門", ("long_doors", None), ("long_a", None))

    def test_fillers_short_forms_and_side_specific_sites(self):
        self.check("哎呀B洞啊，额，小道哦", ("b_tunnels", None), ("short_a", None))
        self.check("唉，卧槽，油桶啊", ("barrels", None))
        self.check("中！斜坡，X箱的", ("mid", None), ("a_ramp", None), ("x_box", None))
        self.check("台，台，台上台上", ("a_platform", None))
        self.check("小道包点小道包点", ("short_a", None), ("site_a", None))
        self.check("B小道包点", ("short_b", None), ("site_b", None))
        self.check("B1层包点", ("b1", None), ("site_b", None))
        for text in ("B", "BB", "哎，B呀", "Ｂ進了"):
            self.check(text, ("site_b", None))

    def test_floor_digits_and_classifiers_do_not_compete(self):
        self.check("Ｂ １ ２个，B2 １人", ("b1", 2), ("b2", 1))
        self.check("B1层2人B2层1人", ("b1", 2), ("b2", 1))
        self.check("B二层B1层B一层", ("b2", None), ("b1", None))
        self.check("B一把狙B2", ("site_b", None), ("b2", None))
        self.check("B1层1把狙", ("b1", None))
        self.check("B一个人", ("site_b", 1))
        self.check("B12有人")

    def test_explicit_numbers_are_local_and_never_added(self):
        self.check("中路俩，A小狙", ("mid", 2), ("short_a", None))
        self.check("两个A大一个B1", ("long_a", 2), ("b1", 1))
        self.check("两个中小道来了", ("mid", 2), ("short_a", None))
        self.check("A大两个B1", ("long_a", 2), ("b1", None))
        self.check("B1，B2，B1俩", ("b1", 2), ("b2", None))
        self.check("B1两个，B1三个", ("b1", None))
        self.check("小道俩，A小，A小两人", ("short_a", 2))

    def test_detached_quantity_needs_an_unambiguous_local_anchor(self):
        self.check("中路，俩", ("mid", 2))
        self.check("B1，两个", ("b1", 2))
        self.check("沙地警家，两个", ("sand", None), ("ct_spawn", None))
        self.check("中门。两个", ("mid_doors", None))
        self.check("A大", ("long_a", None))
        self.check("两个")

    def test_weapons_health_and_approximation_are_presence_only(self):
        self.check("沙地一把狙，中路两把狙", ("sand", None), ("mid", None))
        self.check("A小狙，B通有狙", ("short_a", None), ("b_tunnels", None))
        self.check("A门残血，B门一滴", ("long_doors", None), ("b_doors", None))
        self.check("中门至少一个，B2两三个人", ("mid_doors", None), ("b2", None))

    def test_existing_explicit_reports_and_repaired_names_keep_their_order(self):
        self.check("小道来了，B进了", ("short_a", None), ("site_b", None))
        self.check("B进了A小上了", ("site_b", None), ("short_a", None))
        self.check("中门摸烟出了，B门在架枪", ("mid_doors", None), ("b_doors", None))
        self.check("中门莫烟出了", ("mid_doors", None))
        self.check("我在中门看到两名", ("mid_doors", 2))
        self.check("A大没人沙地两个", ("sand", 2))
        self.check("小道具，小道具，B通", ("short_a", None), ("b_tunnels", None))
        self.check("三名飞客，B1", ("mid", 3), ("b1", None))
        self.assertEqual(visible_locations("三名飞客，B1"), {"b1"})

    def test_negation_questions_and_uncertainty(self):
        for text in (
            "A大没抢", "A大，没抢", "B门，没人", "B2没见", "A小，清了", "A大，空的",
            "B进了吗", "B进了？", "A大，B1吗", "A大有人，吗", "小道能上", "B门有人吧",
            "小道可能还有", "A小好像有人", "可能，A大有人", "B1或者A小", "应该去B洞",
        ):
            self.check(text)
        self.check("A大有人吗？B门俩", ("b_doors", 2))
        self.check("可能，A大有人！中路", ("mid", None))
        self.check("A大，没人，B门有人", ("b_doors", None))
        self.check("中门两个，可能，A大有人", ("mid_doors", 2))
        self.check("B门狙，给我一把")

    def test_friendly_actions_and_equipment_requests(self):
        for text in (
            "我B进了", "我去，A小来了", "我去A大", "我们推B通", "你去B1", "咱们小道来了",
            "看B通，B通", "去A大，A大", "转点，B通", "集合，B门", "帮我架B1",
            "A大，来颗烟", "A大，补个烟", "A大，有烟", "小道，有闪", "B1，B1快烟",
            "中路，两个烟", "B门快烟", "B门狙，给我", "A小狙给我", "B2有AK捡",
            "沙地那把狙给我", "B门一把枪", "B2上来个烟", "B通，给个闪",
        ):
            self.check(text)

    def test_fragments_do_not_invent_locations(self):
        for text in ("", "   ", "来了", "有人", "两个人", "一把狙", "B平台", "中间",
                     "包点", "杀敌两名", "小道具", "B通区", "两个中文", "middle有人"):
            self.check(text)

    def test_repeated_repairs_need_local_evidence(self):
        self.check("BB一BB一", ("b1", None))
        self.check("AA大AA大", ("long_a", None))
        self.check("B门海点两人，B门海点两人", ("b_doors", 2))
        self.check("B门海点两人B门海点两人", ("b_doors", 2))
        self.assertEqual(parse_team("BB一BB一", repeated_repairs=False), [])
        self.assertEqual(parse_team("B门海点两人，B门海点两人", repeated_repairs=False), [])
        for phrase in ("B门海点两人", "B门还差一个，B门还差一个", "BB二",
                       "中门海点一个烟，中门海点一个烟", "我B2海点一个，我B2海点一个",
                       "A小海点两个，A小海点两个？", "B2海点一个，B2海点两个"):
            self.check(phrase)


if __name__ == "__main__":
    unittest.main()
