"""Invented captions for the optional Dust II reporting rules."""
import unittest

from experiments.asr4_candidates import parse_candidate
from src.nlu.parser import parse_calls


class CandidateTests(unittest.TestCase):
    def check(self, text, *pairs):
        self.assertEqual(parse_candidate(text), [
            {"location": place, "count": count} for place, count in pairs
        ], text)

    def test_retains_existing_rules_and_numbered_names(self):
        for text in (
            "", "A大两名，B1有人", "Ｂ１ ２个，B2 1人", "A小狙，B通一把狙",
            "小道来了，小道来了", "B进了", "B门没人沙地两个", "有人在平台",
            "中门两名，先别动，中门两名", "A大一个，A大两个", "我在中门看到两名",
        ):
            self.assertEqual(parse_candidate(text), parse_calls(text), text)

    def test_prefixes_numbered_mid_and_mixed_reports(self):
        self.check("哎呀，中三人！还有个油桶的", ("mid", 3), ("barrels", 1))
        self.check("两名中", ("mid", 2))
        self.check("B洞两个中门人多", ("b_tunnels", 2), ("mid_doors", None))
        self.check("A门两人B门冲进来了", ("long_doors", 2), ("b_doors", None))
        self.check("Ｂ门还有个人，A小上来个", ("b_doors", 1), ("short_a", 1))

    def test_motion_and_descriptions(self):
        self.check("小島冲上来了", ("short_a", None))
        self.check("狗洞摸烟出了，B门在架枪", ("dog_hole", None), ("b_doors", None))
        self.check("中路有个下包的", ("mid", None))
        self.check("Ａ小顶了Ａ小", ("short_a", None))
        self.check("B1还顶个B1还顶个", ("b1", 1))

    def test_sniper_substitutions_require_context(self):
        self.check("B门区，B通区", ("b_doors", None), ("b_tunnels", None))
        self.check("B通机! B通机!", ("b_tunnels", None))
        self.check("中路具中路具", ("mid", None))
        self.check("沙底一把鞠", ("sand", None))
        self.check("閉門局A大两名", ("b_doors", None), ("long_a", 2))
        self.check("B通、B通区", ("b_tunnels", None))
        for phrase in ("B通区", "A小区", "小道具", "中路机", "小道具？小道具", "B通机没了",
                       "小道具，B门狙给我"):
            self.check(phrase)

    def test_no_enemy_from_generic_names_noises_and_uncertainty(self):
        for phrase in (
            "A小A小A小", "B", "中", "警家，蓝车", "B2有", "有烟吗", "两个烟雾",
            "两个中文", "一个不动", "两个钟", "五个手机", "两个包匪", "B12有人",
            "中路没人", "中路人多吗", "B门顶了？", "我中路顶了", "咱们B洞冲上来了",
            "小道应该进来了", "A小可能人多", "帮我架小道", "你去B通顶了",
            "有个中门烟", "中路在架枪吗", "警家没架狙", "B2上来个烟", "A点一把枪",
            "杀敌两名", "我去B1了", "小道能上", "B通快烟", "B点给我一把狙",
        ):
            self.check(phrase)

    def test_vowel_relaxation_requires_people_count_and_common_initial(self):
        self.check("三名飞客", ("mid", 3))
        self.check("飞客")
        self.check("飞客来了")
        self.check("三个飞鹅")


if __name__ == "__main__":
    unittest.main()
