"""虚构语句，覆盖完整话轮中的游戏术语、交火和队友指令。"""
import unittest

from src.multiasr.turn_terms import resolve_turn
from src.multiasr.pipeline import link_round


def clip(uid, start, speaker, text, calls=(), **kwargs):
    return dict(dict(match="game", source="demo", round=4, id=uid, speaker=speaker, text=text,
                     duration_ms=900, raw_text=text, start_ms=start, onset_ms=start+180,
                     end_ms=start+900, calls=[dict(location=k, count=n) for k, n in calls]), **kwargs)


TEAMS = {"alpha": ["a", "b", "c"], "bravo": ["d", "e"]}


class TurnTests(unittest.TestCase):
    def test_weak_place_only_corrections_of_replies_are_left_for_review(self):
        for raw in ("嗯你啊", "呃那个", "他呢", "哦对的", "好的", "啊他们", "我呀"):
            for place, key in (("中门", "mid_doors"), ("斜坡", "a_ramp"), ("暗道", "dark_path"),
                               ("A大", "long_a"), ("小道", "short_a")):
                row = clip("r", 0, "c", place, [(key, None)], raw_text=raw,
                           before_text=raw, before_calls=[], refinement="domain-report",
                           domain={"lexical": .31, "families": 2})
                result = resolve_turn(row)
                self.assertEqual(result["calls"], [])
                self.assertEqual((result["refinement"], result["text"]), ("domain-review", raw))
                self.assertEqual((result["before_text"], result["before_calls"]), (place, row["calls"]))
                self.assertEqual(resolve_turn(result), result)
                for extra in (dict(domain={"lexical": .71}), dict(calls=[dict(location=key, count=1)]),
                              dict(text=place+place), dict(before_text=place), dict(sound_warning=True),
                              dict(raw_text="他在"+place), dict(domain={}), dict(before_calls=row["calls"])):
                    changed = dict(row, **extra)
                    self.assertEqual(resolve_turn(changed), changed)

    def test_questions_and_self_reports_only_veto_their_own_claims(self):
        for text in ("中门干拉出来了，你有闪吗？", "谁去补枪？中门干拉出来了",
                     "我在B门架狙，中门干拉出来了。", "中门干拉出来了，A门静步摸上来了？"):
            item = clip("r", 0, "a", text)
            self.assertEqual(resolve_turn(item)["calls"], [dict(location="mid_doors", count=None)])
        for raw, selected in (("我进坑了", "进坑了"), ("B门没有压过来", "B门压过来了"),
                              ("B门压过来了？", "B门压过来了"), ("别下坑了", "下坑了")):
            item = clip("r", 0, "a", selected, raw_text=raw)
            self.assertEqual(resolve_turn(item), item)

    def test_combat_reports_and_instructions_are_local_to_their_own_clauses(self):
        for name, place in (("A大", "long_a"), ("小道", "short_a"), ("B门", "b_doors"),
                            ("中路", "mid"), ("X箱", "x_box"), ("沙地", "sand")):
            for suffix, count in (("静步摸过来了", None), ("前顶出来了", None),
                                  ("对面干拉出来了", None), ("那个人大残", None),
                                  ("摸出来俩", 2), ("冲出来了两个", 2), ("拉出来一个", 1),
                                  ("有个半血的", 1), ("有个拿狙的", 1)):
                phrase = name + suffix
                for t in (phrase, "我在警家架狙，" + phrase, phrase + "，你别去警家"):
                    row = clip("r", 0, "a", t)
                    got = resolve_turn(row)
                    self.assertEqual(got["calls"], [dict(location=place, count=count)], t)
                    self.assertEqual(got["raw_text"], t)
                    self.assertEqual(resolve_turn(got), got)
                    self.assertEqual(row["calls"], [])
        row = clip("r", 0, "a", "中门冲出来两个，给个过点烟，B门摸出来一个")
        self.assertEqual(resolve_turn(row)["calls"], [dict(location="mid_doors", count=2),
                                                      dict(location="b_doors", count=1)])

    def test_reports_do_not_promote_equipment_friendly_positions_or_questions(self):
        for text in ("我从A门干拉出来了", "匪家有个鸟狙", "蓝车给我反清闪", "小道丢两个闪",
                     "去帮我补枪", "我们，B门压过来了", "中门那个人是我", "他们压过来了吗",
                     "别从沙地干拉", "A大大残，是我", "小道过点烟", "你前顶出来了？",
                     "给中门过点烟", "中远有一把狙", "B通掉了把狙", "B通拉出来一个闪"):
            row = clip("r", 0, "a", text)
            self.assertEqual(resolve_turn(row), row, text)
        for raw in ("中门听不清", "", None):
            row = clip("r", 0, "a", "中门冲出来两个", raw_text=raw)
            self.assertEqual(resolve_turn(row), row)
        row = clip("r", 0, "a", "A大在架的是我，B门有人", [("long_a", None), ("b_doors", None)])
        self.assertEqual(resolve_turn(row)["calls"], [dict(location="b_doors", count=None)])

    def test_numbered_reports_and_existing_uncertainty_are_protected(self):
        for fields in (dict(refinement="acoustic-review"), dict(refinement="domain-utility"),
                       dict(dialogue={"peer_id": "x"}), dict(enemy_down={"location": "mid"}),
                       dict(calls=[("mid", 2)])):
            row = clip("r", 0, "c", "中路冲出来一个", **fields)
            self.assertEqual(resolve_turn(row), row)

    def test_pit_entry_is_a_contact_only_in_standalone_reports(self):
        for text in ("下坑了。", "进坑了啊", "下大坑了"):
            row = clip("r", 0, "b", text, hint_location="pit", refinement="pit-motion")
            got, = link_round([row], TEAMS)
            self.assertEqual(got["calls"], [dict(location="pit", count=None)])
            self.assertNotIn("hint_location", got)
            self.assertEqual(got["text"], got["raw_text"])
            self.assertEqual(resolve_turn(got), got)
            self.assertEqual(row["calls"], [])
        for text in ("我下坑了", "咱俩进坑了", "别下坑了", "他没下坑了", "进坑了吗", "下坑了？"):
            row = clip("r", 0, "b", text)
            self.assertEqual(resolve_turn(row), row)

    def test_reversed_crossing_is_a_direction_not_a_b_site_count(self):
        for text in ("B 过了，过了。", "B过了", "b过了B过了"):
            row = clip("r", 0, "c", text, [("site_b", None)])
            got, = link_round([row], TEAMS)
            self.assertEqual(got["calls"], [])
            self.assertEqual(got["movement"], dict(side="CT", origin="mid_doors",
                                                   toward="site_b", possible=["sand", "site_b"]))
            self.assertEqual(got["raw_text"], text)
            self.assertEqual(resolve_turn(got), got)
        for text in ("我B过了", "B门过了", "B过了一个", "B过了吗", "B过了？"):
            row = clip("r", 0, "c", text)
            self.assertEqual(resolve_turn(row), row)

    def test_crossing_homophone_preserves_the_literal_source_and_marks_inference(self):
        for text in ("你过了。", "你过了，过了。", "你过了你过了"):
            row = clip("r", 0, "c", text)
            got, = link_round([row], TEAMS)
            self.assertTrue(got["movement"]["inferred"])
            self.assertEqual(got["movement"]["toward"], "site_b")
            self.assertEqual(got["text"], text.replace("你", "B"))
            self.assertEqual(got["calls"], [])
            self.assertEqual((got["before_text"], got["raw_text"]), (text, text))
            self.assertEqual(resolve_turn(got), got)
        for text in ("你过了再扔闪", "你过了？", "等你过了我再拉", "你过了没有", "你过了吗",
                     "你过了吧", "你过了就帮我架", "让你过了", "我给你过了", "你过了中门"):
            row = clip("r", 0, "c", text)
            self.assertEqual(resolve_turn(row), row)
        for fields in (dict(raw_text="你过了？"), dict(duration_ms=3200), dict(raw_text="你过了再给")):
            row = clip("r", 0, "c", "你过了", **fields)
            self.assertEqual(resolve_turn(row), row)

    def test_sniper_then_separate_landmark_has_no_invented_exact_count(self):
        for text, first, second in (("中路狙，B 通。", "mid", "b_tunnels"),
                                    ("A 大有狙！警家", "long_a", "ct_spawn"),
                                    ("中门鸟狙、A小", "mid_doors", "short_a")):
            row = clip("r", 0, "c", text, [(first, None)])
            got, = link_round([row], TEAMS)
            self.assertEqual(got["calls"], [dict(location=k, count=None) for k in (first, second)])
            self.assertEqual(got["sniper_location"], first)
            self.assertEqual(resolve_turn(got), got)
            self.assertEqual(len(row["calls"]), 1)
        for text, key in (("中路狙B通", "mid"), ("中路狙，去B通", "mid"), ("我中路狙，B通", "mid"),
                          ("中路狙，B通？", "mid"), ("中路狙，B通没了", "mid"),
                          ("中路狙，B通一个", "mid"), ("中路狙，B通，A小", "mid"),
                          ("中门狙，X箱", "mid_doors"), ("B通狙，B一", "b_tunnels")):
            row = clip("r", 0, "c", text, [(key, None)])
            self.assertEqual(resolve_turn(row), row)
        numbered = clip("r", 0, "c", "中路狙，B 通。", [("mid", 2)])
        self.assertEqual(resolve_turn(numbered), numbered)
