import unittest

from src.multiasr.clauses import interpret
from src.multiasr.review import ReviewRegions, ReviewVerifier


def make(text, *initial, other=None):
    row = dict(text=text, calls=[dict(location=k, count=n) for k, n in initial],
               raw_text=text, duration_ms=2300, speaker="p", round=5, onset_ms=250)
    return interpret(row, {"q06-terms": text, "q17-team": text if other is None else other})


def calls(row):
    return [(p["location"], p["count"]) for p in row["calls"]]


def bind(row, sides, verified=True):
    match = dict(teams={"a": ["p"]}, sample_ms=125, sync={"verified": verified},
                 rounds=[dict(round=5, start_ms=0, end_ms=500)])
    frames = [dict(time=125*i, players={"p": dict(side=s)}) for i, s in enumerate(sides)]
    verifier = ReviewVerifier(match, ReviewRegions.load(), {5: frames})
    return verifier.bind_home(row)


class ClauseTests(unittest.TestCase):
    def test_friendly_short_orders_and_independent_contacts(self):
        for s in ("我让他去中门", "我带他去中门", "我跟着他去A小", "我们派一个人去A小",
                  "A大来一个人接我", "B门来一个替我", "我们俩，打B了", "队友，转B了"):
            self.assertFalse(calls(bind(make(s), ["CT"]*5)), s)
        for s, key, n in (("警家一个，我叫他们去B门", "ct_spawn", 1),
                          ("留一个人在A小，B通两个", "b_tunnels", 2),
                          ("他去中门了", "mid_doors", None), ("对面留一个在A小", "short_a", 1),
                          ("A大来了一个", "long_a", 1), ("A大一个，我在中门", "long_a", 1)):
            self.assertEqual(calls(make(s)), [(key, n)], s)

    def test_team_claims_retract_only_local_actions(self):
        for text, key in (("你看A小，警家有两个自己人", "ct_spawn"), ("中路有两个队友", "mid"),
                          ("A大两个都是自己人", "long_a"), ("A大脚步，是我", "long_a")):
            self.assertFalse(calls(make(text, (key, 2))), text)
            self.assertFalse(make(text).get("sound_warning"), text)
        text = "A大爆闪，我丢的，B门两个"
        self.assertEqual(calls(bind(make(text), ["CT"]*5)), [("b_doors", 2)])
        other = make("A大爆闪", other="我给A大爆闪")
        self.assertFalse(calls(bind(other, ["CT"]*5)))
        self.assertEqual(calls(bind(make("A大爆闪，我给烟"), ["CT"]*5)), [("long_a", None)])

    def test_confirmed_count_is_local_and_requires_agreement(self):
        text = "中门三个，警家一个，我确认中门只有两个人"
        self.assertEqual(calls(make(text, ("mid_doors", 3))), [("mid_doors", 2), ("ct_spawn", 1)])
        self.assertEqual(calls(make("两个A门一个，我确认A门只有一个人")), [("long_doors", 1)])
        self.assertEqual(calls(make("A小两个，不对，A小只有一个人")), [("short_a", 1)])
        repeated = make("A大两个，不对，A大只有一个人", ("long_a", 2), ("long_a", 1))
        self.assertEqual(calls(repeated), [("long_a", 1)])
        self.assertNotIn(("mid_doors", 2), calls(make(text, other=text.replace("两个人", "三个人"))))
        for text in ("我确认A门只有一个人吗", "警家只有一个烟", "你要去中门只有一个人"):
            self.assertFalse(calls(make(text)), text)

    def test_derived_calls_are_recomputed_on_side_change(self):
        for name, text, ct, attacker in (("flash-side", "A大爆闪。", [("long_a", None)], []),
                                         ("home-report", "我们家两个。", [("ct_spawn", 2)], [("t_spawn", 2)])):
            row = dict(text=text, speaker="p", calls=[], onset_ms=250, round=5, refinement=name)
            first = bind(row, ["CT"]*5)
            self.assertEqual(calls(first), ct)
            self.assertEqual(calls(bind(first, ["T"]*5)), attacker)
            self.assertEqual(calls(first), ct)
            self.assertEqual(calls(bind(first, ["CT"]*5, verified=False)), [])

    def test_pair_uses_only_speech_already_finished_by_the_end_of_this_clip(self):
        from src.multiasr.rapid_calls import link_radio

        first = dict(match="demo", round=1, source="demo", speaker="a", text="警家，小道",
                     calls=[dict(location="ct_spawn", count=2), dict(location="short_a", count=1)],
                     start_ms=0, onset_ms=100, end_ms=2300, duration_ms=2300)
        second = dict(first, start_ms=1200, onset_ms=1300, end_ms=2100, duration_ms=900, speaker="b",
                      text="你家小道你家小道", refinement="pair-review", calls=[])
        teams = dict(alpha=["a", "b"], bravo=["c"])
        self.assertEqual(link_radio([first, second], teams)[1], second)
        for end in (900, 1650):
            done = dict(first, end_ms=end, duration_ms=end)
            self.assertEqual(calls(link_radio([done, second], teams)[1]), [("ct_spawn", None), ("short_a", None)])

    def test_incomplete_commands_and_independent_move_clauses(self):
        for alternate in ("我们全A", "先别全A", "我让他们转A了", "A白给了", "他没去A"):
            self.assertFalse(bind(make("全A", other=alternate), ["CT"]*5)["calls"], alternate)
        for alternate in ("打闭了", "打B了，A大白给了", "打B了"):
            for side, expected in (("CT", [("site_b", None)]), ("T", [])):
                self.assertEqual(calls(bind(make("打B了", other=alternate), [side]*5)), expected)
        for s in ("我们两个退回来打B了", "你们退回来别去B", "我们刚刚全在B"):
            self.assertEqual(calls(bind(make(s), ["CT"]*5)), [], s)
        s = "中门一个你先退回来全B"
        self.assertEqual(calls(bind(make(s), ["CT"]*5)), [("mid_doors", 1), ("site_b", None)])
        self.assertEqual(calls(bind(make(s), ["T"]*5)), [("mid_doors", 1)])

    def test_abbreviated_reports_do_not_steal_the_next_count(self):
        for s, expected in (
                ("小道一", [("short_a", 1)]),
                ("警家一个，小道一", [("ct_spawn", 1), ("short_a", 1)]),
                ("俩中一小", [("mid", 2), ("short_a", 1)]),
                ("小道掉一个还有一个A大出了", [("short_a", 1), ("long_a", None)]),
                ("中路狙一枪，两个", [("mid", 2)]),
                ("B通左边，两人", [("b_tunnels", 2)]),
                ("A小，一个，过点烟", []),
                ("你帮我看一下，A大，一个", []),
                ("我们俩中一小", [])):
            self.assertEqual(calls(make(s)), expected, s)
        self.assertEqual(calls(make("A大有一把狙", other="A大有1把狙")), [("long_a", None)])
        self.assertEqual(calls(make("中路狙1枪，两个", other="中路狙一枪两个人")), [("mid", 2)])

    def test_count_correction_must_be_explicit_and_consistent(self):
        text = "中门一个，不对，是两个"
        self.assertEqual(calls(make(text, ("mid_doors", 1))), [("mid_doors", 2)])
        self.assertEqual(calls(make(text, ("mid_doors", 1), other="中门一个")), [("mid_doors", 1)])
        self.assertEqual(calls(make("小道小道", other="你看小道")), [])

    def test_sound_warning_follows_the_reported_location(self):
        for other in ("没听到警家有脚步", "没看见警家有人", "听不见警家脚步", "你先听警家脚步",
                      "警家脚步是我", "警家的脚步是队友", "警家脚步是自己人", "警家有脚步吗",
                      "警家别走路", "帮我听一下警家脚步"):
            for sep in ("", "，"):
                text = other + sep + "A小一个"
                item = make(text, ("ct_spawn", None))
                self.assertEqual(calls(item), [("short_a", 1)], text)
                self.assertFalse(item.get("sound_warning"), text)
        for text in ("我听见警家有脚步，A小一个", "警家走路，A小一个", "警家有人在走路，A小一个"):
            item = make(text, ("ct_spawn", None), ("short_a", 1))
            self.assertTrue(item["sound_warning"], text)
            self.assertEqual(item["sound_locations"], ["ct_spawn"])
        self.assertEqual(make("警家和A小都有脚步")["sound_locations"], ["ct_spawn", "short_a"])

    def test_smoke_at_a_named_place_does_not_create_a_second_call(self):
        for text in ("警家烟里有两个", "警家烟后两人", "警家烟雾后面还有两个人", "警家烟边上两名"):
            self.assertEqual(calls(make(text + "，你看A小")), [("ct_spawn", 2)], text)
        for text in ("你看警家烟里", "警家烟里有人吗", "警家烟里没人", "警家烟散了",
                     "警家烟后有个闪", "我给警家一个烟", "你去搜警家烟里", "烟里有一个"):
            self.assertEqual(calls(make(text)), [], text)

    def test_door_car_and_outer_directions(self):
        for suffix in ("外", "外面", "边上", "右边", "里面"):
            a = "A门" + suffix
            self.assertEqual(calls(make("你守小道，" + a + "有两人")), [("long_doors", 2)])
            for bad in ("没人", "没有人", "有个烟", "一颗闪", "一个过点烟"):
                self.assertFalse(calls(make(a + bad, ("long_doors", 1))), a + bad)
        self.assertEqual(calls(make("A门外黄车一个", ("long_doors", None))), [("yellow_car", 1)])
        self.assertEqual(calls(make("A门外两个，黄车一个")), [("long_doors", 2), ("yellow_car", 1)])
        self.assertEqual(calls(make("我在A门外黄车蹲着", ("long_doors", None), ("yellow_car", None))), [])
        self.assertEqual(calls(make("你守A门外，黄车来了")), [("yellow_car", None)])
        self.assertEqual(calls(make("你看中门X箱两个")), [("x_box", 2)])
        self.assertEqual(calls(make("中门没人X箱有狙")), [("x_box", None)])
        self.assertFalse(calls(make("你去中门X箱后", ("x_box", None))))

    def test_grenades_are_not_player_counts(self):
        for place, key in (("A门", "long_doors"), ("中路", "mid"), ("B通", "b_tunnels")):
            for item in ("有个烟", "两个反闪", "有一个过点烟", "一颗火", "有个雷", "还有个闪"):
                self.assertFalse(calls(make(place + item, (key, 1))), (place, item))
                self.assertEqual(calls(make(place + item + "，警家一个")), [("ct_spawn", 1)])
            for action in ("上来", "出来", "到了", "压了", "进来", "回来", "过来", "上来了", "跳了"):
                self.assertEqual(calls(make(place + action + "两个，你守警家")), [(key, 2)], action)
            self.assertFalse(calls(make("你去" + place + "补两个闪")))

    def test_warning_scope_and_report_after_a_pause(self):
        for label, key in (("B一", "b1"), ("A小", "short_a"), ("中门", "mid_doors")):
            for s in ("烟顶了，" + label + "小心", "烟被顶了" + label + "，注意",
                      "没有没有，" + label, f"出{label}了，出{label}了"):
                self.assertEqual(calls(make(s)), [(key, None)], s)
            for s in ("烟顶了，小心" + label, "没有" + label, "没有没有" + label + "的脚步",
                      "没有没有，" + label + "吗？", f"我出{label}了，我出{label}了"):
                self.assertEqual(calls(make(s)), [], s)
        self.assertFalse(calls(make("B是把狙")))
        self.assertEqual(calls(make("B一是把狙")), [("b1", None)])
        self.assertEqual(calls(make("B点有狙")), [("site_b", None)])

    def test_adjacent_contacts_and_order_without_commas(self):
        for s in ("A小一个中门两个你看B门", "一个A小两个中门，你去搜B门", "一个A小，两个中门，先别去B门"):
            self.assertEqual(calls(make(s)), [("short_a", 1), ("mid_doors", 2)], s)

    def test_assignment_bare_site_and_number_boundary(self):
        for prefix in ("你盯B一", "我在B一", "我架B一", "你看一下B一", "B一没人"):
            for sep in ("", "，"):
                for left, n in (("小道还有一个", 1), ("两个小道", 2), ("小道有脚步", None),
                                ("还有一个在小道", 1), ("对面在小道", None)):
                    for i in range(3):
                        pieces = [left, "中门两个"]
                        pieces.insert(i, prefix)
                        s = sep.join(pieces)
                        self.assertEqual(calls(make(s)), [("short_a", n), ("mid_doors", 2)], s)
        for command in ("你看一下中远我在L位", "别去中远我架L位", "小心中门你盯X箱",
                        "你看B通我守B一", "我在中门你去X箱"):
            self.assertFalse(calls(make(command)), command)

    def test_unmarked_orders_must_not_erase_the_previous_report(self):
        for s in ("警家一个我架中远", "我在中路对面在警家一个", "警家一个你盯中门"):
            self.assertEqual(calls(make(s)), [("ct_spawn", 1)], s)

    def test_local_negation_question_and_instruction(self):
        for s in ("你去搜暗道，小道有脚步，别上A大", "小道有脚步，暗道有人吗？",
                  "先封B门烟，小道有脚步，中门没人", "小道有脚步你先退", "我们去A大，小道有脚步"):
            self.assertEqual(calls(make(s)), [("short_a", None)], s)
        self.assertEqual(calls(make("别去中路，小道来了", ("mid", None))), [("short_a", None)])

    def test_scope_refinement_and_separate_groups(self):
        for s, broad, child in [("B通，B一来了", "b_tunnels", "b1"), ("中门，X箱后", "mid_doors", "x_box"),
                                ("中远，L位一个", "top_mid", "l_corner")]:
            output = make(s, (broad, None))
            self.assertEqual(calls(output), [(child, 1 if s.endswith("一个") else None)])
            self.assertEqual(output["raw_text"], s)
            self.assertEqual(output["before_calls"], [dict(location=broad, count=None)])
        self.assertEqual(calls(make("B通两个，B一一个")), [("b_tunnels", 2), ("b1", 1)])
        self.assertEqual(calls(make("中门和X箱后")), [("mid_doors", None), ("x_box", None)])

    def test_questions_about_actions_and_questions_about_contacts(self):
        for s in ("A大有脚步要不要退？", "A大有人怎么打？", "A大出了你能给我一颗闪吗？"):
            self.assertEqual(calls(make(s)), [("long_a", None)], s)
        self.assertEqual(calls(make("A大两个中门一个还去吗？")), [("long_a", 2), ("mid_doors", 1)])
        for s in ("A大有人吗？", "如果A大有人怎么办？", "你去A大一个人能不能看住？",
                  "万一A大出了怎么办？", "A大有把狙能帮我捡吗？", "A大脚步是你吗？"):
            self.assertEqual(calls(make(s)), [], s)

    def test_counts_stay_with_their_place(self):
        self.assertEqual(calls(make("B门狙B包一个")), [("b_doors", None), ("site_b", 1)])
        self.assertEqual(calls(make("B一有一个中路很多")), [("b1", 1), ("mid", None)])
        self.assertEqual(calls(make("中门两个，中门两个")), [("mid_doors", 2)])
        self.assertEqual(calls(make("小道有人", other="小道两个人")), [("short_a", None)])
        self.assertNotIn(("mid", 1), calls(make("中路一个", other="中路两个")))

    def test_count_direction_survives_an_unrelated_leading_command(self):
        for a, b, place, second in (("警家", "蓝车", "ct_spawn", "blue_car"),
                                    ("小道", "中门", "short_a", "mid_doors"),
                                    ("A大", "大坑", "long_a", "pit")):
            for sep in ("", "，"):
                for prefix in ("别上B门", "我去B门", "B门没人", "你看B门", "守住B门", "B门掉了一个"):
                    for report in (f"两个{a}{sep}一个{b}", f"{a}两个{sep}{b}一个"):
                        s = prefix+sep+report
                        self.assertEqual(calls(make(s)), [(place, 2), (second, 1)], s)

    def test_explicit_distributions_and_totals_are_different(self):
        for sep in ("，", "、", "和", ""):
            pair = "小道"+sep+"B门"
            for ending in ("各两个", "各有两个人"):
                self.assertEqual(dict(calls(make("对面"+pair+ending+"，你看中门"))),
                                 {"short_a": 2, "b_doors": 2})
            for ending in ("都有脚步", "总共三个"):
                self.assertEqual(dict(calls(make(pair+ending))), {"short_a": None, "b_doors": None})
            self.assertFalse(calls(make(pair+"各去一个", ("short_a", None))))
            for ending in ("各一个吗？", "各一个烟", "各安排一个", "都没有人"):
                self.assertFalse(calls(make(pair+ending)))
            self.assertFalse(calls(make("你们去"+pair+"各一个")))
        self.assertFalse(calls(make("帮我看暗道和中门")))
        self.assertFalse(calls(make("可能在暗道和中门")))
        self.assertEqual(calls(make("中门一个，A大也有")), [("mid_doors", 1), ("long_a", None)])

    def test_survivors_and_corrections_never_copy_a_count_to_another_clause(self):
        for word in ("死了一个", "一个倒了", "掉一个"):
            self.assertEqual(calls(make("蓝车"+word+"，还有两个")), [("blue_car", 2)])
            self.assertEqual(calls(make("蓝车"+word+"，还有两个中门")), [("mid_doors", 2)])
            for tail in ("", "，还有一个吗？", "，还有一个烟", "，我去B通"):
                self.assertFalse(calls(make("蓝车"+word+tail)))
        self.assertEqual(calls(make("中门一个，中门两个", ("mid_doors", 1))), [("mid_doors", None)])
        self.assertEqual(calls(make("暗道一个，暗道三个")), [("dark_path", None)])

    def test_withdrawn_and_self_identified_reports_override_existing_calls(self):
        for s in ("中路一个都没看到", "中路一个也没见", "中路有人的话就退", "中路脚步是我",
                  "中路有一个是我", "中路两个脚步是我们", "我跟他去中路了", "要是中路来了怎么办？"):
            self.assertEqual(calls(make(s+"，警家来人", ("mid", 1))), [("ct_spawn", None)], s)
        self.assertEqual(calls(make("他去中路了，注意B门")), [("mid", None)])

    def test_negative_controls(self):
        for s in ("去三个B，等我", "帮我搜一下暗道", "我下大坑了", "小道能上", "我们打B了",
                  "我给A大一个闪", "你去B了？", "小心中门", "你们俩去A小", "别打A了",
                  "小道掉一个", "中门一枪", "可能有一个中路", "B包点没有人", "你去A大看一个"):
            self.assertEqual(calls(bind(make(s), ["CT"]*5)), [], s)

    def test_site_routing_uses_real_side_after_recognition(self):
        for s in ("打B了", "去B了，去B了", "全B", "转B了"):
            row = make(s)
            self.assertEqual(calls(row), [])
            self.assertEqual(calls(bind(row, ["T", "T", "CT"])), [("site_b", None)])
            self.assertEqual(calls(bind(row, ["CT", "CT", "T"])), [])
            self.assertEqual(calls(bind(row, [])), [])
        self.assertEqual(calls(bind(make("他们打B了"), ["T"]*5)), [("site_b", None)])
        r = make("你看中门，打A了，小道一个")
        self.assertEqual(calls(bind(r, ["CT"]*5)), [("short_a", 1), ("site_a", None)])
        self.assertEqual(calls(bind(r, ["T"]*5)), [("short_a", 1)])

    def test_rebinding_keeps_the_warning_and_preserves_explicit_calls(self):
        for text, place, kind in [("你看中门，打A了，小道一个", "site_a", "site"),
                                  ("A大爆闪，B门两个", "long_a", "flash"),
                                  ("就在我们家，你搜一下暗道", "ct_spawn", "home")]:
            row = make(text)
            ct = bind(row, ["CT"] * 5)
            self.assertEqual(ct["resolved_reports"], {place: kind})
            self.assertEqual(bind(ct, ["CT"] * 5), ct)
            self.assertEqual(bind(ct, ["T"] * 5), bind(row, ["T"] * 5))
            self.assertEqual(bind(ct, []), row)
            self.assertEqual(bind(ct, ["CT"] * 5, False)["side_basis"], "round")
        explicit = dict(make("全B"), calls=[dict(location="site_b", count=2)])
        self.assertEqual(calls(bind(bind(explicit, ["CT"] * 5), ["T"] * 5)), [("site_b", 2)])

    def test_round_fallback_is_caller_only_and_requires_coverage(self):
        row = make("全B")
        self.assertEqual(calls(bind(row, ["CT"]*5, False)), [("site_b", None)])
        for sides in ([], ["CT"]*2, ["CT"]*4+["T"], ["CT", "CT", None, "CT", "CT"]):
            self.assertEqual(calls(bind(row, sides, False)), [])
        self.assertEqual(calls(bind(dict(row, onset_ms=None), ["CT"]*5, False)), [])
        self.assertEqual(calls(bind(dict(row, onset_ms=510), ["CT"]*5, False)), [])

    def test_lane_and_site_routing_respect_explicit_instructions(self):
        for phrase, key in (("打A大了", "long_a"), ("去A小了", "short_a"), ("全B通", "b_tunnels")):
            self.assertEqual(calls(bind(make(phrase), ["CT"]*5)), [(key, None)])
            self.assertEqual(calls(bind(make(phrase), ["T"]*5)), [])
            self.assertEqual(calls(bind(make("我们"+phrase), ["CT"]*5)), [])
        both = make("全BA门两个")
        self.assertEqual(calls(bind(both, ["CT"]*5)), [("long_doors", 2), ("site_b", None)])

    def test_mixed_home_and_flash(self):
        r = make("就在我们家，你搜一下暗道")
        self.assertEqual(calls(bind(r, ["T"]*5)), [("t_spawn", None)])
        self.assertEqual(calls(bind(r, ["CT"]*5)), [("ct_spawn", None)])
        r = make("A大爆闪，B门两个")
        self.assertEqual(calls(bind(r, ["T"]*5)), [("b_doors", 2)])
        self.assertEqual(calls(bind(r, ["CT"]*5)), [("b_doors", 2), ("long_a", None)])

    def test_unmapped_calls_retain_name_without_a_verdict(self):
        match = dict(teams={"a": ["p"]}, sample_ms=125, sync={"verified": True},
                     rounds=[dict(round=5, start_ms=0, end_ms=500)])
        verifier = ReviewVerifier(match, ReviewRegions.load(), {})
        for text, label, key, n in (("车位右手", "车位", "car", None), ("黄车，黄车", "黄车", "yellow_car", None)):
            row = make(text)
            self.assertEqual(calls(row), [(key, n)])
            check = verifier.verify_call(row, row["calls"][0])
            self.assertEqual(check["qualified_name"], label)
            self.assertEqual(check["reason"], "location_uncalibrated")
            self.assertIsNone(check["position_match"])
            self.assertIsNone(check["current_count"])
        ac = make("空调一个")
        self.assertEqual(calls(ac), [("ac_unit", 1)])
        self.assertEqual(verifier.verify_call(ac, ac["calls"][0])["mapped_location"], "short_a")
        self.assertFalse(make("空调", other="空的")["calls"])
        for text in ("给车位一颗烟", "我去黄车", "你去空调", "车位右手有人吗？", "我开空调"):
            self.assertFalse(make(text)["calls"], text)

    def test_location_followed_by_an_equipment_name(self):
        for s in ("蓝箱，蓝箱咖喱", "蓝箱蓝箱沙鹰", "蓝箱，蓝箱一把AK"):
            self.assertEqual(calls(make(s)), [("blue_box", None)], s)
        for s in ("蓝箱一把AK", "我去蓝箱捡沙鹰", "蓝箱有一个包", "蓝箱一个闪"):
            self.assertFalse(make(s)["calls"], s)
        self.assertEqual(calls(make("车位一个包点")), [("car", 1)])
        self.assertEqual(calls(make("匪家回一个，匪家回")), [("t_spawn", 1)])
