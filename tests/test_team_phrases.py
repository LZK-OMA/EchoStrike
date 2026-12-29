"""只使用自造短句和可控的模拟读法。"""
import unittest

from src.multiasr.clauses import interpret
from src.multiasr.domain_profile import Evidence, Reading
from src.multiasr.phonetic_rescue import hear_phrase
from src.multiasr.pipeline import link_round
from src.multiasr.radio_cues import door_call
from src.multiasr.team_phrases import resolve_phrase


def clip(text, *calls, **extra):
    return dict(dict(match="example", round=1, id="x", speaker="a", start_ms=50, onset_ms=200,
                     end_ms=1250, text=text, raw_text=text, duration_ms=1200,
                     calls=[dict(location=k, count=n) for k, n in calls]), **extra)


def unpack(row):
    return {c["location"]: c["count"] for c in row["calls"]}


def phrase(text):
    row = interpret(clip(text), {"q06-terms": text, "q17-team": text})
    return link_round([row], {"alpha": ["a"]})[0]


class PhraseTests(unittest.TestCase):
    def test_floor_sniper_and_bombsite(self):
        for text, place in [("B 一狙", "b1"), ("B1 狙，B 再去一个", "b1"),
                            ("B 二有狙", "b2"), ("B2 狙", "b2"), ("B 狙", "site_b"),
                            ("B 包狙", "site_b"), ("B包点有把狙", "site_b"),
                            ("B 一把狙", "site_b")]:
            with self.subTest(text=text):
                row = phrase(text)
                self.assertEqual(unpack(row), {place: None})
                self.assertEqual(row.get("sniper_location"), place)
                self.assertEqual(row["raw_text"], text)
        for text in ("B 一狙吗？", "我去 B 一架狙", "B 包的狙帮我捡一下", "B 一狙，是自己人"):
            self.assertNotIn("sniper_location", resolve_phrase(clip(text)), text)

    def test_sniper_keeps_its_own_location_in_mixed_calls(self):
        for text, sniper, other in [
                ("B 一狙，警家一个", "b1", {"ct_spawn": 1}),
                ("警家一个，B 一狙", "b1", {"ct_spawn": 1}),
                ("B 一狙，别看 A 小", "b1", {}),
                ("B 狙，小道两人", "site_b", {"short_a": 2}),
                ("B 包狙，B 门一个", "site_b", {"b_doors": 1}),
                ("B1 有个狙", "b1", {}),
                ("大坑有狙在看平台", "pit", {}),
                ("B 一狙，B 再去一个，A 门压了", "b1", {"long_doors": None})]:
            with self.subTest(text=text):
                row = phrase(text)
                self.assertEqual(unpack(row), {sniper: None, **other})
                self.assertEqual(row.get("sniper_location"), sniper)
                self.assertEqual(row["raw_text"], text)
        for text in ("我去 B 一架狙", "你去 B 一架狙，A 大两个", "B 一狙吗？", "B 一狙，是队友"):
            self.assertNotIn("sniper_location", phrase(text), text)

    def test_retraction_distinguishes_who_saw_from_who_was_there(self):
        for text in ("B 一狙，哦不是是队友", "B 一狙，不对，是自己人", "A 门压了，看错了，是我"):
            self.assertEqual(unpack(phrase(text)), {}, text)
        for text in ("A 门压了，是我看到的", "A 门压了，不是我", "A 门压了，是队友刚听见的"):
            self.assertEqual(unpack(phrase(text)), {"long_doors": None}, text)

    def test_movement_count_is_not_a_site_count(self):
        for text, n in [("B过了一个", 1), ("过B俩", 2), ("过B了三个人", 3),
                        ("B 过了两个，别露", 2), ("B过了，过了", None)]:
            row = phrase(text)
            self.assertEqual(row["movement"].get("count"), n, text)
            self.assertEqual(row["movement"]["toward"], "site_b")
            self.assertEqual(row["calls"], [])
        for text in ("我过B一个", "你过了一个", "B过了一个吗？", "B过了一个，没过", "B一过了两个"):
            self.assertNotIn("movement", resolve_phrase(clip(text)), text)

    def test_separate_direction_and_contact(self):
        for text, want in (("B过了一个，警家还有俩", {"ct_spawn": 2}),
                           ("B点两个，B过了一个", {"site_b": 2})):
            row = phrase(text)
            self.assertEqual(unpack(row), want)
            self.assertEqual(row["movement"]["count"], 1)

    def test_pressure_including_unqualified_enemy_push(self):
        for text, want in [("A门压了", {"long_doors": None}), ("A口压了", {"long_doors": None}),
                           ("中门的要顶过来了", {"mid_doors": None}), ("B洞贴了两个", {"b_tunnels": 2}),
                           ("对面暗道来得很快", {"dark_path": None}), ("A小很快，快回！", {"short_a": None})]:
            self.assertEqual(unpack(phrase(text)), want, text)
        for text in ("我A门压了", "A门我压了", "A门压了吗？", "A门压了，是我", "别压A门",
                     "A门没压", "咱俩往前压", "你去A门压", "我到A小很快", "中路烟散得很快"):
            self.assertEqual(unpack(resolve_phrase(clip(text))), {}, text)

    def test_enemy_count_is_local(self):
        for text, want in [("快回去，A就俩，我只剩一颗烟", {"site_a": 2}),
                           ("B就一个，B就一个，捡枪，弹匣还有三发", {"site_b": 1}),
                           ("B点只剩一个人了，你先别动", {"site_b": 1}),
                           ("A就一人，警家还有俩", {"site_a": 1, "ct_spawn": 2}),
                           ("蓝车有人捡枪", {"blue_car": None}),
                           ("警家有个钳子，A小有两个人", {"short_a": 2})]:
            self.assertEqual(unpack(phrase(text)), want, text)
        for text in ("B就一颗闪", "B就一个拆弹器", "我守A就一把枪", "A就一人吗？",
                     "B点就一个都没见着", "大坑有个钳子", "你看油箱", "你看L位"):
            self.assertEqual(unpack(phrase(text)), {}, text)

    def test_aimed_at_not_a_second_sniper(self):
        for text, key in (("大坑有狙在看平台", "pit"), ("B通有把狙架着沙地", "b_tunnels"),
                          ("中远狙在，在盯中门呢", "top_mid")):
            self.assertEqual(unpack(phrase(text)), {key: None}, text)
        self.assertEqual(unpack(phrase("中路狙，B门")), {"mid": None, "b_doors": None})
        self.assertEqual(unpack(phrase("A台有狙在架A大，A大还有两个")), {"a_platform": None, "long_a": 2})
        self.assertEqual(unpack(phrase("中门有狙在看中远吗？")), {})

    def test_contextual_names_and_qualifiers(self):
        for text, key, n in [("油箱", "barrels", None), ("油箱后面有俩", "barrels", 2),
                             ("诶尔位有两个", "l_corner", 2), ("L way，elway，确认", "l_corner", None),
                             ("他应该是躲在大坑里了", "pit", 1), ("两个人进坑了", "pit", 2),
                             ("是A的，A的", "site_a", None), ("中门的中门的", "mid_doors", None)]:
            self.assertEqual(unpack(phrase(text)), {key: n}, text)
        for text in ("把邮箱发给我", "我应该是躲大坑了", "油箱后有人吗？", "A大的烟我给",
                     "B门的，B门的，B门的，是我们队友"):
            self.assertEqual(unpack(resolve_phrase(clip(text))), {}, text)

    def test_unqualified_door_uses_the_speaker_binding(self):
        row = resolve_phrase(clip("进门儿里了"))
        self.assertEqual(row["refinement"], "relative-door")
        self.assertEqual(row["calls"], [])
        self.assertEqual(door_call(row["text"]), {"location": None, "count": None})
        self.assertEqual(unpack(phrase("去 B 门里了")), {"b_doors": None})
        for text in ("门里有烟", "我进门里了", "去门里了？"):
            self.assertIsNone(door_call(text))

    def test_do_not_override_existing_evidence(self):
        for kw in (dict(movement={"toward": "site_b"}), dict(side_reports=[{}]),
                   dict(dialogue={"answer": True}), dict(refinement="number-review"),
                   dict(raw_text="小道来得很快吗？")):
            row = clip("小道来得很快", **kw)
            self.assertIs(resolve_phrase(row), row)
        row = clip("A门压了", ("long_doors", 2))
        self.assertEqual(resolve_phrase(row)["calls"], row["calls"])


class ListeningTests(unittest.TestCase):
    def test_short_place_needs_signal_margin_and_matching_phone(self):
        def obs(peak=.93, role=.75, runner=.05):
            return Evidence((), {}, {}, ctc_peaks={"b_tunnels": peak, "mid": runner},
                            ctc_roles={"b_tunnels": role})

        row = clip("币同")
        fixed = hear_phrase(row, obs())
        self.assertEqual(unpack(fixed), {"b_tunnels": None})
        self.assertEqual(fixed["before_text"], row["text"])
        for weak in (obs(peak=.52), obs(role=.08), obs(runner=.9), Evidence((), {}, {})):
            self.assertIs(hear_phrase(row, weak), row)
        for text in ("币同？", "我冲", "看通", "别别", "你们", "没通", "中远", "沙地一个"):
            other = clip(text)
            self.assertIs(hear_phrase(other, obs()), other, text)

    def test_repetition_has_to_include_a_number_twice_and_same_utterance(self):
        voices = tuple(Reading("ctc", t) for t in ("小到俩", "前边小道俩", "兄弟", "看到了"))
        obs = Evidence(voices, {}, {}, ctc_peaks={"short_a": .8}, ctc_roles={"short_a": .8})
        self.assertEqual(unpack(hear_phrase(clip("下俩，下到俩"), obs)), {"short_a": 2})
        for text in ("下俩", "下俩，下到一个", "你俩，你俩", "下俩，下到俩？"):
            row = clip(text)
            self.assertIs(hear_phrase(row, obs), row, text)

    def test_a_single_decoder_cannot_introduce_a_floor(self):
        def obs(families):
            readings = tuple(Reading(f, "B二狙B再去一个") for f in families)
            return Evidence(readings, {"b2": .9}, {"b2": .92},
                            ctc_peaks={"b2": .45}, ctc_roles={"b2": .35})

        row = clip("B G，B再去一个")
        self.assertIs(hear_phrase(row, obs(["q17"]*6)), row)
        fixed = hear_phrase(row, obs(["q06", "q17", "q17"]))
        self.assertEqual(unpack(fixed), {"b2": None})
        self.assertEqual(resolve_phrase(fixed)["sniper_location"], "b2")

    def test_inferred_moving_count_needs_both_speeds_and_another_encoder(self):
        text = "B过了两个"
        once = Reading("q06", text)
        row = clip("比过那个")
        for extra, fast, valid in [(text, (), False), ("过了一个", (once,), False),
                                    (text, (once,), True)]:
            obs = Evidence((once, Reading("ctc", extra)), {"site_b": .8}, {}, faster=fast,
                           ctc_peaks={"site_b": .9}, ctc_roles={"site_b": .4})
            result = hear_phrase(row, obs)
            if valid:
                self.assertEqual(result["calls"], [])
                self.assertTrue(result["movement"]["inferred"])
                self.assertEqual(result["movement"]["count"], 2)
            else:
                self.assertIs(result, row)


if __name__ == "__main__":
    unittest.main()
