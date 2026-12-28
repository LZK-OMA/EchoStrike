"""Functional checks for live caption refinement. All examples are synthetic."""
import unittest

import numpy as np

from src.multiasr.recognize import recognize
from src.multiasr.short_voice import refine, needs_check, needs_site_check


def hypothesis(text, *calls, ms=1000):
    return dict(text=text, raw_text=text, raw_status="original", selected="q17-team",
                calls=list(calls), duration_ms=ms)


def pair(a, b=None):
    return {"q17-team": a, "q06-terms": b or a}


def report(key, n=None):
    return dict(location=key, count=n)


class ShortVoiceTests(unittest.TestCase):
    def test_complete_landmarks_keep_spoken_suffixes(self):
        for text, other, key in (("A门儿。", "A门", "long_doors"),
                                 ("中门儿", "中门儿", "mid_doors"), ("大箱上", "大箱上", "big_box")):
            x = refine(hypothesis(text), pair(text, other))
            self.assertEqual((x["text"], x["calls"]), (text, [report(key)]))
        for text in ("别上", "A小上", "我在蓝车上", "A门儿？", "中门儿没了", "蓝车上吗"):
            self.assertEqual(refine(hypothesis(text), pair(text)), hypothesis(text))

    def test_partial_list_requires_support_and_preserves_prior_calls(self):
        text = "蓝箱，蓝车上。"
        row = hypothesis(text, report("blue_box"))
        evidence = pair(text, "蓝箱，蓝车，车。")
        self.assertEqual(refine(row, evidence), row)
        evidence["small-E"] = "蓝车上"
        self.assertEqual(refine(row, evidence)["calls"], [report("blue_box"), report("blue_car")])
        counted = hypothesis(text, report("blue_box", 1))
        self.assertEqual(refine(counted, evidence), counted)
        evidence["q06-terms"] = "蓝箱，蓝车上吗？"
        self.assertEqual(refine(row, evidence), row)

    def test_only_a_confirmed_report_preceding_retreat_survives(self):
        text = "哎，大有人，你直接退啊！"
        row = hypothesis(text)
        evidence = pair(text, "A大有人，你直接退啊。")
        self.assertEqual(refine(row, evidence), row)
        evidence["small-E"] = "A大有人直接退啊"
        result = refine(row, evidence)
        self.assertEqual((result["text"], result["calls"]), ("A大有人，你直接退啊！", [report("long_a")]))
        for phrase in ("A大有人吗你退", "如果A大有人你退", "A大没人你退", "我去A大你退", "A大有人你退？"):
            self.assertFalse(refine(hypothesis(phrase), dict(pair(phrase), **{"small-E": phrase}))["calls"])

    def test_group_word_requires_confirmation_and_never_assigns_a_number(self):
        row = hypothesis("选小道啊。")
        evidence = pair(row["text"], "前小道啊")
        self.assertTrue(needs_check(row, evidence))
        self.assertEqual(refine(row, evidence), row)
        for answer in ("全中路", "选小道", "全小道吗", "全小道两个", "去小道"):
            self.assertEqual(refine(row, dict(evidence, **{"ctc-100": answer})), row)
        result = refine(row, dict(evidence, **{"ctc-100": "全小道啊"}))
        self.assertEqual((result["text"], result["calls"]), ("全小道啊。", [report("short_a")]))
        self.assertFalse(needs_check(row, pair(row["text"])))
        self.assertFalse(needs_check(row, pair(row["text"], "前中路")))

    def test_orders_and_equipment_are_text_only(self):
        for text, other, sense, expected in (
                ("去个币，去个币，我压一把。", "去隔壁去隔壁我压一把", "去个壁去个B我压一吧", "去个B，去个B，我压一把。"),
                ("我给个啥？我给个啥？", "我给个啥？我给个啥？", "我给个闪我给他闪", "我给个闪，我给个闪。")):
            row = hypothesis(text)
            evidence = pair(text, other)
            self.assertTrue(needs_check(row, evidence))
            self.assertEqual(refine(row, evidence), row)
            result = refine(row, dict(evidence, **{"ctc-100": sense}))
            self.assertEqual((result["text"], result["calls"], result["raw_text"]), (expected, [], text))
        for text in ("我给个啥？", "去隔壁去隔壁", "去个币", "我给个闪吗"):
            self.assertFalse(needs_check(hypothesis(text), pair(text)))

    def test_isolated_site_requires_two_unprompted_decodes(self):
        row = hypothesis("比。")
        evidence = pair("比")
        self.assertTrue(needs_site_check(row, evidence))
        evidence["small-plain"] = "B"
        for text in ("B1", "比", "B吗", "B B", ""):
            self.assertEqual(refine(row, dict(evidence, **{"medium-plain": text})), row)
        evidence["medium-plain"] = "b。"
        result = refine(row, evidence)
        self.assertEqual((result["text"], result["calls"]), ("B。", [report("site_b")]))
        for text in ("比一下", "对比", "第一", "比？", "比较", "别"):
            self.assertFalse(needs_site_check(hypothesis(text), pair(text)))

    def test_short_a_letter_requires_one_literal_and_one_homophone(self):
        row = hypothesis("一小。")
        self.assertEqual(refine(row, pair("一小", "A小"))["calls"], [report("short_a")])
        for other in ("一小", "A小？", "B小", "A小一个", "小道"):
            self.assertEqual(refine(row, pair("一小", other)), row)

    def test_caution_and_past_mentions_do_not_report_current_enemies(self):
        for text, key in (("沙地左手刚才有。", "sand"), ("小道小心", "short_a"), ("注意中门", "mid_doors")):
            result = refine(hypothesis(text), pair(text))
            self.assertEqual((result["hint_location"], result["calls"]), (key, []))
        for text in ("刚才有", "小心油桶", "注意B小", "中门刚才有人吗"):
            self.assertEqual(refine(hypothesis(text), pair(text)), hypothesis(text))

    def test_unclear_site_and_ramp_stay_out_of_reports(self):
        for text, kind in (("小波", "ramp-review"), ("钱币钱币", "site-review")):
            evidence = dict(pair(text), **{"q06-slow": "选B选B"})
            result = refine(hypothesis(text), evidence)
            self.assertEqual((result["refinement"], result["text"], result["calls"]), (kind, text, []))

    def test_pit_motion_is_a_hint_only(self):
        for text in ("下坑了。", "进坑了", "跳下坑了"):
            row = hypothesis(text)
            result = refine(row, pair(text))
            self.assertEqual((result["hint_location"], result["calls"], result["text"]), ("pit", [], text))
            self.assertEqual(refine(row, pair(text, "下空了")), row)
        for text in ("别下坑了", "我下坑了", "下坑了吗", "下坑了？", "比小"):
            self.assertEqual(refine(hypothesis(text), pair(text)), hypothesis(text))

    def test_alias_requires_two_decodes_and_complete_phrase(self):
        for text in ("插箱", "插箱两个"):
            row = hypothesis(text)
            result = refine(row, pair(text))
            self.assertEqual(result["calls"], [report("x_box", 2 if "两个" in text else None)])
            self.assertEqual(result["before_text"], text)
            self.assertEqual(result["raw_text"], text)
            self.assertEqual(refine(result, pair(text)), result)
            self.assertEqual(refine(row, pair(text, "插销")), row)
        for text in ("插箱有人吗？", "我去插箱", "插箱没了", "插销", "往插箱扔闪"):
            self.assertEqual(refine(hypothesis(text), pair(text))["calls"], [])

    def test_short_a_keeps_previous_count_and_original(self):
        text = "小刀两个。"
        row = hypothesis(text, report("short_a", 2))
        evidence = pair(text)
        self.assertEqual(refine(row, evidence), row)
        evidence["q06-slow"] = "小道两个"
        result = refine(row, evidence)
        self.assertEqual(result["text"], "小道两个。")
        self.assertEqual(result["before_calls"], result["calls"])
        self.assertEqual(result["raw_text"], text)
        wrong = hypothesis(text, report("short_a", 1))
        self.assertEqual(refine(wrong, evidence), wrong)

    def test_repeated_clearance_never_becomes_a_positive_call(self):
        text = "闭空了，闭空了，升个A的狙。"
        row = hypothesis(text, ms=2130)
        evidence = pair(text, "避空了，避空了，升个A的狙。")
        self.assertTrue(needs_check(row, evidence))
        self.assertEqual(refine(row, evidence), row)
        for other in ("剩个A的狙", "B空了B空了剩个B的狙", "B空了B空了升个A的狙"):
            self.assertEqual(refine(row, dict(evidence, **{"ctc-100": other})), row)
        evidence["ctc-100"] = "逼空了逼空了剩个 a 的狙"
        result = refine(row, evidence)
        self.assertEqual(result["calls"], [report("site_a")])
        self.assertEqual(result["text"], "B空了，B空了，剩个A的狙。")
        self.assertEqual(row["calls"], [])
        self.assertEqual(result["raw_text"], text)

    def test_equipment_and_intentions(self):
        for text in ("剩个A的狙帮我捡", "剩个B的狙吗", "我剩个B的狙", "B空了", "别空了别空了剩个A的狙",
                     "小刀一把", "小刀打闪", "给我把狙", "小刀来了吗", "剩一把A的狙"):
            row = hypothesis(text)
            self.assertFalse(needs_check(row, pair(text)))
            self.assertEqual(refine(row, dict(pair(text), **{"ctc-100": text})), row)

    def test_chain_requires_support_and_retains_existing_call(self):
        text = "主门沙地、警家"
        row = hypothesis(text, report("ct_spawn"))
        evidence = pair("出门沙地紧张", "出门沙地警家")
        evidence.update({"q17-terms": "中门沙地请加", "small-E": text})
        result = refine(row, evidence)
        self.assertEqual(result["calls"], [report(x) for x in ("mid_doors", "sand", "ct_spawn")])
        self.assertEqual(result["text"], "中门沙地、警家")
        for missing in ("small-E", "q17-terms"):
            self.assertEqual(refine(row, {k:v for k,v in evidence.items() if k!=missing}), row)
        numbered = hypothesis(text, report("ct_spawn", 1))
        self.assertEqual(refine(numbered, evidence), numbered)
        self.assertEqual(refine(row, dict(evidence, **{"q06-terms":"中门在哪？"})), row)

    def test_short_ordinals_are_not_floors_or_counts(self):
        for text in ("第一", "第二个"):
            r = refine(hypothesis(text), pair(text))
            self.assertEqual(r["refinement"], "ordinal-review")
            self.assertEqual((r["text"], r["calls"]), (text, []))
        row = hypothesis("第一把")
        self.assertEqual(refine(row, pair(row["text"])), row)

    def test_jump_peek_is_text_only(self):
        row = hypothesis("挑看一下吧。")
        result = refine(row, pair(row["text"], "跳看一下吧。"))
        self.assertEqual((result["text"], result["calls"]), ("跳看一下吧。", []))
        self.assertEqual(refine(row, pair(row["text"])), row)

    def test_recognizer_routes_only_the_matching_wave(self):
        texts = ["B空了B空了升个A的狙", "B空了"]
        checks = []

        class Models:
            def decode(self, waves, jobs, arm):
                return {k: [texts[i] for i in indices] for k, indices in jobs.items()}

            def cpu(self, need_tiny, need_ctc):
                def confirm(w):
                    checks.append(w)
                    return "B空了B空了剩个A的狙"
                return (None, confirm, None), {}

        ids = [dict(match="example", id=str(i), duration_ms=1900, sha256="0"*64) for i in range(2)]
        waves = [np.zeros(30400), np.zeros(30400)]
        outputs, requests = recognize(ids, waves, Models())
        self.assertEqual(requests["short-check"], 1)
        self.assertIs(checks[0], waves[0])
        self.assertEqual(outputs[0]["calls"], [report("site_a")])
        self.assertFalse(outputs[1]["calls"])
