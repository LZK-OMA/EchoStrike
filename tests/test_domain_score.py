"""领域复听的最小对照。不使用比赛录音、身份信息或模型参数。"""
import unittest

from src.multiasr.dialogue_context import link_dialogue
from src.multiasr.domain_score import Reading, rank, refine_domain, refine_speed
from src.multiasr.domain_words import parse
from src.multiasr.pipeline import attach_prediction


def row(text, *calls, **extra):
    return dict(text=text, calls=[dict(location=k, count=n) for k, n in calls],
                raw_text=text, selected="initial", raw_status="ok", duration_ms=900, **extra)


def views(first, second=None):
    return [Reading("q06", first), Reading("q17", first if second is None else second)]


def decode(text, readings, loc, overrides=None, score=.82):
    return refine_domain(dict(row(text), **(overrides or {})), readings, {loc: score}, {loc: .4})


def decisions(result):
    return [(c["location"], c["count"]) for c in result["calls"]]


class DomainTests(unittest.TestCase):
    def test_speed_review_needs_two_fast_models_and_a_complete_original_candidate(self):
        origin = row("听不清")
        first = views("对对", "A大A大")
        faster = views("A大A大")
        peaks = {"long_a": .8}
        result = refine_speed(origin, first, faster, peaks, peaks)
        self.assertEqual(decisions(result), [("long_a", None)])
        self.assertEqual(result["refinement"], "domain-speed")
        for normal, quick in ((views("对对"), faster), (first, faster[:1]*3),
                              (first, views("A大A大", "A大两人")),
                              (first+[Reading("original", "你们去A大")], faster)):
            self.assertIs(refine_speed(origin, normal, quick, peaks, peaks), origin)
        counts = views("B一个")
        other = {"site_b": .78, "b1": .3}
        self.assertIs(refine_speed(origin, views("B一一个"), counts, other, other), origin)
        self.assertIs(refine_speed(origin, views("B一个", "B两个"), counts, other, other), origin)
        done = row("B点一个", ("site_b", 1))
        self.assertIs(refine_speed(done, first, faster, peaks, peaks), done)

    def test_qualified_locations_and_approaching_enemies(self):
        for text, key, n in (("A门外，黄车那边", "yellow_car", 0),
                             ("A门外黄车两个", "yellow_car", 2),
                             ("A门外有两个人", "long_doors", 2),
                             ("A门外蓝箱那边", "blue_box", 0),
                             ("中门，X箱后", "x_box", 0), ("B通B一来了", "b1", 0),
                             ("小道来了", "short_a", 0), ("那油桶蹲着", "barrels", 0),
                             ("哎呀暗道狙", "dark_path", 0)):
            self.assertEqual(parse(text).calls, ((key, n),), text)
        for text in ("你看一下A门外黄车", "我在A门外黄车蹲着", "我来小道了",
                     "你油桶蹲着", "你帮我看小道来了没", "A门外面有个闪", "A门外面没有人"):
            self.assertEqual(parse(text).calls, (), text)

    def test_integer_and_equipment_are_distinct(self):
        for caption, expected in (
                ("B一个", ("site_b", 1)), ("B1一个", ("b1", 1)), ("B一，一个", ("b1", 1)),
                ("B二两个", ("b2", 2)), ("两个B两个B", ("site_b", 2)),
                ("A小还是狙", ("short_a", 0)), ("小道有脚步", ("short_a", 0))):
            self.assertEqual(parse(caption).calls, (expected,), caption)
        for sentence in ("中门一个烟", "B通两个闪", "你去中门", "他有烟吗", "B是把狙", "还有几个B门"):
            self.assertFalse(parse(sentence).calls, sentence)

    def test_no_splicing_and_no_repeated_model_votes(self):
        a = Reading("q06", "蓝车一个")
        b = Reading("q17", "蓝车两个")
        self.assertEqual(decisions(decode("车", [a, b], "blue_car")), [])
        scores = rank([a, b], {"blue_car": .8}, {"blue_car": .6})
        again = rank([a]*10+[b], {"blue_car": .8}, {"blue_car": .6})
        self.assertAlmostEqual(scores[0].score, again[0].score)
        self.assertEqual(scores[0].direct, 1)
        self.assertFalse(decisions(decode("沙地", [Reading("q17", "沙地")]*10, "sand")))

    def test_uncertain_or_imperative_sentences_do_not_become_bare_reports(self):
        for text in ("你看A大", "我在小道", "买把狙", "可能在中门", "能上了吗", "小心A小",
                     "小道掉一个", "B门给我丢闪", "A大有吗", "我没枪", "不要去B", "看一下油桶"):
            self.assertFalse(parse(text).calls, text)
        for original in ("没抢", "嗯自己打", "点小点小", "去B"):
            self.assertEqual(decisions(decode(original, views("A小")+[Reading("original", original)], "short_a")), [])

    def test_candidate_requires_acoustic_support_and_does_not_override_context(self):
        reads = views("A小上了")
        self.assertFalse(decisions(decode("上了", reads, "short_a", score=0)))
        for field in ("prefix_candidates", "side_reports", "damage_hint", "movement", "enemy_down"):
            self.assertFalse(decisions(decode("上了", reads, "short_a", {field: True})))
        out = decode("上了", reads, "short_a")
        self.assertEqual(decisions(out), [("short_a", None)])
        self.assertEqual(out["before_text"], "上了")
        self.assertEqual(out["domain"]["families"], 2)
        self.assertTrue(decode("声音", views("A小有脚步"), "short_a")["sound_warning"])

    def test_number_only_when_explicitly_repeated_after_the_floor(self):
        base = row("B一，B一", ("b1", None))
        def check(*values):
            return decisions(refine_domain(base, list(values), {"b1": .48}, {"b1": .5}))
        for s in ("B一B一", "B有一", "B一有狙", "B一有一把狙", "B二有一B二有一"):
            self.assertEqual(check(*views(s)), [("b1", None)])
        heard = views("B有一，B有一")
        self.assertEqual(check(*heard), [("b1", 1)])
        self.assertEqual(check(*heard, Reading("original", "B有两个人")), [("b1", None)])

    def test_repeated_event_needs_both_readings_and_consistent_repetition(self):
        for loc, hint, heard, wanted in (("long_a", "注意到", "左A道", "A大"),
                                        ("short_a", "出一小", "出A小", "A小"),
                                        ("mid_doors", "出中门", "出中门", "中门")):
            original = Reading("original", hint*2)
            alt = Reading("q17", heard*2)
            result = decode(original.text, [original, alt], loc)
            self.assertEqual(decisions(result), [(loc, None)])
            self.assertEqual(result["before_text"], original.text)
            self.assertIn(wanted, result["text"])
            self.assertEqual(decisions(decode(original.text, [original], loc)), [])
            for bad in (heard, heard*3, "看"+wanted+"看"+wanted, "去"+wanted+"去"+wanted):
                other = Reading("q17", bad)
                self.assertFalse(decisions(decode(original.text, [original, other], loc)))
        reads = [Reading("original", "注意到注意到"), Reading("q17", "左A道左A道")]
        self.assertFalse(decisions(refine_domain(row("注意到注意到"), reads, {"long_a": .7, "short_a": .6},
                                                {"long_a": .6})))

    def test_repetition_and_standalone_replies_cannot_conceal_commands(self):
        for verb in ("上", "来", "去", "看", "守"):
            reads = [*views("A小A小"), Reading("q17", (verb + "A小")*2)]
            self.assertFalse(decisions(decode("A小A小", reads, "short_a")))
        replies = [*views("中门"), Reading("original", "嗯，好的。")]
        self.assertFalse(decisions(decode("嗯，好的。", replies, "mid_doors")))

    def test_conflict_between_equipment_and_report_requires_two_models(self):
        prior = row("A门出来", ("long_doors", None), refinement="phonetic-report")
        out = refine_domain(prior, views("A门快烟", "A门出来"), {}, {})
        self.assertEqual(out, prior)
        dropped = refine_domain(prior, views("A门快烟"), {}, {})
        self.assertEqual(decisions(dropped), [])
        self.assertEqual(dropped["refinement"], "domain-utility")
        self.assertEqual(dropped["text"], "A门快烟")
        self.assertEqual(dropped["before_text"], "A门出来")
        uncertain = refine_domain(prior, views("A门快烟", "B门快烟"), {}, {})
        self.assertEqual(uncertain["text"], prior["raw_text"])

    def test_two_separated_peaks_support_a_repeated_exit_but_not_an_order(self):
        def replay(text, left, right, second):
            return refine_domain(row(text), [Reading("original", text), *views(left, right)],
                                 {"long_a": .85}, {"long_a": .5}, {"long_a": second})

        left, right = "中路的中路的", "中远道中远道"
        result = replay("注意到注意到", left, right, .62)
        self.assertEqual(decisions(result), [("long_a", None)])
        self.assertEqual(result["repeat_evidence"]["occurrences"], 2)
        self.assertNotIn("出", result["text"])
        for phrase, a, b, score in (("注意到注意到", left, right, .01), ("注意到注意到", left, "中远道", .9),
                                    ("去A大去A大", left, right, .9), ("注意到注意到", left, "上A大上A大", .9),
                                    ("知道了知道了", left, right, .9)):
            self.assertFalse(decisions(replay(phrase, a, b, score)))

    def test_floor_warning_requires_consistent_order_and_action(self):
        for key, name, other in (("b1", "B一", "B二"), ("b2", "B二", "B一")):
            early = "烟顶了，B小心"
            full = "烟顶了，" + name + "小心"

            def heard(first, second, prior=early, rival=.06):
                return refine_domain(row(prior), [Reading("original", prior), *views(first, second)],
                                     {key: .82, "site_b": rival}, {key: .5})

            self.assertEqual(decisions(heard(full, early)), [(key, None)])
            for other_reading in ("烟顶了，小心" + name, "烟顶了，" + other + "小心", "烟顶了，B注意",
                                  "B小心", "我给烟", "小心B"):
                self.assertFalse(decisions(heard(full, other_reading)))
            self.assertFalse(decisions(heard(full, early, "烟顶了，小心B")))
            self.assertFalse(decisions(heard(full, early, rival=.69)))
            self.assertFalse(decisions(heard(early, early)))

    def test_multi_place_command_stays_in_one_transcript(self):
        reads = views("中门一个小道两个你看B门")
        result = refine_domain(row("你看B门"), reads, {"mid_doors": .9, "short_a": .9},
                               {"mid_doors": .7, "short_a": .5})
        self.assertEqual(set(decisions(result)), {("mid_doors", 1), ("short_a", 2)})
        self.assertFalse(decisions(decode("你去B门", views("你去B门，小心A大"), "long_a")))

    def test_independent_numeric_suffix_does_not_invent_locations_or_counts(self):
        for suffix, count in (("一个", 1), ("两个", 2), ("三个", 3)):
            text = "太像" + suffix
            choices = [Reading(k, body + suffix) for k, body in
                       (("original", "太像"), ("ctc", "他像"), ("q06", "台箱"), ("q17", "太强"))]

            def check(readings, runner=.005):
                return decisions(refine_domain(row(text), readings, {"x_box": .18, "big_box": runner}, {"x_box": .2}))

            self.assertEqual(check(choices), [("x_box", count)])
            self.assertFalse(check(choices, runner=.11))
            for index, reading in enumerate(choices):
                partial = choices[:index] + choices[index+1:]
                self.assertFalse(check(partial))
                for other in ("太像", "太像四个", "A小一个", "捡枪一个", "太像一个？", "再来一个", "我买一个"):
                    self.assertFalse(check([*partial, Reading(reading.family, other)]))

    def test_mixed_calls_preserve_unknowns_and_scope_the_directive(self):
        for s, key in (("小道有脚步，你去看B门", "short_a"), ("我架中门，A小有脚步", "short_a"),
                       ("我给闪，中门中门", "mid_doors"), ("A小A小，我给闪", "short_a"),
                       ("我去B，中门有狙", "mid_doors"), ("有AK啊B一", "b1")):
            self.assertEqual(decisions(decode("原句", views(s), key)), [(key, None)], s)
        for s in ("你去，A小A小", "你看着，中门中门", "你守住，B门B门", "你看一下，小道小道",
                  "我架A小，A小A小", "小心中路中路", "我给A小一个烟",
                  "要不你去中门，要不A小", "中门中门，A小有人吗？", "你看B门，可能小道有脚步"):
            self.assertFalse(parse(s).calls, s)
        result = decode("中路", views("中路狙一枪，两个"), "mid")
        self.assertEqual(decisions(result), [("mid", 2)])
        self.assertTrue(result["damage_hint"])
        self.assertEqual(parse("小道一").calls, (("short_a", 1),))
        for s in ("小道一枪", "小道一把狙", "小道一，颗烟"):
            self.assertFalse(any(n for _, n in parse(s).calls))

    def test_full_reading_can_restore_missing_place_but_never_replace_a_count(self):
        prior = row("后花两个", ("backyard", 2))
        prior["duration_ms"] = 1900
        scores = {"backyard": .9, "mid_doors": .85}
        sentence = "中门中门，后花两个"
        result = refine_domain(prior, views(sentence), scores, scores)
        self.assertEqual(set(decisions(result)), {("backyard", 2), ("mid_doors", None)})
        for readings in (views("中门中门，后花一个"), views("中门中门", "后花两个"),
                         views("中门中门，后花两个", "后花两个"), views("中门一个，后花一个")):
            self.assertEqual(refine_domain(prior, readings, scores, scores), prior)

    def test_weapon_follow_up_must_be_this_speakers_own_floor(self):
        teams = {"alpha": ["p", "q"]}
        identity = dict(match="match", source="demo", round=1, speaker="p", sha256="h", duration_ms=900)
        previous = dict(identity, id="1", start_ms=0, onset_ms=100, end_ms=900, text="B二一个",
                        calls=[dict(location="b2", count=1)])
        at = dict(identity, id="2", start_ms=1100, onset_ms=1200, end_ms=2000)
        result = decode("B是把狙", views("B是把狙", "B二是把狙"), "b2")
        self.assertFalse(decisions(result))
        current = attach_prediction(at, dict(result, **at))
        linked = link_dialogue([previous, current], teams)[1]
        self.assertEqual(decisions(linked), [("b2", None)])
        self.assertNotIn("weapon_candidate", linked)
        for changes in (dict(speaker="q"), dict(round=2), dict(source="other"),
                        dict(start_ms=5000, onset_ms=5200, end_ms=5900), dict(start_ms=800)):
            x = link_dialogue([previous, dict(current, **changes)], teams)[1]
            self.assertEqual(decisions(x), [])
            self.assertNotIn("weapon_candidate", x)
