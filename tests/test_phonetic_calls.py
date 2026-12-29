"""Deterministic offline examples for the optional local acoustic pass."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from src.multiasr.lexicon import Reading, compact, fragments, nearest, propose, unit
from src.multiasr.phonetic_calls import (_caption, _counted_floor, _existing, _has_number,
                                         finish_dialogue, resolve)
from src.multiasr.phonetic_evidence import acoustic_scores, proximity, supports
from src.multiasr.relisten import Comparison, observe, shortlist


def row(text, *calls):
    return dict(text=text, raw_text=text, duration_ms=920, calls=[dict(location=k, count=n) for k, n in calls])


def pair(a, b=None):
    return {"q06-terms": a, "q17-team": a if b is None else b}


def observations(text, *phones):
    return [{"text": text, "frames": [{p: .8} if isinstance(p, str) else p for p in phones]} for _ in range(4)]


def packet(scores, quiet):
    return {k+"-contrast": dict(scores=scores, prior=quiet) for k in ("q06", "q17")}


class AudioSupportTests(unittest.TestCase):
    def test_syllable_search_and_variants_count_once(self):
        self.assertEqual(compact("Ａ 小，Ｂ２！"), "A小B2")
        self.assertEqual(unit("B 洞，B洞！"), ("B洞", 2))
        self.assertIn("小道", fragments("小道，小道。"))
        self.assertIn("中门", [r.text for _, r in nearest("钟门")])
        self.assertFalse(nearest("A"))
        once = propose({"q06-one": "中门"})
        self.assertEqual(once, propose({"q06-one": "中门", "q06-two": "中门"}))
        self.assertLess(propose(pair("中门"))[0][0], once[0][0])

    def test_complete_comparison_includes_non_location_alternatives(self):
        obs = observations("钟门", "zhong", "men")
        job = shortlist(row("钟门"), pair("钟门"), obs)
        self.assertIn("钟门", job.options)
        self.assertLessEqual(len(job.options), 12)
        self.assertEqual(len(job.costs), len(job.readings))
        self.assertEqual(shortlist(row("我去中路"), pair("中路"), obs), None)
        self.assertEqual(shortlist(row("可能有一个中路"), pair("中路"), obs), None)

    def test_no_reuse_of_a_frame_or_out_of_order_match(self):
        for p in [({"zhong": .6, "men": .4},), ("men", "zhong")]:
            self.assertEqual(proximity(observations("", *p), "中门"), 0)
        self.assertGreater(proximity(observations("", "zhong", {}, "men"), "中门"), .7)
        self.assertGreater(proximity(observations("", "zhong", "yuan", "er", "wei"), "中远L位"), .5)
        self.assertEqual(proximity(observations("", "zhong", "yuan", "wei"), "中远L位"), 0)

    def test_control_is_scored_independently_of_location_margin(self):
        job = Comparison((Reading("中门", "中门"), Reading("B门", "B门")), (.0, .2),
                         ("中门", "B门", "中文"), 1)
        data = packet([-9., -12., -3.], [-8., -8., -8.])
        signals = observations("中文", "zhong", "wen")
        v = list(supports(job, {"q06-terms": "中门", "q06-slow": "中门"}, signals, data))[0]
        self.assertEqual((v.literal, v.similar, v.agreement), (1, 1, 2))
        self.assertEqual((v.gap, v.signal), (3., -6.))
        # A prompt prior cannot add more than 10 log units to the comparison.
        np.testing.assert_allclose(acoustic_scores(job, packet([-12.]*3, [-500.]*3)), -2.)
        for bad in ([0., 0.], [0., math.nan, 0.], [-math.inf]*3, [[1., 2., 3.]]):
            with self.assertRaises(ValueError):
                acoustic_scores(job, packet(bad, [-2.]*3))

    def test_only_the_count_in_the_same_phrase_can_authorize_a_repair(self):
        cue = Reading("中门", "中门一个", 1)
        self.assertTrue(_has_number(cue, ["中门一个，A大两个"]))
        for example in ("中门，你去A大一个人", "钟门两个，我还有一个", "中门一枪", "中门，两个B门一个"):
            self.assertFalse(_has_number(cue, [example]), example)
        self.assertTrue(_has_number(Reading("L位", "L位一个", 1), ["诶，位一个"]))

    def test_confirmed_ordinary_response_beats_place_hint(self):
        original = row("嗯，好的。")
        ev = pair("A大", "嗯，好的。")
        obs = observations("嗯好的", "en", "hao", "de")
        self.assertIs(resolve(original, ev, obs, None, {}), original)

    def test_repeat_has_distinct_floor_and_quantity_frames(self):
        text = "还剩两个 B B，有人架着。"
        info = row(text)
        phones = ["liang", "ge", "bi", "er", "bi", "er", "you"]
        obs = observations("两个BB有人", *phones)
        z = _counted_floor(info, pair(text), obs)
        self.assertEqual(z["calls"], [dict(location="b2", count=2)])
        self.assertIn("B二，B二", z["text"])
        self.assertEqual(z["before_text"], text)
        self.assertIsNone(_counted_floor(info, pair(text, "三个BB有人"), obs))
        self.assertIsNone(_counted_floor(info, pair(text), obs[:1]))
        self.assertIsNone(_counted_floor(info, pair(text), observations("", "liang", "ge", "bi", "bi", "er", "you")))
        self.assertIsNone(_counted_floor(row("去两个BB"), pair("两个BB"), obs))
        self.assertIsNone(_counted_floor(row("BB"), pair("BB"), obs))

    def test_floor_digit_is_never_the_only_count_evidence(self):
        old = row("B1。", ("b1", None))
        bare = observations("B一", "bi", "yi")
        self.assertIs(_existing(old, pair("B一"), bare, {}), old)
        classified = observations("B一个", "bi", "yi", "ge")
        self.assertIs(_existing(old, pair("B一"), classified, {}), old)
        value = _existing(old, pair("B一个"), classified, {})
        self.assertEqual(value["calls"], [dict(location="b1", count=1)])

    def test_partial_repair_keeps_the_other_clause(self):
        reading = Reading("中门", "中门")
        self.assertEqual(_caption("钟门，先别过钟门", reading, [], .5), "中门，先别过钟门")
        site = Reading("B", "转B了", kind="site")
        self.assertEqual(_caption("转壁了，转壁了，转壁。", site, [], .5), "转B了，转B了，转B。")
        self.assertEqual(_caption("转壁了，转壁了，你先别转壁", site, [], .5), "转B了，转壁了，你先别转壁")

    def test_spoken_statement_before_a_followup_requires_audible_boundary(self):
        job = Comparison((Reading("中门", "中门有人"), Reading("警家", "警家有人")),
                         (.0, .2), ("中门有人", "警家有人", "中门有人怎么办"), 1)
        obs = observations("中门有人", "zhong", "men", "you", "ren")
        streams = dict(packet([-2., -10., -3.], [-5.]*3),
                       **{"q17-focus0": "中门有人，怎么办？", "q17-focus1": "中门有人，刚刚。"})
        original = row("中门有人怎么办？")
        def evaluate(item=original, views=obs, readings=streams):
            return resolve(item, pair(item["text"]), views, job, readings)
        marked = evaluate()
        self.assertEqual(marked["calls"], [dict(location="mid_doors", count=None)])
        self.assertEqual(marked["text"], "中门有人，怎么办？")
        self.assertEqual(marked["before_text"], original["text"])
        for s in ("中门有人吗？", "中门有人捡枪吗？", "如果中门有人怎么办？", "中门有把狙谁的？"):
            self.assertFalse(evaluate(row(s))["calls"], s)
        self.assertIs(evaluate(views=obs[:1]), original)
        for change in ({"q17-focus0": "中门有人怎么办？"}, {"q17-focus1": "中门有人，怎么办？"},
                       {"q06-contrast": dict(scores=[-12., -2., -3.], prior=[-5.]*3)}):
            self.assertIs(evaluate(readings={**streams, **change}), original)

    def test_empty_and_invalid_decoding_responses(self):
        calls = {}
        self.assertEqual(finish_dialogue([], [], object(), [], calls), [])
        self.assertTrue(all(v == 0 for v in calls.values()))
        with self.assertRaises(ValueError):
            finish_dialogue([row("钟门")], [], object(), [], {})
        class Missing:
            def compare_speech(self, waves, jobs):
                return []
            def observe_speech(self, waves, ids):
                return []
        with self.assertRaises(ValueError):
            finish_dialogue([row("钟门")], [pair("钟门")], Missing(), [None], {})

    def test_model_only_receives_waveforms_and_jobs_in_input_order(self):
        audio = [object(), object(), object()]
        seen = []
        class Fake:
            def observe_speech(self, waves, ids):
                seen.append((waves, ids))
                return [observations("钟门", "zhong", "men") for _ in ids]
            def compare_speech(self, waves, jobs):
                seen.append((waves, [i for i, job in jobs]))
                return [packet([-1.]*len(j.options), [-8.]*len(j.options)) for _, j in jobs]
        inputs = [row("钟门"), row("我去B通"), row("钟门")]
        output = finish_dialogue(inputs, [pair(r["text"]) for r in inputs], Fake(), audio, {})
        self.assertEqual(seen, [(audio, [0, 2]), (audio, [0, 2])])
        self.assertEqual(output[1], inputs[1])
        self.assertEqual(output[0]["calls"], [dict(location="mid_doors", count=None)])
        self.assertEqual(output[0]["raw_text"], inputs[0]["text"])
        self.assertEqual(output[2]["calls"], output[0]["calls"])

    def test_speed_views_leave_player_audio_untouched(self):
        wave = np.linspace(-.2, .2, 16000, dtype=np.float32)
        original = wave.copy()
        class View:
            def observe(self, v):
                return len(v)
        with patch("src.multiasr.relisten.condition", side_effect=lambda x: x):
            sizes = observe(View(), wave)
        self.assertEqual(sizes, [16000, 17778, 14546, 18258])
        np.testing.assert_array_equal(wave, original)
