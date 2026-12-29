"""Fictional acoustic scores, including competing speech and rejected candidates."""
import unittest

import numpy as np

from src.multiasr.acoustic import Panel, _earlier, contrast, finish_acoustic, panel, resolve
from src.multiasr.radio_scores import condition
from src.multiasr.voice_frames import _syllable_frames, align


def row(text, **extra):
    return dict(dict(text=text, raw_text=text, duration_ms=860, calls=[], speaker="a", match="m1",
                     source="voice", start_ms=100, onset_ms=200, end_ms=960, round=3), **extra)


def ev(a, b=None):
    return {"q06-terms": a, "q17-team": b or a}


def reply(job, winner, free, phones, *, text="", control=None):
    samples = [-2. if t == winner else -10. for t in job.options]
    if control:
        samples[job.options.index(control)] = -1.
    trace = dict(text=text, frames=[{t: .7} for t in phones.split()])
    return dict(ctc=[trace for _ in range(6)], **{
        m: dict(scores=[[samples.copy(), [-25.]*len(samples)] for _ in range(2)], free=free.copy())
        for m in ("q06", "q17")})


class AcousticsTests(unittest.TestCase):
    def test_syllable_order_and_distinct_frames(self):
        self.assertEqual(align([{"ai": .8, "xiao": .7}], "A小"), (0., 0.))
        self.assertEqual(align([{"ai": .8}, {}, {"xiao": .7}], "A小"), (.8, .7))
        self.assertEqual(align([{"xiao": .8}, {"ai": .7}], "A小"), (0., 0.))
        self.assertEqual(align([{"xiao": .8}, {"xiao": .7}], "小小"), (.8, .7))
        frames = [{"zhao": .9}, {"dao": .7}, {"yi": .4}]
        self.assertEqual(align(frames, "小道一", clipped=True), (.9, .7, .4))
        self.assertEqual(align(frames, "小道一")[0], 0.)

    def test_ctc_aggregates_homophones_not_blanks(self):
        frames = _syllable_frames(np.zeros((2, 4)), {0: "_", 1: "笑", 2: "小", 3: "▁the"})
        self.assertEqual(frames, [{"xiao": .5}, {"xiao": .5}])
        with self.assertRaises(ValueError):
            _syllable_frames(np.array([[np.nan]]), {0: "_"})

    def test_condition_does_not_change_replay_audio(self):
        source = np.zeros(12000, dtype="float32")
        source[4800:7200] = .9
        before = source.copy()
        view = condition(source)
        np.testing.assert_array_equal(source, before)
        self.assertLess(len(view), len(source))
        self.assertTrue(np.isfinite(view).all())
        self.assertEqual(view.dtype, source.dtype)
        self.assertTrue(np.all(condition(np.zeros_like(source)) == 0))

    def test_reject_nonfinite_and_short_responses(self):
        job = Panel("name", ("A小", "A大"), ("",), ("一条", "A小"))
        out = reply(job, "A小", {}, "")
        out["q06"]["scores"][0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            contrast(job, out)
        out["q06"]["scores"][0][0].pop(0)
        with self.assertRaises(ValueError):
            contrast(job, out)

    def test_likelihood_needs_free_speech_and_ctc_support(self):
        base = row("一条")
        job = panel(base, ev("A小", "一条"))
        out = reply(job, "A小", {"original": "A小"}, "ai xiao")
        self.assertEqual(resolve(base, job, out)["calls"], [dict(location="short_a", count=None)])
        for free, phones in [({}, "ai xiao"), ({"original": "A小"}, "yi tiao")]:
            self.assertIs(resolve(base, job, reply(job, "A小", free, phones)), base)
        for model in ("q06", "q17"):
            for voice, _ in out[model]["scores"]:
                voice[job.options.index("一条")] = 0.
        self.assertIs(resolve(base, job, out), base)
        self.assertEqual(base["calls"], [])

    def test_silence_is_a_prior_not_an_independent_vote(self):
        job = Panel("name", ("A大", "A小"), ("",), ("在打",))
        out = reply(job, "A大", {}, "")
        for v, q in out["q17"]["scores"]:
            v[1] = -3.
            q[1] = -40.
        summary = contrast(job, out)
        self.assertEqual(summary["votes"], 1)
        self.assertEqual(summary["name"], "A大")

    def test_negative_questions_commands_and_existing_reports_stay_untouched(self):
        for text in ("A小吗", "有人吗？", "没抢", "别走", "我在A大", "我走路", "可能A大",
                     "A小一枪", "给我打闪", "小道没脚步", "小道有人？", "我们还有一个"):
            self.assertIsNone(panel(row(text), ev(text, text)), text)
        self.assertIsNone(panel(row("一条", calls=[dict(location="mid", count=None)]), ev("A小", "一条")))
        self.assertIsNone(panel(row("一条", duration_ms=299), ev("A小", "一条")))
        self.assertIsNone(panel(row("一条", refinement="site-review"), ev("A小", "一条")))

    def test_clipped_vowel_does_not_create_a_count(self):
        base = row("找大")
        job = panel(base, ev("找到A", "找大"))
        out = reply(job, "小道", {}, "zhao dao yi", text="找到一")
        fixed = resolve(base, job, out)
        self.assertEqual(fixed["calls"], [dict(location="short_a", count=None)])
        self.assertEqual(fixed["refinement"], "number-review")
        self.assertEqual(fixed["before_text"], base["raw_text"])
        self.assertEqual(resolve(base, job, reply(job, "小道", {}, "xiao dao yi", text="小道一"))
                         ["calls"][0]["count"], 1)
        self.assertIs(resolve(base, job, reply(job, "小道", {}, "zhao dao ye", text="找到")), base)

    def test_ambiguous_door_is_not_a_mid_call(self):
        base = row("那么还有一个")
        job = panel(base, ev("门口还有一个", base["text"]))
        out = reply(job, "门口还有一个", {"original": "门口还有一个"}, "men kou hai you yi ge")
        fixed = resolve(base, job, out)
        self.assertEqual(fixed["refinement"], "relative-door")
        self.assertFalse(fixed["calls"])
        out["q06"]["free"]["joined"] = "中门那个还有一个"
        held = resolve(base, job, out)
        self.assertEqual(held["refinement"], "acoustic-review")
        self.assertEqual(held["text"], base["text"])
        self.assertFalse(held["calls"])

    def test_steps_require_the_audible_verb(self):
        base = row("哎喂走")
        job = panel(base, ev("A位中", "哎喂走"))
        out = reply(job, "L位走", {"slow": "走路"}, "ai wei zou lu")
        fixed = resolve(base, job, out)
        self.assertEqual(fixed["calls"], [dict(location="l_corner", count=None)])
        self.assertEqual(fixed["refinement"], "footsteps")
        self.assertIs(resolve(base, job, reply(job, "L位走", {"slow": "走了"}, "ai wei zou le")), base)

    def test_homophone_cannot_erase_real_negation(self):
        base = row("哎大厨")
        job = panel(base, ev("没大厨人", "哎大厨"))
        out = reply(job, "A大出人", {"rapid": "A大出人"}, "ai da chu ren")
        out["q17"]["free"] = {"original": "哎大厨人"}
        self.assertEqual(resolve(base, job, out)["calls"], [dict(location="long_a", count=None)])
        out["ctc"][0]["frames"][0]["mei"] = .3
        self.assertIs(resolve(base, job, out), base)
        for t in ("没出人", "A大没出人", "没大厨人", "没人在A大", "大厨出人了吗"):
            self.assertIsNone(panel(row(t), ev(t, "哎大厨")))
        self.assertIsNone(panel(base, ev("A大没出人", "哎大厨")))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.prev = row("中门两个", id="prev", calls=[dict(location="mid_doors", count=2)])
        self.next = row("他家有一个", start_ms=1260, onset_ms=1360, end_ms=2120)
        self.job = panel(self.next, ev("他家有一个", "比较有一个"), 0)

    def test_context_is_causal_and_same_source_only(self):
        self.assertEqual(_earlier([self.next, self.prev]), {0: 1})
        for change in (dict(speaker="b"), dict(round=4), dict(match="m2"), dict(source="other"),
                       dict(start_ms=920), dict(onset_ms=None), dict(start_ms=1861, onset_ms=1900)):
            self.assertFalse(_earlier([self.prev, dict(self.next, **change)]))
        self.assertEqual(_earlier([self.prev, dict(self.next, start_ms=1860, onset_ms=1900)]), {1: 0})

    def test_prior_does_not_supply_count_or_override_current_audio(self):
        out = reply(self.job, "中门有一个", {"joined": "中门两个，中门有一个"}, "men you yi ge", text="有一个")
        fixed = resolve(self.next, self.job, out, self.prev)
        self.assertEqual(fixed["calls"], [dict(location="mid_doors", count=1)])
        self.assertEqual(self.prev["calls"][0]["count"], 2)
        self.assertIs(resolve(self.next, self.job, out), self.next)
        out["q17"]["free"]["joined-slow"] = "中门两个，中门有两个"
        self.assertIs(resolve(self.next, self.job, out, self.prev), self.next)
        out["q17"]["free"].clear()
        self.assertIs(resolve(self.next, self.job, out, self.prev), self.next)
        self.assertIsNone(panel(self.next, ev("他家有一个", "比较有两个"), 0))

    def test_previous_echo_is_not_a_new_report(self):
        prev = dict(self.prev, text="中门有一个，中门有一个")
        out = reply(self.job, "中门有一个", {"joined": prev["text"]}, "men you yi ge", text="有一个")
        self.assertIs(resolve(self.next, self.job, out, prev), self.next)

    def test_full_stage_is_sparse_and_keeps_input_order(self):
        rows = [self.next, row("嗯"), self.prev]
        evidence = [ev("他家有一个", "比较有一个"), ev("嗯"), ev("中门两个")]
        class Models:
            def score_radio(self, waves, jobs):
                self.jobs = jobs
                return [reply(j, "中门有一个", {"joined": "中门两个，中门有一个"}, "men you yi ge",
                              text="有一个") for _, j in jobs]
        requests, model = {}, Models()
        out = finish_acoustic(rows, evidence, rows, model, [None]*3, requests)
        self.assertEqual(requests, {"acoustic": 1, "acoustic-joined": 1})
        self.assertEqual(model.jobs[0][1].previous, 2)
        self.assertEqual(out[1:], rows[1:])
        self.assertFalse(rows[0]["calls"])
        self.assertEqual(out[0]["calls"][0]["count"], 1)
        self.assertEqual(out[0]["acoustic"]["peer_id"], "prev")
        self.assertEqual(out[0]["acoustic"]["gap_ms"], 300)
