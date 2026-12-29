"""只用合成信号和可检查的文本候选测试分段复听。"""
from unittest import TestCase

import numpy as np

from src.multiasr.domain_profile import Evidence, finish_domain
from src.multiasr.domain_score import Reading
from src.multiasr.domain_spans import boundaries, extend_segments
from src.multiasr.domain_words import NAMES, parse
from src.multiasr.pipeline import attach_prediction


def heard(text, families=("q06", "q17")):
    keys = {key: .95 for key, label in NAMES.items() if label in text}
    return Evidence(tuple(Reading(k, text, .93) for k in families), keys, keys)


def sample(text, calls=(), **kw):
    return dict(text=text, calls=list(calls), raw_text="原话", selected="stub",
                raw_status="ok", match="demo", id=11, sha256="abc", duration_ms=2400,
                start_ms=500, onset_ms=620, end_ms=2900, **kw)


def resolve(row, *texts):
    pieces = [(j*600, j*600+600, heard(s)) for j, s in enumerate(texts)]
    return extend_segments(row, {}, heard(row["text"]), pieces)


class SegmentTests(TestCase):
    def test_partial_reader_needs_different_whole_sentence_model(self):
        row = sample("没听清")
        spans = [(0, 610, heard("中门一个", ("q06",))), (610, 1280, heard("我先退了"))]
        for caption, source in (("中门一个", "q06"), ("中门", "q17"),
                                ("中门两人", "q17"), ("帮我看中门", "q17")):
            self.assertIs(extend_segments(row, {}, heard(caption, (source,)), spans), row)
        out = extend_segments(row, {}, heard("中门一个，我先退了", ("q17",)), spans)
        self.assertEqual(out["calls"], [dict(location="mid_doors", count=1)])
        row = sample("中路狙，B通")
        self.assertEqual(resolve(row, "中路狙", "B通")["calls"], [dict(location="mid", count=None)])

    def test_audio_bounds_are_local_and_non_overlapping(self):
        tone = np.ones(8000, np.float32)*.15
        pause = np.zeros(1920, np.float32)
        x = np.concatenate([tone, pause, tone, np.ones(48, np.float32)*.1])
        old = x.copy()
        self.assertEqual(boundaries(x), [(0, 560), (560, 1123)])
        self.assertEqual(boundaries(np.concatenate([tone, pause[:640], tone])), [])
        for value in (tone, np.ones(32000), np.zeros(32000), np.tile(x, 9)):
            self.assertEqual(boundaries(value), [])
        self.assertEqual(len(boundaries(np.tile(x, 5))), 4)
        np.testing.assert_array_equal(x, old)

    def test_batch_keeps_identity_caption_and_calls(self):
        whole = sample("你看住B门，然后呢")
        whole.update(duration_ms=1120, end_ms=1620)
        second = sample("中门", [dict(location="mid_doors", count=2)])
        second.update(duration_ms=500, end_ms=1000, id=12)
        x = np.r_[np.ones(8000), np.zeros(1920), -np.ones(8000)].astype(np.float32)
        seen = []

        class Local:
            domain_segments = True

            def domain_evidence(self, batch):
                seen.append(batch)
                return [heard(s) for s in ("你看住B门", "你看住B门", "A大两个")]

        requests = {}
        out = finish_domain([whole, second], [{}, {}], Local(), [x, x[:8000]], requests)
        self.assertEqual(requests, {"domain-check": 1, "domain-spans": 2})
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][0], x)
        np.testing.assert_array_equal(np.concatenate(seen[0][1:]), x)
        self.assertIs(out[1], second)
        self.assertEqual(whole["calls"], [])
        self.assertEqual(out[0]["calls"], [dict(location="long_a", count=2)])
        self.assertEqual(out[0]["refinement"], "domain-segments")
        clip = attach_prediction(whole, out[0])
        self.assertEqual(clip["segment_evidence"][0]["start_ms"], 560)
        self.assertEqual(clip["segment_evidence"][0]["text"], "A大两个")
        for k in ("start_ms", "end_ms", "onset_ms", "text", "raw_text", "id", "duration_ms"):
            self.assertEqual(clip[k], whole[k])

    def test_local_contact_can_follow_or_precede_an_order(self):
        row = sample("你守A小")
        result = resolve(row, "你守A小", "中门一个")
        self.assertEqual(result["calls"], [dict(location="mid_doors", count=1)])
        row = sample("别看B门")
        result = resolve(row, "A大两个", "别看B门", "警家有人")
        self.assertEqual(result["calls"], [dict(location="long_a", count=2),
                                           dict(location="ct_spawn", count=None)])

    def test_bare_call_next_to_an_independent_turn(self):
        for a, b, key in (("中门", "我先退了", "mid_doors"), ("我先退了", "A大", "long_a"),
                          ("A小", "别说话让他先打", "short_a"), ("我丢颗烟上A小吧", "X箱", "x_box"),
                          ("黄车", "那小心B一吧", "yellow_car")):
            with self.subTest(a=a, b=b):
                row = sample(a+"，"+b)
                result = resolve(row, a, b)
                self.assertEqual(result["calls"], [dict(location=key, count=None)])
                self.assertEqual(result["text"], row["text"])
                spans = [(0, 600, heard(a)), (600, 1200, heard(b))]
                for family in ("q06", "q17"):
                    limited = heard(row["text"], (family, family))
                    self.assertIs(extend_segments(row, {}, limited, spans), row)

    def test_new_shout_does_not_complete_a_pending_order_or_repeat_its_target(self):
        for a, b in (("我已经去中门了", "X箱"), ("我已经去B通了", "B一"),
                     ("我丢颗烟上A小吧", "A小"), ("我看", "A大"), ("小心", "中门"),
                     ("我准备去沙地", "A小"), ("我先退了", "A门有人吗"),
                     ("B通", "小心B一"), ("中门", "我去守中门")):
            with self.subTest(a=a, b=b):
                row = sample(a+"，"+b)
                self.assertIs(resolve(row, a, b), row)
        for text in ("A大别管了我看，中门", "B通别管了我守，A大"):
            self.assertFalse(parse(text).calls, text)

    def test_footsteps_from_rejected_speech_cannot_leak_to_another_report(self):
        row = sample("警家脚步是我")
        out = resolve(row, "警家脚步是我", "中门一个")
        self.assertEqual(out["calls"], [dict(location="mid_doors", count=1)])
        self.assertFalse(out.get("sound_warning"))
        row = sample("我守警家")
        out = resolve(row, "我守警家", "中门有脚步", "A大两个")
        self.assertEqual(out["sound_locations"], ["mid_doors"])


    def test_pauses_inside_instructions_and_negative_statements(self):
        for chunks in [("帮我看一下", "A大"), ("我在", "A门"), ("A门", "没人"),
                       ("我帮你架", "B门B门"), ("看住", "A小"), ("中门一个", "烟"),
                       ("你先帮我看", "A门", "你去守B门"), ("中门一个", "死了"),
                       ("我要去", "警家"), ("A大", "我来架枪")]:
            with self.subTest(chunks=chunks):
                row = sample("，".join(chunks))
                self.assertIs(resolve(row, *chunks), row)

    def test_dont_overrule_scope_side_or_previous_number(self):
        row = sample("你去守中门")
        self.assertIs(resolve(row, "A门", "中门一个"), row)
        row = sample("打B了", side_reports=[{"location": "site_b"}])
        self.assertIs(resolve(row, "打B了", "中门两个"), row)
        row = sample("A小两个", [dict(location="short_a", count=2)])
        self.assertIs(resolve(row, "中门一个", "A小一个"), row)
        for broad, precise, target in [("B通", "B一来了", "b1"), ("中门", "X箱后", "x_box")]:
            row = sample(precise, [dict(location=target, count=None)])
            self.assertIs(resolve(row, broad, precise), row)

    def test_no_vote_from_duplicate_models_or_overlapping_samples(self):
        row = sample("没听清")
        for a, b in ((-5, 600), (500, 1100), (600, 600), (600, 2600)):
            spans = [(0, 600, heard("A小一个")), (a, b, heard("警家两个"))]
            self.assertIs(extend_segments(row, {}, heard(""), spans), row)
        spans = [(0, 600, heard("A大两个", ("q17", "q17"))), (600, 1200, heard("我先退了"))]
        self.assertIs(extend_segments(row, {}, heard(""), spans), row)
