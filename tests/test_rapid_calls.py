"""Fictional probes for the new-match decoder. No experiments or reference data."""
import unittest

import numpy as np

from src.multiasr.models import _rapid_view
from src.multiasr.rapid_calls import resolve_rapid, link_radio, finish_rapid
from src.multiasr.review import ReviewVerifier, ReviewRegions


def clip(text, start=0, speaker="p1", **kwargs):
    return dict(text=text, raw_text=text, calls=[], duration_ms=900, speaker=speaker, match="demo",
                source="demo", round=1, start_ms=start, onset_ms=start+100, end_ms=start+900, **kwargs)


def candidates(a, b=None, **others):
    return {"q06-terms": a, "q17-team": b or a, **others}


class RapidTests(unittest.TestCase):
    def test_acoustic_views_leave_input_alone(self):
        x = np.zeros(16000, dtype="float32")
        x[400] = .5
        before = x.copy()
        for variant, speed in enumerate((.92, .82)):
            y = _rapid_view(x, variant)
            self.assertTrue(np.isfinite(y).all())
            self.assertAlmostEqual(len(y), len(x)/speed, delta=1)
            self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(x, before)

    def test_repeated_phrase_has_one_count_and_preserves_source(self):
        row = clip("报一下，报一下")
        ev = candidates("A门两个，A门两个", row["text"])
        self.assertEqual(resolve_rapid(row, ev, {"q06-0": "A门两个A门两个"}), row)
        fixed = resolve_rapid(row, ev, {"q17-1": "A门两个A门两个"})
        self.assertEqual(fixed["calls"], [dict(location="long_doors", count=2)])
        self.assertEqual(fixed["raw_text"], row["text"])
        self.assertEqual(resolve_rapid(fixed, ev, {}), fixed)

    def test_rapid_count_requires_acoustic_agreement(self):
        row = clip("东门俩")
        ev = candidates("东门俩", "中门的")
        for ctc in ("", "东门三个", "我们俩"):
            self.assertEqual(resolve_rapid(row, ev, {}, ctc), row)
        fixed = resolve_rapid(row, ev, {}, "同门俩")
        self.assertEqual(fixed["calls"], [dict(location="mid_doors", count=2)])

    def test_clipped_letter_veto(self):
        row = clip("太少")
        ev = candidates("A小", "太少")
        self.assertEqual(resolve_rapid(row, ev, {"q06-1":"A小"}), row)
        extra = {"q17-1":"A小"}
        self.assertEqual(resolve_rapid(row, ev, extra)["calls"][0]["location"], "short_a")
        self.assertEqual(resolve_rapid(row, ev, dict(extra, **{"q17-0":"A大"})), row)

    def test_questions_and_orders_do_not_become_calls(self):
        for t in ("A大出了？", "A小有人吗", "我去中门", "别去A大", "中路没人", "给我打闪", "小道掉了一个"):
            row = clip(t)
            self.assertEqual(resolve_rapid(row, candidates(t), {"q17-0":"A大", "q06-1":"A大"}), row)

    def test_flash_is_bound_only_at_verified_onset(self):
        row = resolve_rapid(clip("A大爆闪"), candidates("A大爆闪"), {})
        self.assertFalse(row["calls"])
        match = dict(teams={"a":["p1"],"b":["p2"]}, sample_ms=125,
                     rounds=[dict(round=1,start_ms=0,end_ms=5000)], sync=dict(verified=True))
        frames = {1:[dict(time=0,players={"p1":dict(side="T")}),
                     dict(time=125,players={"p1":dict(side="CT")})]}
        verify = ReviewVerifier(match, ReviewRegions.load(), frames)
        self.assertEqual(verify.bind_home(row)["flash_side"], "T")
        self.assertEqual(verify.bind_home(row)["calls"], [])
        later = dict(row, onset_ms=130)
        self.assertEqual(verify.bind_home(later)["calls"], [dict(location="long_a", count=None)])
        for onset in (None, 400):
            self.assertNotIn("flash_side", verify.bind_home(dict(row, onset_ms=onset)))
        match["sync"]["verified"] = False
        self.assertEqual(verify.bind_home(later), later)

    def test_same_team_pair_guard_never_inherits_counts(self):
        first = clip("警家两个，小道一个")
        first["calls"] = [dict(location="ct_spawn",count=2),dict(location="short_a",count=1)]
        t = "你家小道你家小道"
        row = clip(t, 1200, "p2")
        extra = {"small-chain":"警家小道", "medium-chain":"警家小道"}
        provisional = resolve_rapid(row, candidates(t), extra)
        self.assertEqual(provisional["refinement"], "pair-review")
        teams = {"a":["p1","p2"], "b":["p3"]}
        for prior in (dict(first,speaker="p3"),dict(first,round=2),dict(first,source="external"),
                      dict(first,onset_ms=2000),dict(first,refinement="pair-confirmed")):
            self.assertEqual(link_radio([prior, provisional], teams)[1], provisional)
        result = link_radio([first,provisional],teams)[1]
        self.assertEqual([c["count"] for c in result["calls"]], [None,None])
        self.assertEqual(result["onset_ms"], row["onset_ms"])
        self.assertEqual(result["raw_text"], t)

    def test_head_hit_is_never_an_enemy_location(self):
        row = clip("两个桥头")
        ev = candidates(row["text"])
        self.assertEqual(resolve_rapid(row, ev, {}), row)
        hit = resolve_rapid(row, ev, {"q17-0":"两个敲头"})
        self.assertEqual((hit["text"],hit["calls"]), ("两个敲头",[]))
        next_clip = clip("枪都掉了", 1150)
        linked = link_radio([hit,next_clip], {"a":["p1"]})[1]
        self.assertEqual(linked["refinement"], "head-down-review")
        self.assertEqual(linked["calls"], [])
        self.assertEqual(linked["text"], next_clip["text"])

    def test_new_decodes_are_sparse_and_paired(self):
        class Models:
            def relisten(self, waves, indices, *, rapid):
                return [{"q17-0":"A小近点贴了"} for i in indices]
        words = ["有烟吗", "哎，小经典贴了"]
        requests = {}
        _, fixed = finish_rapid([clip(t) for t in words], [candidates(t) for t in words],
                                Models(), [None,None], requests)
        self.assertEqual(requests["rapid-relisten"],1)
        self.assertEqual(fixed["calls"],[dict(location="short_a",count=None)])

    def test_negated_second_location(self):
        text = "在中门那边，他不在警家里"
        result = resolve_rapid(clip(text), candidates(text), {})
        self.assertEqual(result["calls"], [dict(location="mid_doors", count=None)])

    def test_explicit_locations_and_ambiguous_smoke(self):
        for t, place in [("中远出了", "top_mid"), ("A大出了，我退了", "long_a"),
                         ("A口摸过来了", "long_doors"), ("A小近点贴了", "short_a")]:
            self.assertEqual(resolve_rapid(clip(t), candidates(t), {})["calls"],
                             [dict(location=place, count=None)])
        for t in ["中烟出了", "我打爆闪", "给个爆闪", "A口摸过来了吗"]:
            self.assertEqual(resolve_rapid(clip(t), candidates(t), {}), clip(t))
        self.assertFalse(resolve_rapid(clip("中远出了"), candidates("中远出了", "中烟出了"), {})["calls"])

    def test_repeated_count_disagreement_veto(self):
        text = "A门两个A门两个"
        self.assertEqual(resolve_rapid(clip(text), candidates(text), {"q06-1":"A门三个A门三个"}), clip(text))

    def test_smoke_event_pairing_is_local_and_anonymous(self):
        from src.multiasr.smoke import intervals
        event = dict(entityid=7, x=10, y=5, z=0, tick=20, user_name="private")
        events = {"smokegrenade_detonate":[event,dict(event,tick=60)],
                  "smokegrenade_expired":[dict(event,tick=45),dict(event,tick=90)]}
        self.assertEqual(intervals(events, dict(start_tick=10, end_tick=80)),
                         [dict(start=20,end=45,xyz=[10,5,0])])

    def test_nearest_smoke_needs_live_speaker_and_separation(self):
        from src.multiasr.smoke import nearest, sighting
        cloud = dict(xyz=[100,20,0],pos=[1,2])
        person = dict(xyz=[0,0,0],alive=True)
        frame = dict(players={"p1":person},smokes=[cloud,dict(xyz=[10,20,160])])
        self.assertIs(nearest(frame,"p1"),cloud)
        self.assertIsNone(nearest(frame,"p2"))
        frame["smokes"].append(dict(xyz=[125,10,0]))
        self.assertIsNone(nearest(frame,"p1"))
        frame["smokes"].pop()
        person["alive"] = False
        self.assertIsNone(nearest(frame,"p1"))
        self.assertEqual(sighting("烟后有一个")["count"],1)
        self.assertIsNone(sighting("烟里一个狙")["count"])
        for t in ("烟里没人","我在烟里","烟后有人吗","来个烟","然后有一个"):
            self.assertIsNone(sighting(t))

    def test_smoke_hint_requires_clock_and_does_not_count_enemies(self):
        match = dict(teams={"a":["p1"],"b":["p2"]},sample_ms=125,
                     rounds=[dict(round=1,start_ms=0,end_ms=5000)], sync=dict(verified=True))
        frame = dict(time=50,players={"p1":dict(xyz=[0,0,0],alive=True)},
                     smokes=[dict(xyz=[100,0,0],pos=[50,30])])
        verifier = ReviewVerifier(match, ReviewRegions.load(), {1:[frame]})
        row = clip("烟里一个狙")
        bound = verifier.bind_home(row)
        self.assertEqual(bound["smoke_hint"],dict(description="烟里",count=None,pos=[50,30]))
        self.assertEqual(bound["calls"],[])
        match["sync"]["verified"] = False
        self.assertNotIn("pos",verifier.bind_home(row)["smoke_hint"])
