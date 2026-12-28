"""Functional cases for live Dust II vocabulary, using only invented input."""
import unittest

import numpy as np

from src.multiasr.recognize import recognize
from src.multiasr.team_terms import needs_terms, resolve_terms


def caption(text):
    return dict(text=text, raw_text=text, duration_ms=1300, calls=[])


def evidence(first, second=None, small="", medium=""):
    return {"q17-team": first, "q06-terms": second or first, "small-team": small, "medium-team": medium}


class TeamTermTests(unittest.TestCase):
    def test_spawn_alarms_preserve_original_and_unknown_count(self):
        for phrase in ("CT，CT", "哎呀，C T C T。", "CT杀的我", "CT杀的我，CT杀的我", "CT有人"):
            original = caption(phrase)
            result = resolve_terms(original, evidence(phrase))
            self.assertEqual(result["calls"], [dict(location="ct_spawn", count=None)])
            self.assertEqual(result["text"], result["raw_text"])
            self.assertEqual(result["before_calls"], [])
            self.assertEqual(original["calls"], [])
            self.assertEqual(resolve_terms(result, evidence(phrase)), result)

    def test_team_and_utility_mentions_are_not_spawn_alarms(self):
        for phrase in ("CT", "我们是CT", "CT阵营", "CT没了", "我去CT", "CT杀了两个", "给CT烟",
                       "CT有人吗", "CT，CT？", "就CTM嘛", "先别扔CT，我蹭一个"):
            self.assertEqual(resolve_terms(caption(phrase), evidence(phrase)), caption(phrase))
        self.assertEqual(resolve_terms(caption("CT CT"), evidence("CT CT", "去CT")), caption("CT CT"))

    def test_crossing_is_direction_only_even_with_health_or_weapon(self):
        for phrase in ("过B", "过B了", "过B一滴", "过B1滴", "过B狙腿", "过B，过B"):
            result = resolve_terms(caption(phrase), evidence(phrase))
            self.assertEqual(result["movement"], dict(side="CT", origin="mid_doors", toward="site_b",
                                                      possible=["sand", "site_b"]))
            self.assertEqual(result["calls"], [])
            self.assertFalse(needs_terms(caption(phrase), evidence(phrase)))
        for phrase in ("过B1", "过B2", "B一", "中门", "我过B", "过B吗", "没过B", "别过B", "去B", "B点一滴"):
            self.assertEqual(resolve_terms(caption(phrase), evidence(phrase)), caption(phrase))

    def test_phonetic_route_evidence_required(self):
        row = caption("戈壁一滴")
        views = evidence(row["text"], "隔壁一地", small="过B1滴")
        self.assertTrue(needs_terms(row, views))
        self.assertEqual(resolve_terms(row, views), row)
        views["q06-slow"] = "过 B 一 D"
        result = resolve_terms(row, views)
        self.assertEqual((result["text"], result["calls"]), ("过B一滴。", []))
        self.assertEqual(result["raw_text"], row["text"])
        self.assertEqual(resolve_terms(caption("隔壁鸡腿"), evidence("隔壁鸡腿")), caption("隔壁鸡腿"))
        row = caption("锅壁鸡腿")
        views = evidence(row["text"], "锅逼鸡腿", small="过B组队")
        self.assertEqual(resolve_terms(row, views), row)
        views["medium-places"] = "过B具队"
        result = resolve_terms(row, views)
        self.assertEqual((result["refinement"], result["calls"]), ("crossing-review", []))

    def test_sand_requires_a_weapon_and_both_checkpoints(self):
        row = caption("沙里有狙。")
        views = evidence(row["text"], "少條狙", small="沙六G")
        self.assertTrue(needs_terms(row, views))
        self.assertEqual(resolve_terms(row, views), row)
        views["medium-places"] = "沙九G"
        result = resolve_terms(row, views)
        self.assertEqual((result["text"],result["calls"]), ("沙地有狙。",[dict(location="sand",count=None)]))
        self.assertEqual(result["before_text"], row["text"])
        views["medium-plain"] = "中门有狙"
        self.assertEqual(resolve_terms(row, views), row)
        for phrase in ("沙里", "沙里没有狙", "我在沙里有狙", "沙里有狙吗", "沙里有狙？",
                       "沙里有狙帮我拿", "沙里有烟", "山里有狙", "杀敌有狙", "这里有狙"):
            self.assertFalse(needs_terms(caption(phrase), evidence(phrase)))
        self.assertFalse(needs_terms(row, evidence(row["text"], "沙里没狙")))

    def test_new_declaration_must_follow_a_closed_question(self):
        phrase = "要吗？我出他们A大出了。"
        views = evidence(phrase, "要吗？我他们一大出了", "要吗？他们A大出了", "他们A大出了")
        result = resolve_terms(caption(phrase), views)
        self.assertEqual((result["text"],result["calls"]), ("要吗？他们A大出了。",[dict(location="long_a",count=None)]))
        views["small-team"] = "他们A小出了"
        self.assertEqual(resolve_terms(caption(phrase), views), caption(phrase))
        for other in ("要吗他们A大出了", "他们A大出了？", "他们A大出了吗", "是不是他们A大出了", "我们A大出了"):
            self.assertFalse(needs_terms(caption(other), evidence(other)))

    def test_ramp_motion_has_no_count_check(self):
        r = resolve_terms(caption("过斜坡了"), evidence("过斜坡了"))
        self.assertEqual((r["hint_location"],r["calls"]), ("a_ramp", []))

    def test_only_ambiguous_phrase_invokes_extra_decode(self):
        texts = ["沙里有狙", "CT CT", "过B一滴", "没看到"]
        jobs_seen = []

        class Models:
            def decode(self, waves, jobs, arm):
                return {k: [texts[i] for i in ids] for k,ids in jobs.items()}

            def plain_sites(self, waves, indices, contrast, terms, accents):
                jobs_seen.append((indices, contrast, terms))
                return [{"small-places":"沙里有狙", "medium-places":"沙地有狙"}]

        ids = [dict(match="fiction", id=str(i), duration_ms=1300, sha256=str(i)*64) for i in range(len(texts))]
        result, requests = recognize(ids, [np.zeros(20800)]*len(texts), Models())
        self.assertEqual(requests["term-check"], 1)
        self.assertEqual(jobs_seen, [([0],set(),{0})])
        self.assertEqual(result[0]["calls"][0]["location"], "sand")
        self.assertEqual(result[1]["calls"][0]["location"], "ct_spawn")
        self.assertEqual(result[2]["movement"]["origin"], "mid_doors")
        self.assertTrue(all(not r["calls"] for r in result[2:]))
