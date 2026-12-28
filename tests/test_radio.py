"""Synthetic probes for short live voice reports."""
import unittest

from src.multiasr.radio import link_cover_hints, needs_relisten, resolve_radio


def clip(text, **extra):
    return dict(dict(text=text, calls=[], duration_ms=820), **extra)


def votes(word):
    return {f"{model}-{i}": word for model in ("q06", "q17") for i in (0, 1)}


class RadioTests(unittest.TestCase):
    def test_site_counts_are_not_floors_or_additive(self):
        for text, site, count in [("B 就一个。", "site_b", 1), ("两个A两个A", "site_a", 2),
                                  ("三个 B，三个 B。", "site_b", 3)]:
            evidence = {"q06-terms": text, "q17-team": text}
            result = resolve_radio(clip(text), evidence)
            self.assertEqual(result["calls"], [dict(location=site, count=count)])
            self.assertEqual(result["refinement"], "site-number")
            self.assertEqual(resolve_radio(clip(text), {**evidence, "q17-team": "五个B"}), clip(text))
        for text in ("B一", "B2", "B一个？", "三个B两个B", "两个B一个A", "一个B去架", "B就一个吗"):
            self.assertEqual(resolve_radio(clip(text), {"q06-terms": text, "q17-team": text}), clip(text))

    def test_mid_and_l_sequences_require_literal_support(self):
        mid = clip("中院中院多，X箱X箱。", calls=[dict(location="x_box", count=None)])
        views = {"q06-terms": "中院中院多插箱插箱", "q17-team": "中院中院多插枪插枪"}
        self.assertEqual(resolve_radio(mid, views), mid)
        fixed = resolve_radio(mid, {**views, "small-E": mid["text"]})
        self.assertEqual([c["location"] for c in fixed["calls"]], ["top_mid", "x_box"])
        self.assertEqual(fixed["text"], "中远中远多，X箱X箱。")
        alarm = clip("插枪L位L位狙L位狙")
        views = {"q17-team": alarm["text"], "small-E": "X箱、L位、L位、G"}
        self.assertEqual([c["location"] for c in resolve_radio(alarm, views)["calls"]], ["x_box", "l_corner"])
        self.assertEqual(resolve_radio(alarm, {"q17-team": alarm["text"]}), alarm)

    def test_cover_hint_needs_adjacent_same_speaker_and_never_counts(self):
        a = clip("箱子后面。", match="new", round=1, source="demo", speaker="p1", start_ms=0, end_ms=820)
        b = dict(a, text="B一项在后面。", start_ms=3000, end_ms=3820)
        hint = link_cover_hints([b, a])[0]
        self.assertEqual(hint["refinement"], "cover-review")
        self.assertEqual((hint["text"], hint["calls"]), (b["text"], []))
        for change in (dict(speaker="p2"), dict(round=2), dict(source="other"), dict(start_ms=3321)):
            other = dict(b, **change)
            self.assertEqual(link_cover_hints([a, other]), [a, other])

    def test_sniper_hit_does_not_create_an_extra_opponent(self):
        hit = resolve_radio(clip("狙一枪！"), {})
        self.assertTrue(hit["damage_hint"])
        self.assertEqual(hit["calls"], [])
        calls = [dict(location="mid", count=2)]
        for kw in ({}, dict(calls=calls, refinement="mid-burst")):
            result = resolve_radio(clip("中路狙一枪，两个。", **kw), {})
            self.assertTrue(result["damage_hint"])
            self.assertEqual(result["calls"], calls)
            if kw:
                self.assertEqual(result["refinement"], "mid-burst")
        self.assertEqual(resolve_radio(clip("中门狙1枪。"), {})["calls"],
                         [dict(location="mid_doors", count=None)])

    def test_unconfirmed_damage_and_conflicts_are_preserved(self):
        for text in ("狙一枪？", "给我狙一枪", "中路狙", "我被狙一枪", "狙一枪两个", "狙击枪"):
            self.assertEqual(resolve_radio(clip(text), votes("狙一枪。")), clip(text))
        conflict = clip("中路狙一枪，两个", calls=[dict(location="mid", count=1)])
        self.assertEqual(resolve_radio(conflict, {}), conflict)

    def test_short_relisten_requires_two_models(self):
        row = clip("举一下。")
        evidence = votes("狙一枪。")
        self.assertTrue(needs_relisten(row))
        self.assertFalse(needs_relisten(dict(row, duration_ms=3001)))
        self.assertFalse(needs_relisten(dict(row, refinement="floor-review")))
        self.assertEqual(resolve_radio(row, {"q06-0": "狙一枪", "q06-1": "狙一枪"}), row)
        self.assertEqual(resolve_radio(row, dict(evidence, **{"q06-1": "举一下"})), row)
        hit = resolve_radio(row, evidence)
        self.assertEqual(hit["text"], "狙一枪。")
        self.assertEqual(hit["before_text"], row["text"])
        self.assertEqual(hit["calls"], [])
        self.assertTrue(hit["damage_hint"])
        uncertain = resolve_radio(clip("继续讲。"), {"q06-0": "狙一枪", "q06-1": "狙一枪", "q17-0": "狙击枪"})
        self.assertEqual(uncertain["refinement"], "sniper-review")
        self.assertEqual(uncertain["text"], "继续讲。")
        self.assertNotIn("damage_hint", uncertain)

    def test_utility_and_negative_reports_never_count(self):
        for before, after in [("要想。", "要闪。"), ("要中元伞跟我说啊。", "要中远闪跟我说啊。"),
                              ("要伞吗？", "要闪吗？"), ("中了没人。", "中路没人。")]:
            fixed = resolve_radio(clip(before), votes(after))
            self.assertEqual(fixed["text"], after)
            self.assertEqual(fixed["calls"], [])
            self.assertEqual(resolve_radio(clip(before), {}), clip(before))
        self.assertFalse(needs_relisten(clip("你要想清楚。")))
