"""Fictional, audio-independent checks for the live vocabulary and its vetoes."""
import unittest

from src.multiasr.accent_terms import link_boosts, needs_accent, resolve_accent


def clip(text, speaker="a", t=1000, calls=None):
    return dict(match="sample", source="demo", round=1, onset_ms=t, speaker=speaker,
                text=text, raw_text=text, duration_ms=1200, calls=calls or [])


def votes(a, b, small="", medium=""):
    return {"q06-terms": a, "q17-team": b, "small-game": small, "medium-radio": medium}


class AccentTests(unittest.TestCase):
    def test_smoke_needs_both_checkpoints_and_an_initial_decode(self):
        r = clip("耶力耶力")
        e = votes("烟里烟里", r["text"], "烟里烟里", "烟里烟里")
        result = resolve_accent(r, e)
        self.assertEqual((result["text"], result["calls"]), ("烟里，烟里。", []))
        self.assertEqual(result["raw_text"], result["before_text"])
        for key in ("q06-terms", "small-game", "medium-radio"):
            self.assertEqual(resolve_accent(r, {**e, key:"耶力耶力"}), r)
        for other in ("你说烟里吗", "烟边烟边", "烟里有几个人", "他很严厉"):
            self.assertFalse(needs_accent(clip(other), votes(other, other)))

    def test_boost_needs_same_team_overlap_and_echo(self):
        lead = resolve_accent(clip("孙教孙教"), votes("孙教孙教", "孙教孙教", "", "双架双架"))
        echo = resolve_accent(clip("放假","b",3000), votes("放假","放假","双架","双架"))
        other = clip("放假","b",1150)
        rows = [lead, other, echo]
        teams = {"one":["a","b"]}
        self.assertEqual(link_boosts(rows[:2], teams), rows[:2])
        self.assertEqual(link_boosts(rows, {"one":["a"],"two":["b"]}), rows)
        for kw in (dict(round=2), dict(onset_ms=5000), dict(source="external")):
            trial = [lead, other, dict(echo, **kw)]
            self.assertEqual(link_boosts(trial, teams), trial)
        fixed = link_boosts(rows, teams)
        self.assertEqual([v["text"] for v in fixed], ["双架，双架。","双架。","双架。"])
        self.assertTrue(all(v["calls"] == [] for v in fixed))
        self.assertFalse(needs_accent(clip("明天放假"), votes("明天放假","明天放假")))

    def test_preserve_uncertainty_for_smoke_and_barrels(self):
        a, b = "烟边烟边别了烟边烟", "烟别烟别别了烟别烟"
        e = votes(a,b)
        self.assertEqual(resolve_accent(clip(b),e),clip(b))
        e["small-plain"] = a
        self.assertEqual(resolve_accent(clip(b),e)["text"],a)
        r = resolve_accent(clip("有种有种"),votes("姚总姚总","有种有种","油桶油桶","油桶油桶"))
        self.assertEqual((r["refinement"],r["calls"]),("barrel-review",[]))

    def test_counts_are_not_shots_or_repeated_mentions(self):
        r = clip("中路狙击枪两个")
        e = votes("中路继续抢两个",r["text"],"中路积架两个","中路狙一枪两个")
        self.assertEqual(resolve_accent(r,e)["calls"],[dict(location="mid",count=2)])
        self.assertEqual(resolve_accent(r,{**e,"q06-terms":"中路继续抢三个"}),r)
        b = dict(location="site_b",count=1)
        r = clip("B一个以下一个"*2, calls=[b])
        e = votes("B一个一个小一个"*2,r["text"],"","B一个A小一个")
        e.update({"q06-slow":"B一个一小一个"*2, "q17-terms":"B一个一小一个"*2,
                  "medium-plain":"逼一个一小一个"})
        self.assertEqual(resolve_accent(r,e)["calls"],[b,dict(location="short_a",count=1)])
        self.assertEqual(resolve_accent(r,{**e,"medium-plain":"B2"}),r)
