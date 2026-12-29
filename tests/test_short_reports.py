"""Fictional short radio, speaker-side and missing data checks."""
import unittest

from src.multiasr.radio import link_cover_hints
from src.multiasr.short_reports import finish_short, resolve_short
from src.multiasr.review import ReviewVerifier, ReviewRegions


def clip(text, **kw):
    return dict(dict(text=text, calls=[], duration_ms=900, speaker="a", match="local",
                     round=1, source="demo", onset_ms=1000, start_ms=800, end_ms=1700), **kw)


def fix(text, extra=None, **kw):
    return resolve_short(clip(text, **kw), {"q06-terms": text, "q17-team": text}, extra or {})


class ShortReportTests(unittest.TestCase):
    def test_enemy_death_is_not_a_live_report(self):
        for text, location in (("小道掉一个", "short_a"), ("B掉了一个", "site_b"), ("中门掉了1个", "mid_doors")):
            row = fix(text, calls=[dict(location=location, count=1)])
            self.assertEqual(row["calls"], [])
            self.assertEqual(row["enemy_down"], dict(location=location, count=1))
        for word, live in (("还有人", None), ("还有两个", 2), ("还剩1个", 1)):
            row = fix("小道掉了三个，" + word)
            self.assertEqual(row["enemy_down"]["count"], 3)
            self.assertEqual(row["calls"], [dict(location="short_a", count=live)])
        for word in ("我掉了一个", "B掉了一个吗？", "小道掉包", "B掉了把AK", "B掉了一个，还有A大两个"):
            self.assertEqual(fix(word), clip(word))
        cut = fix("小道掉，小道。", calls=[dict(location="short_a", count=None)])
        self.assertEqual((cut["refinement"], cut["calls"]), ("drop-review", []))
        self.assertNotIn("enemy_down", cut)

    def test_home_is_relative_and_uses_no_future_frame(self):
        match = dict(teams={"x":["a"], "y":["b"]}, sample_ms=125, sync=dict(verified=True),
                     rounds=[dict(round=1, start_ms=0, end_ms=3000)])
        frames = [dict(time=t, players={"a": dict(side=side)}) for t,side in [(990,"T"), (1010,"CT")]]
        verifier = ReviewVerifier(match, ReviewRegions.load(), {1:frames})
        for side, t, place in (("T",1000,"t_spawn"), ("CT",1010,"ct_spawn")):
            for word, count in (("我们家，我们家", None), ("就在我们家", None), ("我们家有两个",2)):
                row = fix(word, onset_ms=t)
                bound = verifier.bind_home(row)
                self.assertEqual(bound["home_side"],side)
                self.assertEqual(bound["calls"], [dict(location=place,count=count)])
                self.assertEqual(row["calls"], [])
        for text in ("回我们家", "我们家吗？", "我们家没人", "我在我们家", "我们家"):
            self.assertEqual(fix(text), clip(text))
        for t in (None, 750, 1500):
            self.assertFalse(verifier.bind_home(fix("就在我们家",onset_ms=t))["calls"])
        match["sync"]["verified"] = False
        self.assertFalse(verifier.bind_home(fix("就在我们家"))["calls"])

    def test_only_short_disputes_use_acoustic_recheck(self):
        class Probe:
            def relisten(self, waves, indices, *, places):
                self.args = indices, places
                return [{"q06-0":"B掉了一个", "q17-0":"B掉了一个"},
                        {"q06-1":"要闪光等一下", "q17-1":"要闪光等一下"}]
        model, requests = Probe(), {}
        rows = [clip("B调了一个。"), clip("B调了一个吗？"), clip("要上国，等一下。")]
        fixed = finish_short(rows, [{}]*3, model, [None]*3, requests)
        self.assertEqual(model.args, ([0,2], True))
        self.assertEqual(requests["place-relisten"],2)
        self.assertEqual(fixed[0]["before_text"], rows[0]["text"])
        self.assertEqual(fixed[1], rows[1])
        self.assertEqual(fixed[2]["text"], "要闪光，等一下。")
        self.assertTrue(all(not r["calls"] for r in fixed))
        single = {"q06-0":"B掉了一个", "q06-1":"B掉了一个"}
        self.assertEqual(fix("B调了一个", single),clip("B调了一个"))

    def test_ambiguous_motion_and_box_do_not_assign_a_precise_target(self):
        single = {"q06-0":"跑了暗道了", "q06-1":"跑了暗道了"}
        self.assertEqual(fix("跑了按到了",single)["refinement"],"dark-review")
        moving = fix("跑了按到了",dict(single, **{"q17-1":"跑了暗道了"}))
        self.assertEqual((moving["hint_location"], moving["calls"]), ("dark_path", []))
        first = clip("箱子后面")
        second = fix("B一项在后面", {"q06-1":"B项后面","q17-0":"B箱后面","q17-1":"B箱后面"},
                     start_ms=3000,end_ms=3900)
        self.assertEqual(link_cover_hints([dict(first,speaker="b"),second])[1],second)
        linked = link_cover_hints([first,second])
        self.assertEqual(linked[1]["text"],"B箱子后面。")
        self.assertEqual(linked[1]["calls"],[])
        self.assertEqual(link_cover_hints(linked), linked)
