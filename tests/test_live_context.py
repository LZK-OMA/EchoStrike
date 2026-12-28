"""Synthetic live recognition and split-caption checks, independent of benchmarks."""
import unittest

from src.multiasr.count_links import link_counts
from src.multiasr.short_consensus import reconcile, needs_contrast


def call(key, count=None):
    return dict(location=key, count=count)


def clip(text, *calls, start=0, speaker="p1", **fields):
    data = dict(match="demo", round=3, id=str(start), speaker=speaker, source="demo",
                start_ms=start, onset_ms=start+100, end_ms=start+900, duration_ms=900,
                text=text, raw_text=text, calls=list(calls))
    return dict(data, **fields)


def evidence(a, b=None, small="", medium="", plain=""):
    return {"q06-terms": a, "q17-team": b or a, "small-plain": plain,
            "small-digits": small, "medium-digits": medium}


class ConsensusTests(unittest.TestCase):
    def test_floor_requires_independent_digit_and_unprompted_support(self):
        for ordinal, floor in (("第一", "B1"), ("第二", "B2")):
            row = clip(ordinal)
            signal = evidence(ordinal, small=floor, medium=floor)
            self.assertTrue(needs_contrast(row, signal))
            held = reconcile(row, signal)
            self.assertEqual((held["floor_candidate"], held["text"], held["calls"]), (floor, ordinal, []))
            signal["small-plain"] = floor
            fixed = reconcile(row, signal)
            self.assertEqual(fixed["calls"], [call(floor.lower())])
            self.assertEqual(fixed["raw_text"], ordinal)
            self.assertEqual(reconcile(fixed, signal), fixed)
            signal["medium-terms"] = "B2" if floor == "B1" else "B1"
            self.assertEqual(reconcile(row, signal), row)

    def test_ordinal_context_is_not_an_enemy_floor_or_count(self):
        for phrase in ("第一把", "第一？", "第一个", "第一能压", "第二个", "先拿第一", "第一个人"):
            e = evidence(phrase, small="B1", medium="B1", plain="B1")
            self.assertFalse(reconcile(clip(phrase), e)["calls"])
        signals = evidence("第一", "第二", small="B1", medium="B1", plain="B1")
        self.assertFalse(reconcile(clip("第一"), signals)["calls"])
        self.assertFalse(reconcile(clip("第一"), evidence("第一", small="B", medium="B"))["calls"])

    def test_a_side_needs_a_literal_and_the_same_tail(self):
        for mistaken, target, location in (("一大", "A大", "long_a"), ("一小来了", "A小来了", "short_a")):
            row = clip(mistaken)
            result = reconcile(row, evidence(mistaken, target))
            self.assertEqual((result["text"], result["calls"]), (target, [call(location)]))
            for other in (mistaken, target+"？", "A大有人吗", "去A小"):
                self.assertEqual(reconcile(row, evidence(mistaken, other)), row)

    def test_a_utility_and_uncertain_estimates_change_text_only(self):
        for a, b, s, m in (("一小在清", "一小在青", "A小在清", "A小在轻"),
                            ("我把一脚淹了", "我把一小淹了", "我把A小研了", "我把A小咽了")):
            e = evidence(a, b, s, m)
            self.assertFalse(reconcile(clip(a), e)["calls"])
            self.assertIn("A小", reconcile(clip(a), e)["text"])
            e["medium-digits"] = "A大"
            self.assertEqual(reconcile(clip(a), e), clip(a))
        phrase = "北大应该还有一个"
        e = evidence(phrase, "A大应该还有一个")
        self.assertEqual(reconcile(clip(phrase), e), clip(phrase))
        e["small-E"] = "A大应该还有一个"
        result = reconcile(clip(phrase), e)
        self.assertEqual((result["text"], result["calls"]), ("A大应该还有一个", []))

    def test_split_warning_preserves_narrow_count_and_rejects_conflicts(self):
        text = "两个A大的，三人抢的，一个B。"
        row = clip(text, call("long_a", 2))
        e = evidence(text)
        self.assertEqual(reconcile(row, e), row)
        e["small-E"] = "2个A大的，3人抢的，1个B。"
        result = reconcile(row, e)
        self.assertEqual(result["calls"], [call("long_a", 2), call("site_b", 1)])
        self.assertEqual(row["calls"], result["before_calls"])
        for other in ("两个A大，一个B吗？", "两个A大，一个B1", "两个A大，两个B", "两个A大去一个B"):
            self.assertEqual(reconcile(row, dict(e, **{"q17-team":other})), row)

    def test_cutoff_retains_first_location_without_inventing_a_second(self):
        text = "两个A大，两个A小"
        r = clip(text, call("long_a", 2), call("short_a", 2))
        e = evidence(text, "两个一大两个一")
        self.assertEqual(reconcile(r, e), r)
        e["small-E"] = "两个A大两个A大"
        self.assertEqual(reconcile(r, e)["calls"], r["calls"][:1])
        e["q17-team"] = text
        self.assertEqual(reconcile(r, e), r)


class CountLinkTests(unittest.TestCase):
    def test_both_orders_original_order_and_no_count_duplication(self):
        for reverse in (True, False):
            point = clip("中门", call("mid_doors"), start=1200 if reverse else 0)
            count = clip("两个，两个", start=0 if reverse else 1200)
            result, other = link_counts([point, count])
            self.assertEqual(result["calls"], [call("mid_doors", 2)])
            self.assertEqual(other["calls"], [])
            self.assertEqual(result["before_calls"], point["calls"])
            self.assertEqual(result["count_link"]["peer_id"], count["id"])
            self.assertEqual(result["onset_ms"], point["onset_ms"])
            self.assertEqual(link_counts([result, other]), [result, other])

    def test_same_voice_stream_and_gap_required(self):
        p = clip("B1", call("b1"))
        n = clip("三名", start=1100)
        for fields in ({"speaker":"p2"}, {"round":4}, {"source":"external"}, {"speaker":None},
                       {"match":"other"}, {"onset_ms":None}, {"start_ms":800}, {"start_ms":3000,"end_ms":3900}):
            rows = [p, dict(n, **fields)]
            self.assertEqual(link_counts(rows), rows)
        result = link_counts([p, clip("一名", start=1000, speaker="p2"), n])
        self.assertEqual(result[0]["calls"], [call("b1", 3)])
        self.assertNotIn("count_link", result[1])

    def test_unlocated_and_long_gaps_allow_listening_only(self):
        count = clip("三个", start=2660)
        for place,status in ((clip("包点"), "unlocated"), (clip("A小", call("short_a")), "review")):
            result = link_counts([place,count])
            self.assertEqual(result[0]["count_link"]["status"], status)
            self.assertEqual(result[0]["calls"], place["calls"])
        result = link_counts([clip("A小", call("short_a"), raw_text="一小"),clip("三个", start=1050)])
        self.assertEqual(result[0]["count_link"]["status"], "review")

    def test_no_attachment_on_competing_neighbours_or_non_people(self):
        p = clip("A大", call("long_a"))
        n = clip("两个", start=1000)
        for text in ("B1", "第一个", "两把狙", "三个闪", "两个？", "两个人吗", "两个三个", "我去两个"):
            rows=[p,clip(text,start=1000)]
            self.assertEqual(link_counts(rows), rows)
        for rows in ([p,n,clip("A小",call("short_a"),start=2100)],
                     [p,n,clip("三个",start=2100)],
                     [p,clip("A小",call("short_a"),start=1050),clip("两个",start=2100)],
                     [p,clip("嗯",start=950),clip("三个",start=1900)],
                     [clip("中门",call("mid_doors",1)),n],
                     [clip("油桶",call("barrels")),n]):
            self.assertEqual(link_counts(rows),rows)
