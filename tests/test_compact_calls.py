"""Fictional compact speech probes. No map or player data."""
import unittest
from src.multiasr.compact_calls import compact_call, needs_support, finish_compact
from src.multiasr.short_reports import resolve_contrast


def row(text):
    return dict(text=text, calls=[], duration_ms=1100)


def parse(text, other=None, support=None):
    ev = {"q17-team": text, "q06-terms": other or text}
    return compact_call(row(text), ev, support or {})


class CompactTests(unittest.TestCase):
    def test_very_short_dark_report_requires_independent_support(self):
        class Models:
            def relisten(self, waves, indices, *, compact):
                return [{"q06-0": "暗道里", "q06-1": "暗道里"} for _ in indices]
        for sound, count in [("按到位", 1), ("很到位", 0)]:
            req = {}
            evidence = [{"q06-terms": "暗道位", "q17-team": "啊到了"}]
            result, = finish_compact([row("啊，到了。")], evidence, Models(), [None], req, lambda _: sound)
            self.assertEqual(len(result["calls"]), count)
            self.assertEqual(req["compact-ctc"], 1)
            if count:
                self.assertEqual(result["calls"], [dict(location="dark_path", count=None)])

    def test_forced_floor_requires_no_conflicting_literal_for_review(self):
        forced = dict(row("B一B一B一"), selected="whisper-contrast", calls=[dict(location="b1",count=None)])
        ev = {"q06-terms":"B B B", "q06-slow":"B B B", "q17-team":"逼逼逼"}
        self.assertEqual(compact_call(forced, ev, {})["calls"], [])
        ev["q17-terms"] = "B1 B1"
        self.assertEqual(compact_call(forced, ev, {}), forced)

    def test_split_and_repeat(self):
        for text, quantities in [("俩中一小", [2,1]), ("两个中，一个A小", [2,1]),
                                 ("一个中一个A小", [1,1]), ("俩中俩中也小俩中也小", [2,1])]:
            fixed = parse(text)
            self.assertEqual([c["location"] for c in fixed["calls"]], ["mid", "short_a"])
            self.assertEqual([c["count"] for c in fixed["calls"]], quantities)
        self.assertEqual(parse("俩中一小", "一个中一小")["calls"], [])
        for word in ("俩中一小吗", "我去中路", "还有一个中了", "一个中一个小？", "不是吧？", "一个中门"):
            self.assertEqual(parse(word),row(word))
        self.assertEqual(parse("还有一个中呢")["calls"],[dict(location="mid",count=1)])

    def test_weapons_and_directions_are_not_people(self):
        self.assertEqual(parse("A小一个法玛斯")["calls"], [dict(location="short_a",count=None)])
        self.assertEqual(parse("中路鸟狙一把M四")["calls"], [dict(location="mid",count=None)])
        self.assertEqual(parse("A大出了，A大出了！")["calls"],[dict(location="long_a",count=None)])
        for word in ("给我A小一个法玛斯", "中门掉了把AK", "A小一个法玛斯吗", "A大要出"):
            self.assertEqual(parse(word), row(word))

    def test_relisten_and_veto(self):
        for word in ("按到一个", "按到按到"):
            target = word.replace("按到", "暗道")
            result = parse(word, support={"q06-0":target,"q17-1":target})
            self.assertEqual(result["calls"][0]["location"], "dark_path")
            self.assertEqual(parse(word,support={"q06-0":target,"q06-1":target}), row(word))
        for word in ("我按到键了", "按到没？", "按哪一个？", "在暗道吗？"):
            self.assertFalse(needs_support(row(word),{"q17-team":word,"q06-terms":word}))
        tail = parse("按哪一个给我用？","按大一个飞我油",{"q06-0":"暗道一个飞我用","q17-1":"暗道一个飞了"})
        self.assertEqual(tail["calls"],[dict(location="dark_path",count=1)])
        self.assertEqual(tail["before_text"], "按哪一个给我用？")

    def test_unprompted_repeat_and_sand_ambiguity(self):
        item = row("比一比")
        ev = {"q06-slow":"BB","small-E":"BB"}
        self.assertEqual(resolve_contrast(item,ev,{"small-game":"BB","medium-game":"BB"}), item)
        result = resolve_contrast(item,ev,{"small-plain":"BB","medium-plain":"BB"})
        self.assertEqual(result["calls"],[dict(location="site_b",count=None)])
        mid = dict(location="mid",count=3)
        item = dict(row("三个中路沙地，中路三个"), calls=[mid,dict(location="sand",count=None)])
        result = resolve_contrast(item,{"q06-slow":"三个中路杀的"},
                                  {"small-plain":"三个中路殺的","medium-plain":"中路杀了"})
        self.assertEqual(result["calls"],[mid])
        self.assertEqual(result["before_calls"],item["calls"])

    def test_vowel_ambiguity_only_requests_a_second_listen(self):
        from src.multiasr.rapid_calls import resolve_rapid

        text = "我操！大爷的。"
        clues = {"medium-" + k: "我草，一大一大" for k in ("plain", "game", "radio")}
        for alternative in ("我才大了", "我才带了", "哇呆了"):
            ev = {"q17-team": text, "q06-terms": alternative}
            base = row(text)
            self.assertEqual(compact_call(base, ev, {}), base)
            for key in clues:
                self.assertEqual(compact_call(base, ev, dict(clues, **{key: "我带了"})), base)
            pending = compact_call(base, ev, clues)
            self.assertEqual(pending["refinement"], "long-repeat-review")
            self.assertFalse(pending["calls"])
            self.assertEqual(resolve_rapid(pending, ev, {}, "我带了"), pending)
            confirmed = resolve_rapid(pending, ev, {}, "我草一大一大")
            self.assertEqual(confirmed["calls"], [dict(location="long_a", count=None)])
            self.assertEqual(confirmed["refinement"], "repeat-confirmed")

    def test_ordinary_speech_does_not_expand_the_repeat_gate(self):
        from src.multiasr.compact_calls import _long_conflict

        def requested(first, second, **extra):
            return _long_conflict(dict(row(first), **extra), {"q06-terms": first, "q17-team": second})

        first, second = "哇带了", "我草大爷的"
        self.assertTrue(requested(first, second))
        self.assertTrue(requested(second, first))
        for a, b in ((first, "我才带了"), ("我带了", "我大了"), ("我没带了", second),
                     ("我才带了？", second), ("我才到了", second), ("我带了闪", second)):
            self.assertFalse(requested(a, b))
        self.assertFalse(requested(first, second, calls=[dict(location="long_a", count=1)]))
        self.assertFalse(requested(first, second, duration_ms=2101))
        self.assertFalse(requested(first, second, refinement="number-review"))
