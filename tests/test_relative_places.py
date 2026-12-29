"""纯虚构的回合、说话人和报点。"""
import unittest

from src.multiasr.clauses import interpret
from src.multiasr.dialogue_context import link_dialogue
from src.multiasr.review import ReviewRegions, ReviewVerifier


def record(text, key=None, n=None, *, speaker="p", start=1000):
    return dict(match="m", source="demo", speaker=speaker, round=1, id=str(start), text=text, raw_text=text,
                start_ms=start, onset_ms=start, end_ms=start + 500, duration_ms=500,
                calls=[dict(location=key, count=n)] if key else [])


def verify(xyz, *, enemy=(1500, 1600, 18), death=None, gap=False, verified=True):
    regions = ReviewRegions.load()
    match = dict(teams={"a": ["p", "q"], "b": ["x"]}, sample_ms=125, sync=dict(verified=verified),
                 rounds=[dict(round=1, start_ms=0, end_ms=8000)])
    frames = []
    for t in range(0, 1500, 125):
        if gap and t == 750:
            continue
        alive = death is None or t < death
        frames.append(dict(time=t, players={
            "p": dict(alive=alive, xyz=xyz if alive else enemy, location=None),
            "x": dict(alive=True, xyz=enemy, location=regions.locate(*enemy)),
        }))
    return ReviewVerifier(match, regions, {1: frames})


class RelativePlaceTests(unittest.TestCase):
    def test_subphrase_has_its_own_map_scope_and_keeps_the_onset(self):
        v = verify((-140, 565, 1))
        row = dict(record("你架 A 小", "mid", 2), refinement="domain-segments",
                   segment_evidence=[dict(locations=["mid"], text="中路两个")])
        for side, expected in [("T", ["mid_doors"]), ("CT", ["mid", "top_mid", "dark_path"])]:
            for frame in v.frames_by_round[1]:
                frame["players"]["p"]["side"] = side
            self.assertEqual(v.verify_call(row, row["calls"][0])["scope"], expected)
            prev = dict(row, previous_refinement="mid-count",
                        segment_evidence=[dict(locations=["long_a"], text="A大")])
            self.assertEqual(v.verify_call(prev, row["calls"][0])["scope"], expected)
        for key, word, name in [("l_corner", "A小L位", "A小L位"), ("barrels", "B点油桶", "B包点油桶")]:
            local = dict(row, text="中路油桶，L位", segment_evidence=[dict(locations=[key], text=word)])
            self.assertEqual(v.verify_call(local, dict(location=key))["qualified_name"], name)
        self.assertEqual(row["text"], "你架 A 小")

    def test_static_yellow_car_aligns_to_white_shape_on_local_radar(self):
        v = verify((-1700, 2060, 15), verified=False)
        row = record("黄车一个", "yellow_car", 1)
        bound = v.bind_home(row)
        marker, = bound["place_hints"]
        self.assertFalse(marker["inferred"])
        self.assertEqual(marker["basis"], "named")
        self.assertEqual(marker["name"], "A 门外黄车")
        self.assertEqual(marker["count"], 1)
        x, y = marker["pos"]
        self.assertAlmostEqual(x, 712 * 900/1024)
        self.assertAlmostEqual(y, 746 * 900/1024)
        self.assertEqual(len(marker["outline"]), 4)
        self.assertEqual(row["calls"], bound["calls"])
        check = v.verify_call(bound, row["calls"][0])
        self.assertIsNone(check["position_match"])

    def test_vehicle_inference_is_not_an_enemy_search(self):
        row = record("车位右手", "car")
        for point, expected in [((750, 50, 2), "yellow_car"), ((1600, 1950, 10), "blue_car"),
                                ((-1600, 1890, 20), "b_car"), ((-1760, -900, 30), "spawn_car")]:
            one = verify(point).bind_home(row)
            marker, = one["place_hints"]
            self.assertEqual(marker["location"], expected)
            self.assertTrue(marker["inferred"])
            self.assertEqual(one, verify(point, enemy=(-1777, 2680, 62)).bind_home(row))
            self.assertEqual(one["calls"], row["calls"])
            self.assertEqual(one, verify(point).bind_home(one))

    def test_dead_callers_last_position_never_the_spectated_player(self):
        row = record("箱子这个地方")
        v = verify((-310, 1450, 32), death=625)
        ref, = v.bind_home(row)["place_hints"]
        self.assertEqual((ref["location"], ref["basis"], ref["lag_ms"]), ("x_box", "last_alive", 500))
        for other in [verify((-310, 1450, 32), death=625, gap=True), verify((10, 30, 5), verified=False),
                      verify((float("inf"), 330, 1)), verify((0, 40, 5), death=0)]:
            self.assertNotIn("pos", other.bind_home(row)["place_hints"][0])
        self.assertNotIn("pos", v.bind_home(dict(row, onset_ms=None))["place_hints"][0])

    def test_generic_sites_and_boxes_are_marked_as_guesses(self):
        for text, xyz, target in [
            ("包点，包点", (700, 2450, 15), "site_a"),
            ("包点还有一个", (-1790, 2120, 12), "site_b"),
            ("箱子这个地方", (818, 1040, 0), "blue_box"),
            ("箱子后面", (-1830, 2310, 20), "big_box"),
        ]:
            bound = verify(xyz).bind_home(record(text))
            self.assertFalse(bound["calls"])
            hint, = bound["place_hints"]
            self.assertTrue(hint["inferred"])
            self.assertEqual(hint["location"], target)
            self.assertEqual(hint["count"], 1 if "一个" in text else None)

    def test_keep_a_spoken_call_beside_a_guess(self):
        row = record("油桶狙，还有一个箱子，这两个在。", "barrels", 1)
        bound = verify((791, 955, 2)).bind_home(row)
        self.assertEqual(bound["calls"], row["calls"])
        self.assertEqual(bound["place_hints"][0]["location"], "blue_box")
        self.assertEqual(bound["place_hints"][0]["count"], 1)

    def test_do_not_turn_actions_and_specific_locations_into_generic_guesses(self):
        v = verify((780, 980, 0))
        for text in ("给包点烟", "去包点下包", "B包点", "我在箱子", "箱子有人吗", "箱子？",
                     "不要去包点", "蓝车位", "车位一个包点", "我帮你架包点", "箱子没有人", "B大箱子"):
            self.assertNotIn("place_hints", v.bind_home(record(text)), text)

    def test_ac_uses_the_short_region_without_duplicating_the_report(self):
        row = record("空调一个", "ac_unit", 1)
        v = verify((728, 918, 8), enemy=(110, 1480, 0))
        check = v.verify_call(row, row["calls"][0])
        self.assertEqual(check["location"], "ac_unit")
        self.assertEqual(check["mapped_location"], "short_a")
        self.assertEqual(check["current_count"], 1)
        self.assertTrue(check["count_match"])
        self.assertFalse(verify((728, 918, 8)).verify_call(row, row["calls"][0])["count_match"])
        self.assertEqual(v.bind_home(row), row)

    def test_same_speaker_continuation_across_other_players(self):
        first = record("A大两个", "long_a", 2)
        other = record("B二", "b2", speaker="q", start=2000)
        last = record("大锤子啊，很快。", start=6000)
        out = link_dialogue([first, other, last], {"a": ["p", "q"]})
        self.assertEqual(out[2]["calls"], [dict(location="long_a", count=None)])
        self.assertEqual(out[2]["raw_text"], last["text"])
        self.assertEqual(out[2]["dialogue"]["peer_id"], first["id"])
        for before in [dict(first, speaker="q"), dict(first, round=2), dict(first, source="record"),
                       dict(first, end_ms=7100), record("B二", "b2"), dict(first, match="x")]:
            self.assertFalse(link_dialogue([before, last], {"a": ["p", "q"]})[-1]["calls"])
        changed = dict(other, speaker="p")
        self.assertFalse(link_dialogue([first, changed, last], {"a": ["p"]})[-1]["calls"])
        for text in ("锤子走吧", "我来得很快", "对面来得很快？", "大锤子", "他可能很快"):
            self.assertFalse(link_dialogue([first, record(text, start=4000)], {"a": ["p"]})[-1]["calls"])

    def test_car_near_homophone_requires_a_confirming_teammate_and_contact(self):
        first = record("车位一个", "car", 1)
        last = record("各位打头的", speaker="q", start=5500)
        out = link_dialogue([first, last], {"a": ["p", "q"]})[-1]
        self.assertEqual(out["calls"], [dict(location="car", count=None)])
        self.assertFalse(link_dialogue([first, last], {"a": ["p"], "b": ["q"]})[-1]["calls"])
        for t in ("各位注意", "各位打得好", "各位有狙吗", "给各位打头的", "可谓很快"):
            self.assertFalse(link_dialogue([first, dict(last, text=t)], {"a": ["p", "q"]})[-1]["calls"])

    def test_request_location_belongs_to_utility(self):
        for phrase in ("在油桶，帮我扔一个闪吧", "从B门请帮我封烟", "在中门帮我给一颗闪"):
            self.assertFalse(interpret(record(phrase), {})["calls"])
            out = interpret(record("A小两个，" + phrase), {})
            self.assertEqual(out["calls"], [dict(location="short_a", count=2)])
        self.assertEqual(interpret(record("中门有一个，帮我架一下"), {})["calls"],
                         [dict(location="mid_doors", count=1)])
