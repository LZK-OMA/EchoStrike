"""Fictional probes for the optional live review map."""
import unittest
from unittest.mock import patch

from src.map import Regions
from src.nlu import parse_calls
from src.multiasr.review import ReviewRegions, ReviewVerifier, display_point, project


class ReviewMapTests(unittest.TestCase):
    def setUp(self):
        self.map = ReviewRegions.load()

    def test_history_recognizes_opposite_half_millisecond_rounding(self):
        from src.replay.verification import CallVerifier

        frames = [dict(tick=i, time=round(i * 1000 / 64)) for i in (4, 12, 20, 28)]
        self.assertEqual([f["time"] for f in frames], [62, 188, 312, 438])
        self.assertFalse(CallVerifier._complete_window(frames, 62, 438, 125)[1])
        window, ok = ReviewVerifier._complete_window(frames, 62, 438, 125)
        self.assertTrue(ok)
        self.assertEqual(window, frames)
        self.assertEqual([f["time"] for f in frames], [62, 188, 312, 438])

    def test_history_keeps_real_gaps_and_boundary_limits(self):
        first, last = dict(time=62, tick=4), dict(time=188, tick=12)
        for right in (dict(time=188), dict(last, tick=20), dict(last, time=189),
                      dict(last, tick=12.0), dict(last, time=312, tick=20)):
            with self.subTest(right=right):
                self.assertFalse(ReviewVerifier._complete_window([first, right], 62, 312, 125)[1])
        # Even eight ticks are insufficient without evidence of rounding.
        shifted = [dict(first, time=63), dict(last, time=189)]
        self.assertFalse(ReviewVerifier._complete_window(shifted, 63, 189, 125)[1])
        for start, end, interval in ((62, 314, 125), (-64, 188, 125), (62, 188, 124)):
            self.assertFalse(ReviewVerifier._complete_window([first, last], start, end, interval)[1])
        both = [first, last, dict(time=438, tick=28)]
        self.assertFalse(ReviewVerifier._complete_window(both, 62, 438, 125)[1])

    def test_local_background_does_not_change_the_map(self):
        with patch("src.multiasr.review.OVERVIEW") as image:
            image.name = "dust2-overview.png"
            image.is_file.return_value = False
            plain = self.map.overlay()
            image.is_file.return_value = True
            illustrated = self.map.overlay()
        self.assertTrue(plain)
        self.assertEqual({r["overview"] for r in plain}, {"regions-only"})
        self.assertEqual([dict(r, overview="dust2-overview.png") for r in plain], illustrated)

    def check_call(self, key, xyz, text="", synced=True):
        match = dict(teams={"a": ["p01"], "b": ["p02", "p03"]}, sample_ms=125,
                     sync=dict(verified=synced), rounds=[dict(round=1, start_ms=0, end_ms=5000)])
        player = dict(alive=True, xyz=xyz, location=self.map.locate(*xyz))
        team = {"p01": player, "p02": player, "p03": dict(player, alive=False)}
        frames = [dict(time=t, players=team) for t in range(0, 2001, 125)]
        verifier = ReviewVerifier(match, self.map, {1: frames})
        row = dict(speaker="p01", round=1, onset_ms=2000, text=text, id="local")
        return verifier.verify_call(row, dict(location=key, count=None))

    def test_dictionary_and_original_viewer_are_unchanged(self):
        base = Regions.load()
        names = {"car", "yellow_car", "ac_unit"}
        self.assertEqual(self.map.ids, base.ids | {"top_mid"} | names)
        self.assertTrue(all(not self.map.is_calibrated(key) for key in names))
        self.assertFalse(names.intersection(region["id"] for region in self.map.overlay()))
        self.assertEqual(len(base.entries), 9)
        self.assertEqual(len(self.map.entries), 27)
        self.assertFalse(base.is_calibrated("blue_car"))
        for key in base.ids:
            self.assertEqual(base.definitions[key]["aliases"], self.map.definitions[key]["aliases"])
        self.assertNotEqual(base.definitions["mid_doors"]["polygon"],
                            self.map.definitions["mid_doors"]["polygon"])
        self.assertEqual(base.definitions, Regions.load().definitions)

    def test_radar_landmarks_and_floors(self):
        # Centers read from the supplied overview, with independent world probes.
        for xyz, expected, key in [
            ((-1560, 2670, 5), (183, 114), "site_b"),
            ((1110, 2490, 96), (716, 150), "site_a"),
            ((-420, 1620, -124), (411, 323), "mid_doors"),
            ((-765, -815, 70), (342, 810), "t_spawn"),
            ((360, 2320, -120), (567, 184), "ct_spawn"),
            ((360, 2320, 96), (567, 184), "a_platform"),
        ]:
            with self.subTest(key=key):
                u, v = project(*xyz[:2])
                self.assertAlmostEqual(u, expected[0], delta=1)
                self.assertAlmostEqual(v, expected[1], delta=1)
                self.assertEqual(self.map.locate(*xyz), key)
        self.assertIsNone(self.map.locate(360, 2320, 12))
        self.assertEqual(self.map.locate(725, 2460, 96), "a_platform")
        self.assertEqual(self.check_call("barrels", (-2080, 3040, 36), "B包点油桶")["current_count"], 0)

    def test_named_interiors_and_height_limits(self):
        points = {
            "blue_car": (1710, 1980, 40), "b1": (-720, 1420, -110),
            "b2": (-1820, 1190, 34), "b_tunnels": (-1160, 1100, -30),
            "b_doors": (-1160, 2300, 0), "dog_hole": (-1320, 2670, 128),
            "sand": (-810, 2370, -85), "x_box": (-315, 1400, -28),
            "under_platform": (760, 2210, -10), "a_ramp": (1370, 2540, 85),
            "dark_path": (-444, -210, 5), "backyard": (-1810, -430, 85),
            "a_platform": (625, 2620, 99), "pit": (1450, 520, -75),
            "blue_box": (960, 1100, 25), "ninja": (535, 2740, 96)
        }
        for key, xyz in points.items():
            with self.subTest(key=key):
                self.assertEqual(self.map.locate(*xyz), key)
                self.assertEqual(self.check_call(key, xyz)["current_count"], 1)
                ceiling = self.map.definitions[key]["z_max"]
                self.assertEqual(self.check_call(key, (*xyz[:2], ceiling))["current_count"], 0)

    def test_mid_uses_speaker_side_at_onset_after_halftime(self):
        targets = [(-600, 520, 1), (-200, 565, 1), (-444, -210, 5),
                   (-400, 1000, -100), (-420, 1620, -124)]
        opponents = {str(i): dict(alive=True, xyz=pos, location=self.map.locate(*pos))
                     for i, pos in enumerate(targets)}
        match = dict(teams={"a": ["s"], "b": list(opponents)}, sample_ms=125,
                     sync=dict(verified=True), rounds=[
                         dict(round=n, start_ms=t, end_ms=t+3000)
                         for n, t in [(1, 0), (2, 3000)]])
        frames = {n: [dict(time=start+t, players=dict(opponents, s=dict(side=side)))
                      for t in range(0, 2251, 125)]
                  for n, start, side in [(1, 0, "T"), (2, 3000, "CT")]}
        verify = ReviewVerifier(match, self.map, frames)
        for n, side, expected, scope in [(1, "T", 1, ["mid_doors"]),
                                          (2, "CT", 4, ["mid", "top_mid", "dark_path"])]:
            for word in ("中路狙", "两个中路", "中路一个", "中路狙一枪，两个"):
                row = dict(speaker="s", round=n, onset_ms=3000*n-970, text=word)
                result = verify.verify_call(row, dict(location="mid"))
                self.assertEqual((result["speaker_side"], result["scope"]), (side, scope))
                self.assertEqual([result[k] for k in ("current_count", "window_min", "window_max")],
                                 [expected]*3)
        self.assertEqual(verify.verify_call(dict(row, text="中门有人"),
                                            dict(location="mid_doors"))["current_count"], 1)
        frames[2][-3]["players"]["s"].clear()
        missing = verify.verify_call(row, dict(location="mid"))
        self.assertEqual(missing["reason"], "missing_speaker_side")
        self.assertEqual(missing["scope"], [])
        self.assertIsNone(missing["current_count"])
        del frames[2][-3]
        self.assertEqual(verify.verify_call(row, dict(location="mid"))["reason"], "frame_gap")
        match["sync"]["verified"] = False
        self.assertEqual(verify.verify_call(row, dict(location="mid"))["reason"], "sync_unverified")

    def test_nested_labels_count_the_player_once(self):
        for point, broad in [((1710, 1980, 40), "long_a"), ((-720, 1420, -110), "b_tunnels"),
                             ((-1820, 1190, 34), "b_tunnels"), ((1110, 2590, 96), "a_platform")]:
            call = self.check_call(broad, point)
            self.assertEqual((call["current_count"], call["window_min"], call["window_max"]), (1, 1, 1))
        self.assertEqual(self.check_call("b2", (-720, 1420, -110))["current_count"], 0)

    def test_edges_and_unqualified_calls_are_unknown(self):
        self.assertIsNone(self.check_call("blue_car", (1604, 1860, 0))["current_count"])
        for key, word in [("l_corner", "A大L位"), ("barrels", "油桶"),
                          ("barrels", "A平台油桶"), ("barrels", "中路油桶和B包点油桶")]:
            check = self.check_call(key, (1400, 2920, 120), word)
            self.assertEqual(check["reason"], "location_uncalibrated")
            self.assertIsNone(check["current_count"])

    def test_l_repetitions_and_conflicting_qualifiers(self):
        repeated = self.check_call("l_corner", (-600, 520, 1), "X箱，L位，L位狙，L位狙")
        self.assertEqual(repeated["current_count"], 1)
        self.assertIsNone(self.check_call("l_corner", (-600, 520, 1), "A小L位中远L位")["current_count"])

    def test_spoken_aliases_resolve_the_existing_footprint(self):
        mid, site = (-200, 565, 1), (-1860, 2730, 36)
        for word in ("油箱", "呃，邮箱。", "油箱后面有人", "B 点油箱"):
            with self.subTest(word=word):
                call = self.check_call("barrels", site, word)
                self.assertEqual((call["qualified_name"], call["current_count"]), ("B包点油桶", 1))
                self.assertEqual(self.check_call("barrels", mid, word)["current_count"], 0)
        self.assertEqual(self.check_call("barrels", mid, "中路油箱")["current_count"], 1)
        for word in ("油桶", "中路油桶和B包点油箱", "把邮箱给我", "油箱和中路油桶"):
            self.assertIsNone(self.check_call("barrels", site, word)["current_count"])
        for word in ("艾尔位", "Elway，elway，确认", "EL位有人"):
            call = self.check_call("l_corner", (-600, 520, 1), word)
            self.assertEqual((call["qualified_name"], call["current_count"]), ("中路L位", 1))
        self.assertEqual(self.check_call("l_corner", (375, 2520, 105), "A小艾尔位")["current_count"], 1)

    def test_site_numbers_are_area_warnings(self):
        site = dict(location="site_b", count=3)
        match = dict(teams={"a": ["p1"], "b": ["p2"]}, sample_ms=125,
                     sync=dict(verified=True), rounds=[dict(round=1, start_ms=0, end_ms=5000)])
        player = dict(alive=True, xyz=(-1560, 2670, 5), location="site_b")
        frames = [dict(time=2000, players={"p1": player, "p2": player})]
        verifier = ReviewVerifier(match, self.map, {1: frames})
        row = dict(speaker="p1", round=1, onset_ms=2000, text="三个B，三个B", refinement="site-number")
        alarm = verifier.verify_call(row, site)
        self.assertTrue(alarm["broad_warning"])
        self.assertEqual((alarm["reported_count"], alarm["current_count"], alarm["count_match"]), (3, 1, None))

    def test_l_default_and_local_display_correction(self):
        result = self.check_call("l_corner", (-600, 520, 1), "L位两个")
        self.assertEqual((result["qualified_name"], result["current_count"]), ("中路L位", 1))
        self.assertEqual(self.check_call("l_corner", (375, 2520, 105), "L位")["current_count"], 0)
        self.assertEqual(display_point(545, 234), (545, 225.5))
        self.assertEqual(display_point(374, 285), (376, 285))
        self.assertEqual(display_point(848, 285), (848, 279))
        self.assertEqual(display_point(494, 230), (494, 230))
        for u in (525, 545, 830, 848):
            ys = [display_point(u, v)[1] for v in range(200, 320)]
            self.assertTrue(all(a < b for a, b in zip(ys, ys[1:])))

    def test_speaker_hint_cannot_verify_a_report(self):
        mid = (-200, 565, 1)
        site = (-1860, 2730, 36)
        for xyz, name in [(mid, "中路油桶"), (site, "B包点油桶")]:
            result = self.check_call("barrels", xyz, "油桶油桶")
            self.assertEqual(result["speaker_hint"], name)
            for field in ("current_count", "window_min", "window_max", "position_match", "count_match"):
                self.assertIsNone(result[field])
            self.assertNotIn("qualified_name", result)
        self.assertNotIn("speaker_hint", self.check_call("barrels", mid, "油桶", False))
        self.assertNotIn("speaker_hint", self.check_call("barrels", mid, "A平台油桶"))
        self.assertNotIn("speaker_hint", self.check_call("barrels", (-200, 565, 192), "油桶"))
        explicit = self.check_call("barrels", mid, "B点油桶")
        self.assertEqual((explicit["qualified_name"], explicit["current_count"]), ("B包点油桶", 0))

    def test_speaker_hint_requires_stable_past_positions(self):
        match = dict(teams={"a":["p01"], "b":["p02"]}, sample_ms=125, sync=dict(verified=True),
                     rounds=[dict(round=1, start_ms=0, end_ms=5000)])
        speaker = dict(alive=True, xyz=(-200, 565, 1))
        frames = [dict(time=t, players={"p01":speaker}) for t in range(0, 2251, 125)]
        verify = ReviewVerifier(match, self.map, {1: frames})
        row = dict(speaker="p01", round=1, onset_ms=2000, text="油桶")
        frames[-1]["players"] = {}
        self.assertEqual(verify.verify_call(row, dict(location="barrels"))["speaker_hint"], "中路油桶")
        for missing in ({}, {"p01":dict(speaker,alive=False)}, {"p01":dict(speaker,xyz=(0,0,0))}):
            frames[-5]["players"] = missing
            self.assertNotIn("speaker_hint", verify.verify_call(row, dict(location="barrels")))

    def test_qualified_landmarks_do_not_leak_between_requests(self):
        for word, key, xyz in [("A小L位", "l_corner", (375, 2520, 105)),
                               ("中路L位", "l_corner", (-600, 520, 1)),
                               ("中路油桶", "barrels", (-200, 565, 1)),
                               ("中远油桶", "barrels", (-200, 565, 1)),
                               ("B包点油桶", "barrels", (-1860, 2730, 36)),
                               ("B后点油桶", "barrels", (-1860, 2730, 36))]:
            with self.subTest(word=word):
                self.assertEqual(self.check_call(key, xyz, word)["current_count"], 1)
                self.assertIsNone(self.check_call(key, xyz, word, False)["current_count"])
                self.assertFalse(self.map.is_calibrated(key))
        self.assertEqual(self.check_call("barrels", (1370, 2900, 129), "中路油桶")["current_count"], 0)

    def test_team_big_box_needs_no_prefix_and_preserves_site_membership(self):
        point = (-1830, 2390, 8)
        self.assertEqual(self.map.locate(*point), "big_box")
        self.assertEqual(self.map.definitions["big_box"]["name"], "B点大箱")
        for text in ("大箱两个", "大箱子有人", "B点大箱两个"):
            call, = parse_calls(text)
            self.assertEqual(call["location"], "big_box")
            self.assertEqual(self.check_call(call["location"], point, text)["current_count"], 1)
        self.assertEqual(self.check_call("site_b", point, "B点有人")["current_count"], 1)

    def test_team_barrels_have_exactly_two_distinct_footprints(self):
        labels = [r["qualified_name"] for r in self.map.overlay() if r["id"] == "barrels"]
        self.assertCountEqual(labels, ["中路油桶", "B包点油桶"])
        mid, site = (-200, 565, 1), (-1860, 2730, 36)
        for text, point, other, label in [("中路油桶两个", mid, site, "中路油桶"),
                                          ("B包点油桶有人", site, mid, "B包点油桶"),
                                          ("b 点油桶两个", site, mid, "B包点油桶")]:
            call, = parse_calls(text)
            check = self.check_call(call["location"], point, text)
            self.assertEqual((check["qualified_name"], check["current_count"]), (label, 1))
            self.assertEqual(self.check_call(call["location"], other, text)["current_count"], 0)

    def test_team_does_not_use_short_b(self):
        self.assertNotIn("short_b", {r["id"] for r in self.map.overlay()})
        for synced in (True, False):
            check = self.check_call("short_b", (-720, 1420, -110), "B小两个", synced)
            self.assertEqual(check["reason"], "team_unused")
            self.assertIsNone(check["current_count"])
            self.assertIsNone(check["position_match"])

    def test_terse_site_warning_retains_uncertainty(self):
        warning = self.check_call("site_b", (1450, 520, -75), "B B。")
        self.assertTrue(warning["broad_warning"])
        self.assertEqual(warning["current_count"], 0)
        self.assertIsNone(warning["position_match"])
        self.assertIsNone(warning["minimum_match"])
        self.assertNotIn("broad_warning", self.check_call("site_b", (1450, 520, -75), "B点两人"))
