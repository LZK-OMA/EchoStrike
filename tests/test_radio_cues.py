"""Speaker-side interpretation of short Dust II voice calls."""
import unittest

from src.multiasr.radio_cues import direct_report, door_call
from src.multiasr.review import ReviewRegions, ReviewVerifier


def heard(word, alternate=None, calls=None):
    row = dict(text=word, duration_ms=800, calls=calls or [], speaker="a1", round=1, onset_ms=500)
    return direct_report(row, {"q06-terms": word, "q17-team": alternate or word})


class CallTests(unittest.TestCase):
    def test_clipped_one_is_a_number_only_when_confirmed(self):
        for word in ("小道一", "小道 1", "小道一…", "小道一……"):
            self.assertEqual(heard(word)["calls"], [dict(location="short_a", count=1)])
        for word in ("小道一枪", "小道一下", "小道一把狙", "小道一？", "小道A", "小道…"):
            self.assertEqual(heard(word)["calls"], [])
        disputed = heard("小道一", "小道", [dict(location="short_a", count=1)])
        self.assertEqual(disputed["calls"], [dict(location="short_a", count=None)])
        self.assertEqual(disputed["refinement"], "number-review")
        self.assertEqual(disputed["before_calls"][0]["count"], 1)
        other = heard("小道一", "老大", [dict(location="short_a", count=1)])
        self.assertIsNone(other["calls"][0]["count"])

    def test_footsteps_are_an_unknown_count(self):
        for word, key in (("L位走路", "l_corner"), ("小道有脚步", "short_a"),
                          ("A小 L 位有脚步声", "l_corner"), ("中远脚步", "top_mid"),
                          ("中门有人走路", "mid_doors"), ("A大走路声", "long_a")):
            row = heard(word)
            self.assertEqual(row["refinement"], "footsteps")
            self.assertEqual(row["calls"], [dict(location=key, count=None)])
        for word in ("我走路", "小道我走路", "小道没脚步", "小道别走路", "听到脚步", "有脚步吗",
                     "L位走了", "小道有脚步？", "A大有脚步吗", "警家两个人走路", "B小走路"):
            self.assertFalse(heard(word)["calls"], word)
        self.assertFalse(heard("小道有脚步", "没有脚步")["calls"])

    def test_short_contact_guards(self):
        for word, key, count in (("A大出了", "long_a", None), ("A门近一个", "long_doors", 1),
                                 ("小道近点", "short_a", None), ("中远出了", "top_mid", None)):
            self.assertEqual(heard(word)["calls"], [dict(location=key, count=count)])
        for word in ("中烟出了", "我从A大出了", "去小道近点", "B小近点", "A门近一个吗"):
            self.assertEqual(heard(word)["calls"], [])

    def test_door_phrase_must_be_complete(self):
        for word in ("大门", "门口", "门口要一个", "门口我还有一个", "门口还有一个闪",
                     "门口还有一个吗", "门口没有人", "门口还有一个？", "我们还有一个"):
            self.assertIsNone(door_call(word))
        self.assertIsNone(heard("门口还有一个", "我们还有一个").get("refinement"))
        self.assertEqual(door_call("门口还有两个人")["count"], 2)
        self.assertIsNone(door_call("门口有人")["count"])


class DoorTests(unittest.TestCase):
    def setUp(self):
        self.match = dict(teams=dict(alpha=["a1"], bravo=["b1"]), sample_ms=125,
                          rounds=[dict(round=1, start_ms=0, end_ms=5000)], sync=dict(verified=True))
        self.speaker = dict(xyz=[-1100, 2200, 0], alive=True, side="CT")
        self.frame = dict(time=490, players=dict(a1=self.speaker))
        self.verifier = ReviewVerifier(self.match, ReviewRegions.load(), {1: [self.frame]})
        self.row = heard("门口还有一个。")

    def assert_door(self, key, basis):
        bound = self.verifier.bind_home(self.row)
        self.assertEqual(bound["calls"], [dict(location=key, count=1)])
        self.assertEqual(bound["door_basis"], basis)
        self.assertEqual(self.row["text"], "门口还有一个。")
        self.assertEqual(self.row["calls"], [])
        self.assertIs(self.verifier.bind_home(bound), bound)
        return bound

    def test_b_exception_only_in_or_near_its_footprint(self):
        self.assert_door("b_doors", "nearby")
        self.speaker.update(xyz=[-749, 2180, 0])  # 240 game units from eastern edge.
        self.assert_door("b_doors", "nearby")
        self.speaker.update(xyz=[-748, 2180, 0])
        self.assert_door("long_doors", "default")
        for xyz in ([-400, 1760, 0], [-25, 400, 0], [-1100, 2200, 200], [-1100, 2200, -180],
                    [None, 0, 0], [0, 0, float("nan")], []):
            self.speaker.update(xyz=xyz)
            self.assert_door("long_doors", "default")

    def test_default_even_with_unusable_caller_or_timing(self):
        self.speaker["alive"] = False
        self.assert_door("long_doors", "default")
        self.speaker["alive"] = True
        self.frame["time"] = 501
        self.assert_door("long_doors", "default")
        self.frame["time"] = 100
        self.assert_door("long_doors", "default")
        self.frame["time"] = 490
        self.match["sync"]["verified"] = False
        self.assert_door("long_doors", "default")
        self.match["sync"]["verified"] = True
        self.row["onset_ms"] = None
        self.assert_door("long_doors", "default")
        self.row["onset_ms"] = 500
        del self.frame["players"]["a1"]
        self.assert_door("long_doors", "default")

    def test_explicit_door_always_wins(self):
        for word, key in (("A门口", "long_doors"), ("中门口", "mid_doors"), ("B门口", "b_doors")):
            row = self.verifier.bind_home(heard(word+"还有一个"))
            self.assertEqual(row["calls"], [dict(location=key, count=1)])
            self.assertNotIn("door_basis", row)

    def test_never_locate_or_validate_a_guess_by_enemy_position(self):
        for pos in ([-1200, 2220, 0], [-400, 1760, 0], [610, 400, 0]):
            self.frame["players"]["b1"] = dict(alive=True, side="T", xyz=pos, location="mid_doors")
            bound = self.assert_door("b_doors", "nearby")
            check = self.verifier.verify_call(bound, bound["calls"][0])
            self.assertEqual(check["door_basis"], "nearby")
            for key in ("position_match", "minimum_match", "count_match"):
                self.assertIsNone(check[key])

    def test_recognition_defers_unqualified_doors_until_replay(self):
        texts = ["门口还有一个", "门口有人", "中门口还有一个", "B门口还有两个"]
        rows = self.recognized(texts)
        for row in rows[:2]:
            self.assertEqual(row["refinement"], "relative-door")
            self.assertFalse(row["calls"])
        for xyz, expected in (([-1100, 2200, 0], "b_doors"), ([-400, 1760, 0], "long_doors")):
            self.speaker["xyz"] = xyz
            bound = [self.verifier.bind_home(r) for r in rows]
            self.assertEqual([r["calls"] for r in bound], [
                [dict(location=expected, count=1)], [dict(location=expected, count=None)],
                [dict(location="mid_doors", count=1)], [dict(location="b_doors", count=2)]])
            self.assertEqual([r["raw_text"] for r in bound], texts)
            self.assertFalse(any(r.get("door_basis") for r in bound[2:]))

    def test_short_reports_through_recognition_and_replay(self):
        positives = ["小道一", "L位走路", "小道有脚步"]
        others = ["门口还有一个闪", "门口还有一个吗", "门口没人", "门口还有一个？",
                  "我在门口", "我到门口了", "门口来一个", "门口集合", "我走路",
                  "小道一下", "小道一枪", "小道有脚步吗", "小道没脚步"]
        rows = [self.verifier.bind_home(r) for r in self.recognized(positives + others)]
        self.assertEqual([r["calls"] for r in rows[:3]], [
            [dict(location="short_a", count=1)], [dict(location="l_corner", count=None)],
            [dict(location="short_a", count=None)]])
        self.assertTrue(all(r["refinement"] == "footsteps" for r in rows[1:3]))
        for row in rows[3:]:
            self.assertFalse(row["calls"], row["text"])
            self.assertNotIn("door_basis", row)

    @staticmethod
    def recognized(texts):
        """Run actual routing and semantic stages with identical fictional transcripts."""
        import numpy as np
        from src.multiasr.recognize import recognize

        class Models:
            def decode(self, waves, jobs, arm):
                return {key: [texts[i] for i in ids] for key, ids in jobs.items()}

        clips = [dict(match="fixture", id=f"c{i}", duration_ms=900, sha256=f"{i:064x}")
                 for i in range(len(texts))]
        rows, _ = recognize(clips, [np.zeros(14400, dtype="float32")] * len(clips), Models())
        return [dict(r, round=1, speaker="a1", onset_ms=500) for r in rows]
