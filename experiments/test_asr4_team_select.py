"""Whole-caption selection tests with invented strings and synthetic identities."""
import unittest

from experiments.asr4_team import parse_team
from experiments.asr4_team_eval import reselect
from experiments.asr4_team_select import choose_team
from src.correction import Corrector


class TeamSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Corrector()

    def pick(self, *texts, limit=0.5):
        index, text, calls = choose_team(texts, 900, self.engine, max_distance=limit)
        self.assertEqual(text, self.engine.correct(texts[index])[0] if index >= 0 else "")
        self.assertEqual(calls, parse_team(text))
        return index, text, calls

    def test_support_distance_and_repetition(self):
        self.assertEqual(self.pick("停家", "警家", "说话")[0], 0)
        self.assertEqual(self.pick("停家", "警家", "警家")[0], 1)
        self.assertEqual(self.pick("停家停家", "警家警家", "说话")[0], 1)
        self.assertEqual(self.pick("甲乙丙", "中路", "中路")[0], 0)
        self.assertEqual(self.pick("甲乙丙", "中路", "中路", limit=None)[0], 1)
        self.assertEqual(self.pick("中白中白", "中门中门", "中门，中门", limit=0.4)[0], 0)
        self.assertEqual(self.pick("中白中白", "中门中门", "中门，中门")[0], 1)

    def test_veto_before_and_after_the_frozen_choice(self):
        for primary in ("A大没抢", "帮我扔烟", "小道能上", "可能中路", "小道有人吗？",
                        "我上A小", "小道没人", "B门来个烟", "你去中门", "别去B通"):
            with self.subTest(primary=primary):
                self.assertEqual(self.pick(primary, "中路两人", "中路来了"), (0, primary, []))
        self.assertEqual(self.pick("B门快烟", "B门", "B门")[2], [])
        self.assertEqual(self.pick("停家", "警家？", "警家")[0], 0)

    def test_no_unsupported_floor_or_borrowed_count(self):
        self.assertEqual(self.pick("逼一个，逼一个", "B一个，B一个", "B一个，B一个")[0], 0)
        self.assertEqual(self.pick("沙地有人", "沙地两个", "沙地两个"),
                         (0, "沙地有人", [{"location": "sand", "count": None}]))
        self.assertEqual(self.pick("B1两个", "B1一个", "B1一个")[2], [{"location": "b1", "count": 2}])

    def test_identical_pronunciation_can_recover_a_complete_mixed_caption(self):
        self.assertEqual(self.pick("两个钟，小道来了", "两个中小道来了", "小道来了"),
                         (1, "两个中小道来了", [{"location": "mid", "count": 2},
                                           {"location": "short_a", "count": None}]))

    def test_near_non_reports_and_echoes(self):
        self.assertEqual(self.pick("两个币", "两个B", "两个B"), (1, "两个B", []))
        self.assertEqual(self.pick("两个币", "两个B", "一个B")[0], 0)
        self.assertEqual(self.pick("闭门快烟", "B门快烟", "B门快点"), (1, "B门快烟", []))
        echo = "A大 A小 B门 警家 B1"
        self.assertEqual(self.pick(echo, echo, echo), (-1, "", []))
        self.assertEqual(self.pick(echo, "警家", echo)[0], 1)
        with self.assertRaises(ValueError):
            self.pick()

    def test_source_identity_and_private_metadata_are_outside_selection(self):
        clip = dict(id="u", match="m", duration_ms=960, sha256="a" * 64)
        sources = [[dict(clip, raw_text=text, transcript="ignore", calls=[], batch="ignored")]
                   for text in ("听家", "警家", "警家")]
        names = ["x", "y", "z"]
        def replay():
            return list(reselect(sources, names, self.engine, 0.5))
        first = replay()[0]
        self.assertEqual(first["raw_text"], sources[names.index(first["selected"])][0]["raw_text"])
        self.assertEqual(set(first), set(clip) | {"raw_text", "calls", "text", "selected"})
        for group in sources:
            group[0].update(transcript="changed", id="v", match="m2", calls=[{"location": "wrong"}])
        self.assertEqual(replay()[0], dict(first, id="v", match="m2"))
        sources[1][0]["duration_ms"] += 1
        with self.assertRaises(ValueError):
            replay()
        sources[1].clear()
        with self.assertRaises(ValueError):
            replay()


if __name__ == "__main__":
    unittest.main()
