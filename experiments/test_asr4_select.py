"""Synthetic decisions for the portable candidate selector."""
import unittest

from src.correction import Corrector
from experiments.asr4_select import choose, select_clips


class ChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Corrector()

    def pick(self, *texts):
        return choose(list(texts), 1000, self.engine)

    def test_positive_full_caption_beats_no_report(self):
        self.assertEqual(self.pick("沙地", "沙地一把狙"), (
            1, "沙地一把狙", [{"location": "sand", "count": None}]))
        self.assertEqual(self.pick("我去中门", "中门两个"), (0, "我去中门", []))
        self.assertEqual(self.pick("小道来了吗？", "小道来了"), (0, "小道来了吗？", []))

    def test_copy_detection_and_empty_input(self):
        bad = "A大 A小 B门 警家 B1"
        self.assertEqual(self.pick(bad, "中门"), (1, "中门", []))
        self.assertEqual(self.pick(bad), (-1, "", []))
        with self.assertRaises(ValueError):
            self.pick()

    def test_tie_and_agreement_keep_original_count(self):
        rows = ["A小两名", "B门一名", "B门有狙"]
        self.assertEqual(self.pick(*rows[:2])[0], 0)
        self.assertEqual(self.pick(*rows), (
            1, "B门一名", [{"location": "b_doors", "count": 1}]))
        self.assertEqual(self.pick("A大有人", "A大两个")[2][0]["count"], None)

    def test_unsupported_place_is_not_an_enemy(self):
        self.assertEqual(self.pick("中门", "B门", "中路"), (0, "中门", []))
        self.assertEqual(self.pick("沙地", "A小一个吗？"), (0, "沙地", []))

    def test_trace_keeps_selected_raw_caption_and_rejects_mixed_clips(self):
        first = dict(match="m", id="p", sha256="a"*64, duration_ms=850, raw_text="中门")
        other = dict(first, raw_text="中门两个")
        rows = list(select_clips([[first], [other]], ["A", "B"], self.engine))
        self.assertEqual(rows[0]["raw_text"], other["raw_text"])
        self.assertEqual(rows[0]["selected"], "B")
        self.assertEqual(rows[0]["sha256"], first["sha256"])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            list(select_clips([[first], [dict(other, id="x")]], ["A", "B"], self.engine))


if __name__ == "__main__":
    unittest.main()
