"""Semantics of complete, independent radio readings, without model weights."""
import unittest

from src.multiasr.clauses import interpret
from src.multiasr.sequences import resolve_sequence


def parse(text, *initial, alternative=None, selected=None, **fields):
    row = dict(text=selected or text, calls=[dict(location=k, count=n) for k, n in initial],
               raw_text=selected or text, duration_ms=1850, **fields)
    free = {"q06-terms": text, "q17-team": alternative if alternative is not None else text}
    return interpret(resolve_sequence(row, free), free)


def calls(row):
    return [(c["location"], c["count"]) for c in row["calls"]]


class SequenceTests(unittest.TestCase):
    def test_numerals_in_a_single_consistent_list(self):
        row = parse("小到三人警家一个", alternative="小道三人警家一个", selected="小到三个井家一个")
        self.assertEqual(calls(row), [("short_a", 3), ("ct_spawn", 1)])
        self.assertEqual(row["raw_text"], "小到三个井家一个")
        for other in ("小道三人警家两个", "小道一个警家三人", "你看小道三人警家一个", "小道三人警家一个？"):
            result = parse("小到三人警家一个", alternative=other, selected="小到三人井家一个")
            self.assertEqual(result["calls"], [], other)

    def test_short_word_requires_literal_and_separate_models(self):
        self.assertEqual(calls(parse("仨钟", alternative="三中")), [("mid", 3)])
        self.assertEqual(calls(parse("两小", alternative="两个小")), [("short_a", 2)])
        for other in ("三钟", "两中", "三中吗？", ""):
            self.assertEqual(parse("三钟", alternative=other)["calls"], [], other)

    def test_retreat_is_not_a_rotation(self):
        for s, t, place in [("A，A，快撤", "诶诶快撤", "site_a"),
                            ("B B B 往后退", "哔哔哔往后退", "site_b")]:
            row = parse(s, alternative=t)
            self.assertEqual(calls(row), [(place, None)])
            self.assertEqual(row["text"], s)
        for s in ("BB去B", "我在BB你退", "AA你撤吗？", "赶紧打BB，退了", "BBB往后退？"):
            self.assertNotEqual(parse(s).get("refinement"), "site-retreat")
        self.assertEqual(parse("BB，快撤", alternative="AA快撤")["calls"], [])
        self.assertEqual(parse("哔哔快退")["calls"], [])

    def test_assignment_and_isolated_pronoun(self):
        for name in ("小道", "中门", "蓝箱"):
            self.assertFalse(parse("你们两个去A大，剩下的去"+name)["calls"])
        for s in ("我们，打B了", "你，去B了", "咱们，全A"):
            row = parse(s)
            self.assertFalse(row.get("side_reports"))
            self.assertFalse(row["calls"])
        self.assertEqual(calls(parse("对面，打B了")), [("site_b", None)])

    def test_separate_headcounts_survive_rejected_homophone(self):
        row = parse("两个A，B门三人沙地", ("b_doors", 3), refinement="sand-conflict")
        self.assertEqual(calls(row), [("site_a", 2), ("b_doors", 3)])
        self.assertEqual(row["refinement"], "sand-conflict")
        unknown = parse("两个A，B门三人沙地", ("b_doors", 3),
                        refinement="sand-conflict", alternative="三个A，B门三人杀的")
        self.assertEqual(calls(unknown), [("b_doors", 3)])

    def test_deaths_and_local_negations(self):
        for clause in ("警家掉了一个", "警家没人", "警家空了", "警家不在", "警家一个还是两个"):
            row = parse(clause+"，小道一个", ("ct_spawn", 1))
            self.assertEqual(calls(row), [("short_a", 1)], clause)
        row = parse("B门掉了一个还有两个，警家也有人，你看中路")
        self.assertEqual(calls(row), [("b_doors", 2), ("ct_spawn", None)])

    def test_broad_places_conjunctions_and_omitted_punctuation(self):
        for s in ("A大和中门都有脚步", "A大有人中门也有人"):
            self.assertEqual(calls(parse(s)), [("long_a", None), ("mid_doors", None)])
        self.assertEqual(calls(parse("你先去A大还有一个暗道")), [("dark_path", 1)])
        self.assertEqual(calls(parse("你看中路蓝车一个警家又来两个")), [("blue_car", 1), ("ct_spawn", 2)])
        self.assertEqual(calls(parse("中门，X箱后", ("mid_doors", None))), [("x_box", None)])
        self.assertNotIn(("mid_doors", None), calls(parse("中门和X箱都有人", alternative="X箱有人")))

    def test_honor_prior_negative_or_uncertain_decisions(self):
        for kind in ("enemy-down", "short-side-review", "cover-review", "head-hit"):
            self.assertEqual(parse("中路一个，警家两个", refinement=kind)["calls"], [])
