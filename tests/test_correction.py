"""Synthetic Mandarin callouts. No voice, model or references required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.asr.__main__ import main
from src.asr.prompt import map_prompt
from src.correction import Corrector
from src.correction.phonetics import distance, substitution, syllables
from src.nlu.parser import DICTIONARY, CallParser


class PhoneticsTests(unittest.TestCase):
    def test_costs_for_initial_final_tone_and_mixed_letters(self):
        self.assertEqual(substitution("da4", "da4"), 0)
        self.assertLess(substitution("da2", "da4"), substitution("ba4", "da4"))
        self.assertLess(substitution("zong1", "zhong1"), substitution("dong1", "zhong1"))
        self.assertLess(substitution("lan2", "lang2"), substitution("lei2", "lang2"))
        self.assertEqual(syllables("Ａ 大Ｂ２"), ("ei", "da4", "bi", "er4"))
        self.assertAlmostEqual(distance(syllables("一大"), syllables("A大")), 0.12)

    def test_insertion_deletion_and_empty(self):
        self.assertEqual(distance((), ()), 0)
        self.assertEqual(distance((), ("bi",)), 1)
        self.assertEqual(distance(("bi", "yi1"), ("bi",)), 0.5)
        self.assertEqual(distance(("bi",), ("bi", "yi1")), 0.5)


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Corrector()

    def test_multiple_reports_and_original_offsets(self):
        text = "诶 大两名，鐘門还有一个！有人在拦车"
        after, log = self.engine.correct(text)
        self.assertEqual(after, "A大两名，中门还有一个！有人在蓝车")
        self.assertEqual(len(log), 3)
        for item in log:
            self.assertEqual(item["original"], text[item["start"]:item["end"]])
            self.assertNotEqual(item["best"]["location"], item["second"]["location"])
            self.assertEqual(item["reason"], "report_match")
            self.assertGreaterEqual(item["margin"], self.engine.config["min_margin"])
        self.assertEqual(self.engine.correct(after), (after, []))

    def test_letter_aliases_and_repetitions(self):
        for raw, expected in (("必一有人", "B1有人"), ("比二两个", "B2两个"),
                              ("诶大门有人", "A门有人"), ("一大三名一大三名", "A大三名A大三名"),
                              ("钟门两名拦车一个", "中门两名蓝车一个")):
            with self.subTest(raw=raw):
                self.assertEqual(self.engine.correct(raw)[0], expected)
        after, log = self.engine.correct("一大三名一大三名")
        self.assertEqual(len(log), 2)
        self.assertEqual(CallParser().parse(after), [{"location": "long_a", "count": 3}])

    def test_added_location_readings_require_report_context(self):
        for raw, name in (("油筒", "油桶"), ("沙底", "沙地"), ("比通", "B通"), ("闭门", "B门"),
                          ("爱克斯箱", "X箱"), ("比洞", "B通"), ("狗栋", "狗洞"),
                          ("诶斜", "A斜坡"), ("后华", "后花园")):
            with self.subTest(raw=raw):
                self.assertEqual(self.engine.correct(raw + "两名")[0], name + "两名")
                self.assertEqual(self.engine.correct(raw), (raw, []))
                self.assertEqual(self.engine.correct(name + "两名")[1], [])

    def test_kill_count_does_not_turn_into_a_sand_call(self):
        for text in ("杀敌两名", "殺敵一人", "杀敌 2 人", "杀敌三个了"):
            self.assertEqual(self.engine.correct(text), (text, []))
        result, _ = self.engine.correct("杀敌两名，沙地有人")
        self.assertEqual(result, "杀敌两名，沙地有人")
        self.assertEqual(self.engine.parser.parse(result), [{"location": "sand", "count": None}])

    def test_warning_and_preposed_count_require_whole_report(self):
        for text, caption in (("沙底狙", "沙地狙"), ("閉門G", "B门G"), ("沙底一把狙", "沙地一把狙"),
                              ("兩個飛口", "兩個中路"), ("拦车去了一个", "蓝车去了一个")):
            self.assertEqual(self.engine.correct(text)[0], caption)
        for text in ("沙底狙给我", "两个飞口吗", "闭门G?", "我去沙底狙", "两个烟给我"):
            self.assertEqual(self.engine.correct(text)[0], text)

    def test_leave_aliases_chat_questions_and_commands_intact(self):
        for text in ("", "  ", "拦车", "A大道两个", "中路门有人", "Ｂ １ 有人", "B一有人",
                     "钟门有人吗", "诶大两个？", "钟门没有人", "别去钟门", "我去诶大两人",
                     "两个人去钟门", "我在家拦车", "诶大一个烟", "一大早开会", "今天有人来吗",
                     "这个游戏太难了", "我们两个在钟门", "拦车好玩吗", "这里有两个人"):
            with self.subTest(text=text):
                self.assertEqual(self.engine.correct(text)[0], text)
        self.assertEqual(self.engine.correct("诶大有人？钟门两名")[0], "诶大有人？中门两名")

    def test_margin_distance_and_exact_ties(self):
        for text, reason in (("一小有人", "ambiguous"), ("香蕉两名", "too_far")):
            after, log = self.engine.correct(text)
            self.assertEqual(after, text)
            self.assertEqual(log[0]["reason"], reason)
        strict = Corrector(max_distance=0.11)
        self.assertEqual(strict.correct("一大三名")[1][0]["reason"], "too_far")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ambiguous.json"
            data = json.loads(DICTIONARY.read_text(encoding="utf-8"))
            data["locations"][1]["pronunciations"].append("ei da")
            path.write_text(json.dumps(data), encoding="utf-8")
            text, log = Corrector(path, min_margin=0).correct("诶大两名")
            self.assertEqual(text, "诶大两名")
            self.assertEqual(log[0]["margin"], 0)
            self.assertEqual(log[0]["reason"], "ambiguous")

    def test_invalid_parameters(self):
        for params in (dict(max_distance=-1), dict(min_margin=1.1), dict(min_margin=float("nan"))):
            with self.assertRaises(ValueError):
                Corrector(**params)

    def test_cli_switches_are_independent(self):
        match = DICTIONARY.parents[3] / "examples/asr1/match.json"
        with tempfile.TemporaryDirectory() as tmp:
            for prompt, correction in ((False, False), (True, False), (False, True), (True, True)):
                out = Path(tmp) / f"{prompt}-{correction}"
                argv = ["asr", "--match", str(match), "--model", str(match), "--tracks", tmp,
                        "--team", "alpha", "--round", "1", "--output", str(out)]
                if prompt:
                    argv.append("--map-prompt")
                if correction:
                    argv.append("--correct")
                with patch("sys.argv", argv), patch("builtins.print"):
                    main()
                report = json.loads((out / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(report["initial_prompt"], map_prompt(DICTIONARY) if prompt else None)
                self.assertEqual("correction" in report, correction)
                self.assertEqual((out / "corrections.jsonl").exists(), correction)
                self.assertNotIn("nlu", report)
