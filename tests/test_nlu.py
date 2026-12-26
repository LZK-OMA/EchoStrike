"""Text-only rules, cached captions and the shared replay fixture."""
import json
import tempfile
import unittest
from pathlib import Path

from src.nlu import CallParser, parse_calls
from src.nlu.__main__ import annotate
from src.nlu.parser import DICTIONARY


ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "examples/replay"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class CallTests(unittest.TestCase):
    def check(self, text, *pairs):
        self.assertEqual(parse_calls(text), [
            {"location": location, "count": count} for location, count in pairs
        ], text)

    def test_all_dictionary_aliases(self):
        data = json.loads(DICTIONARY.read_text(encoding="utf-8"))
        for place in data["locations"]:
            for alias in place["aliases"]:
                with self.subTest(alias=alias):
                    self.check(alias + "有人", (place["id"], None))
                    self.check(alias)

    def test_longest_alias_and_embedded_digits(self):
        self.check("A大门2人，中路门一名", ("long_doors", 2), ("mid_doors", 1))
        self.check("Ｂ １ 有人，b二还有３个", ("b1", None), ("b2", 3))
        self.check("B1两名 B2一个", ("b1", 2), ("b2", 1))
        self.check("B1 2个，B 2 1人", ("b1", 2), ("b2", 1))
        self.check("B12有人")
        self.check("Ａ 大 道有兩個，ＭｉＤ來人了", ("long_a", 2), ("mid", None))

    def test_asr4_locations_keep_distinct_ids(self):
        self.check("油桶一个，沙地有人，B通两名，B门三个",
                   ("barrels", 1), ("sand", None), ("b_tunnels", 2), ("b_doors", 3))
        self.check("中门有人，砂地两人，Ｂ 通道三人，b門口有人，B2一个",
                   ("mid_doors", None), ("sand", 2), ("b_tunnels", 3),
                   ("b_doors", None), ("b2", 1))
        parser = CallParser()
        for text in ("油桶", "沙地", "B通", "我给B门快烟", "B门有人吗", "B通没人"):
            self.assertTrue(parser.has_location(text))
            self.check(text)

    def test_asr4_batch_two_location_names(self):
        self.check("x箱一个，中门两人，台下有一个，警家有人",
                   ("x_box", 1), ("mid_doors", 2), ("under_platform", 1), ("ct_spawn", None))
        self.check("Ｘ Ｂｏｘ一个，A斜两名，后花有人，B包两个",
                   ("x_box", 1), ("a_ramp", 2), ("backyard", None), ("site_b", 2))
        self.check("X箱一个，Xbox一个，後花園兩人，T家斜坡两名，臺下有人",
                   ("x_box", 1), ("backyard", 2), ("under_platform", None))
        self.check("A斜一人，A点斜坡一个，B窗有人，狗洞有人",
                   ("a_ramp", 1), ("dog_hole", None))
        self.check("狗洞三个，B洞两人，B通两名，B通一个",
                   ("dog_hole", 3), ("b_tunnels", 2), ("b_tunnels", 1))
        self.check("A小道一人，小道两人，暗道有人，B小道三个",
                   ("short_a", 1), ("short_a", 2), ("dark_path", None), ("short_b", 3))
        self.check("小道两人，A小两名，A小道两人", ("short_a", 2))
        parser = CallParser()
        for text in ("狗洞", "去B洞吧", "小心后花", "小道小道", "A斜", "X箱有烟", "台下没人"):
            self.assertTrue(parser.has_location(text))
            self.check(text)
        for text in ("两个外面", "找家一个", "中间", "AK一个"):
            self.assertFalse(parser.has_location(text))
            self.check(text)

    def test_team_aliases_keep_geometry_and_weapon_count_separate(self):
        self.check("两个匪口，平台狙，A大坑两人，蓝箱有人，大箱一个",
                   ("mid", 2), ("a_platform", None), ("pit", 2),
                   ("blue_box", None), ("big_box", 1))
        self.check("平台一个，A平台一个，A包一个", ("a_platform", 1), ("site_a", 1))
        self.check("中路狙，中路狙，B门狙，B包一个",
                   ("mid", None), ("b_doors", None), ("site_b", 1))
        for phrase in ("匪口", "我下大坑了", "平台", "大箱蓝箱", "B平台一个", "A包"):
            self.check(phrase)

    def test_lower_bounds_and_fragments_with_an_explicit_count(self):
        self.check("沙地是狙，A小G，L位有一把狙刚刚，中门至少一个，B门一滴",
                   ("sand", None), ("short_a", None), ("l_corner", None),
                   ("mid_doors", None), ("b_doors", None))
        self.check("两个B1两个B1，一个警家一个A门",
                   ("b1", 2), ("ct_spawn", 1), ("long_doors", 1))
        self.check("B2上来一个，A小一个包匪，警家回两个",
                   ("b2", 1), ("short_a", 1), ("ct_spawn", 2))
        for phrase in ("A小没人", "沙地那把狙给我", "B门一滴水", "警家回一个队友",
                       "我去B2上一个", "A小一把枪", "中门至少一个吗", "中路给个烟"):
            self.check(phrase)

    def test_arrival_warnings_without_friendly_subject(self):
        self.check("B进了，B进了啊", ("site_b", None))
        self.check("小道上了小道上了，A小来了", ("short_a", None))
        self.check("B通，B1来了，B1", ("b1", None))
        self.check("小道来了，很快啊", ("short_a", None))
        self.check("B2进了，中门进了两个", ("b2", None), ("mid_doors", 2))
        self.assertTrue(CallParser().has_location("Ｂ進了"))
        for text in ("B", "B没进", "B没见", "B进了吗", "B进了？", "B进了烟",
                     "我B进了", "我小道上了", "咱们小道来了", "小道能上", "小道上了个烟",
                     "别去小道", "我们进了B", "看好小道", "小道上了没", "我去B1了"):
            self.check(text)

    def test_order_counts_and_multiple_clauses(self):
        self.check("A大两名，中门还有一个", ("long_a", 2), ("mid_doors", 1))
        self.check("A大两名中门还有一个", ("long_a", 2), ("mid_doors", 1))
        self.check("A大两人和中门一人", ("long_a", 2), ("mid_doors", 1))
        self.check("A大两名还有中门一个", ("long_a", 2), ("mid_doors", 1))
        self.check("A大两名中门", ("long_a", 2))
        self.check("A大没人中门有人", ("mid_doors", None))
        self.check("我在中门看到仨人", ("mid_doors", 3))
        self.check("两个A大", ("long_a", 2))
        self.check("中门有人！A大来了仨？B小有一个人", ("mid_doors", None), ("short_b", 1))
        self.check("两个人在中门，有人在蓝车", ("mid_doors", 2), ("blue_car", None))
        self.check("A点有俩，CT家四个，B包点5人", ("site_a", 2), ("ct_spawn", 4), ("site_b", 5))
        self.check("我去A大，中门两名，B1有人吗", ("mid_doors", 2))

    def test_unknown_counts_are_not_one_or_zero(self):
        for phrase in ("有人", "好几个", "来了好多人", "有敌人", "两三个", "还有一群人"):
            self.check("中门" + phrase, ("mid_doors", None))

    def test_sniper_warnings_do_not_count_weapons_as_people(self):
        self.check("A小狙", ("short_a", None))
        self.check("沙地一把狙，A大有一把狙", ("sand", None), ("long_a", None))
        self.check("B门狙，B包一个", ("b_doors", None), ("site_b", 1))
        self.check("A小狙A小狙", ("short_a", None))
        self.check("沙地狙A小狙", ("sand", None), ("short_a", None))
        self.check("Ｂ２ １把狙，X箱有狙", ("b2", None), ("x_box", None))
        self.check("小心A小道狙，小道狙", ("short_a", None))

    def test_sniper_questions_negation_and_weapon_requests_are_not_reports(self):
        for text in (
            "狙", "有一把狙", "A小狙？", "沙地有一把狙吗", "A大有没有狙", "B门没狙",
            "A小不是狙", "A小狙没了", "去A小狙", "我在A小狙", "你去A小狙",
            "A小狙给我", "A小捡一把狙", "A大掉了一把狙", "B门狙掉了", "A小买一把狙",
            "给我在沙地买一把狙", "A小有一把狙去捡", "A大有一把AK",
        ):
            with self.subTest(text=text):
                self.check(text)
        self.check("A小狙吗？B门两个", ("b_doors", 2))

    def test_adjacent_duplicates_only(self):
        self.check("A大两个，A大道2人，中门有人，A大两个，A大一个",
                   ("long_a", 2), ("mid_doors", None), ("long_a", 2), ("long_a", 1))
        self.check("B1有人B1有人", ("b1", None))
        self.check("中门一个一个", ("mid_doors", 1))
        self.check("中门有人，先别动，中门有人", ("mid_doors", None), ("mid_doors", None))

    def test_no_call(self):
        for text in (
            "", "  ", "两个两个", "有人", "A大，中门", "诶大两名", "B1", "B2", "B1 0人",
            "我去中门", "我去A大两个人", "你们两个去A小", "我们两个人在中门",
            "我在中门", "我在中门两个人", "你去A大我去中门两个", "两个人去A大",
            "我去A大和中门两个人", "中门11", "B12个",
            "A大两个人去守", "中门一个烟", "A大两个闪光弹", "蓝车一个队友", "中门有自己人",
            "A大没人", "中门一个都没有", "B1没有人", "A大不是两个人", "中门有0个人",
            "A大有人吗", "中门有没有人", "A大两名？", "中门有几个", "B1有人吧", "有人在中门吗",
            "A大，两个", "今天玩得不错", "middle有人", "admin有人", "这里有人看中门",
        ):
            with self.subTest(text=text):
                self.check(text)

    def test_dictionary_rejects_ambiguous_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "locations.json"
            data = json.loads(DICTIONARY.read_text(encoding="utf-8"))
            data["locations"][1]["aliases"].append("ａ 大")
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                CallParser(path)


class CaptionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "new.jsonl"

    def test_rebuild_from_text_only(self):
        rows = read_rows(REPLAY / "utterances.jsonl")
        source = self.out.with_name("input.jsonl")
        # No roster, audio, states, annotations or pre-existing calls required.
        source.write_text("\n".join(json.dumps({k: v for k, v in row.items() if k != "calls"})
                                    for row in rows), encoding="utf-8-sig")
        self.assertEqual(annotate(source, self.out), (6, 5))
        self.assertEqual(read_rows(self.out), rows)
        self.assertNotEqual(rows[0]["raw_text"], rows[0]["text"])
        with self.assertRaises(FileExistsError):
            annotate(source, self.out)
        self.assertEqual(read_rows(self.out), rows)

    def test_baseline_preserves_non_call_fields_and_empty_rows(self):
        source = ROOT / "examples/asr1/utterances.jsonl"
        rows = read_rows(source)
        self.assertEqual(annotate(source, self.out), (3, 1))
        rows[0]["calls"] = [{"location": "mid_doors", "count": 1}]
        self.assertEqual(read_rows(self.out), rows)

    def test_invalid_input_leaves_no_partial_output(self):
        source = self.out.with_name("input.jsonl")
        valid = '{"match":"m01","id":"u01","text":"B1有人"}'
        for invalid in (valid, "{}", '{"match":"m01","id":"u02","text":null}', "bad"):
            source.write_text(valid + "\n" + invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                annotate(source, self.out)
            self.assertFalse(self.out.exists())

    def test_fixture_matches_replay_roster_and_time(self):
        match = json.loads((REPLAY / "match.json").read_text(encoding="utf-8"))
        states = read_rows(REPLAY / "states.jsonl")
        captions = read_rows(REPLAY / "utterances.jsonl")
        frame_time, = {s["time_ms"] for s in states}
        current, stale = captions[:2]
        for row in captions:
            self.assertEqual(row["source"], "staged")
            self.assertEqual(row["match"], match["match"])
            self.assertIn(row["speaker"], {s["player"] for s in states})
            period, = [r for r in match["rounds"] if r["round"] == row["round"]]
            self.assertTrue(period["start_ms"] <= row["start_ms"] <= row["onset_ms"]
                            < row["end_ms"] <= period["end_ms"])
        self.assertEqual(current["onset_ms"], frame_time)
        side, = [s["side"] for s in states if s["player"] == current["speaker"]]
        call, = current["calls"]
        self.assertEqual(call["count"], len({s["player"] for s in states
                         if s["side"] != side and s["alive"] and s["location"] == call["location"]}))
        self.assertGreater(stale["onset_ms"] - frame_time, match["sample_ms"])
        self.assertIsNone(stale["calls"][0]["count"])
