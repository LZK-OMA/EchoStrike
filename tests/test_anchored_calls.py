"""用合成的单音节概率验证整句约束，测试不加载权重或真实语音。"""
import unittest

from src.multiasr.anchored_calls import anchor
from src.multiasr.dialogue_context import link_dialogue
from src.multiasr.phonetic_calls import finish_dialogue
from src.multiasr.pipeline import attach_prediction


def sample(text, **kw):
    return dict(dict(text=text, raw_text=text, calls=[], duration_ms=2200, speaker="s",
                     match="game", source="radio", id="new", round=3,
                     start_ms=8000, end_ms=10200, onset_ms=8200), **kw)


def frames(phones):
    return [dict(text="", frames=[{p: .9} for p in phones.split()]) for _ in range(4)]


def hear(text, second, phones):
    return anchor(sample(text), {"q17-team": text, "q06-terms": second}, frames(phones))


class AnchoredCallTests(unittest.TestCase):
    def test_each_direction_needs_a_separate_location_in_audio(self):
        row, other = "拦左手，拦左手", "蓝箱左手，蓝箱左手"
        unit = "lan xiang zuo shou "
        out = hear(row, other, unit*2)
        self.assertEqual(out["calls"], [dict(location="blue_box", count=None)])
        self.assertEqual(out["raw_text"], row)
        self.assertEqual(out["text"], other+"。")
        self.assertEqual(hear(row, other, unit+"zuo shou"), sample(row))
        for bad in ("注意左手注意左手", "大箱右手大箱右手", "大箱左手大箱左手", other+"？"):
            self.assertFalse(hear(bad, other, unit*2)["calls"])

    def test_shortened_nasal_repetition_contains_two_classifiers(self):
        spoken = "挤家两个，挤家两个，听见脚步"
        other = "几加两个几加两个听见脚步"
        unit = "ji jia liang ge "
        out = hear(spoken, other, unit*2)
        self.assertTrue(out["sound_warning"])
        self.assertEqual(out["calls"], [dict(location="ct_spawn", count=2)])
        for wrong in ("ji jia liang ge", "ji jia liang ji jia liang ge", "ji jia yi ge "*2):
            self.assertFalse(hear(spoken, other, wrong)["calls"])
        self.assertFalse(hear(spoken, other.replace("两", "三"), unit*2)["calls"])
        self.assertFalse(hear(spoken+"？", other, unit*2)["calls"])

    def test_motion_requires_both_syllables_before_the_action(self):
        text, other = "中文冲出来了", "中闻冲出来了"
        phones = "zhong men chong chu lai le"
        out = hear(text, other, phones)
        self.assertEqual(out["calls"], [dict(location="mid_doors", count=None)])
        for wrong in ("zhong chong chu lai le", "chong chu lai le zhong men"):
            self.assertFalse(hear(text, other, wrong)["calls"])
        for bad in (text, "你冲出来了", "中门冲出来了吗", "中门走出来了"):
            self.assertFalse(hear(text, bad, phones)["calls"])

    def test_contraction_needs_last_same_speaker_and_pending_side(self):
        original = "逮小了，逮小了"
        later = hear(original, "白小了白小了", "dai xiao le "*2)
        prediction = dict(later, sha256="hash", selected="mock", raw_status="original")
        later = attach_prediction(sample(original, sha256="hash"), prediction)
        self.assertEqual(later["calls"], [])
        first = sample("A小两个", id="first", start_ms=2100, onset_ms=2150, end_ms=4300,
                       calls=[dict(location="short_a", count=2)])
        teams = dict(a=["s", "t"], b=["v"])
        out = link_dialogue([first, later], teams)[1]
        self.assertEqual(out["calls"], [])
        self.assertEqual(out["side_reports"], [dict(kind="site", location="short_a", count=None)])
        self.assertEqual(out["dialogue"], dict(peer_id="first", gap_ms=3700))
        self.assertNotIn("fused_candidate", out)
        for peer in (dict(first, speaker="t"), dict(first, round=1), dict(first, end_ms=9000),
                     dict(first, calls=[]), dict(first, end_ms=1500, start_ms=100, onset_ms=190)):
            self.assertEqual(link_dialogue([peer, later], teams)[1],
                             sample(original, sha256="hash", selected="mock", raw_status="original"))
        self.assertEqual(link_dialogue([first, later, later], teams)[2]["calls"], [])
        next_one = dict(later, id="third", start_ms=10500, onset_ms=10700, end_ms=12700)
        self.assertNotIn("side_reports", link_dialogue([first, later, next_one], teams)[2])

    def test_parallel_counts_and_unlocated_remainder(self):
        first, second = "门一个，大两个，剩两个不知道", "众门一个大两个剩两个不知道"
        phones = "zhong men yi ge ei da liang ge"
        out = hear(first, second, phones)
        self.assertEqual(out["calls"], [dict(location="mid_doors", count=1), dict(location="long_a", count=2)])
        self.assertIn("剩两个不知道", out["text"])
        for p in ("men", "zhong", "ei", "liang", "yi"):
            self.assertFalse(hear(first, second, phones.replace(p, ""))["calls"])
        for bad in (first, second.replace("大", "小"), second.replace("两", "三"), "去"+second):
            self.assertFalse(hear(first, bad, phones)["calls"])
        self.assertFalse(hear(first.replace("剩两", "剩三"), second.replace("剩两", "剩三"), phones)["calls"])

    def test_reuse_audio_and_do_not_request_for_unrelated_speech(self):
        seen = []

        class Reader:
            def observe_speech(self, waves, items):
                seen.extend(items)
                return [frames("zhong men liang ge yi xiao yi ge") for _ in items]

        rows = [sample("门两个小一个剩两个不知道"), sample("回去买个甲")]
        evidence = [{"q17-team": r["text"], "q06-terms": "众"+r["text"]} for r in rows]
        requests = {}
        result = finish_dialogue(rows, evidence, Reader(), [], requests)
        self.assertEqual(seen, [0])
        self.assertEqual(requests["anchor-ctc"], 1)
        self.assertEqual(len(result[0]["calls"]), 2)
        self.assertEqual(result[1], rows[1])
