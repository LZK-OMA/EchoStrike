"""Audio and transcript only. These tests use invented text and synthetic frames."""
import unittest

from src.multiasr.dialogue_context import link_dialogue, needs_prefix, prefix_candidate


def clip(uid, start, speaker, text, calls=(), **kwargs):
    return dict(dict(match="game", source="demo", round=4, id=uid, speaker=speaker, text=text,
                     duration_ms=900, raw_text=text, start_ms=start, onset_ms=start+180,
                     end_ms=start+900, calls=[dict(location=k, count=n) for k, n in calls]), **kwargs)


def views(*phones):
    frames = [{p: .85} if isinstance(p, str) else p for p in phones]
    return [dict(text="", frames=frames) for _ in range(4)]


TEAMS = {"alpha": ["a", "b", "c"], "bravo": ["d", "e"]}


def heard(row, observations, other=None):
    return prefix_candidate(row, {"q06-terms": other or row["text"], "q17-team": row["text"]}, observations)


class DialogueTests(unittest.TestCase):
    def test_acoustic_prefix_only_resolved_by_an_earlier_teammate(self):
        row = clip("late", 3000, "b", "一滴啊！你先拉回来。")
        broad = views({"yi": .32, "bi": .35}, "men", "yi", "di")
        candidate = heard(row, broad, "一毛一滴啊！你先拉回来。")
        self.assertTrue(needs_prefix(row))
        self.assertEqual(candidate["calls"], [])
        self.assertEqual(len(candidate["prefix_candidates"]), 2)
        peer = clip("first", 600, "a", "B门三个人", [("b_doors", 3)])
        out, first = link_dialogue([candidate, peer], TEAMS)
        self.assertEqual(first, peer)
        self.assertEqual(out["text"], "B门一滴啊！你先拉回来。")
        self.assertEqual(out["before_text"], row["text"])
        self.assertEqual(out["calls"], [dict(location="b_doors", count=None)])
        self.assertEqual(out["dialogue"], dict(peer_id="first", gap_ms=1500))
        self.assertNotIn("prefix_candidates", out)
        self.assertEqual(row["calls"], [])
        self.assertNotIn("refinement", candidate)

    def test_reject_conflicting_sites_unrelated_clips_and_future_speech(self):
        row = clip("late", 3000, "b", "一滴啊！我退了。")
        candidate = heard(row, views({"yi": .32, "bi": .35}, "men", "yi", "di"), "一们一滴啊！我退了。")
        peer = clip("first", 600, "a", "A门一个", [("long_doors", 1)])
        other = clip("other", 1800, "c", "B门两个", [("b_doors", 2)])
        for preceding in [[], [peer, other], [dict(peer, speaker="d")], [dict(peer, speaker="b")],
                          [dict(peer, source="other")], [dict(peer, match="other")], [dict(peer, round=2)],
                          [dict(peer, onset_ms=None)], [dict(peer, end_ms=3001)],
                          [clip("future", 4100, "a", "A门", [("long_doors", None)])],
                          [clip("stale", 100, "a", "A门", [("long_doors", None)], end_ms=400)]]:
            with self.subTest(preceding=preceding):
                self.assertEqual(link_dialogue([candidate, *preceding], TEAMS)[0], row)
        self.assertNotIn("prefix_candidates", link_dialogue([candidate], {})[0])

    def test_no_evidence_no_location(self):
        row = clip("late", 3000, "b", "一滴啊！我退了。")
        for obs in (views("men", "bi", "yi", "di"), views("bi", "yi", "di"),
                    views("bi", "men", "di", "yi"), views("bi", "men", "yi", {"di": .02}),
                    views("yi", "di", *["na"]*18, "bi", "men", "yi", "di")):
            self.assertEqual(heard(row, obs, "一毛一滴啊！我退了。"), row)
        self.assertEqual(heard(row, views("bi", "men", "yi", "di")), row)
        question = dict(row, text="一滴吗？")
        self.assertEqual(heard(question, views("bi", "men", "yi", "di"), "B门一滴吗？"), question)

    def test_shot_is_damage_and_not_a_number(self):
        row = clip("late", 2200, "b", "中录狙一枪了。")
        prefix = heard(row, views("zhong", "lu", "ju", "yi", "qiang"), "中录狙一下了。")
        peer = clip("first", 100, "a", "中路两人", [("mid", 2)])
        repaired = link_dialogue([peer, prefix], TEAMS)[1]
        self.assertTrue(repaired["damage_hint"])
        self.assertEqual(repaired["text"], "中路狙一枪了。")
        self.assertEqual(repaired["calls"], [dict(location="mid", count=None)])
        for command in ("你去打一枪", "看到就狙一枪", "我中门狙一枪了", "别狙一枪了", "给一个闪"):
            self.assertFalse(needs_prefix(dict(row, text=command)))

    def test_current_clip_must_contain_both_locations_and_classifier(self):
        row = clip("late", 3200, "b", "蓝香，小两个。")
        obs = views("lan", "xiang", "ei", "xiao", "liang", "ge")
        peer = clip("first", 300, "a", "蓝箱", [("blue_box", None)])
        candidate = heard(row, obs)
        repaired = link_dialogue([peer, candidate], TEAMS)[1]
        self.assertEqual(repaired["calls"], [dict(location="blue_box", count=None),
                                              dict(location="short_a", count=2)])
        self.assertEqual(heard(row, obs, "蓝箱小三个"), row)
        self.assertEqual(heard(row, views("lan", "xiang", "xiao", "liang", "ge")), row)

    def test_movement_stays_a_hint_until_an_exchange_is_complete(self):
        question = clip("q", 0, "a", "对面还在吗？")
        answer = clip("a", 1600, "b", "还在呢。")
        motion = clip("m", 3200, "b", "下坑了。", refinement="pit-motion", hint_location="pit")
        out = link_dialogue([motion, question, answer], TEAMS)[0]
        self.assertEqual(out["calls"], [dict(location="pit", count=None)])
        self.assertEqual((out["dialogue"]["question_id"], out["dialogue"]["peer_id"]), ("q", "a"))
        self.assertNotIn("hint_location", out)
        for neighbors in ([question], [answer], [question, dict(answer, speaker="c")],
                          [dict(question, speaker="d"), answer], [dict(question, text="你还在吗？"), answer],
                          [dict(question, end_ms=1710), answer],
                          [question, answer, clip("no", 2000, "c", "他掉了")]):
            self.assertEqual(link_dialogue([motion, *neighbors], TEAMS)[0], motion)
