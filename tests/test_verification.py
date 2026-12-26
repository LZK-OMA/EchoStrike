import unittest

from src.map import Regions
from src.replay.verification import CallVerifier, calibrate_sync


def make_frames(missing=None, gap=False):
    times = range(0, 2001, 250 if gap else 125)
    frames = []
    for time in times:
        players = {
            "p01": {"alive": True, "location": "mid"},
            "p06": {"alive": True, "location": "long_a"},
            "p07": {"alive": True, "location": "long_a"},
            "p08": {"alive": True, "location": "mid"},
        }
        if missing:
            players.pop(missing, None)
        frames.append({"time": time, "tick": time, "players": players})
    return frames


def match(verified=True):
    return {
        "match": "m01",
        "map": "de_dust2",
        "teams": {"alpha": ["p01"], "bravo": ["p06", "p07", "p08"]},
        "rounds": [{"round": 1, "start_ms": 0, "end_ms": 4000}],
        "sample_ms": 125,
        "sync": {"verified": verified, "offset_ms": 0},
    }


class CalibrationTests(unittest.TestCase):
    def test_median_three_and_independent_fourth(self):
        result = calibrate_sync(
            [
                {"audio_ms": 0, "replay_ms": 120},
                {"audio_ms": 1000, "replay_ms": 1125},
                {"audio_ms": 2000, "replay_ms": 2118},
                {"audio_ms": 3000, "replay_ms": 3120},
            ]
        )
        self.assertEqual(result["offset_ms"], 120)
        self.assertTrue(result["verified"])
        self.assertEqual(result["errors_ms"], [0, 5, 2, 0])

    def test_fourth_anchor_rejects_large_error(self):
        anchors = [{"audio_ms": i * 1000, "replay_ms": i * 1000 + 120} for i in range(3)]
        anchors.append({"audio_ms": 3000, "replay_ms": 5000})
        self.assertFalse(calibrate_sync(anchors)["verified"])


class VerificationTests(unittest.TestCase):
    def verifier(self, verified=True, frames=None):
        return CallVerifier(
            match(verified), Regions.load(), {1: make_frames() if frames is None else frames}
        )

    def row(self, speaker="p01", onset=2000):
        return {"match": "m01", "round": 1, "id": "u01", "speaker": speaker, "onset_ms": onset}

    def test_current_and_window_counts(self):
        result = self.verifier().verify_call(self.row(), {"location": "long_a", "count": 2})
        self.assertEqual(result["status"], "ok")
        self.assertEqual((result["current_count"], result["window_min"], result["window_max"]), (2, 2, 2))
        self.assertTrue(result["position_match"])
        self.assertTrue(result["count_match"])
        self.assertEqual(result["frame_gap_ms"], 0)

    def test_unverified_sync_and_uncalibrated_location(self):
        result = self.verifier(False).verify_call(self.row(), {"location": "long_a", "count": 2})
        self.assertEqual(result["reason"], "sync_unverified")
        result = self.verifier().verify_call(self.row(), {"location": "b1", "count": None})
        self.assertEqual(result["reason"], "location_uncalibrated")
        self.assertIsNone(result["minimum_match"])

    def test_enemy_presence_is_a_lower_bound_not_an_exact_count(self):
        for bad in ("1", True, -1, 0):
            invalid = self.verifier().verify_call(self.row(), {"location": "mid", "count": bad})
            self.assertEqual(invalid["reason"], "invalid_call")
            self.assertIsNone(invalid["minimum_match"])
        for count in (0, 1, 2):
            frames = make_frames()
            for i, player in enumerate(("p06", "p07")):
                frames[-1]["players"][player]["alive"] = i < count
            verify = self.verifier(frames=frames).verify_call
            result = verify(self.row(), {"location": "long_a", "count": None})
            self.assertEqual(result["reported_min_count"], 1)
            self.assertEqual(result["minimum_match"], count >= 1)
            self.assertIsNone(result["count_match"])
            exact = verify(self.row(), {"location": "long_a", "count": 1})
            self.assertEqual(exact["count_match"], count == 1)

    def test_missing_player_and_frame_gap_are_unknown(self):
        result = self.verifier(frames=make_frames(missing="p08")).verify_call(
            self.row(), {"location": "long_a", "count": 2}
        )
        self.assertEqual(result["reason"], "missing_player_data")
        result = self.verifier(frames=make_frames(gap=True)).verify_call(
            self.row(onset=2251), {"location": "long_a", "count": 2}
        )
        self.assertEqual(result["reason"], "frame_gap")

    def test_ambiguous_enemy_location_is_unknown(self):
        frames = make_frames()
        frames[-1]["players"]["p08"]["location"] = None
        result = self.verifier(frames=frames).verify_call(
            self.row(), {"location": "long_a", "count": 2}
        )
        self.assertEqual(result["reason"], "missing_player_data")

    def test_unlabelled_enemy_clearly_outside_target(self):
        frames = make_frames()
        for frame in frames:
            frame["players"]["p08"].update(location=None, xyz=[0, 0, 0])
        result = self.verifier(frames=frames).verify_call(self.row(), {"location": "long_a"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual((result["current_count"], result["window_min"]), (2, 2))
        self.assertIsNone(result["count_match"])

    def test_target_boundary_overlap_and_missing_coordinates_stay_unknown(self):
        for xyz in ([1268, 2036, 0], [1400, 1500, 0], [None, 0, 0]):
            with self.subTest(xyz=xyz):
                frames = make_frames()
                frames[-1]["players"]["p08"].update(location=None, xyz=xyz)
                result = self.verifier(frames=frames).verify_call(self.row(), {"location": "long_a"})
                self.assertIsNone(result["current_count"])
                self.assertIsNone(result["position_match"])

    def test_unknown_speaker_does_not_infer_team(self):
        result = self.verifier().verify_call(self.row("p99"), {"location": "long_a", "count": 2})
        self.assertEqual(result["reason"], "unknown_speaker_team")
