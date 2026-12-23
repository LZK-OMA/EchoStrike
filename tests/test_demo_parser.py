import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.demo_parser.__main__ import demo_file, run
from src.demo_parser.export import COACH, export
from src.demo_parser.timeline import Round, official_rounds, playback_clock


def events(starts, freezes, ends):
    columns = ["tick", "total_rounds_played", "is_warmup_period"]
    return [
        (name, pd.DataFrame(rows, columns=columns))
        for name, rows in (
            ("round_start", starts),
            ("round_freeze_end", freezes),
            ("round_end", ends),
        )
    ]


class FakeDemo:
    """Synthetic 5v5. Steam IDs are deliberately fictitious."""

    def __init__(self, rounds, rate=64):
        self.rounds = rounds
        self.rate = rate

    def parse_header(self):
        return {"map_name": "de_dust2"}

    def parse_events(self, names, other):
        return events(
            [(r.start, i, False) for i, r in enumerate(self.rounds)],
            [(r.freeze_end, i, False) for i, r in enumerate(self.rounds)],
            [(r.end, i + 1, False) for i, r in enumerate(self.rounds)],
        )

    def parse_ticks(self, props, ticks):
        rows = []
        for tick in ticks:
            for player in range(1, 12):
                side = 3 if player <= 5 else 2
                if tick > self.rounds[0].end:
                    side = 5 - side
                alive = not (player == 1 and 8 <= tick <= self.rounds[0].end)
                rows.append(
                    dict(
                        tick=tick,
                        game_time=53.40625 + tick / self.rate,
                        steamid=10000000000000000 + player,
                        name="private-player",
                        team_num=side,
                        X=1.5,
                        Y=2.5,
                        Z=3,
                        is_alive=alive,
                        health=100 if alive else 0,
                        **{COACH: 2 if player == 11 else 0},
                    )
                )
        return pd.DataFrame(rows[::-1])


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.demo = FakeDemo([Round(0, 6, 24), Round(40, 48, 56)])

    def read(self, file):
        return json.loads((self.root / file).read_text(encoding="utf-8"))

    def test_pilot_sampling_and_count_with_synthetic_players(self):
        report = export(FakeDemo([Round(0, 1182, 7811)]), self.root, "m01")["rounds"][0]
        self.assertEqual((report["frames"], report["records"]), (979, 9790))
        self.assertEqual(report["gaps"], [])
        manifest = self.read("match.json")
        self.assertEqual(manifest["rounds"][0]["end_ms"], 122047)
        self.assertEqual(manifest["sample_ms"], 125)
        self.assertEqual(manifest["sync"], {"verified": False, "offset_ms": 0})
        lines = (self.root / "states.jsonl").read_text().splitlines()
        states = [json.loads(line) for line in lines]
        self.assertEqual(len({(s["tick"], s["player"]) for s in states}), 9790)
        self.assertEqual(states[0]["time_ms"], 0)
        self.assertEqual(states[-1]["tick"], 7811)
        self.assertIn((1182, 18469), {(s["tick"], s["time_ms"]) for s in states})

    def test_dead_and_switched_players_keep_alias(self):
        checks = export(self.demo, self.root, "m01")
        self.assertEqual(
            self.read("match.json")["teams"]["alpha"], ["p01", "p02", "p03", "p04", "p05"]
        )
        roster = self.read("private/roster.json")
        self.assertEqual(roster["p01"], "10000000000000001")
        self.assertEqual(len(roster), 10)
        for file in ["match.json", "states.jsonl", "checks.json"]:
            text = (self.root / file).read_text()
            self.assertNotIn("private-player", text)
            self.assertNotIn("100000000000000", text)
        death = checks["examples"]["death"]
        self.assertEqual(
            [(s["player"], s["alive"], s["health"]) for s in death],
            [("p01", True, 100), ("p01", False, 0)],
        )
        swap = checks["examples"]["side_switch"]
        self.assertEqual([(s["player"], s["side"]) for s in swap], [("p01", "CT"), ("p01", "T")])

    def test_incomplete_data_is_not_death(self):
        frame = self.demo.parse_ticks([], [0, 6, 8, 24, 40, 48, 56])
        frame.loc[(frame.tick == 8) & (frame.steamid == 10000000000000002), "X"] = None
        with patch.object(self.demo, "parse_ticks", return_value=frame):
            first = export(self.demo, self.root, "m01")["rounds"][0]
        self.assertEqual(first["missing_frames"], 1)
        self.assertEqual(first["incomplete_frames"], 2)
        self.assertEqual(first["gaps"][0]["missing"], ["p02"])
        self.assertEqual(first["gaps"][1]["first_tick"], 16)
        self.assertEqual(first["records"], 39)

    def test_clock_uses_recorded_rate_and_keeps_pause(self):
        frame = pd.DataFrame({"tick": [0, 8, 16, 24], "game_time": [50, 50.0625, 55.125, 55.1875]})
        millis, _, _, step = playback_clock(frame)
        self.assertEqual(step, 1 / 128)
        self.assertEqual(millis[16], 5125)
        frame.loc[3, "game_time"] = 51
        with self.assertRaises(ValueError):
            playback_clock(frame)

    def test_missing_end_tick_is_flagged_without_creating_states(self):
        frame = self.demo.parse_ticks([], [0, 6, 8, 16, 40, 48, 56])
        frame.loc[frame.tick >= 8, "game_time"] += 2
        with patch.object(self.demo, "parse_ticks", return_value=frame):
            checks = export(self.demo, self.root, "m01")
        self.assertEqual(checks["estimated_boundary_ticks"], [24])
        self.assertEqual(checks["rounds"][0]["missing_frames"], 1)
        self.assertEqual(self.read("match.json")["rounds"][0]["end_ms"], 2375)

    def test_duplicate_sample_leaves_no_output(self):
        frame = self.demo.parse_ticks([], [0, 6, 8, 16, 24, 40, 48, 56])
        duplicate = pd.concat([frame, frame.tail(1)])
        source = self.root / "match.dem"
        source.write_bytes(b"PBDEMS2\0synthetic")
        with patch("src.demo_parser.__main__.DemoParser", return_value=self.demo), patch.object(
            self.demo, "parse_ticks", return_value=duplicate
        ), self.assertRaisesRegex(ValueError, "重复"):
            run(source, self.root / "result", "m01")
        self.assertFalse((self.root / "result").exists())

    def test_warmup_restart_and_trailing_incomplete_round(self):
        data = events(
            [(0, 0, False), (32, 0, True), (48, 0, False), (50, 0, False), (80, 1, False)],
            [(8, 0, False), (36, 0, True), (56, 0, False)],
            [(0, 0, False), (24, 1, False), (40, 0, True), (72, 1, False)],
        )
        self.assertEqual(official_rounds(data), [Round(50, 56, 72)])
        self.assertEqual(
            official_rounds(events([], [(10, 0, False)], [(20, 1, False)])), [Round(0, 10, 20)]
        )
        with self.assertRaises(ValueError):
            official_rounds(events([(0, 0, True)], [], [(30, 0, True)]))

    def test_zip_and_dem_same_export_and_no_overwrite(self):
        source = self.root / "input.dem"
        source.write_bytes(b"PBDEMS2\0synthetic")
        archive = self.root / "match.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.write(source, "nested/INPUT.DEM")
            handle.writestr("notes.txt", "ignored")
        with patch("src.demo_parser.__main__.DemoParser", return_value=self.demo):
            run(source, self.root / "direct", "m01")
            run(archive, self.root / "zip", "m01")
            with self.assertRaises(ValueError):
                run(source, self.root / "direct", "m01")
        for name in ["match.json", "states.jsonl", "private/roster.json", "checks.json"]:
            self.assertEqual(
                (self.root / "direct" / name).read_bytes(), (self.root / "zip" / name).read_bytes()
            )

    def test_bad_archives_and_corrupt_input(self):
        for count in [0, 2]:
            path = self.root / "bad.zip"
            with zipfile.ZipFile(path, "w") as handle:
                for i in range(count):
                    handle.writestr(f"{i}.dem", b"invalid")
            with self.assertRaises(ValueError), demo_file(path):
                self.fail("Invalid archive accepted")
        path = self.root / "bad.dem"
        path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            run(path, self.root / "result", "m01")
        self.assertFalse((self.root / "result").exists())

    def test_shared_frame_matches_contract(self):
        root = Path(__file__).resolve().parents[1] / "examples/replay"
        match = json.loads((root / "match.json").read_text())
        rows = [json.loads(s) for s in (root / "states.jsonl").read_text().splitlines()]
        self.assertEqual({row["player"] for row in rows}, set(sum(match["teams"].values(), [])))
        self.assertEqual({row["time_ms"] for row in rows}, {185400})
        self.assertEqual(
            sum(
                row["side"] == "T" and row["alive"] and row["location"] == "long_a" for row in rows
            ),
            2,
        )
