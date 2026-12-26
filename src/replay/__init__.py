"""Read the sorted, anonymous REP-1 export without serving the input directory."""

import json
from functools import lru_cache
from itertools import groupby

from src.map import Regions, radar
from .verification import CallVerifier


class Replay:
    def __init__(self, folder):
        self.folder = folder.resolve()
        self.match = json.loads((folder / "match.json").read_text(encoding="utf-8-sig"))
        if (
            self.match["map"] != "de_dust2"
            or not self.match["rounds"]
            or self.match["sample_ms"] <= 0
        ):
            raise ValueError("需要包含正式回合和采样间隔的沙二比赛清单")
        self.regions = Regions.load()
        self.file = folder / "states.jsonl"
        self.roster = {pid for members in self.match["teams"].values() for pid in members}
        self.rounds = {r["round"]: r for r in self.match["rounds"]}
        self._utterances = CallVerifier.load_utterances(folder, self.match)
        self.audio_files = set()
        for rows in self._utterances.values():
            for row in rows:
                relative = row.get("audio")
                if not isinstance(relative, str):
                    continue
                target = (self.folder / relative).resolve()
                try:
                    target.relative_to(self.folder)
                except ValueError:
                    continue
                if target.is_file():
                    self.audio_files.add(relative.replace("\\", "/"))
        self.offsets = {}
        previous = None
        # Keep byte offsets only. Loading a long match should not retain every state in RAM.
        with self.file.open("rb") as handle:
            for line in handle:
                row = json.loads(line)
                number = row["round"]
                if (
                    row["match"] != self.match["match"]
                    or number not in self.rounds
                    or row["player"] not in self.roster
                ):
                    raise ValueError("玩家状态与比赛清单不一致")
                key = number, row["time_ms"], row["tick"]
                if previous is not None and key < previous:
                    raise ValueError("状态必须按回合、时间和 tick 排序")
                if number not in self.offsets:
                    self.offsets[number] = handle.tell() - len(line)
                previous = key

    def utterances(self, number):
        return [dict(row) for row in self._utterances.get(number, [])]

    def verification(self, number):
        verifier = CallVerifier(self.match, self.regions, {number: self.frames(number)})
        rows = verifier.verify_round(self.utterances(number))
        for row in rows:
            audio = row.get("audio")
            row["audio_available"] = (
                isinstance(audio, str) and audio.replace("\\", "/") in self.audio_files
            )
        return rows

    def states(self, number):
        if number not in self.offsets:
            return
        with self.file.open("rb") as handle:
            handle.seek(self.offsets[number])
            for line in handle:
                row = json.loads(line)
                if row["round"] != number:
                    break
                row["location"] = self.regions.locate(row["x"], row["y"], row["z"])
                yield row

    def write_locations(self, target):
        with target.open("x", encoding="utf-8") as out:
            for number in self.rounds:
                for row in self.states(number):
                    out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + chr(10))

    @lru_cache(maxsize=2)
    def frames(self, number):
        frames = []
        for tick, group in groupby(self.states(number), key=lambda row: row["tick"]):
            players = {}
            for row in group:
                if row["player"] in players:
                    raise ValueError("同一帧出现重复玩家")
                x, y, z = row["x"], row["y"], row["z"]
                if None in (x, y, z):
                    continue
                # Explicit field list excludes any local metadata or identity mappings.
                players[row["player"]] = dict(
                    side=row["side"],
                    alive=row["alive"],
                    hp=row["health"],
                    pos=radar(x, y),
                    xyz=[x, y, z],
                    location=row["location"],
                )
            frames.append(dict(tick=tick, time=row["time_ms"], players=players))
        return frames
