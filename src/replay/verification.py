"""Synchronize captions with replay frames and verify structured callouts."""

import json
from pathlib import Path
from statistics import median


def calibrate_sync(anchors, tolerance_ms=1000):
    """Estimate replay-minus-audio offset from three anchors and validate a fourth."""
    if len(anchors) != 4:
        raise ValueError("calibration requires exactly four anchors")
    offsets = []
    for anchor in anchors:
        if not isinstance(anchor, dict) or not all(
            type(anchor.get(key)) is int for key in ("audio_ms", "replay_ms")
        ):
            raise ValueError("anchors require integer audio_ms and replay_ms")
        offsets.append(anchor["replay_ms"] - anchor["audio_ms"])
    offset = int(median(offsets[:3]))
    errors = [abs(value - offset) for value in offsets]
    return {
        "verified": all(error < tolerance_ms for error in errors),
        "offset_ms": offset,
        "anchors": [dict(anchor) for anchor in anchors],
        "errors_ms": errors,
        "tolerance_ms": tolerance_ms,
    }


class CallVerifier:
    """Verify calls against parsed replay frames.

    Missing players and incomplete frame coverage remain unknown. They are not
    interpreted as deaths or zero enemies.
    """

    def __init__(self, match, regions, frames_by_round):
        self.match = match
        self.regions = regions
        self.frames_by_round = frames_by_round
        self.sample_ms = match["sample_ms"]
        self.teams = match["teams"]

    @classmethod
    def load_utterances(cls, folder, match):
        path = Path(folder) / "utterances.jsonl"
        if not path.is_file():
            return {}
        valid_rounds = {r["round"] for r in match["rounds"]}
        result = {}
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("match") != match["match"]:
                    raise ValueError("utterance match does not match replay")
                number = row.get("round")
                if number not in valid_rounds:
                    raise ValueError("utterance round does not match replay")
                if not isinstance(row.get("calls", []), list):
                    raise ValueError("utterance calls must be a list")
                result.setdefault(number, []).append(row)

        def sort_key(row):
            onset = row.get("onset_ms")
            return (onset if type(onset) is int else row.get("start_ms", -1), row.get("id", ""))

        for rows in result.values():
            rows.sort(key=sort_key)
        return result

    def _speaker_team(self, speaker):
        matches = [team for team, members in self.teams.items() if speaker in members]
        return matches[0] if len(matches) == 1 else None

    def _frame_at(self, frames, onset):
        preceding = [frame for frame in frames if frame["time"] <= onset]
        if not preceding:
            return None, "no_preceding_frame"
        frame = preceding[-1]
        gap = onset - frame["time"]
        if gap > self.sample_ms:
            return None, "frame_gap"
        return frame, None

    @staticmethod
    def _complete_window(frames, start, end, sample_ms):
        window = [frame for frame in frames if start <= frame["time"] <= end]
        if not window:
            return [], False
        if window[0]["time"] - start > sample_ms:
            return window, False
        if end - window[-1]["time"] > sample_ms:
            return window, False
        if any(b["time"] - a["time"] > sample_ms for a, b in zip(window, window[1:])):
            return window, False
        return window, True

    def _count(self, frame, enemy_ids, location):
        count = 0
        for pid in enemy_ids:
            player = frame["players"].get(pid)
            if player is None:
                return None
            if not player["alive"]:
                continue
            if player["location"] == location:
                count += 1
            elif player["location"] is None and not self.regions.definitely_outside(
                location, player.get("xyz")
            ):
                return None
        return count

    def verify_call(self, row, call):
        number = row["round"]
        onset = row.get("onset_ms")
        location = call.get("location")
        result = {
            "utterance_id": row.get("id"),
            "location": location,
            "reported_count": call.get("count"),
            "reported_min_count": 1 if call.get("count") is None else call["count"],
            "minimum_match": None,
            "current_count": None,
            "window_min": None,
            "window_max": None,
            "position_match": None,
            "count_match": None,
            "frame_time_ms": None,
            "frame_gap_ms": None,
            "status": "unknown",
            "reason": None,
        }
        if not self.match.get("sync", {}).get("verified", False):
            result["reason"] = "sync_unverified"
            return result
        if onset is None:
            result["reason"] = "unknown_onset"
            return result
        count = call.get("count")
        if (type(onset) is not int or location not in self.regions.ids
                or (count is not None and (type(count) is not int or count < 1))):
            result["reason"] = "invalid_call"
            return result
        round_info = next((item for item in self.match["rounds"] if item["round"] == number), None)
        if round_info is None or not round_info["start_ms"] <= onset < round_info["end_ms"]:
            result["reason"] = "invalid_call"
            return result
        if not self.regions.is_calibrated(location):
            result["reason"] = "location_uncalibrated"
            return result
        team = self._speaker_team(row.get("speaker"))
        if team is None:
            result["reason"] = "unknown_speaker_team"
            return result
        frames = self.frames_by_round.get(number, [])
        frame, reason = self._frame_at(frames, onset)
        if frame is None:
            result["reason"] = reason
            return result
        result["frame_time_ms"] = frame["time"]
        result["frame_gap_ms"] = onset - frame["time"]
        enemy_ids = [player for name, members in self.teams.items() if name != team for player in members]
        current = self._count(frame, enemy_ids, location)
        if current is None or row.get("speaker") not in frame["players"]:
            result["reason"] = "missing_player_data"
            return result
        result["current_count"] = current
        result["position_match"] = current > 0
        result["minimum_match"] = current >= result["reported_min_count"]
        if call.get("count") is not None:
            result["count_match"] = current == call["count"]
        round_start = round_info["start_ms"]
        window, complete = self._complete_window(
            frames, max(round_start, onset - 2000), onset, self.sample_ms
        )
        counts = [self._count(item, enemy_ids, location) for item in window]
        if not complete or any(value is None for value in counts):
            result["reason"] = "window_incomplete"
            return result
        result.update(window_min=min(counts), window_max=max(counts), status="ok")
        return result

    def verify_round(self, rows):
        return [
            dict(row, verification=[self.verify_call(row, call) for call in row.get("calls", [])])
            for row in rows
        ]
