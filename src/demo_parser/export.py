"""Turn demoparser2 snapshots into the anonymous replay contract."""

import json
from bisect import bisect_left
from itertools import groupby

from .timeline import official_rounds, playback_clock


COACH = "CCSPlayerController.m_iCoachingTeam"
SIDES = {2: "T", 3: "CT"}


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def roster(players, first):
    # A player may connect after the round starts. Use their first known side.
    initial = players[players.tick.between(first.start, first.end)]
    initial = initial.drop_duplicates("steamid").sort_values(
        ["team_num", "steamid"], ascending=[False, True]
    )
    teams = {"alpha": [], "bravo": []}
    aliases = {}
    for row in initial.itertuples(index=False):
        steam = str(row.steamid)
        if not steam.isdigit() or len(steam) != 17:
            raise ValueError("存在无有效 SteamID64 的参赛者，无法确定匿名身份")
        alias = f"p{len(aliases) + 1:02d}"
        aliases[row.steamid] = alias
        teams["alpha" if row.team_num == 3 else "bravo"].append(alias)
    if not all(teams.values()) or not players.steamid.isin(aliases).all():
        raise ValueError("首回合阵容不完整或后续出现替补，请先核对固定队伍名单")
    return teams, aliases


def add_gap(gaps, tick, missing):
    if gaps and gaps[-1]["missing"] == missing and tick - gaps[-1]["last_tick"] <= 8:
        gaps[-1]["last_tick"] = tick
        gaps[-1]["samples"] += 1
    else:
        gaps.append(dict(first_tick=tick, last_tick=tick, samples=1, missing=missing))


def write_states(handle, match, rounds, players, aliases, millis):
    """Walk sorted rows once. Missing players are gaps, never inferred deaths."""
    expected = set(aliases.values())
    groups = groupby(players.itertuples(index=False), key=lambda row: row.tick)
    next_tick, rows = next(groups, (None, ()))
    reports, previous = [], {}
    examples = {}
    for number, item in enumerate(rounds, 1):
        ticks = item.samples()
        report = dict(
            round=number,
            expected_frames=len(ticks),
            frames=0,
            records=0,
            incomplete_frames=0,
            missing_frames=0,
            gaps=[],
        )
        for tick in ticks:
            seen = set()
            if next_tick == tick:
                for row in rows:
                    player = aliases[row.steamid]
                    if player in seen:
                        raise ValueError(f"第 {number} 回合 tick {tick} 的 {player} 状态重复")
                    seen.add(player)
                    state = dict(
                        match=match,
                        round=number,
                        time_ms=millis[tick],
                        tick=tick,
                        player=player,
                        side=SIDES[row.team_num],
                        alive=bool(row.is_alive),
                        health=int(row.health),
                        x=row.X,
                        y=row.Y,
                        z=row.Z,
                        location=None,
                    )
                    handle.write(json.dumps(state, separators=(",", ":"), allow_nan=False) + "\n")
                    current = {
                        k: state[k] for k in ("round", "tick", "player", "side", "alive", "health")
                    }
                    before = previous.get(player)
                    if before:
                        if before["side"] != current["side"]:
                            examples.setdefault("side_switch", [before, current])
                        if before["round"] == number and before["alive"] and not current["alive"]:
                            examples.setdefault("death", [before, current])
                    previous[player] = current
                next_tick, rows = next(groups, (None, ()))
            report["records"] += len(seen)
            if seen:
                report["frames"] += 1
            else:
                report["missing_frames"] += 1
            if seen != expected:
                report["incomplete_frames"] += 1
                add_gap(report["gaps"], tick, sorted(expected - seen))
        reports.append(report)
    return reports, examples


def export(parser, output, match_id):
    if parser.parse_header().get("map_name") != "de_dust2":
        raise ValueError("目前仅支持沙二（de_dust2）录像")
    events = parser.parse_events(
        ["round_start", "round_freeze_end", "round_end"],
        other=["is_warmup_period", "total_rounds_played"],
    )
    rounds = official_rounds(events)
    ticks = set()
    for item in rounds:
        ticks.update(item.samples())
    frame = parser.parse_ticks(
        ["game_time", "team_num", "is_alive", "health", "X", "Y", "Z", COACH],
        ticks=sorted(ticks | {0}),
    )
    millis, interval, origin, step = playback_clock(frame)
    # Do not infer a missing player's state from the last available sample.
    columns = ["tick", "steamid", "team_num", "is_alive", "health", "X", "Y", "Z"]
    valid = (
        frame.tick.isin(ticks)
        & frame.tick.isin(millis)
        & frame.team_num.isin(SIDES)
        & ~frame[COACH].isin(SIDES)
    )
    players = frame.loc[valid, columns].dropna().sort_values(["tick", "steamid"])
    teams, aliases = roster(players, rounds[0])
    # Anchor missing boundaries locally so earlier pauses remain in the timeline.
    known = sorted(millis)
    estimated = []

    def boundary(tick):
        if tick in millis:
            return millis[tick]
        estimated.append(tick)
        index = bisect_left(known, tick)
        anchor = min(known[index - 1 : index + 1], key=lambda t: abs(t - tick))
        return millis[anchor] + round((tick - anchor) * step * 1000)

    entries = []
    for number, item in enumerate(rounds, 1):
        entries.append(
            dict(
                round=number,
                start_ms=boundary(item.start),
                end_ms=boundary(item.end),
                start_tick=item.start,
                freeze_end_tick=item.freeze_end,
                end_tick=item.end,
            )
        )
    manifest = dict(
        match=match_id,
        map="de_dust2",
        teams=teams,
        rounds=entries,
        sample_ms=interval,
        sync=dict(verified=False, offset_ms=0),
    )
    write_json(output / "match.json", manifest)
    private = output / "private"
    private.mkdir()
    write_json(private / "roster.json", {alias: str(key) for key, alias in aliases.items()})
    with (output / "states.jsonl").open("x", encoding="utf-8") as handle:
        reports, examples = write_states(handle, match_id, rounds, players, aliases, millis)
    checks = dict(
        match=match_id,
        origin_game_time_s=origin,
        tick_rate_hz=1 / step,
        sample_ticks=8,
        estimated_boundary_ticks=estimated,
        rounds=reports,
        examples=examples,
    )
    write_json(output / "checks.json", checks)
    return checks
