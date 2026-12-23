"""Keep demo ticks for debugging and use the recorded clock for playback."""

from dataclasses import dataclass
from itertools import pairwise
from statistics import median

import pandas as pd


@dataclass(frozen=True)
class Round:
    start: int
    freeze_end: int | None
    end: int

    def samples(self):
        ticks = set(range(self.start, self.end, 8))
        ticks.add(self.end)
        if self.freeze_end is not None:
            ticks.add(self.freeze_end)
        return sorted(ticks)


def official_rounds(events):
    """Pair starts and ends without allowing an abandoned start to consume an end."""
    order = {"round_end": 0, "round_start": 1, "round_freeze_end": 2}
    sequence = []
    for name, table in events:
        for row in table.itertuples(index=False):
            if pd.notna(row.is_warmup_period) and row.is_warmup_period:
                continue
            sequence.append((int(row.tick), order[name], name, row.total_rounds_played))

    rounds = []
    start = freeze = None
    restart = False
    for tick, _, name, played in sorted(sequence, key=lambda event: event[:2]):
        if name == "round_start":
            start, freeze = tick, None
            restart = pd.notna(played) and played == 0
        elif name == "round_freeze_end":
            # Some platform recordings begin mid-freeze, before any round_start.
            if start is None and not rounds and (pd.isna(played) or played == 0):
                start = 0
            if start is not None:
                freeze = tick
        elif start is not None and tick > start:
            # A server restart can leave a complete practice round before the match.
            if restart and pd.notna(played) and played == 1 and rounds:
                rounds.clear()
            rounds.append(Round(start, freeze, tick))
            start = freeze = None
    if not rounds:
        raise ValueError("未找到完整的正式回合，请检查录像和回合事件")
    return rounds


def playback_clock(frame):
    """Measure tick duration, preserving pauses and gaps on the recorded timeline."""
    clock = frame.groupby("tick")["game_time"].first().dropna().sort_index()
    times = {int(tick): float(value) for tick, value in clock.items()}
    rates = [
        (b - a) / (j - i) for (i, a), (j, b) in pairwise(times.items()) if j - i == 8 and b > a
    ]
    if not rates:
        raise ValueError("有效采样不足，无法测量 tick 与回放时间的关系")
    step = median(rates)
    if 0 not in times:
        raise ValueError("缺少 tick 0 的时钟，无法确认录像起点")
    origin = times[0]
    millis = {tick: round((value - origin) * 1000) for tick, value in times.items()}
    if any(b <= a for a, b in pairwise(millis.values())):
        raise ValueError("录像时钟重复或倒退，请检查 game_time 和暂停区间")
    return millis, round(8000 * step), origin, step
