"""Optional DEMO smoke events for review only. No enemy data or transcript edits."""
from math import dist, isfinite
import re
from .short_voice import _compact

_SIGHTING = re.compile(r"(烟里|烟后|烟边)(?:有)?([一二两三四五1-5]个(?:人|狙)?|人|狙)?")
_NUMBERS = str.maketrans("一二两三四五", "122345")


def intervals(events, rd):
    """Match start and end by entity and tick inside one round. Ignore incomplete pairs."""
    timeline = []
    for name, start in (("smokegrenade_detonate", True), ("smokegrenade_expired", False)):
        for event in events.get(name, ()):
            if rd["start_tick"] <= event["tick"] <= rd["end_tick"]:
                timeline.append((int(event["tick"]), start, event))
    active = {}
    result = []
    for tick, start, event in sorted(timeline, key=lambda e: e[:2]):
        entity = event["entityid"]
        xyz = [float(event[k]) for k in "xyz"]
        if start:
            active[entity] = tick, xyz
        elif entity in active:
            first, center = active.pop(entity)
            if first < tick and all(map(isfinite, center)) and dist(center, xyz) < 4:
                result.append(dict(start=first, end=tick, xyz=center))
    return result


def extract(demo, rd):
    from demoparser2 import DemoParser
    names = ["smokegrenade_detonate", "smokegrenade_expired"]
    events = {}
    for key, table in DemoParser(str(demo)).parse_events(names):
        if not table.empty:
            events[key] = table[["tick","entityid","x","y","z"]].to_dict("records")
    return intervals(events, rd)


def sighting(text):
    word = _compact(text)
    for n in (1, 2, 3):
        part = word[:len(word)//n]
        hit = _SIGHTING.fullmatch(part)
        if hit and part*n == word and (hit[2] or n > 1):
            number = hit[2] or ""
            count = int(number[0].translate(_NUMBERS)) if number.endswith(("个","个人")) else None
            return dict(description=hit[1], count=count)


def nearest(frame, speaker):
    """Rank smoke centers only, with a conservative lateral and height gate."""
    p = frame["players"].get(speaker)
    if not p or not p["alive"] or not p.get("xyz"):
        return None
    xyz = p["xyz"]
    candidates = sorted((dist(xyz, s["xyz"]), i) for i,s in enumerate(frame.get("smokes", ()))
                        if abs(xyz[2]-s["xyz"][2]) <= 96)
    if not candidates or candidates[0][0] > 700:
        return None
    if len(candidates)>1 and candidates[1][0]-candidates[0][0] < 160:
        return None
    return frame["smokes"][candidates[0][1]]
