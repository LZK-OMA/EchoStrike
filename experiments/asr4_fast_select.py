"""Development-only rescue of complete repeated floor warnings."""
import re

from experiments.asr4_fast_stress import trigger, vote
from experiments.asr4_fast_padding import resolve
from experiments.asr4_cascade_probe import MODES, compare
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import unsafe
from experiments.compare_models import normalize

_MOTION = re.compile(r"(b(压了|上了|来了|进了|出了))\1")
_FLOOR = {"B一": "b1", "B二": "b2"}


def support(record, floor):
    return all(compare(record["scores"][m], record["prior"][m])["two"] == floor for m in MODES)


def recover(text, ms, calls, models, speed=None, allow_mono=False):
    """No clip identity, references or speaker metadata. Return one intact hypothesis."""
    if not 0 < ms <= 1800 or re.search("[?？]", text):
        return
    token = normalize(text)
    motion = _MOTION.fullmatch(token)
    if motion and not calls and not unsafe(text):
        medium = models["medium"]
        for floor in ("b1", "b2"):
            if (len(medium["free"]) == 2 and all(not unsafe(t) and normalize(t) == (floor + motion[2]) * 2
                                                for t in medium["free"])
                    and all(support(models[k], floor) for k in ("medium", "small"))):
                return "motion", medium["free"][0], [{"location": floor, "count": None}]
    n = trigger(text, ms)
    if not n or not speed:
        return
    choices = vote(speed["views"], speed["prior"], n)
    second = vote(speed["retry"], speed["prior"], n) if speed.get("retry") else None
    chosen = resolve(choices, second)
    if not chosen:
        return
    floor = _FLOOR[chosen[:2]]
    result = parse_short(chosen)
    if result != [{"location": floor, "count": None}]:
        return
    if token == "b" * n and calls == [{"location": "site_b", "count": None}]:
        # The explicit digit must occur in both Base decodes. Score the
        # complete repeated hypothesis separately on Small and Medium.
        base = models["base"]
        if (len(base["free"]) == 2 and all(not unsafe(t) and normalize(t) == floor + "b" * (n-1)
                                           for t in base["free"])
                and compare(base["scores"]["hanzi"], base["prior"]["hanzi"])["two"] == floor
                and all(support(models[k], floor) for k in ("medium", "small"))):
            return "site-repeat", chosen, result
    if allow_mono and not calls and re.fullmatch(r"(别|比|哔|逼)\1{1,2}", token) and ms < 1000:
        return "mono", chosen, result
