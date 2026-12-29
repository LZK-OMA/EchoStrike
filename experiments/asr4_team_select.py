"""Whole-caption alternatives for the team supplement. No reference or clip keys."""
import re
from collections import Counter
from functools import lru_cache

from experiments.asr4_challenger import echo
from experiments.asr4_select import choose
from experiments.asr4_team import _UTILITY, mentions, parse_team, unsafe
from experiments.compare_models import normalize
from src.correction.phonetics import distance, syllables


@lru_cache(maxsize=2048)
def _phones(text):
    return syllables(normalize(text))


def _pairs(calls):
    return {(c["location"], c["count"]) for c in calls}


def choose_team(alternatives, duration_ms, engine, *, max_distance=0.50):
    """Guard the primary first, then require support for a complete alternative.

    None is a deliberately permissive ablation accepting any safe new report.
    All paths use the original prompt-echo filter and correction.
    """
    index, text, _ = choose(alternatives[:3], duration_ms, engine)
    # The older veto does not catch all first-person, negative or uncertain
    # language. Inspect the first eligible caption before trusting a fallback.
    if index > 0:
        first = next(i for i, raw in enumerate(alternatives[:3]) if not echo(raw, duration_ms))
        primary = engine.correct(alternatives[first])[0]
        if (unsafe(primary, commands=any(mentions(primary))) or _UTILITY.search(normalize(primary))):
            return first, primary, parse_team(primary)
    current = parse_team(text)
    default = index, text, current
    if index < 0 or unsafe(text):
        return default
    existing = _pairs(current)
    options = []
    for i, raw in enumerate(alternatives):
        if i == index or echo(raw, duration_ms):
            continue
        corrected = engine.correct(raw)[0]
        calls = parse_team(corrected)
        if unsafe(corrected) and (calls or current or any(mentions(corrected))):
            continue
        if not existing.issubset(_pairs(calls)):
            continue
        options.append((i, corrected, calls, Counter(mentions(corrected))))

    def rank(option):
        i, other, calls, names = option
        if calls and (_UTILITY.search(normalize(text)) or _UTILITY.search(normalize(other))):
            return None
        if max_distance is None:
            return (len(calls), -i) if len(calls) > len(current) else None
        if normalize(other) == normalize(text):
            return None
        cost = distance(_phones(text), _phones(other))
        if cost > max_distance:
            return None
        others = [x for x in options if x[0] != i]
        # Keep a close, independently agreed A/B spelling in non-reports too.
        # The two alternatives must agree on the entire normalized utterance.
        if not names:
            if (not calls and cost <= 0.08 and re.search("[ab]", normalize(other))
                    and any(normalize(other) == normalize(x[1]) for x in others)):
                return 0, 0, -cost, -i
            return None
        # Do not turn an unqualified mention (e.g. a tactic) into a call by
        # dropping the surrounding speech. Preserve explicit counts throughout.
        added = {loc for loc, _ in _pairs(calls) - existing}
        if added.intersection(mentions(text)):
            return None
        # A letter alone cannot recover a lost floor. B一个 is particularly
        # ambiguous between a site count and a clipped floor plus a count.
        if "site_b" in added and not any(s in normalize(other) for s in ("b包", "b点", "b区")):
            return None
        agreed = any(names.keys() == x[3].keys() for x in others)
        repeated = all(names[loc] >= 2 for loc in added) if added else max(names.values()) >= 2
        # An identical pronunciation can disambiguate a mixed, explicit report.
        if not (agreed or repeated or (cost == 0 and existing and added)):
            return None
        if not added and (current or set(mentions(text))):
            return None
        return len(added), names.total(), -cost, -i

    ranked = [(key, option[:3]) for option in options if (key := rank(option)) is not None]
    return max(ranked)[1] if ranked else default
