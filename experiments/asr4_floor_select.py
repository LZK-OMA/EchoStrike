"""Evidence gates for a third pass on unresolved floor calls.

All inputs are text or per-utterance acoustic scores. A decision returns one
intact alternative or the original. No speaker, clip key or labels are used.
"""
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from experiments.asr4_challenger import echo
from experiments.asr4_floor_probe import WORDS, repetitions
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import unsafe, visible_locations
from experiments.compare_models import normalize


FLOORS = {"b1", "b2"}
_MOTION = re.compile(r"别((?:上来|过去|过来|上去)[一二两三四五1-5]个)")
_MIXED = re.compile(r"(b[一二12]?b[一二12]?)\1")
_QUANTIFIED = re.compile(r"([比逼毕必哔][一二两三四五1-5]个)\1")
_MONO = re.compile(r"(别|比|哔|逼)\1{1,2}")
_QUESTION = re.compile("[?？]")


@dataclass(frozen=True)
class Alternative:
    source: str
    text: str


def _clean(text, ms):
    return bool(text.strip() and "�" not in text and not _QUESTION.search(text) and not echo(text, ms))


def _places(text):
    return {c["location"] for c in parse_short(text)}


def _mixed(primary, alternatives, ms):
    """A clipped pair may gain a missing digit only from a complete repeated pair."""
    if unsafe(primary) or not _MIXED.fullmatch(normalize(primary)) or len(_places(primary) & FLOORS) != 1:
        return
    for alt in alternatives:
        token = normalize(alt.text)
        if (_clean(alt.text, ms) and re.fullmatch(r"(b[一二12]b[一二12])\1", token)
                and _places(alt.text) == FLOORS and not unsafe(alt.text)):
            return alt


def _motion(primary, views, ms):
    """Require corroboration of a full movement report, including the local count."""
    motion = _MOTION.fullmatch(normalize(primary))
    if not motion or _QUESTION.search(primary):
        return
    choices = [v for v in views if _clean(v.text, ms) and not unsafe(v.text)]
    support = Counter(normalize(v.text) for v in choices)
    for v in choices:
        token = normalize(v.text)
        if not (support[token] >= 2 and re.fullmatch("b[12]" + motion[1], token)):
            continue
        calls = parse_short(v.text)
        if len(calls) == 1 and calls[0]["location"] in FLOORS and calls[0]["count"] is not None:
            return v


def _classifier(primary, views, free, ms):
    """A repeated digit-plus-classifier view is never sufficient by itself."""
    if unsafe(primary) or not _QUANTIFIED.fullmatch(normalize(primary)):
        return
    for candidate in free:
        text = candidate.text
        match = re.fullmatch(r"(b[12])\1", normalize(text))
        if (not match or not _clean(text, ms) or unsafe(text)
                or parse_short(text) != [{"location": match[1], "count": None}]):
            continue
        if any(_clean(other.text, ms) and normalize(other.text) == (match[1] + "个") * 2 for other in views):
            return candidate


def contrast(scores, prior, n, *, margin=2.0, all_words=False):
    """Compare whole-phrase scores with the same phrase on a silent carrier."""
    values, silence = np.asarray(scores, float), np.asarray(prior, float)
    if (n not in (2, 3) or values.shape != (2, len(WORDS)) or values.shape != silence.shape
            or not np.isfinite(values).all() or not np.isfinite(silence).all() or margin < 0):
        raise ValueError("Invalid acoustic comparison")
    lift = values - silence
    best = int(lift[0, :2].argmax())
    # Require the same floor across both prompt orders and a positive acoustic lift.
    if (np.min(lift[:, best]) <= 0 or np.min(lift[:, best] - lift[:, 1 - best]) < margin
            or np.min(values[:, best] - values[:, 1 - best]) <= 0):
        return None
    if all_words and not np.all(lift[:, best] > lift[:, 2:].max(axis=1)):
        return None
    return Alternative("whisper-contrast", WORDS[best] * n)


def choose(primary, duration_ms, views, ctc, free, forced=None, *, mixed=True, motion=True,
           classifier=True, acoustic=True):
    """Return a reason and one complete alternative. None means unchanged."""
    if duration_ms <= 0:
        raise ValueError("Expected a positive original duration")
    if not primary or _QUESTION.search(primary) or len(set(v.source for v in views)) != len(views):
        return None
    if mixed and (pair := _mixed(primary, ctc, duration_ms)):
        return "mixed", pair
    if parse_short(primary) or visible_locations(primary):
        return None
    if motion and (spoken := _motion(primary, views, duration_ms)):
        return "motion", spoken
    if classifier and (quantified := _classifier(primary, views, free, duration_ms)):
        return "classifier", quantified
    # Contrast compares two floors only. It cannot decide whether the audio
    # contains a place. Require a matching B cue in both ordinary
    # decodes, without questions or directives.
    if acoustic and forced and _MONO.fullmatch(normalize(primary)):
        support = {a.source for a in free if _clean(a.text, duration_ms)
                   and "b" in normalize(a.text) and not unsafe(a.text)}
        if len(support) < 2 or len({normalize(a.text) for a in free}) != 1:
            return None
        n = repetitions(primary)
        if (n and duration_ms <= 1800 and forced.text in ("B一" * n, "B二" * n)
                and _clean(forced.text, duration_ms)):
            return "acoustic", forced
    return None
