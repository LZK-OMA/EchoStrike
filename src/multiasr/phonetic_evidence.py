"""给完整短句候选建立可解释的证据，不读取比赛或标注。"""
from dataclasses import dataclass
from functools import lru_cache
from math import exp, log
import re

import numpy as np

from .lexicon import _READINGS, cost, sounds, unit
from .voice_frames import align


@lru_cache(maxsize=8192)
def _loss(heard, word):
    sequence = sounds(heard)
    if not word or abs(len(sequence)-len(word)) > 1:
        return 1.
    prev = list(range(len(word)+1))
    for i, syl in enumerate(sequence):
        nxt = [i+1]
        for j, ch in enumerate(word):
            nxt.append(min(prev[j]+cost(syl, ch), prev[j+1]+.70, nxt[j]+.70))
        prev = nxt
    return prev[-1]/max(len(word), len(sequence))


def _parts(text):
    token = unit(text)[0].strip("啊呃嗯呀哦")
    token = re.sub("^(?:我操|我靠|哎呀)", "", token)
    yield token
    if token:
        for part in re.split("[,，。!！?？、]", text):
            if part and (w := unit(part)[0].strip("啊呃嗯呀哦")):
                yield w


def _mass(frames, word):
    peaks = align(frames, word.replace("X", "插"))
    if not peaks:
        return 0., 0.
    return min(peaks), exp(sum(log(max(p, 1e-9)) for p in peaks)/len(peaks))


_SYLLABLE = re.compile(r"(zh|ch|sh|[bpmfdtnlgkhjqxrzcswy])?([a-z]+)")
_INITIALS = (("b", "p"), ("d", "t"), ("g", "k"), ("j", "q", "x"),
             ("l", "n"), ("f", "h"), ("z", "c", "s"), ("zh", "ch", "sh"))


@lru_cache(maxsize=8192)
def _near(phone, ch):
    """Partial credit for similar sounds, never for an arbitrary substitution."""
    value = 0.
    heard = _SYLLABLE.fullmatch(phone)
    if not heard:
        return 0.
    if ch == "L" and phone == "er":
        return .8
    a, b = heard.groups("")
    for other in _READINGS.get(ch, sounds(ch)):
        if phone == other:
            return 1.
        expected = _SYLLABLE.fullmatch(other)
        if expected is None:
            continue
        c, d = expected.groups("")
        if a == c:
            if b.rstrip("g") == d.rstrip("g"):
                value = max(value, .55)
            elif (b, d) in (("ao", "a"), ("ai", "a"), ("ei", "en"), ("en", "ei"),
                            ("ia", "iao"), ("iao", "ia"), ("ian", "uan"), ("uan", "ian"),
                            ("ang", "uan"), ("uan", "ang")):
                value = max(value, .32)
        elif b == d:
            related = any(a in group and c in group for group in _INITIALS)
            if a and c and (related or a.rstrip("h") == c.rstrip("h")):
                value = max(value, .40)
            elif ch == "A" and not c:
                value = max(value, .16)
    return value


def proximity(views, word):
    """Match each syllable in order, at most one per nonblank frame."""
    result = 0.
    for view in views:
        scores = [1.] + [0.]*len(word)
        for frame in view["frames"]:
            if not frame:
                continue
            for end in range(len(word), 0, -1):
                if not scores[end-1]:
                    continue
                mass = sum(prob*_near(phone, word[end-1]) for phone, prob in frame.items() if prob > .01)
                scores[end] = max(scores[end], min(scores[end-1], mass))
        result = max(result, scores[-1])
    return result


@dataclass(frozen=True)
class Support:
    index: int
    error: float
    minimum: float
    strength: float
    whole: float
    literal: int
    similar: int
    guided: int
    variants: int
    ctc: int
    signal: float
    gap: float
    agreement: int


def acoustic_scores(job, streams):
    """Score every reading against quoted speech and other places.

    A bounded silence correction discounts some of the language prior without
    rewarding words that have negligible probability on *both* inputs.
    """
    values = []
    for model in ("q06", "q17"):
        packet = streams[model+"-contrast"]
        scores, priors = [np.asarray(packet[k], dtype=float) for k in ("scores", "prior")]
        if any(x.shape != (len(job.options),) or not np.isfinite(x).all() for x in (scores, priors)):
            raise ValueError("Invalid comparison scores")
        values.append(scores - .25 * np.clip(priors, -40, 0))
    return np.stack(values)


def supports(job, evidence, observations, streams):
    votes = acoustic_scores(job, streams)
    mean = votes.mean(axis=0)
    names = [r.location for r in job.readings]
    free = {k: set(_parts(v)) for k, v in evidence.items()}
    guided = {k: set(_parts(v)) for k, v in streams.items() if "-focus" in k}
    ctc = [set(_parts(v["text"])) for v in observations]
    for i, r in enumerate(job.readings):
        word = r.text
        families, close = set(), set()
        for key, texts in free.items():
            family = key.split("-")[0]
            if word in texts:
                families.add(family)
            if any(_loss(p, word) <= .12 for p in texts):
                close.add(family)
        echoes = [k for k, texts in guided.items() if word in texts]
        conf = [j for j, name in enumerate(names) if name != r.location]
        # An explicit placement is always required, even if all available
        # competing hypotheses are alternative spellings of the same call.
        margin = mean[i] - max((mean[j] for j in conf), default=mean[i])
        rivals = [j for j in range(len(job.options)) if j not in range(len(names)) or names[j] != r.location]
        gap = mean[i] - max((mean[j] for j in rivals), default=mean[i])
        agreed = sum(not conf or row[i] >= max(row[j] for j in conf) for row in votes)
        key = r.name if len(r.name) >= 2 else word
        peaks = [_mass(v["frames"], key) for v in observations]
        value = max(_mass(v["frames"], word)[1] for v in observations)
        yield Support(i, job.costs[i], max(q[0] for q in peaks), max(q[1] for q in peaks), value,
                      len(families), len(close), len({k.split("-")[0] for k in echoes}),
                      len(echoes), sum(word in values for values in ctc),
                      float(gap), float(margin), int(agreed))
