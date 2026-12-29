"""在本机用同一段声音对比地名、近音词和普通对话。"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from .lexicon import Reading, compact, eligible, propose, unit
from .radio_scores import condition

_CONTEXT = ("CS2沙二队内交流，可能是报点、指令或聊天。A大、A门、A小、小道、斜坡、蓝车、蓝箱、"
            "大坑、中门、中远、L位、X箱、中路、暗道、沙地、匪家、警家、B门、B通、B一、B二、油桶。")
_FAMILY = ("q06-terms", "q17-team")


@dataclass(frozen=True)
class Comparison:
    readings: tuple[Reading, ...]
    costs: tuple[float, ...]
    options: tuple[str, ...]
    repeats: int


def observe(voice, wave):
    clean = resample_poly(condition(wave), 100, 90)
    # Last stream is phase-shifted by 30 ms, half a CTC frame.
    signals = (wave, resample_poly(wave, 100, 90), resample_poly(wave, 100, 110), np.pad(clean, (480, 0)))
    return [voice.observe(x) for x in signals]


def shortlist(row, evidence, observations):
    if not eligible(row):
        return
    candidates = {**evidence, **{f"ctc-{i}": v["text"] for i, v in enumerate(observations)}}
    ranks = propose(candidates)
    if not ranks:
        return
    source = [evidence.get(k, "") for k in _FAMILY]
    repeats = min(4, max(unit(t)[1] for t in [row["text"], *source]))
    if ranks[0][0] > (.44 if repeats > 1 else .32):
        return
    # Keep a mixture of places, not eleven variations of the same place.
    used = Counter()
    choices, costs = [], []
    for cost, form in ranks:
        if used[form.location] >= 3:
            continue
        choices.append(form)
        costs.append(cost)
        used[form.location] += 1
        if len(choices) == 9:
            break
    options = [w.text*repeats for w in choices]
    texts = [*source, row["text"], *(v["text"] for v in observations)]
    for text in texts:
        raw = compact(text)
        if raw and raw not in options and len(raw) <= 22:
            options.append(raw)
            if len(options) == len(choices)+3:
                break
    return Comparison(tuple(choices), tuple(costs), tuple(options), repeats)


def _hint(job, order):
    # The entire shortlist, in opposite orders on the two views. Never
    # mention the proposed count or imply that a report must be present.
    names = list(dict.fromkeys(x.name for x in job.readings))
    return "沙二游戏队友，有口音。可能听到的地名有" + "、".join(names[::order]) + "。也有指令、装备和闲聊。"


def decode(net, waves, jobs, variant):
    from experiments.asr4_fast_decode import live
    from .models import _rapid_view
    for start in range(0, len(jobs), 12):
        batch = jobs[start:start+12]
        signals = [waves[i] if not variant else _rapid_view(waves[i], 0) for i, _ in batch]
        hints = [_hint(job, -1 if variant else 1) for i, job in batch]
        answers = net.transcribe(audio=[(x, 16000) for x in signals], context=hints,
                                 language="Chinese", return_time_stamps=False)
        for raw, answer in zip(signals, answers, strict=True):
            text = answer.text.strip()
            yield text if len(text) <= 40 and not live.cn.echo(text, round(len(raw)/16)) else ""


def compare(net, waves, jobs):
    """Return paired scores with one fixed prompt and a silent control."""
    from experiments.asr4_cascade_probe import _score

    prior, silence = {}, np.zeros(16000, dtype=np.float32)
    words = list(dict.fromkeys(word for _, job in jobs for word in job.options))
    for start in range(0, len(words), 12):
        options = words[start:start+12]
        prior.update(zip(options, _score(net, silence, _CONTEXT, options), strict=True))
    for i, job in jobs:
        scores = _score(net, waves[i], _CONTEXT, job.options)
        yield dict(scores=scores, prior=[prior[w] for w in job.options])


def compare_all(waves, jobs):
    """Load each local checkpoint just once for free and forced responses."""
    import torch
    from experiments.asr4_cascade_probe import _setup
    from .models import release

    replies = [{} for _ in jobs]
    for checkpoint in ("q06", "q17"):
        net, _ = _setup(checkpoint)
        try:
            with torch.inference_mode():
                for variant in (0, 1):
                    for dest, text in zip(replies, decode(net, waves, jobs, variant), strict=True):
                        dest[f"{checkpoint}-focus{variant}"] = text
                for dest, packet in zip(replies, compare(net, waves, jobs), strict=True):
                    dest[checkpoint+"-contrast"] = packet
        finally:
            del net
            release()
    return replies
