"""Signal processing and full-hypothesis scoring for the live player only."""
from collections import defaultdict

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from experiments import asr4_cascade_probe as phrases
from experiments import asr4_fast_decode as fast

_CONTEXTS = ("沙二队内语音，A大，A门，A小，小道，中门，中路，暗道，B门，中远，L位，警家，斜坡，大坑。",
             "CS2 沙二队友沟通，口音、快速报点和日常对话。")
_TERMS = "沙二队内交流。A大，A小，小道，暗道，L位，A门，中门，B门，中路，中远，X箱，烟后，门口，脚步，走路，近点，出人，掉包。"
_SHORT = "CS2 沙二，A大、A小、小道、A门、B门、中门、中路、B一、B二、B通、暗道、L位、中远、警家、匪家。"


def condition(wave):
    """Keep an 80 ms margin around the signal. Never edit the saved audio."""
    active = np.flatnonzero(abs(wave) > .0005)
    if not len(active):
        return wave
    x = wave[max(0, active[0]-1280):active[-1]+1281]
    y = sosfilt(butter(2, 100, fs=16000, btype="highpass", output="sos"), x)
    gain = .35 / max(.01, np.percentile(abs(y), 98))
    return np.tanh(y*gain).astype("float32")


def _views(waves, i, job):
    wave = waves[i]
    yield "original", wave, _TERMS
    clean = condition(wave)
    if job.kind == "homophone":
        from .models import RAPID_TERMS, _rapid_view
        yield "rapid", _rapid_view(wave, 0), RAPID_TERMS
    if job.kind in ("close", "cut", "name", "door"):
        yield "clean", clean, _SHORT
    if job.kind in ("steps", "bomb"):
        yield "slow", resample_poly(clean, 100, 73), _TERMS
    if job.previous is not None or job.kind == "door":
        # A doubled control is never a second speaker or an independent vote.
        start = condition(waves[job.previous]) if job.previous is not None else clean
        joined = np.concatenate((start, np.zeros(2400, dtype="float32"), clean))
        yield "joined", joined, _TERMS
        yield "joined-slow", resample_poly(joined, 100, 88), _SHORT


def _observe(voice, wave):
    # A 30 ms offset is half a SenseVoice hop. Keep the unmodified view.
    views = [wave, resample_poly(wave, 100, 90), resample_poly(wave, 100, 110)]
    for src, speed in ((wave, 92), (wave, 108), (condition(wave), 90)):
        views.append(np.pad(resample_poly(src, 100, speed), (480, 0)))
    return [voice.observe(x) for x in views]


def _checkpoint(net, waves, jobs, groups):
    quiet = np.zeros(16000, dtype="float32")
    priors = {p: {} for p in _CONTEXTS}

    def likelihood(samples, context, options):
        values = []
        for i in range(0, len(options), 12):
            values.extend(phrases._score(net, samples, context, options[i:i+12]))
        return values

    records = []
    for i, job in jobs:
        scores = []
        words = job.options
        for context, prior in priors.items():
            missing = [w for w in words if w not in prior]
            if missing:
                prior.update(zip(missing, likelihood(quiet, context, missing), strict=True))
            scores.append([likelihood(waves[i], context, words), [prior[w] for w in words]])
        records.append(dict(scores=scores, free={}))
    for (tag, prompt), parts in groups.items():
        for start in range(0, len(parts), 10):
            batch = parts[start:start+10]
            audio = [(x, 16000) for _, x in batch]
            answers = net.transcribe(audio=audio, context=prompt, language="Chinese", return_time_stamps=False)
            for (index, x), reply in zip(batch, answers, strict=True):
                text = reply.text.strip()
                if text and len(text) <= 36 and not fast.live.cn.echo(text, round(len(x)/16)):
                    records[index]["free"][tag] = text
    return records


def score(waves, jobs, voice):
    import torch
    from .models import release

    groups = defaultdict(list)
    results = []
    for index, (i, job) in enumerate(jobs):
        results.append(dict(ctc=_observe(voice, waves[i])))
        for tag, view, prompt in _views(waves, i, job):
            groups[tag, prompt].append((index, view))
    for model in ("q06", "q17"):
        print("Acoustic contrast", model, len(jobs), flush=True)
        net, _ = phrases._setup(model)
        try:
            with torch.inference_mode():
                replies = _checkpoint(net, waves, jobs, groups)
                for result, detail in zip(results, replies, strict=True):
                    result[model] = detail
        finally:
            del net
            release()
    return results
