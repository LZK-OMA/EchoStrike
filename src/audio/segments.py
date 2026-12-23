"""Round-limited RMS segmentation. All public timestamps use replay time."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_round(path, start, end, offset):
    """Map replay time back to source samples once, keeping all round silence."""
    with sf.SoundFile(path) as track:
        rate = track.samplerate
        first = max(0, round((start - offset) * rate / 1000))
        stop = min(len(track), round((end - offset) * rate / 1000))
        origin = max(start, offset)
        if first >= stop:
            return np.empty(0, dtype="float32"), rate, origin
        track.seek(first)
        samples = track.read(stop - first, dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate, origin


def segments(samples, rate):
    """Yield (start_ms, onset_ms, end_ms, mono_16k) relative to this round track."""
    duration = round(len(samples) * 1000 / rate)
    if not duration:
        return
    # Compute boundaries from elapsed time to avoid drift at fractional frame sizes.
    edges = np.rint(np.arange(0, duration, 20) * rate / 1000).astype(int)
    power = np.add.reduceat(samples ** 2, edges) / np.diff(np.append(edges, len(samples)))
    active = np.flatnonzero(power > 0.003 ** 2)
    divisor = gcd(rate, 16000)
    for group in np.split(active, np.flatnonzero(np.diff(active) > 25) + 1):
        if len(group) < 7:
            continue
        onset = int(group[0]) * 20
        start = max(0, onset - 200)
        end = min(duration, int(group[-1] + 1) * 20 + 220)
        raw = samples[round(start * rate / 1000):round(end * rate / 1000)]
        clip = resample_poly(raw, 16000 // divisor, rate // divisor)
        clip *= 0.85 / max(0.01, np.max(np.abs(clip)))
        yield start, onset, end, clip
