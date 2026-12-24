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


def segments(samples, rate, *, source_start_ms=0):
    """Yield clip bounds and first active frame in source time, plus mono 16 kHz audio.

    If a round starts mid-frame, that frame's timestamp can precede the clip.
    Only samples inside the round contribute to its power or the exported audio.
    """
    duration = round(len(samples) * 1000 / rate)
    if not duration:
        return
    # Anchor frames to the full track. Use int64 before multiplying even on Windows.
    source_end_ms = source_start_ms + duration
    first_frame = source_start_ms // 20 * 20
    frames = np.arange(first_frame, source_end_ms, 20, dtype=np.int64)
    first_sample = round(source_start_ms * rate / 1000)
    edges = np.rint(frames * rate / 1000).astype(np.int64) - first_sample
    edges[0] = 0
    power = np.add.reduceat(samples ** 2, edges) / np.diff(np.append(edges, len(samples)))
    active = np.flatnonzero(power > 0.003 ** 2)
    divisor = gcd(rate, 16000)
    for group in np.split(active, np.flatnonzero(np.diff(active) > 25) + 1):
        if len(group) < 7:
            continue
        onset = int(frames[group[0]])
        start = max(source_start_ms, onset - 200)
        end = min(source_end_ms, int(frames[group[-1]]) + 20 + 220)
        # Round absolute sample positions before subtracting the crop origin (e.g. 44.1 kHz).
        left = round(start * rate / 1000) - first_sample
        right = round(end * rate / 1000) - first_sample
        raw = samples[left:right]
        clip = resample_poly(raw, 16000 // divisor, rate // divisor)
        clip *= 0.85 / max(0.01, np.max(np.abs(clip)))
        yield start, onset, end, clip
