"""Plan speaker-local windows, restore real pauses and map timed words back."""
from collections import defaultdict
from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True)
class MergePolicy:
    short_ms: int = 1500
    gap_ms: int = 1500
    max_ms: int = 8000

    def __post_init__(self):
        if self.short_ms <= 0 or self.gap_ms < 0 or self.max_ms <= 0:
            raise ValueError("Invalid merge policy")


def plan_windows(rows, policy=MergePolicy()):
    """Greedy, non-overlapping groups. Keep long and anonymous clips as singles."""
    streams = defaultdict(list)
    seen = set()
    for row in rows:
        identity = row["match"], row["id"]
        if identity in seen:
            raise ValueError("Duplicate (match, id)")
        seen.add(identity)
        if not 0 <= row["start_ms"] < row["end_ms"]:
            raise ValueError("Invalid clip bounds")
        key = row["match"], row["round"], row["speaker"], row["source"]
        streams[key].append(row)
    windows = []
    for stream in streams.values():
        current = []
        for row in sorted(stream, key=lambda r: (r["start_ms"], r["id"])):
            if not row["speaker"] or row["end_ms"] - row["start_ms"] >= policy.short_ms:
                windows.append([row])
                current = []
                continue
            if current:
                gap = row["start_ms"] - current[-1]["end_ms"]
                span = row["end_ms"] - current[0]["start_ms"]
                if not 0 <= gap <= policy.gap_ms or span > policy.max_ms:
                    current = []
            if not current:
                windows.append(current)
            current.append(row)
    return sorted(windows, key=lambda w: (w[0]["start_ms"], w[0]["id"]))


def window_audio(window, clips, track_path, origin_ms):
    """Retain decoded 16 kHz PCM exactly. Only resample the intervening track."""
    if len(window) != len(clips) or len(window) < 2:
        raise ValueError("Expected one waveform per merged clip")
    streams = {(r["match"], r["round"], r["speaker"], r["source"]) for r in window}
    if len(streams) != 1 or not window[0]["speaker"]:
        raise ValueError("Cannot mix streams or merge anonymous speakers")
    parts = []
    with sf.SoundFile(track_path) as track:
        rate = track.samplerate
        factor = gcd(rate, 16000)
        for i, (row, samples) in enumerate(zip(window, clips)):
            duration = row["end_ms"] - row["start_ms"]
            if samples.ndim != 1 or abs(len(samples) - duration * 16) > 1:
                raise ValueError("Unexpected clip length or channel count")
            if i:
                left = window[i - 1]["end_ms"] - origin_ms
                right = row["start_ms"] - origin_ms
                first, stop = round(left * rate / 1000), round(right * rate / 1000)
                if left < 0 or right < left or stop > len(track):
                    raise ValueError("Missing or overlapping source interval")
                if right > left:
                    track.seek(first)
                    gap = track.read(stop - first, dtype="float32", always_2d=True).mean(axis=1)
                    gap = resample_poly(gap, 16000 // factor, rate // factor)
                    parts.append(gap[:(right - left) * 16])
            parts.append(samples[:duration * 16])
    result = np.concatenate(parts)
    if len(result) != (window[-1]["end_ms"] - window[0]["start_ms"]) * 16:
        raise ValueError("Window samples do not match the original time span")
    return result


def align_words(window, text, words):
    """Require increasing, unambiguous word times and full transcript coverage."""
    origin = window[0]["start_ms"]
    pieces = [""] * len(window)
    previous_end = origin
    for word in words:
        start = origin + word["start_ms"]
        end = origin + word["end_ms"]
        if start < previous_end or end <= start or end > window[-1]["end_ms"]:
            return None
        previous_end = end
        overlaps = [min(row["end_ms"], end) - max(row["start_ms"], start) for row in window]
        matches = [i for i, overlap in enumerate(overlaps) if overlap > 0]
        if len(matches) != 1 or overlaps[matches[0]] <= (end - start) / 2:
            return None
        pieces[matches[0]] += word["word"]
    if "".join(pieces).strip() != text.strip() or not all(p.strip() for p in pieces):
        return None
    return [p.strip() for p in pieces]


def decode_window(window, samples, recognize):
    """Keep the genuine joint prediction even when playback needs a fallback."""
    text, words = recognize.timed(samples)
    aligned = align_words(window, text, words)
    first = window[0]
    record = {k: first[k] for k in ("match", "round", "speaker", "source", "start_ms")}
    record.update(end_ms=window[-1]["end_ms"], ids=[r["id"] for r in window],
                  gaps_ms=[b["start_ms"] - a["end_ms"] for a, b in zip(window, window[1:])],
                  raw_text=text, words=words, status="aligned" if aligned else "review")
    return aligned, record
