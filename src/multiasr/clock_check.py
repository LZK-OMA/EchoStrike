"""Check the offline DEMO clock against a second, independent Opus decode.

This measures archived voice relative to state ticks, not CS2 client latency.
Only local candidate bundles and new output paths are used.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.demo_parser.__main__ import DemoParser, demo_file, run as parse_demo
from src.replay.verification import calibrate_sync


def packet_audio(packets, clock):
    import av

    previous = None
    samples, times = [], []
    for packet in sorted(packets, key=lambda p: p["tick"]):
        ms = clock[packet["tick"]]
        if previous is None or ms - previous > 150:
            decoder = av.CodecContext.create("opus", "r")
            decoder.layout = "mono"
        previous = ms
        frames = decoder.decode(av.Packet(packet["bytes"]))
        if len(frames) != 1 or frames[0].samples != 480 or frames[0].sample_rate != 48000:
            raise ValueError("Requires one 10 ms Opus frame per voice packet")
        samples.append(frames[0].to_ndarray()[0])
        times.append(ms)
    if not times:
        raise ValueError("No archived packets for speaker")
    return resample_poly(np.concatenate(samples), 1, 3).astype(float), np.asarray(times)


def align(clip, onset, audio, times):
    """Find a strong local waveform anywhere in the speaker's entire DEMO."""
    n = 160 * 16
    if onset < 0 or len(clip) < onset+n or len(audio) < n or len(audio) != 160*len(times):
        raise ValueError("Insufficient audio or invalid packet clock")
    # Take the most energetic 160 ms within the first 600 ms of speech.
    head = clip[onset:onset+9600]
    energy = np.cumsum(np.r_[0., head*head])
    shift = int(np.argmax(energy[n:]-energy[:-n]))
    template = head[shift:shift+n]
    if not np.isfinite(template).all() or np.mean(template**2) < 1e-7:
        raise ValueError("Silent or invalid candidate")
    power = np.cumsum(np.r_[0., audio*audio])
    denom = np.maximum(1e-12, (power[n:]-power[:-n])*np.sum(template**2))
    score = correlate(audio, template, mode="valid", method="fft") / np.sqrt(denom)
    best = int(np.argmax(score))
    peak = float(score[best])
    score[max(0, best-n):best+n] = -1
    runner = float(score.max())
    if not (0.92 <= peak <= 1.00001 and peak-runner >= 0.10):
        raise ValueError(f"Weak or ambiguous speech match ({peak:.3f}, {runner:.3f})")
    # Transfer the original onset through the matched samples. Reject gaps
    # rather than bridging a silent interval between two push-to-talk events.
    first = best - shift
    if first < 0:
        raise ValueError("Onset precedes available packets")
    a, b = first//160, (best+n-1)//160
    # The RMS onset is the left edge of a 20 ms bin. It can start just
    # before the first voice packet. Never use the preceding talk spurt.
    breaks = np.flatnonzero(np.diff(times[a:b+1]) > 55)
    if len(breaks):
        a += int(breaks[-1])+1
        if a*160 > best or a*160-first > 20*16:
            raise ValueError("Packet gap within speech")
    clock = times[a:b+1] - np.arange(b-a+1)*10
    if np.ptp(clock) > 55 or np.any(np.diff(times[a:b+1]) < 0):
        raise ValueError("Discontinuous reference clock")
    replay_ms = round(float(np.median(clock)) + (first-a*160)/16)
    return replay_ms, dict(correlation=round(peak, 5), next_peak=round(runner, 5),
                           spread_ms=int(np.ptp(clock)), lead_ms=max(0, (a*160-first)/16))


def measure(source, folder):
    draft = read_json(folder / "sync.draft.json")
    candidates = read_json(folder / "candidates.json")
    if len(candidates) != 4 or len(set(c["round"] for c in candidates)) != 4:
        raise ValueError("Choose four different rounds for the automatic check")
    with demo_file(source) as demo, tempfile.TemporaryDirectory() as tmp:
        if sha256(demo) != draft["demo_sha256"]:
            raise ValueError("Wrong DEMO")
        parsed = Path(tmp)/"parsed"
        parse_demo(demo, parsed, draft["match"])
        roster = read_json(parsed / "private/roster.json")
        rounds = {r["round"]: r for r in read_json(parsed / "match.json")["rounds"]}
        parser = DemoParser(str(demo))
        by_id = {int(roster[c["speaker"]]): c["speaker"] for c in candidates}
        packets = {speaker: [] for speaker in by_id.values()}
        ticks = {0}
        for packet in parser.parse_voice():
            if packet["steamid"] in by_id:
                ticks.add(packet["tick"])
                packets[by_id[packet["steamid"]]].append(packet)
        frame = parser.parse_ticks(["game_time"], ticks=sorted(ticks))
        game = frame.groupby("tick")["game_time"].first().dropna().to_dict()
        clock = {t: round(1000*(game[t]-game[0])) for t in ticks}
        signals = {s: packet_audio(ps, clock) for s, ps in packets.items()}
    points, evidence = [], []
    for c in candidates:
        file = (folder / c["file"]).resolve()
        if file.parent != folder.resolve() or sha256(file) != c["sha256"]:
            raise ValueError("Wrong candidate file")
        clip, rate = sf.read(file)
        if rate != 16000 or clip.ndim != 1 or not c["isolated"]:
            raise ValueError("Expected isolated mono 16 kHz speech")
        start = c["candidate_onset_in_clip_ms"]
        replay_ms, info = align(clip, 16*start, *signals[c["speaker"]])
        r = rounds[c["round"]]
        if not r["start_ms"] <= replay_ms < r["end_ms"]:
            raise ValueError("Matched another round")
        points.append(dict(audio_ms=c["track_start_ms"]+start, replay_ms=replay_ms))
        evidence.append(dict(round=c["round"], **info))
    if not points[0]["replay_ms"] < points[1]["replay_ms"] < points[2]["replay_ms"]:
        raise ValueError("Expected early, middle and late anchors in order")
    sync = calibrate_sync(points)
    if not sync["verified"]:
        raise ValueError(f"Clock fit failed: {sync['errors_ms']}")
    return dict(match=draft["match"], demo_sha256=draft["demo_sha256"],
                method="demo-opus-v1", anchors=points, evidence=evidence)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new output file")
    result = measure(args.source, args.folder)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2)
    sync = calibrate_sync(result["anchors"])
    print(result["evidence"], sync["offset_ms"], sync["errors_ms"])


if __name__ == "__main__":
    main()
