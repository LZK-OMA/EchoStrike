"""Find four independent clock samples without a second map export or split.

Never use transcript content, player positions or historic match IDs. An
ambiguous, missing or incompatible signal leaves the replay unverified.
"""
from collections import defaultdict
from functools import lru_cache
import logging

log = logging.getLogger("studio")


def _windows(rounds):
    """Reserve early/middle/late windows. The fourth round is only a check."""
    if len(rounds) < 4:
        return []
    order = sorted(rounds, key=lambda rd: rd["start_ms"])
    n = len(order)
    zones = (order[:n//3], order[n//3:2*n//3], order[2*n//3:], order)
    return [sorted(group, key=lambda rd: abs((order.index(rd) + .5)/n - target))
            for group, target in zip(zones, (.10, .48, .91, .72))]


def _clock(parser, roster, tracks):
    # Same tick convention as the original Opus clock verifier. Keep the
    # private roster and the original packet payloads in RAM only.
    by_id = {int(roster[name]): name for name, path in tracks.items() if path is not None}
    packets = defaultdict(list)
    ticks = {0}
    for packet in parser.parse_voice():
        speaker = by_id.get(packet["steamid"])
        if speaker is not None:
            ticks.add(packet["tick"])
            packets[speaker].append(packet)
    if not packets:
        raise ValueError("No reference packets")
    frame = parser.parse_ticks(["game_time"], ticks=sorted(ticks))
    game = frame.groupby("tick")["game_time"].first().dropna().to_dict()
    return packets, {t: round(1000 * (game[t] - game[0])) for t in ticks}


def measure(parser, roster, tracks, match, digest):
    from src.audio.segments import read_round, segments
    from src.multiasr.clock_check import align, packet_audio
    from src.multiasr.pipeline import validated_sync

    windows = _windows(match["rounds"])
    if not windows or not any(tracks.values()):
        return None
    packets, clock = _clock(parser, roster, tracks)
    stamps = {s: sorted(clock[p["tick"]] for p in values) for s, values in packets.items()}

    @lru_cache(maxsize=3)
    def signal(speaker):
        return packet_audio(packets[speaker], clock)

    def candidates(rd):
        from bisect import bisect_left
        a, b = rd["start_ms"], rd["end_ms"]
        count = {s: bisect_left(t, b) - bisect_left(t, a) for s, t in stamps.items()}
        for speaker in sorted(count, key=lambda s: (-count[s], s)):
            if count[speaker] < 16:
                continue
            samples, rate, origin = read_round(tracks[speaker], a, b, 0)
            clips = segments(samples, rate, source_start_ms=origin)
            for start, onset, end, clip in clips:
                if start < a or onset < start or end - onset < 400:
                    continue
                yield speaker, onset, clip, (onset-start) * 16

    def point(group):
        # Limit work on recordings with malformed or unsupported voice data.
        attempts = 0
        for rd in group:
            if rd["round"] in used:
                continue
            for speaker, onset, clip, pos in candidates(rd):
                if attempts >= 10:
                    return None
                attempts += 1
                try:
                    replay, info = align(clip.astype(float), pos, *signal(speaker))
                except ValueError:
                    continue
                if rd["start_ms"] <= replay < rd["end_ms"]:
                    return (dict(audio_ms=onset, replay_ms=replay),
                            dict(round=rd["round"], **info))
        return None

    used, anchors, evidence = set(), [], []
    try:
        for group in windows:
            sample = point(group)
            if sample is None:
                return None
            anchor, proof = sample
            anchors.append(anchor)
            evidence.append(proof)
            used.add(proof["round"])
    finally:
        signal.cache_clear()
    payload = dict(match=match["match"], demo_sha256=digest, method="demo-opus-v1",
                   anchors=anchors, evidence=evidence)
    # Fit only the first three. A failed fourth point cannot be replaced.
    validated_sync(match, digest, payload)
    return payload


def try_measure(*args):
    try:
        return measure(*args)
    except Exception as exc:
        # This is an optional verifier. No packet contents or real IDs in logs.
        log.warning("Clock verification unavailable (%s)", type(exc).__name__)
        return None
