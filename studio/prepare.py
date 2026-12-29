"""Process a recording once. Map and audio are published independently of inference."""
from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

from .storage import (EXTRACTOR, LOCAL, audio_path, clip_path, lines, read, result_path, save)


def smoke_events(parser):
    names = ["smokegrenade_detonate", "smokegrenade_expired"]
    return {key: table[["tick", "entityid", "x", "y", "z"]].to_dict("records")
            for key, table in parser.parse_events(names) if not table.empty}


def saved_rounds(match_id):
    """Only for initializing the three built-in replays. No upload is labeled this way."""
    saved = defaultdict(list)
    views = [match_id] + (["m01-extra"] if match_id == "m01" else [])
    for name in views:
        folder = LOCAL / "replay" / name
        if read(folder / "match.json")["match"] != match_id:
            raise ValueError("存档场次与编号不符")
        for row in lines(folder / "utterances.jsonl"):
            if row["match"] != match_id:
                raise ValueError("字幕场次与编号不符")
            saved[row["round"]].append(row)
    return saved


def same_clips(first, second):
    keys = ("match", "round", "speaker", "id", "audio", "sha256", "start_ms",
            "onset_ms", "end_ms", "duration_ms")
    def signature(rows):
        return sorted(tuple(x.get(k) for k in keys) for x in rows)
    return signature(first) == signature(second)


def restore_archived(folder, number, fresh, saved):
    """Keep the archived WAV and its own transcript together, including old clock edges.

    Only called for bundled recordings whose DEMO hash is already verified.
    A new upload never borrows predictions. Fresh audio remains separate on a
    real re-analysis, even when its recording matches a bundled match.
    """
    from experiments.prepare_asr4 import sha256
    old = {r["id"]: r for r in saved}
    if len(old) != len(fresh) or set(old) != {r["id"] for r in fresh}:
        return None
    fields = ("match", "round", "speaker", "audio")
    paired = [(r, old[r["id"]]) for r in fresh]
    if any(any(a[k] != b[k] for k in fields) or
           any(abs(a[k]-b[k]) > 10 for k in ("start_ms","end_ms")) for a,b in paired):
        return None
    restored = []
    for c, row in paired:
        original = {k: row[k] for k in c}
        if c["sha256"] != row["sha256"]:
            src = audio_path(LOCAL / "replay" / row["match"], row)
            if not src.exists() and row["match"] == "m01":
                src = audio_path(LOCAL / "replay" / "m01-extra", row)
            if sha256(src) != row["sha256"]:
                raise ValueError("存档录音与字幕校验不符")
            target = audio_path(folder, c)
            copy = target.with_suffix(".pending")
            shutil.copyfile(src, copy)
            os.replace(copy, target)
        restored.append(original)
    return restored


def prepare(source, folder, match_id, *, anchors=None, builtin=False, expected_sha=None,
            notify=lambda *args: None, preferred=lambda: None, cancelled=lambda: False):
    """A single parser run, one smoke-event pass and one split-full for both teams.

    State rows from the parser are anonymous. Only the temporary parsed directory
    receives the private roster and the long tracks. Each clip directory is local.
    """
    from src.multiasr import pipeline as p
    from src.multiasr.smoke import intervals
    from src.demo_parser.__main__ import DemoParser, demo_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audio").mkdir(exist_ok=True)
    clocks = {}
    start = prev = perf_counter()

    def mark(label):
        nonlocal prev
        end = perf_counter()
        clocks[label] = round(end - prev, 4)
        prev = end

    with tempfile.TemporaryDirectory(dir=folder, prefix=".parse-") as temp, demo_file(source) as demo:
        work = Path(temp)
        parsed = work / "parsed"
        mark("unpack")
        digest = p.sha256(demo)
        if expected_sha and expected_sha != digest:
            raise ValueError("原始录像与登记的文件摘要不符")
        p.parse_demo(demo, parsed, match_id)
        match = read(parsed / "match.json")
        rounds = {rd["round"]: rd for rd in match["rounds"]}
        if not rounds or len(rounds) != len(match["rounds"]):
            raise ValueError("找不到有效的正式回合")
        if anchors:
            match["sync"] = p.validated_sync(match, digest, read(anchors))
        mark("parse_clock")
        parser = DemoParser(str(demo))
        try:
            events = smoke_events(parser)
            for rd in rounds.values():
                if "start_tick" in rd and "end_tick" in rd:
                    rd["smokes"] = intervals(events, rd)
        except (KeyError, ValueError, RuntimeError, TypeError, OSError):
            clocks["smokes_unavailable"] = True
        mark("smoke")
        # The map does not wait for the codec, VAD, model imports, or GPU.
        mapfile = folder / "match.json"
        if mapfile.exists():
            old = read(mapfile)
            if any(old.get(k) != match[k] for k in ("match", "map", "teams")) or [
                    (r["round"],r["start_ms"],r["end_ms"]) for r in old["rounds"]] != [
                    (r["round"],r["start_ms"],r["end_ms"]) for r in rounds.values()]:
                raise ValueError("重新解析的录像与已保存的时间轴不符")
            if old["sync"] != match["sync"]:
                if old["sync"].get("verified") or any(clip_path(folder,n).exists() for n in rounds):
                    raise ValueError("已保存的回合不能更换时间轴")
                save(mapfile, match)
        else:
            os.replace(parsed / "states.jsonl", folder / "states.jsonl")
            save(mapfile, match)
        clocks["map_s"] = round(perf_counter() - start, 4)
        notify("map", match, clocks.copy())
        if cancelled():
            raise InterruptedError()
        cached = saved_rounds(match_id) if builtin else {}
        members = [pid for team in ("alpha", "bravo") for pid in match["teams"][team]]
        roster = read(parsed / "private/roster.json")
        reports = {}
        pending = list(rounds)
        stages = []
        with p.demo_tracks(demo, EXTRACTOR, roster, members) as tracks:
            mark("split")
            clocks["tracks"] = sum(x is not None for x in tracks.values())
            clocks["players"] = len(members)
            notify("tracks", None, clocks.copy())
            if not anchors:
                # The map is already playable. Use the same extracted player
                # tracks for the optional Opus clock check and for all clips.
                from .alignment import try_measure
                result = None
                if not any(clip_path(folder,n).exists() for n in rounds):
                    result = try_measure(parser, roster, tracks, match, digest)
                if result:
                    match["sync"] = p.validated_sync(match, digest, result)
                    save(folder / "calibration.json", result)
                    save(mapfile, match)
                    notify("clock", None, None)
                else:
                    blank = [dict(audio_ms=None, replay_ms=None) for _ in range(4)]
                    save(folder / "sync-template.json", dict(match=match_id, demo_sha256=digest, anchors=blank))
                mark("alignment")
            while pending:
                if cancelled():
                    raise InterruptedError()
                chosen = preferred()
                number = chosen if chosen in pending else pending[0]
                pending.remove(number)
                out = work / f"r{number}"
                (out / "audio").mkdir(parents=True)
                rows, status = [], []
                for team in ("alpha", "bravo"):
                    clips, info = p.cut_round(match, team, number, tracks, out, save_tracks=False)
                    rows.extend(clips)
                    status.extend(info)
                pieces = sorted((c for c, _ in p._segments(rows, out)),
                                key=lambda c: (c["start_ms"], c["id"]))
                checks = Counter(r["status"] for r in status)
                reports[number] = dict(checks)
                ready = result_path(folder, number)
                archived = restore_archived(folder, number, pieces, cached[number]) if number in cached else None
                fresh = pieces
                if archived is not None:
                    pieces = archived
                for c in pieces:
                    dest = audio_path(folder, c)
                    if dest.is_file():
                        if p.sha256(dest) != c["sha256"]:
                            raise ValueError("新切片与已保存音频不一致，请检查原录像")
                    else:
                        os.replace(audio_path(out, c), dest)
                if ready.is_file() and not same_clips(read(ready), pieces):
                    raise ValueError("已保存的字幕与当前音频不符")
                save(clip_path(folder, number), pieces)
                if not ready.exists():
                    if not pieces:
                        save(ready, [])
                    elif number in cached and same_clips(cached[number], pieces):
                        save(ready, cached[number])
                stages.append(dict(round=number, clips=len(pieces), at_s=round(perf_counter()-start, 4),
                                   archived=archived is not None,
                                   original_edges=sum(a["sha256"] != b["sha256"] for a, b in zip(fresh, pieces))))
                notify("clips", number, reports[number])
        mark("cut")
    clocks["total_s"] = round(perf_counter() - start, 4)
    record = dict(demo_sha256=digest, timings=clocks, tracks=reports, rounds=stages)
    save(folder / "prepared.json", record)
    return record


def main():
    import sys
    from data.local import start
    from .storage import LIBRARY, calibration, dump, source_file, valid_id
    start.init()
    key = sys.argv[1]
    if not valid_id(key):
        raise ValueError("无效的比赛编号")
    folder = LIBRARY / "matches" / key
    meta = read(folder / "source.json")
    source = source_file(folder, meta)
    anchor = calibration(meta["digest"])
    match_id = read(anchor)["match"] if anchor else key
    if (folder / "calibration.json").is_file():
        anchor = folder / "calibration.json"
    output = sys.stdout
    sys.stdout = sys.stderr

    def report(event, number, details):
        tracks = {k: details[k] for k in ("tracks","players")} if event == "tracks" else {}
        print(dump({"event": event, "number": number if event == "clips" else None,
                    "audio_info": tracks,
                    "tracks": details if event == "clips" else None}),
              file=output, flush=True)

    def preferred():
        return read(folder / "source.json").get("priority")

    try:
        prepare(source, folder, match_id, anchors=anchor, builtin=key in start.MATCHES,
                expected_sha=meta["digest"], notify=report, preferred=preferred)
    except ValueError as exc:
        # Only relay curated messages outside this process.
        if "de_dust2" in str(exc):
            print(dump({"event": "unsupported"}), file=output, flush=True)
        raise


if __name__ == "__main__":
    main()
