"""Build the local replay bundle for one team and one round."""
import json
from dataclasses import asdict

import soundfile as sf

from src.audio.extract import select_round
from src.audio.segments import read_round, segments
from src.nlu import CallParser
from .merge import MergePolicy, decode_window, plan_windows, window_audio


def _transcribe(rows, reports, output, recognize, policy):
    tracks = {item["speaker"]: item for item in reports}
    windows = plan_windows(rows, policy) if policy else ([row] for row in rows)
    records = []
    for window in windows:
        clips = [sf.read(output / row["audio"], dtype="float32")[0] for row in window]
        texts = None
        if len(window) > 1:
            info = tracks[window[0]["speaker"]]
            audio = window_audio(window, clips, output / info["track"], info["start_ms"])
            texts, record = decode_window(window, audio, recognize)
            records.append(record)
        if texts is None:
            # Never fabricate per-clip timestamps from an unaligned transcript.
            texts = [recognize(clip) for clip in clips]
        for row, text in zip(window, texts, strict=True):
            row["raw_text"] = text
    return records


def cut_round(match, team, number, tracks, output, source="demo", *, save_tracks=True):
    """Cut the same stable clips for replay and blind evaluation, without decoding."""
    members, start, end, offset = select_round(match, team, number)
    speakers = [None] if source == "external" else members
    rows, reports = [], []
    for speaker in speakers:
        path = tracks.get(speaker)
        report = {"speaker": speaker, "status": "missing", "clips": 0}
        reports.append(report)
        if path is None or not path.is_file():
            continue
        samples, rate, origin = read_round(path, start, end, offset)
        if not len(samples):
            report["status"] = "no_coverage"
            continue
        if save_tracks:
            track = f"tracks/{speaker or 'team'}.wav"
            sf.write(output / track, samples, rate, subtype="PCM_16")
            report["track"] = track
        report.update(start_ms=origin, status="no_activity")
        source_start = origin - offset
        for a, onset, b, clip in segments(samples, rate, source_start_ms=source_start):
            # Keep the source frame for identity, even if the round clips its beginning.
            uid = f"r{number:02d}-{speaker or 'team'}-{onset:09d}"
            audio = f"audio/{uid}.wav"
            sf.write(output / audio, clip, 16000, subtype="PCM_16")
            rows.append({
                "match": match["match"], "round": number, "id": uid,
                "speaker": speaker, "source": source, "audio": audio,
                "start_ms": a + offset, "onset_ms": max(a, onset) + offset, "end_ms": b + offset,
            })
            report["clips"] += 1
            report["status"] = "ok"

    rows.sort(key=lambda row: (row["onset_ms"], row["id"]))
    return rows, reports


def export_round(match, team, number, tracks, output, recognize, source="demo", *,
                 with_calls=False, with_correction=False, merge_short=False):
    select_round(match, team, number)
    if (with_calls or with_correction) and match.get("map") != "de_dust2":
        raise ValueError("报点解析仅支持 de_dust2")
    corrector = None
    if with_correction:
        from src.correction import Corrector
        corrector = Corrector()
    parser = CallParser() if with_calls else None
    output.mkdir(parents=True, exist_ok=False)
    (output / "audio").mkdir()
    (output / "tracks").mkdir()
    rows, reports = cut_round(match, team, number, tracks, output, source)
    policy = MergePolicy() if merge_short else None
    records = _transcribe(rows, reports, output, recognize, policy)
    corrections = []
    for row in rows:
        text = row["raw_text"]
        if corrector:
            text, decisions = corrector.correct(text)
            corrections.append({"match": row["match"], "id": row["id"], "decisions": decisions})
        row.update(text=text, calls=parser.parse(text) if parser else [])

    report = {
        "match": match["match"], "team": team, "round": number,
        "source": source, "sync": match["sync"], "tracks": reports,
        "clips": len(rows), "empty_predictions": sum(not r["text"] for r in rows),
    }
    if policy:
        report["merge"] = {**asdict(policy), "merged_windows": len(records),
                           "merged_clips": sum(len(r["ids"]) for r in records),
                           "fallback_clips": sum(len(r["ids"]) for r in records
                                                 if r["status"] == "review")}
        with (output / "merge_windows.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if corrector:
        report["correction"] = {**corrector.config,
                                "changed_clips": sum(r["raw_text"] != r["text"] for r in rows)}
        with (output / "corrections.jsonl").open("w", encoding="utf-8") as handle:
            for record in corrections:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if parser:
        report["nlu"] = {"map": parser.map, "dictionary_version": parser.version,
                         "calls": sum(len(row["calls"]) for row in rows)}
    with (output / "utterances.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report
