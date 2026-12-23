"""Build the local replay bundle for one team and one round."""
import json

import soundfile as sf

from src.audio.extract import select_round
from src.audio.segments import read_round, segments


def export_round(match, team, number, tracks, output, recognize, source="demo"):
    members, start, end, offset = select_round(match, team, number)
    speakers = [None] if source == "external" else members
    output.mkdir(parents=True, exist_ok=False)
    (output / "audio").mkdir()
    (output / "tracks").mkdir()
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
        track = f"tracks/{speaker or 'team'}.wav"
        sf.write(output / track, samples, rate, subtype="PCM_16")
        report.update(track=track, start_ms=origin, status="no_activity")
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
    for row in rows:
        # Decode the same PCM waveform the listener will hear.
        samples, _ = sf.read(output / row["audio"], dtype="float32")
        text = recognize(samples)
        row.update(raw_text=text, text=text, calls=[])

    report = {
        "match": match["match"], "team": team, "round": number,
        "source": source, "sync": match["sync"], "tracks": reports,
        "clips": len(rows), "empty_predictions": sum(not r["text"] for r in rows),
    }
    with (output / "utterances.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report
