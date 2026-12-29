"""Export one development round for the local viewer using ASR-4 predictions only."""
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import soundfile as sf

from experiments.asr4_data import split_rows
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json, select_round
from src.map import Regions
from src.replay import Replay


CLIP_FIELDS = ("match", "id", "round", "source", "speaker", "audio",
               "start_ms", "onset_ms", "end_ms")
STATE_FIELDS = ("match", "round", "tick", "time_ms", "player", "side", "alive",
                "health", "x", "y", "z")


def _predictions(rows, path):
    """Join by identity. Never take paths, clocks or player metadata from the model."""
    expected = {(r["match"], r["id"]): r for r in rows}
    places = Regions.load().ids
    captions = {}
    for pred in read_lines(path):
        key = pred["match"], pred["id"]
        if key not in expected or key in captions:
            raise ValueError(f"Unexpected or duplicate prediction: {key}")
        row = expected[key]
        if (pred.get("sha256") != row["sha256"] or type(pred.get("duration_ms")) is not int
                or pred["duration_ms"] != row["end_ms"] - row["start_ms"]
                or not isinstance(pred.get("raw_text"), str) or not isinstance(pred.get("text"), str)
                or not isinstance(pred.get("calls"), list)):
            raise ValueError(f"Prediction does not match the frozen clip: {key}")
        calls = []
        for call in pred["calls"]:
            if (not isinstance(call, dict) or call.get("location") not in places
                    or "count" not in call or (call["count"] is not None
                                               and (type(call["count"]) is not int or call["count"] <= 0))):
                raise ValueError(f"Invalid predicted call: {key}")
            calls.append(dict(location=call["location"], count=call["count"]))
        captions[key] = dict(raw_text=pred["raw_text"], text=pred["text"], calls=calls)
    if captions.keys() != expected.keys():
        raise ValueError("Predictions do not cover the complete development split")
    return captions


def _one_round(dataset, replay, number):
    match = read_json(dataset / "match.json")
    if match != read_json(replay / "match.json"):
        raise ValueError("Replay and dataset match metadata differ")
    if type(match["sync"].get("verified")) is not bool:
        raise ValueError("Invalid synchronization status")
    select_round(match, "alpha", number)
    item = next(r for r in match["rounds"] if r["round"] == number)
    # Keep original round numbers, absolute timestamps and unmodified sync.
    fields = ("round", "start_ms", "end_ms", "start_tick", "freeze_end_tick", "end_tick")
    info = {k: item[k] for k in fields if k in item}
    return dict(match=match["match"], map=match["map"], teams=match["teams"], rounds=[info],
                sample_ms=match["sample_ms"], sync=match["sync"])


def _states(path, match):
    """Stream the sorted REP-1 file, retaining only anonymous viewer fields."""
    info, = match["rounds"]
    last = None
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["round"] > info["round"]:
                break
            if row["round"] != info["round"]:
                continue
            tick, ms = row["tick"], row["time_ms"]
            if (type(tick) is not int or type(ms) is not int
                    or not info["start_ms"] <= ms <= info["end_ms"]
                    or not info.get("start_tick", 0) <= tick <= info.get("end_tick", tick)
                    or (last and (tick < last[0] or (tick == last[0] and ms != last[1])))):
                raise ValueError("Invalid state clock in selected round")
            last = tick, ms
            yield {k: row[k] for k in STATE_FIELDS}


def _copy_clip(row, dataset, target, match):
    info, = match["rounds"]
    uid = row["id"]
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", uid) or Path(uid).is_reserved()
            or row["audio"] != f"audio/{uid}.wav"):
        raise ValueError("Unsafe clip ID or audio path")
    if (row["speaker"] not in match["teams"].get(row["team"], ())
            or not all(type(row[k]) is int for k in ("start_ms", "onset_ms", "end_ms"))
            or not info["start_ms"] <= row["start_ms"] <= row["onset_ms"] < row["end_ms"] <= info["end_ms"]):
        raise ValueError(f"Speaker or clip time outside source round: {uid}")
    source = dataset.resolve() / row["audio"]
    if source.resolve(strict=True) != source:
        raise ValueError(f"Audio must be a regular file under the frozen audio directory: {uid}")
    destination = target / row["audio"]
    with source.open("rb") as original, destination.open("xb") as wav:
        shutil.copyfileobj(original, wav)
    if sha256(destination) != row["sha256"]:
        raise ValueError(f"Audio digest mismatch: {uid}")
    audio = sf.info(destination)
    if ((audio.format, audio.samplerate, audio.channels, audio.subtype) != ("WAV", 16000, 1, "PCM_16")
            or abs(audio.frames - 16 * (row["end_ms"] - row["start_ms"])) > 1):
        raise ValueError(f"Audio format or duration mismatch: {uid}")


def export_round(dataset, replay, predictions, number, output):
    """Stage and validate a single local viewer bundle without touching the sources."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    rows = split_rows(dataset, "dev")
    selected = [r for r in rows if r["round"] == number]
    if not selected:
        raise ValueError("Choose a non-pilot development round containing audio")
    match = _one_round(dataset, replay, number)
    captions = _predictions(rows, predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "viewer"
        (target / "audio").mkdir(parents=True)
        utterances = []
        for row in selected:
            _copy_clip(row, dataset, target, match)
            item = {k: row[k] for k in CLIP_FIELDS}
            item.update(captions[row["match"], row["id"]])
            utterances.append(item)
        write_jsonl(target / "utterances.jsonl", utterances)
        write_jsonl(target / "states.jsonl", _states(replay / "states.jsonl", match))
        (target / "match.json").write_text(json.dumps(match, indent=2) + "\n", encoding="utf8")
        viewer = Replay(target)
        frames = viewer.frames(number)
        if (not frames or len(viewer.audio_files) != len(selected)
                or len(viewer.utterances(number)) != len(selected)):
            raise ValueError("Incomplete viewer round")
        report = dict(match=match["match"], round=number, split="dev", sync=match["sync"],
                      clips=len(selected), frames=len(frames), calls=sum(len(r["calls"]) for r in utterances),
                      manifest_sha256=sha256(dataset / "dev.jsonl"), predictions_sha256=sha256(predictions))
        (target / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        target.rename(output)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "replay", "predictions", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--round", type=int, dest="number", required=True)
    print(json.dumps(export_round(**vars(cli.parse_args())), indent=2))
