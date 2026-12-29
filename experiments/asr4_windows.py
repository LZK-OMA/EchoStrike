"""Prepare real-pause ASR-4 windows and compare joint decoding with a fixed clip cache."""
import argparse
import json
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.asr4_data import split_rows
from experiments.asr4_metrics import score
from experiments.blind_pages import read_lines
from experiments.compare_merge import evaluate, infer
from experiments.prepare_asr4 import sha256
from experiments.score_merge import playback
from src.asr.merge import MergePolicy, plan_windows, window_audio
from src.asr.pipeline import cut_round
from src.asr.prompt import map_prompt
from src.asr.whisper import WhisperBaseline
from src.audio.extract import demo_tracks, read_json
from src.correction import Corrector
from src.nlu.parser import DICTIONARY


def _plan(dataset, split):
    rows = split_rows(dataset, split)
    windows = plan_windows(rows)
    if all(len(w) == 1 for w in windows):
        raise ValueError("No adjacent short clips for a paired comparison")
    for row in rows:
        if sha256(dataset / row["audio"]) != row["sha256"]:
            raise ValueError(f"Frozen clip changed: {row['id']}")
    source = read_json(dataset / "summary.json")
    manifest = dict(split=split, manifest_sha256=source[split]["sha256"],
                    input_sha256=source["input_sha256"], extractor_sha256=source["extractor_sha256"],
                    match_sha256=sha256(dataset / "match.json"), policy=asdict(MergePolicy()),
                    groups=[[r["id"] for r in window] for window in windows])
    return rows, windows, manifest


def _restore(dataset, match, tracks, windows, temp, output):
    """Re-cut only the required round/speaker pairs to verify the pause source."""
    groups = defaultdict(list)
    for window in windows:
        if len(window) > 1:
            first = window[0]
            groups[first["round"], first["team"], first["speaker"]].append(window)
    (temp / "audio").mkdir()
    (output / "audio").mkdir()
    merged = {}
    for (number, team, speaker), group in groups.items():
        track = tracks.get(speaker)
        if not track or not track.is_file():
            raise ValueError(f"No original track for {speaker} in round {number}")
        recut, _ = cut_round(match, team, number, {speaker: track}, temp, save_tracks=False)
        original = {r["id"]: r for r in recut}
        for window in group:
            parts = []
            for row in window:
                uid = row["id"]
                restored = original.get(uid)
                if (not restored or any(restored[k] != row[k] for k in restored)
                        or sha256(temp / restored["audio"]) != row["sha256"]):
                    raise ValueError(f"Original DEMO does not reproduce frozen clip {uid}")
                parts.append(sf.read(dataset / row["audio"], dtype="float32")[0])
            # The full track starts at offset_ms in replay time. Only the gaps
            # within this same-speaker, same-round window are read from it.
            samples = window_audio(window, parts, track, match["sync"]["offset_ms"])
            uid = window[0]["id"]
            path = output / "audio" / f"{uid}.wav"
            sf.write(path, samples, 16000, subtype="FLOAT")
            merged[uid] = sha256(path)
    return merged


def prepare(dataset, split, demo, extractor, replay, output):
    """No labels, predictions or model are used to prepare these windows."""
    if output.exists():
        raise FileExistsError(output)
    rows, windows, manifest = _plan(dataset, split)
    if sha256(demo) != manifest["input_sha256"] or sha256(extractor) != manifest["extractor_sha256"]:
        raise ValueError("DEMO or extractor differs from the frozen dataset")
    match = read_json(dataset / "match.json")
    if read_json(replay / "match.json") != match:
        raise ValueError("Replay and frozen dataset match metadata differ")
    roster = read_json(replay / "private/roster.json")
    members = sorted({w[0]["speaker"] for w in windows if len(w) > 1})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        destination = Path(tmp) / "windows"
        destination.mkdir()
        with demo_tracks(demo, extractor, roster, members) as tracks:
            merged = _restore(dataset, match, tracks, windows, Path(tmp), destination)
        (destination / "inputs.json").write_text(
            json.dumps(dict(**manifest, merged_sha256=merged), indent=2) + "\n", encoding="utf8")
        destination.rename(output)
    return dict(split=split, clips=len(rows), windows=len(windows), merged_windows=len(merged),
                merged_clips=sum(len(w) for w in windows if len(w) > 1),
                gap_ms=sum(b["start_ms"] - a["end_ms"] for w in windows for a, b in zip(w, w[1:])))


def _load_windows(dataset, split, directory):
    rows, windows, expected = _plan(dataset, split)
    original = read_json(directory / "inputs.json")
    digests = original.pop("merged_sha256")
    if original != expected or set(digests) != {w[0]["id"] for w in windows if len(w) > 1}:
        raise ValueError("Window manifest or merge policy has changed")
    waves = {}
    for window in windows:
        if len(window) == 1:
            continue
        first = window[0]
        uid = first["id"]
        path = directory / "audio" / f"{uid}.wav"
        if sha256(path) != digests[uid]:
            raise ValueError(f"Window file changed: {uid}")
        wave, rate = sf.read(path, dtype="float32")
        if (rate != 16000 or wave.shape != ((window[-1]["end_ms"] - first["start_ms"]) * 16,)
                or not np.isfinite(wave).all()):
            raise ValueError(f"Invalid window waveform: {uid}")
        for row in window:
            clip, rate = sf.read(dataset / row["audio"], dtype="float32")
            start = (row["start_ms"] - first["start_ms"]) * 16
            end = (row["end_ms"] - first["start_ms"]) * 16
            if rate != 16000 or not np.array_equal(wave[start:end], clip[:end-start]):
                raise ValueError(f"Window PCM does not match frozen clip {row['id']}")
        waves[uid] = wave
    return rows, windows, waves


def _pair(rows, dataset, split, cache, references, model, dictionary, prompt):
    """Require one cache and a complete, compatible sealed reference snapshot."""
    manifest = sha256(dataset / f"{split}.jsonl")
    lexicon = sha256(dictionary)
    baseline = read_json(cache)
    config = baseline["summary"]
    if config.get("prompt_guard") is not None:
        raise ValueError("Expected an unguarded independent A or B baseline")
    expected = dict(split=split, manifest_sha256=manifest,
                    model=model.stem, sha256=sha256(model), precision="fp16", batch_size=1,
                    language="zh", history=False, temperature=0,
                    initial_prompt=map_prompt(dictionary) if prompt else None)
    # Unprompted cache A never consulted its recorded lexicon during decoding.
    if prompt:
        expected["dictionary_sha256"] = lexicon
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f"Baseline configuration mismatch: {key}")
    snapshot = read_json(references.parent / "snapshot.json")
    if (snapshot["manifest_sha256"] != manifest or snapshot["dictionary_sha256"] != lexicon
            or snapshot["references_sha256"] != sha256(references) or snapshot["split"] != split):
        raise ValueError("Incompatible or modified reference snapshot")
    labels, texts = {}, {}
    for r, c, ref in zip(rows, baseline["clips"], read_lines(references), strict=True):
        uid = r["id"]
        if (any(c[k] != r[k] for k in ("id", "match", "sha256"))
                or c["duration_ms"] != r["end_ms"] - r["start_ms"]
                or not isinstance(c["raw_text"], str)):
            raise ValueError(f"Baseline audio or ID mismatch: {uid}")
        if (any(ref[k] != r[k] for k in ("match", "id", "split", "source"))
                or ref["status"] not in ("ok", "review", "exclude")):
            raise ValueError(f"Reference identity or status mismatch: {uid}")
        labels[uid], texts[uid] = ref, c["raw_text"]
    return config, labels, texts


def _paired_predictions(windows, texts, waves, decoder, corrector):
    """Run timed inference only for actual merges, independent of label status."""
    baseline = []
    combined = [w for w in windows if len(w) > 1]
    joint = iter(infer(combined, {}, waves, decoder, corrector, merge=True))
    merged = []
    for window in windows:
        ids = [r["id"] for r in window]
        raw = [texts[uid] for uid in ids]
        result = dict(ids=ids, mapped=raw, raw="".join(raw),
                      corrected="".join(corrector.correct(t)[0] for t in raw),
                      alignment=dict(ids=ids, status="independent"))
        baseline.append(result)
        merged.append(next(joint) if len(window) > 1 else result)
    return dict(independent=baseline, merged=merged)


def _summarize(windows, labels, predictions, corrector):
    """Keep unalignable joint text in both paired CER subsets. Use the clip
    fallback exclusively for the separate playback metrics on original IDs.
    """
    singles = [r for window in windows for r in window]
    unassigned = [p for p in predictions["merged"] if p["mapped"] is None]
    summary = dict(clips=len(singles), windows=len(windows),
                   merged_windows=sum(len(w) > 1 for w in windows),
                   unassigned_windows=len(unassigned),
                   unassigned_clips=sum(len(p["ids"]) for p in unassigned))
    for arm, output in predictions.items():
        result = {k: evaluate(windows, labels, output, k) for k in ("raw", "corrected")}
        mapped = playback(windows, predictions["independent"], output, corrector)
        raw = [text for base, pred in zip(predictions["independent"], output, strict=True)
               for text in (pred["mapped"] if pred["mapped"] is not None else base["mapped"])]
        result["playback"] = {}
        for key, captions in (("raw", raw), ("corrected", [p["corrected"] for p in mapped])):
            per_clip = [dict(match=r["match"], id=r["id"], duration_ms=r["end_ms"] - r["start_ms"],
                             text=text, calls=corrector.parser.parse(text))
                        for r, text in zip(singles, captions, strict=True)]
            result["playback"][key] = score(labels.values(), per_clip)
        summary[arm] = result
    return summary


def compare(dataset, split, windows, cache, references, model, output,
            dictionary=DICTIONARY, prompt=False):
    """Re-use independent decoding and infer only new merged waveforms."""
    if output.exists():
        raise FileExistsError(output)
    rows, groups, waves = _load_windows(dataset, split, windows)
    config, labels, texts = _pair(rows, dataset, split, cache, references, model, dictionary, prompt)
    import torch
    import whisper

    if (model.stem not in ("small", "medium", "large-v3-turbo")
            or config["sha256"] != whisper._MODELS[model.stem].split("/")[-2]):
        raise ValueError("Unexpected Whisper checkpoint digest")
    if (config["torch"] != torch.__version__ or config["whisper"] != whisper.__version__
            or not torch.cuda.is_available() or torch.cuda.get_device_name() != config["gpu"]):
        raise ValueError("Baseline and joint decoding require the same GPU, Torch and Whisper")
    corrector = Corrector(dictionary)
    decoder = WhisperBaseline(model, "cuda", initial_prompt=config["initial_prompt"])
    decoder.load()
    torch.cuda.synchronize()
    start = time.perf_counter()
    predictions = _paired_predictions(groups, texts, waves, decoder, corrector)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    summary = _summarize(groups, labels, predictions, corrector)
    result = dict(baseline=config, baseline_sha256=sha256(cache),
                  references_sha256=sha256(references), inputs_sha256=sha256(windows / "inputs.json"),
                  dictionary_sha256=corrector.config["dictionary_sha256"],
                  correction=corrector.config, joint_word_timestamps=True,
                  additional_pass_s=elapsed, summary=summary, predictions=predictions)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "result.json"
        path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
        path.rename(output)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    prepare_cli = commands.add_parser("prepare", help="Recover and verify inter-clip audio")
    prepare_cli.set_defaults(run=prepare)
    for name in ("demo", "extractor", "replay"):
        prepare_cli.add_argument("--" + name, type=Path, required=True)
    compare_cli = commands.add_parser("compare", help="Decode and score the paired windows")
    compare_cli.set_defaults(run=compare)
    for name in ("windows", "cache", "references", "model"):
        compare_cli.add_argument("--" + name, type=Path, required=True)
    compare_cli.add_argument("--dictionary", type=Path, default=DICTIONARY)
    compare_cli.add_argument("--prompt", action="store_true", help="Expect the prompted B cache")
    for sub in (prepare_cli, compare_cli):
        sub.add_argument("--dataset", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--split", choices=["dev", "test"], default="dev")
    args = vars(cli.parse_args())
    run = args.pop("run")
    print(json.dumps(run(**args), indent=2))


if __name__ == "__main__":
    main()
