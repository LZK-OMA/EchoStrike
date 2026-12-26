"""Run a paired short-utterance experiment on one anonymous pilot round."""
import argparse
import base64
import csv
import hashlib
import io
import json
import re
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
from rapidfuzz.distance import Levenshtein

from experiments.compare_models import PILOT_DICTIONARY, normalize
from src.asr.merge import MergePolicy, decode_window, plan_windows, window_audio
from src.asr.whisper import WhisperBaseline
from src.correction import Corrector


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_pilot(cache, references, bundle, policy):
    """Recover the exact PCM from the offline comparison page by WAV digest."""
    meta = read_json(cache / "small.json")["clips"]
    index = {r["id"]: r for r in meta}
    lines = references.read_text(encoding="utf-8-sig").splitlines()
    refs = [json.loads(line) for line in lines if line.strip()]
    labels = {r["id"]: r for r in refs}
    if not index or len(index) != len(meta) or len(labels) != len(refs) or index.keys() != labels.keys():
        raise ValueError("Missing or duplicate pilot IDs")
    report = read_json(bundle / "run.json")
    tracks = {r["speaker"]: r for r in report["tracks"] if "track" in r}
    manifest = read_json(bundle / "match.json")
    if manifest["sync"]["offset_ms"] != 0 or manifest["map"] != "de_dust2":
        raise ValueError("The pilot cache uses the unshifted Dust II track")
    page = (cache / "comparison.html").read_text(encoding="utf-8-sig")
    waves = {}
    for encoded in re.findall(r"data:audio/[^;]+;base64,([a-zA-Z0-9+/=]+)", page):
        wav = base64.b64decode(encoded, validate=True)
        waves[hashlib.sha256(wav).hexdigest()] = wav

    rows, clips = [], {}
    for uid, item in index.items():
        ref = labels[uid]
        if (ref["status"] not in ("ok", "review", "exclude")
                or (ref["match"], ref["round"]) != (report["match"], report["round"])
                or (ref["speaker"], ref["side"]) != (item["speaker"], item["side"])
                or ref["end_ms"] - ref["start_ms"] != item["duration_ms"]
                or ref["start_ms"] != item["onset_ms"] - 200
                or item["sha256"] not in waves):
            raise ValueError(f"Unpaired metadata or waveform for {uid}")
        samples, sr = sf.read(io.BytesIO(waves[item["sha256"]]), dtype="float32")
        if sr != 16000 or samples.shape != (item["duration_ms"] * 16,):
            raise ValueError(f"Bad PCM format for {uid}")
        clips[uid] = samples
        # Only identity, timing and waveform provenance enter window planning.
        row = {k: ref[k] for k in ("match", "round", "speaker", "id", "start_ms", "end_ms")}
        row.update(source="demo", onset_ms=item["onset_ms"], sha256=item["sha256"])
        rows.append(row)

    windows = plan_windows(rows, policy)
    combined = {}
    exported = [json.loads(s) for s in (bundle / "utterances.jsonl").read_text("utf-8-sig").splitlines()]
    track_clips = {(r["speaker"], r["start_ms"], r["end_ms"]): r for r in exported}
    for window in windows:
        if len(window) == 1:
            continue
        info = tracks[window[0]["speaker"]]
        for r in window:
            original = track_clips[r["speaker"], r["start_ms"], r["end_ms"]]
            if hashlib.sha256((bundle / original["audio"]).read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError("Pause track and clips come from different exports")
        combined[window[0]["id"]] = window_audio(
            window, [clips[r["id"]] for r in window], bundle / info["track"], info["start_ms"])
    return windows, clips, combined, labels


def infer(windows, clips, combined, decoder, corrector, merge):
    """Decode fresh audio in both arms, including every singleton and review item."""
    predictions = []
    for window in windows:
        ids = [r["id"] for r in window]
        if merge and len(ids) > 1:
            aligned, info = decode_window(window, combined[ids[0]], decoder)
            raw = [info["raw_text"]]
        else:
            raw = [decoder.timed(clips[uid])[0] for uid in ids]
            aligned = raw
            info = {"ids": ids, "status": "independent"}
        # Use the same text-only rules for each actual decoder output. A merged
        # window stays whole for scoring even if timestamps cannot be assigned.
        corrected = [corrector.correct(t)[0] for t in raw]
        predictions.append(dict(ids=ids, raw="".join(raw), corrected="".join(corrected),
                                mapped=aligned, alignment=info))
    return predictions


def evaluate(windows, labels, predictions, field, reference_key="transcript"):
    """Score both arms on the same windows, without replacing failed alignments."""
    totals = {k: dict(n=0, chars=0, edits=0, exact=0) for k in ("all", "merged_only", "short")}
    for window, pred in zip(windows, predictions, strict=True):
        ids = [r["id"] for r in window]
        if ids != pred["ids"]:
            raise ValueError("Window/ID mismatch")
        if any(labels[uid]["status"] != "ok" for uid in ids):
            continue
        reference = "".join(labels[uid].get(reference_key, labels[uid]["transcript"]) for uid in ids)
        target = normalize(reference)
        edits = Levenshtein.distance(target, normalize(pred[field]))
        subsets = ["all"]
        if len(window) > 1:
            subsets.append("merged_only")
        if window[-1]["end_ms"] - window[0]["start_ms"] < 1000:
            subsets.append("short")
        for subset in subsets:
            stats = totals[subset]
            stats["n"] += 1
            stats["chars"] += len(target)
            stats["edits"] += edits
            stats["exact"] += int(edits == 0)
    for stats in totals.values():
        stats["cer"] = stats["edits"] / stats["chars"] if stats["chars"] else None
    return totals


def benchmark(model, windows, clips, combined, labels, device, repeats, dictionary=PILOT_DICTIONARY):
    import torch
    import whisper

    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != whisper._MODELS[model.stem].split("/")[-2]:
        raise ValueError(f"Unexpected model digest for {model.stem}")
    decoder = WhisperBaseline(model, device)
    corrector = Corrector(dictionary)
    decoder.timed(next(iter(clips.values())))
    config = dict(model=model.stem, sha256=digest, torch=torch.__version__, whisper=whisper.__version__,
                  device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                  correction=corrector.config, language="zh", temperature=0, initial_prompt=None,
                  condition_on_previous_text=False, word_timestamps=True)
    times = {"independent": [], "merged": []}
    results = {}
    for i in range(repeats):
        for arm in (list(times) if i % 2 == 0 else list(reversed(times))):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = infer(windows, clips, combined, decoder, corrector, arm == "merged")
            if device == "cuda":
                torch.cuda.synchronize()
            times[arm].append(time.perf_counter() - start)
            if arm in results and results[arm] != predictions:
                raise RuntimeError(f"Non-repeatable decoding for {model.stem}/{arm}")
            results[arm] = predictions
    audio_s = sum(len(w) for w in clips.values()) / 16000
    merged_s = sum(w[-1]["end_ms"] - w[0]["start_ms"] for w in windows) / 1000
    rows = []
    for arm, predictions in results.items():
        elapsed = statistics.median(times[arm])
        row = dict(model=model.stem, arm=arm, clips=len(clips), windows=len(windows),
                   decodes=len(windows) if arm == "merged" else len(clips),
                   unassigned=sum(len(p["ids"]) for p in predictions if p["mapped"] is None),
                   input_s=merged_s if arm == "merged" else audio_s,
                   median_s=elapsed, rtf=elapsed / audio_s)
        for field in ("raw", "corrected"):
            for ref in ("transcript", "alternative"):
                stats = evaluate(windows, labels, predictions, field, ref)
                for subset, scores in stats.items():
                    if ref == "alternative" and subset == "short":
                        continue
                    prefix = field + ("_alt" if ref == "alternative" else "") + "_" + subset
                    row.update({f"{prefix}_{key}": value for key, value in scores.items()})
        rows.append(row)
    return dict(config=config, passes_s=times, predictions=results, summary=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "references", "bundle", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--models", type=Path, nargs="+", required=True)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--dictionary", type=Path, default=PILOT_DICTIONARY)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    if args.output.exists() or args.repeats < 1:
        cli.error("Use a fresh private directory and a positive repeat count")
    models = [m.stem for m in args.models]
    if len(set(models)) != len(models) or set(models) - {"small", "medium", "large-v3-turbo"}:
        cli.error("Use distinct original multilingual checkpoints")
    policy = MergePolicy()
    windows, clips, combined, labels = load_pilot(args.cache, args.references, args.bundle, policy)
    args.output.mkdir(parents=True)
    inputs = dict(policy=asdict(policy), windows=windows,
                  reference_sha256=hashlib.sha256(args.references.read_bytes()).hexdigest(),
                  merged_pcm_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in combined.items()})
    (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")
    rows = []
    for model in args.models:
        result = benchmark(model, windows, clips, combined, labels, args.device, args.repeats,
                           args.dictionary)
        path = args.output / f"{model.stem}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.extend(result["summary"])
        for row in result["summary"]:
            print("{model} {arm} edits={corrected_all_edits}/{corrected_all_chars} "
                  "unassigned={unassigned} RTF={rtf:.4f}".format(**row), flush=True)
    with (args.output / "summary.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
