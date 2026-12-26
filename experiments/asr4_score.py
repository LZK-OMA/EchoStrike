"""Re-score independent Whisper caches on the same sealed references. No model needed."""
import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from experiments.asr4_data import split_rows
from experiments.asr4_metrics import score
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.prompt import map_prompt
from src.asr.whisper import excessive_prompt_text
from src.audio.extract import read_json
from src.correction import Corrector
from src.nlu.parser import DICTIONARY


def validate(rows, cache, snapshot, dictionary, *, guarded=False):
    info = cache["summary"]
    if guarded:
        if info.get("prompt_guard") != "length-v1" or info["initial_prompt"] is None:
            raise ValueError("Expected real prompted guard decoding")
    elif info.get("prompt_guard") is not None:
        raise ValueError("Use only plain A/B caches for paired scoring")
    if (info["split"] != snapshot["split"] or info["manifest_sha256"] != snapshot["manifest_sha256"]
            or info["language"] != "zh" or info["temperature"] != 0 or info["history"] is not False
            or info["precision"] != "fp16" or info["batch_size"] != 1):
        raise ValueError("Incompatible split or decoding options")
    if info["initial_prompt"] is not None:
        if (info["initial_prompt"] != map_prompt(dictionary)
                or info["dictionary_sha256"] != snapshot["dictionary_sha256"]):
            raise ValueError("Prompt or dictionary differs from scoring snapshot")
    samples_ms = 0
    for r, c in zip(rows, cache["clips"], strict=True):
        if (any(c[k] != r[k] for k in ("match", "id", "sha256"))
                or c["duration_ms"] != r["end_ms"] - r["start_ms"] or not isinstance(c["raw_text"], str)):
            raise ValueError("Incompatible predictions or audio")
        samples_ms += c["duration_ms"]
    if (not info["passes_s"]
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in [info["audio_s"], info["peak_allocated_mib"], *info["passes_s"]])
            or type(info["load_s"]) not in (int, float)
            or not math.isfinite(info["load_s"]) or info["load_s"] < 0
            or abs(samples_ms / 1000 - info["audio_s"]) > len(rows) / 16000
            or median(info["passes_s"]) != info["median_s"]):
        raise ValueError("Invalid timing")


def process(clips, corrector, correction):
    results = []
    start = perf_counter()
    for row in clips:
        raw = row["raw_text"]
        text, changes = corrector.correct(raw) if correction else (raw, [])
        results.append(dict(**row, text=text, decisions=changes, calls=corrector.parser.parse(text)))
    return results, perf_counter() - start


def evaluate(dataset, labels, caches, output, dictionary=DICTIONARY, guard_prompt=False, guard_caches=()):
    if output.exists():
        raise FileExistsError(output)
    snapshot = read_json(labels / "snapshot.json")
    split = snapshot["split"]
    reference = labels / "references.jsonl"
    if (sha256(reference) != snapshot["references_sha256"]
            or sha256(dictionary) != snapshot["dictionary_sha256"]
            or sha256(dataset / f"{split}.jsonl") != snapshot["manifest_sha256"]):
        raise ValueError("Changed references, dictionary or manifest")
    rows, refs = split_rows(dataset, split), read_lines(reference)
    for r, ref in zip(rows, refs, strict=True):
        if any(r[k] != ref[k] for k in ("match", "id", "source", "split")):
            raise ValueError("Reference identity mismatch")
    engine = Corrector(dictionary)
    summaries, models, used = [], {}, set()
    raw_groups = {}
    environment = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "scores"
        staged.mkdir()
        for path in caches:
            cache = read_json(path)
            validate(rows, cache, snapshot, dictionary)
            info = cache["summary"]
            model = info["model"]
            if model not in ("small", "medium", "large-v3-turbo"):
                raise ValueError("Unexpected model")
            config = [info[k] for k in ("torch", "whisper", "gpu", "precision", "batch_size")]
            if environment is not None and config != environment:
                raise ValueError("Mixed environments")
            environment = config
            if models.setdefault(model, info["sha256"]) != info["sha256"]:
                raise ValueError("Different checkpoints for the same model")
            if guard_prompt:
                raw_groups[model, "A" if info["initial_prompt"] is None else "B"] = cache["clips"]
            for group in ("AC" if info["initial_prompt"] is None else "BD"):
                if (model, group) in used:
                    raise ValueError("Duplicate condition")
                used.add((model, group))
                predictions, post = process(cache["clips"], engine, group in "CD")
                metrics = score(refs, predictions)
                changes = sum(p["text"] != p["raw_text"] for p in predictions)
                result = dict(model=model, group=group, changed=changes, **metrics,
                              load_s=info["load_s"], decode_s=info["median_s"], post_s=post,
                              audio_s=info["audio_s"], peak_mib=info["peak_allocated_mib"],
                              rtf=(info["median_s"] + post) / info["audio_s"],
                              cache_sha256=sha256(path))
                write_jsonl(staged / f"{model}-{group}.jsonl", predictions)
                summaries.append(result)
        if not summaries:
            raise ValueError("Missing caches")
        for model, group in used:
            if (model, "A") not in used:
                raise ValueError("Prompt comparison requires an unprompted baseline")
        if guard_prompt:
            for model in models:
                if (model, "B") not in used:
                    continue
                # E switches between A and B using duration alone with text length.
                # Read the paired caches after both have passed integrity checks.
                fallback = raw_groups[model, "A"]
                prompted = raw_groups[model, "B"]
                selected = []
                retries = 0
                for a, b in zip(fallback, prompted, strict=True):
                    retry = excessive_prompt_text(b["raw_text"], b["duration_ms"])
                    selected.append(dict(a if retry else b, prompt_retry=retry))
                    retries += retry
                predictions, post = process(selected, engine, True)
                write_jsonl(staged / f"{model}-E.jsonl", predictions)
                # Cached re-scoring does not measure selective re-decoding time.
                summaries.append(dict(model=model, group="E",
                                      changed=sum(p["text"] != p["raw_text"] for p in predictions),
                                      **score(refs, predictions), load_s=None, decode_s=None, post_s=post,
                                      audio_s=sum(p["duration_ms"] for p in selected) / 1000,
                                      peak_mib=None, rtf=None, cache_sha256=None, retries=retries))
        for path in guard_caches:
            cache = read_json(path)
            validate(rows, cache, snapshot, dictionary, guarded=True)
            info = cache["summary"]
            model = info["model"]
            timed = next((r for r in summaries if r["model"] == model and r["group"] == "E"), None)
            if (not timed or timed["cache_sha256"] or models[model] != info["sha256"]
                    or environment != [info[k] for k in ("torch", "whisper", "gpu", "precision", "batch_size")]
                    or info["retry_counts"] != [timed["retries"]] * len(info["passes_s"])):
                raise ValueError("Unpaired or incompatible guard timing")
            paired = read_lines(staged / f"{model}-E.jsonl")
            if any(x["raw_text"] != y["raw_text"] for x, y in zip(paired, cache["clips"], strict=True)):
                raise ValueError("Real guard predictions differ from cached selection")
            timed.update(load_s=info["load_s"], decode_s=info["median_s"],
                         peak_mib=info["peak_allocated_mib"], cache_sha256=sha256(path),
                         rtf=(info["median_s"] + timed["post_s"]) / info["audio_s"])
        for result in summaries:
            result.setdefault("retries", 0)
            baseline = next(s for s in summaries if s["group"] == "A" and s["model"] == result["model"])
            for key in ("cer", "f1", "false_alarm_rate", "joint_accuracy", "rtf"):
                result[f"delta_{key}"] = (None if None in (result[key], baseline[key])
                                          else result[key] - baseline[key])
        report = dict(snapshot=snapshot, correction=engine.config, checkpoints=models,
                      environment=environment, results=summaries)
        if guard_prompt:
            report["prompt_guard"] = "length-v1"
        if split == "dev":
            # Isolate parser errors after scoring. Never pass labels to the decoder
            # or corrector, or include these diagnostic calls among predictions.
            report["parser_on_transcripts"] = score(refs, [
                dict(match=r["match"], id=r["id"], duration_ms=r["end_ms"] - r["start_ms"],
                     text=ref["transcript"], calls=engine.parser.parse(ref["transcript"]))
                for r, ref in zip(rows, refs, strict=True)
            ])
        (staged / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + "\n", encoding="utf8")
        with (staged / "summary.csv").open("w", encoding="utf8", newline="") as stream:
            fields = [k for k, v in summaries[0].items() if not isinstance(v, dict) and k != "cache_sha256"]
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
        staged.rename(output)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, default=DICTIONARY)
    parser.add_argument("--guard-prompt", action="store_true", help="Also score guarded D from paired caches")
    parser.add_argument("--guard-caches", type=Path, nargs="+", default=(),
                        help="Measure E only after verifying direct retries against cached selections")
    for result in evaluate(**vars(parser.parse_args())):
        print(result["model"], result["group"], {k: result[k] for k in
              ("n", "f1", "false_alarm_rate", "joint_accuracy", "cer", "rtf")})
