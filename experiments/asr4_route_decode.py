"""Live paired full/routed recognition, limited to the locked dev manifest."""
import argparse
import json
import re
import tempfile
from pathlib import Path
from time import perf_counter

from experiments import asr4_challenger as cn
from experiments import asr4_short_cache as cache
from experiments import asr4_short_decode as short
from experiments import asr4_trio as trio
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_eval import _plan
from experiments.asr4_short_route import routes
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY


ROOT = short.ROOT
PRIOR = ROOT / "runs/dev-short-v1"
GUARDED = PRIOR / "results/private/guarded.jsonl"
ROUTER = "eee4292763e553b104ccf97eb638de01af462ae6726d7a06f09d2e3efab4f46d"
SOURCES = {
    "q06": ("q06-terms", "q06-map", "q06-compact", "q06-pad", "q06-slow", "q06-spoken"),
    "q17": ("q17-team", "q17-terms", "q17-compact", "q17-terms-pad"),
    "small": ("small-E", "small-floor"),
    "turbo": ("turbo", "turbo-map", "turbo-floor"),
}
COMMON = ("q17-team", "q06-terms", "small-E")


def root_for(name):
    if not re.fullmatch(r"dev-route-[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Expected a dev-route-* name")
    return ROOT / "runs" / name


def routing_inputs():
    plan = _plan()
    require(sha256(GUARDED) == cache.GUARDED and sha256(DICTIONARY) == cn.DICTIONARY_SHA
            and sha256(Path(__file__).with_name("asr4_short_route.py")) == ROUTER
            and sha256(PRIOR / "results/plan.json") == sha256(cache.PLAN), "Changed baseline, vocabulary or router")
    return read_lines(GUARDED), plan["recipes"]["focused"]


def requests(guarded, keys):
    start = perf_counter()
    schedule = [routes(row["text"], row["duration_ms"], keys) for row in guarded]
    all_rows = list(range(len(guarded)))
    result = dict(common={k: all_rows for k in COMMON}, full={k: all_rows for k in keys},
                  routed={k: [i for i, row in enumerate(schedule) if k in row] for k in keys})
    return result, perf_counter() - start


def settings(key):
    if key == "q06-map":
        return cn.context("map"), "original", 12, False
    if key in ("q06-terms", "q17-team", "q17-terms"):
        return cn.context(key.split("-")[1]), "original", 12, True
    model, variant = key.split("-", 1)
    name, transform = short.SETTINGS[variant]
    return short.CONTEXTS[name], transform, 24 if model == "q06" else 12, True


def measure_qwen(checkpoint, waves, requested, emit):
    model = short.MODELS[checkpoint]
    recognize, info, cuda = cn.backend(model, ROOT / "models" / model, 24 if checkpoint == "q06" else 12)
    require(info["weights"] == read_json(trio.LOCK)["models"][checkpoint]["weights"], "Bad Qwen assets")
    for n, key in enumerate(SOURCES[checkpoint]):
        context, mode, batch, guard = settings(key)
        order = ("full", "routed") if n % 2 else ("routed", "full")
        for arm in ("common",) if key in COMMON else order:
            indices = requested[arm][key]
            print(arm, key, len(indices), flush=True)
            start = perf_counter()
            inputs = [short.transform(waves[i], mode) for i in indices]
            pre = perf_counter() - start
            texts, timing = cn.measure(inputs, recognize, context, batch, cuda, guard=guard)
            emit(arm, key, {key: texts}, dict(**info, **timing, model=model, context=context,
                                             transform=mode, preprocess_s=pre, elapsed_s=pre + timing["median_s"]))


def save_block(path, base, schedule, arm, group, outputs, metadata, route_s):
    require(path.name == arm + "-" + group + ".json" and outputs and metadata["elapsed_s"] > 0,
            "Missing outputs or invalid timing")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    clips = {}
    for key, texts in outputs.items():
        require(all(isinstance(v, str) for v in texts), "Non-string transcript")
        clips[key] = [dict(**{k: base[i][k] for k in IDENTITY}, raw_text=t)
                      for i, t in zip(schedule[arm][key], texts, strict=True)]
    record = dict(split="dev", arm=arm, group=group, guarded_sha256=cache.GUARDED,
                  manifest_sha256=cn.DEV_SHA, router_sha256=ROUTER, request_planning_s=route_s,
                  runner_sha256=sha256(Path(__file__)), summary=metadata, clips=clips)
    if group in ("turbo", "turbo-pair", "small-E", "small-floor"):
        record["whisper_sha256"] = sha256(Path(__file__).with_name("asr4_route_whisper.py"))
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "block.json"
        staged.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
        staged.rename(path)
    print("Saved", path.name, round(metadata["elapsed_s"], 3), flush=True)


def run(name, checkpoint):
    out = root_for(name) / "live"
    base, recipe = routing_inputs()
    rows, waves = cn.load_dev(ROOT / "dataset")
    for b, r in zip(base, rows, strict=True):
        require(all(b[k] == r[k] for k in ("match", "id", "sha256"))
                and b["duration_ms"] == r["end_ms"] - r["start_ms"], "Mismatched development audio")
    schedule, plan_s = requests(base, recipe["sources"])
    requested = {arm: {k: indices for k, indices in jobs.items() if k in SOURCES[checkpoint]}
                 for arm, jobs in schedule.items() if set(jobs).intersection(SOURCES[checkpoint])}
    out.mkdir(parents=True, exist_ok=True)
    for arm, jobs in requested.items():
        for key in jobs:
            group = "turbo-pair" if key in ("turbo-map", "turbo-floor") else key
            path = out / f"{arm}-{group}.json"
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)

    def emit(arm, group, outputs, metadata):
        save_block(out / f"{arm}-{group}.json", base, requested, arm, group, outputs, metadata, plan_s)

    if checkpoint in short.MODELS:
        measure_qwen(checkpoint, waves, requested, emit)
    else:
        from experiments.asr4_route_whisper import measure
        measure(checkpoint, waves, requested, emit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--checkpoint", required=True, choices=SOURCES)
    run(**vars(cli.parse_args()))
