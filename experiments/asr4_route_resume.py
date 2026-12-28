"""Resume a partially recorded development checkpoint without rerunning saved blocks."""
import argparse
from pathlib import Path
from time import perf_counter

from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments import asr4_trio as trio
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def group(key):
    return "turbo-pair" if key in ("turbo-map", "turbo-floor") else key


def split_jobs(folder, checkpoint, jobs):
    saved, pending = {}, {}
    for arm, schedule in jobs.items():
        for key in live.SOURCES[checkpoint]:
            if key not in schedule:
                continue
            path = folder / f"{arm}-{group(key)}.json"
            if path.is_symlink():
                raise ValueError("Unexpected link in benchmark output")
            target = saved if path.exists() else pending
            target.setdefault(arm, {})[key] = schedule[key]
    return saved, pending


def _remaining_qwen(checkpoint, waves, jobs, emit):
    model = live.short.MODELS[checkpoint]
    recognize, info, cuda = live.cn.backend(model, live.ROOT / "models" / model, 24 if checkpoint == "q06" else 12)
    require(info["weights"] == read_json(trio.LOCK)["models"][checkpoint]["weights"], "Different Qwen assets")
    for step, key in enumerate(live.SOURCES[checkpoint]):
        context, mode, batch, guard = live.settings(key)
        order = ("full", "routed") if step % 2 else ("routed", "full")
        for arm in ("common",) if key in live.COMMON else order:
            if key not in jobs.get(arm, {}):
                continue
            ids = jobs[arm][key]
            print("Resuming", arm, key, len(ids), flush=True)
            start = perf_counter()
            inputs = [live.short.transform(waves[i], mode) for i in ids]
            pre = perf_counter() - start
            texts, timing = live.cn.measure(inputs, recognize, context, batch, cuda, guard=guard)
            emit(arm, key, {key: texts}, dict(**info, **timing, model=model, context=context, transform=mode,
                                             preprocess_s=pre, elapsed_s=pre + timing["median_s"]))


def run(name, checkpoint):
    folder = live.root_for(name) / "live"
    base, recipe = live.routing_inputs()
    jobs, route_s = live.requests(base, recipe["sources"])
    saved, pending = split_jobs(folder, checkpoint, jobs)
    if not saved:
        live.run(name, checkpoint)
        return
    bench.blocks(folder, base, saved)
    if not pending:
        print("Verified complete checkpoint", checkpoint, flush=True)
        return
    manifest, waves = live.cn.load_dev(live.ROOT / "dataset")
    for row, anchor in zip(manifest, base, strict=True):
        require(all(row[k] == anchor[k] for k in IDENTITY if k != "duration_ms")
                and row["end_ms"] - row["start_ms"] == anchor["duration_ms"], "Changed audio index")

    def emit(arm, label, outputs, info):
        info["resume_sha256"] = sha256(Path(__file__))
        live.save_block(folder / f"{arm}-{label}.json", base, pending, arm, label, outputs, info, route_s)

    if checkpoint in live.short.MODELS:
        _remaining_qwen(checkpoint, waves, pending, emit)
    else:
        from experiments.asr4_route_whisper import measure
        measure(checkpoint, waves, pending, emit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--checkpoint", choices=live.SOURCES, required=True)
    run(**vars(cli.parse_args()))
