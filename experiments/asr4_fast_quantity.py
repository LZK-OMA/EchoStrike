"""Charge both Qwen checkpoints for just the unresolved short classifier route."""
import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_cascade_probe as probe, asr4_cascade_quantity as quantity
from experiments import asr4_fast_decode as fast, asr4_cascade_eval as scoring
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_team import unsafe, visible_locations
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

TASK = ("quantity", 1, "", "")


def eligible(text, ms):
    return 0 < ms < 1000 and not unsafe(text) and not visible_locations(text) and probe.template(text, ms) == TASK


def decode(waves, jobs, checkpoint):
    import torch
    net, info = probe._setup(checkpoint)
    net.max_new_tokens = 48

    def scores(wave):
        return {m: [probe._score(net, wave, ctx, probe.words(TASK, m == "digits"))
                    for ctx in probe.CONTEXTS] for m in probe.MODES}

    with torch.inference_mode():
        silence = np.zeros(16000, dtype=np.float32)
        probe._score(net, silence, probe.CONTEXTS[0], probe.words(TASK, False))
        torch.cuda.synchronize()
        start = perf_counter()
        prior = scores(silence)
        outputs = []
        for i in jobs:
            free = [net.transcribe(audio=[(waves[i], 16000)], context=ctx, language="Chinese",
                                   return_time_stamps=False)[0].text.strip() for ctx in probe.CONTEXTS]
            outputs.append(dict(free=free, prior=prior, scores=scores(waves[i])))
        torch.cuda.synchronize()
        info["seconds"] = perf_counter() - start
    return outputs, info


def run(name, verify):
    folder = fast.root(name)
    source = folder / "results/private/all-words.jsonl"
    rows = read_lines(source)
    out = folder / "quantity"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    start = perf_counter()
    jobs = [i for i, r in enumerate(rows) if not r["calls"] and eligible(r["text"], r["duration_ms"])]
    routing = perf_counter() - start
    if verify:
        saved = read_json(out / "summary.json")
        records = read_lines(out / "private/raw.jsonl")
        routing, times = saved["routing"], saved["times"]
    else:
        import torch
        waves = fast.common.samples(rows)
        records = [{k: rows[i][k] for k in IDENTITY} for i in jobs]
        times = {}
        for checkpoint in ("q17", "q06"):
            signals, times[checkpoint] = decode(waves, jobs, checkpoint)
            for row, signal in zip(records, signals, strict=True):
                row[checkpoint] = signal
            gc.collect()
            torch.cuda.empty_cache()
    weights = read_json(fast.live.trio.LOCK)["models"]
    for key in ("q17", "q06"):
        require(times[key]["weights"] == weights[key]["weights"] and 0 < times[key]["seconds"] < float("inf"),
                "Changed classifier probe")
    require(0 < routing < float("inf"), "Invalid routing time")
    for i, record in zip(jobs, records, strict=True):
        require(all(rows[i][k] == record[k] for k in IDENTITY), "Wrong classifier route")
        result = quantity.proposal(rows[i]["text"], rows[i]["duration_ms"], {k: record[k] for k in ("q17", "q06")})
        if result:
            key, text, calls = result
            rows[i] = dict(**{k: rows[i][k] for k in IDENTITY}, text=text, calls=calls,
                           selected=key + "-free", reason="quantity-contrast")
    summary = dict(split="dev", batches=["01", "02", "04"], source=sha256(source),
                   code=sha256(Path(__file__)), times=times, routing=routing, inputs=len(jobs))
    scoring.emit(out, summary, dict(raw=records, quantity=rows), verify)
    print(len(jobs), "classifier requests", [t["seconds"] for t in times.values()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
