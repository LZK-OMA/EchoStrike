"""Replay every request, charge all warm stages and compare against the restored cascade."""
import argparse
import math
from pathlib import Path
from time import perf_counter

from experiments import asr4_fast_decode as fast, asr4_cascade_eval as scoring
from experiments import asr4_cascade_audit as prior
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_fast_decode import live, bench, common
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_select import _caption
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

PARENT = "8ac1e38b8804b159aa6122b6728f44ca4abad47d85f80f83c8021c7ca6d96974"
BATCHES = ["01", "02", "04"]


def baseline():
    require(sha256(prior.PLAN) == PARENT, "Unexpected cascade version")
    plan = read_json(prior.PLAN)
    require(plan["split"] == "dev" and plan["batches"] == BATCHES and
            all(sha256(prior.PLAN.parent / k) == h for k, h in plan["code_sha256"].items()),
            "Changed cascade dependencies")
    parent = common.root(common.NAME)
    require(all(sha256(parent / k) == h for k, h in plan["files"].items()), "Changed parent artifacts")
    return read_lines(parent / "batch-results/private/restored.jsonl")


def inputs(folder):
    base, recipe = live.routing_inputs()
    require(sha256(live.ROOT / "dataset/dev.jsonl") == live.cn.DEV_SHA, "Changed manifest")
    streams, times, hashes = fast.read(folder, base, {"common": fast.pair_jobs(base)})
    pair = [streams["common"][k] for k in live.COMMON[:2]]
    ids = fast.small_jobs(pair)
    streams, stage, files = fast.read(folder, base, {"common": {common.KEY: ids}})
    third = streams["common"][common.KEY]
    times.update(stage)
    hashes.update(files)
    primary = common.reconstruct(pair, third)
    jobs = fast.extra_jobs(primary, recipe)
    streams, stage, files = fast.read(folder, base, {"routed": jobs})
    times.update(stage)
    hashes.update(files)
    require(len({t["device"] for t in times.values()}) == 1, "Changed GPU")
    plan = {arm: {read_json(folder / f)["request_planning_s"] for f in hashes if f.startswith(arm)}
            for arm in ("common-small", "routed")}
    require(all(len(v) == 1 for v in plan.values()), "Inconsistent planning time")
    host = {k: next(iter(v)) for k, v in plan.items()}
    _caption.cache_clear()
    start = perf_counter()
    data = scoring.prepare(primary, pair, third, streams["routed"], recipe, jobs)
    host["prepare"] = perf_counter() - start
    return primary, data, times, host, hashes


def measure(times, host, seconds):
    require(all(math.isfinite(v) and v > 0 for v in [seconds, *host.values()]), "Bad warm stage")
    total = sum(host.values()) + sum(t["seconds"] for t in times.values())
    return dict(warm_s=total, audio_s=seconds, rtf=total / seconds,
                requests=sum(t["requested"] for t in times.values()),
                retries=sum(t["retries"] for t in times.values()))


def run(name, verify):
    folder = fast.root(name)
    out = folder / "results"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    primary, data, times, host, hashes = inputs(folder)
    focused, _, _, tasks = data
    cpu = scoring.cpu
    if verify:
        old = read_json(out / "summary.json")
        meta, silence = old["cpu"], old["silence"]
        records = read_lines(out / "private/probes.jsonl")
        items = cpu.restore(focused, tasks, records)
        require(all(old["host"][k] == host[k] for k in ("common-small", "routed")), "Changed planning")
        host["prepare"] = old["host"]["prepare"]
    else:
        waves = common.samples(primary)
        models, silence, meta = cpu.load_models()
        start = perf_counter()
        items = cpu.response(waves, tasks, *models)
        host["acoustic"] = perf_counter() - start
    predictions = {}
    for gate in scoring.GATES:
        start = perf_counter()
        predictions[gate] = scoring.finalize(data, items, silence, gate)[1]
        if gate == "all-words":
            host["final"] = perf_counter() - start
    if verify:
        for key in ("acoustic", "final"):
            host[key] = old["host"][key]
    cpu.check_time(dict(meta, planning_s=host["routed"], recognition_s=host["acoustic"],
                        **{g + "_selection_s": host["final"] for g in scoring.GATES}))
    reference = baseline()
    history = bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    scores = {k: evaluate(refs, reference, v) for k, v in predictions.items()}
    parent = common.root(common.NAME)
    raw = {}
    for f in hashes:
        groups = read_json(folder / f)["clips"]
        for k, rows in groups.items():
            if k in live.COMMON[:2]:
                old_rows = read_lines(parent / f"primary-{k[:3]}/private/primary.jsonl")
            elif k == common.KEY:
                old_rows = read_lines(parent / "small-gated/private/small.jsonl")
            elif k == fast.batches.KEY:
                old_rows = read_lines(parent / "batch-restored/private/source.jsonl")
            else:
                old_rows = read_json(parent / "live" / f)["clips"][k]
            previous = {(r["match"], r["id"]): r for r in old_rows}
            raw[k] = dict(requests=len(rows), changed=sum(r != previous.get((r["match"], r["id"])) for r in rows),
                          skipped=len(previous.keys() - {(r["match"], r["id"]) for r in rows}))
    duration = sum(r["duration_ms"] for r in primary) / 1000
    result = dict(split="dev", batches=BATCHES, parent=PARENT, code_sha256=sha256(Path(__file__)),
                  reference_sha256=history["reference_sha256"], hashes=hashes, stages=times,
                  host=host, cpu=meta, silence=silence, timing=measure(times, host, duration),
                  drift=scoring.compare(reference, predictions["all-words"]), raw=raw, scores=scores)
    predictions["primary"] = primary
    predictions["probes"] = [dict(**{k: b[k] for k in IDENTITY}, **x)
                             for b, x in zip(focused, items, strict=True) if x]
    scoring.emit(out, result, predictions, verify)
    print(result["timing"], result["drift"], scores["all-words"]["overall"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
