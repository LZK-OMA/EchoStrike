"""Paired family ablations. Replace one family's stored views with live measurements."""
import argparse
from pathlib import Path

from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments import asr4_short_cache as cache
from experiments import asr4_short_eval as prior
from experiments.asr4_challenger_score import require
from experiments.asr4_short_metrics import evaluate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def compare(path, family):
    saved = bench.verify_prior()
    base, recipe = live.routing_inputs()
    jobs, _ = live.requests(base, recipe["sources"])
    keys = [k for k in recipe["sources"] if k in live.SOURCES[family]]
    require(keys, "Unknown family")
    arms = ("full", "routed")
    measured = {a: {k: jobs[a][k] for k in keys} for a in arms}
    fresh, timing, hashes = bench.blocks(path / "live", base, measured)
    historical, recorded, _ = cache.load("dev-short-v1", base)
    require(recorded == saved["cache_sha256"], "Changed stored captions")
    original = read_lines(live.PRIOR / "results/private/focused-parsed.jsonl")
    predictions = {}
    stats = {}
    for arm in arms:
        captions = {**historical, **fresh[arm]}
        predictions[arm] = bench.select(base, captions, recipe, jobs[arm])
        blocks = [v for v in timing.values() if v["arm"] == arm]
        stats[arm] = dict(requests=sum(v["requested"] for v in blocks), retries=sum(v["retries"] for v in blocks),
                          decode_s=sum(v["seconds"] for v in blocks))
    changes = {}
    for key in keys:
        full, routed = fresh["full"][key], fresh["routed"][key]
        changes[key] = dict(
            full_vs_recorded=sum(x["raw_text"] != y["raw_text"] for x, y in zip(full, historical[key], strict=True)),
            routed_vs_full=sum(full[i]["raw_text"] != routed[i]["raw_text"] for i in measured["routed"][key]))
    stats["routed"]["fraction_saved"] = 1 - stats["routed"]["decode_s"] / stats["full"]["decode_s"]
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    primary = predictions["full"]
    quality = {k: evaluate(refs, primary, rows) for k, rows in predictions.items()}
    change = dict(full_vs_saved=bench.differences(original, primary),
                  routed_vs_full=bench.differences(primary, predictions["routed"]))
    return dict(version=1, split="dev", batches=saved["batches"], family=family, keys=keys,
                measured=stats, timing=timing, hashes=hashes, source_sha256=sha256(Path(__file__)),
                metrics=quality, raw_changes=changes, selected_changes=change,
                cached=[k for k in recipe["sources"] if k not in keys]), predictions


def run(name, family, verify):
    path = live.root_for(name)
    target = path / ("paired-" + family)
    if not verify and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    data, outputs = compare(path, family)
    if verify:
        require(read_json(target / "summary.json") == data, "Changed paired benchmark")
        for key, rows in outputs.items():
            require(rows == read_lines(target / "private" / f"{key}.jsonl"), "Changed paired predictions")
    else:
        bench.publish(target, data, outputs)
    print(family, data["measured"], data["selected_changes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", default="dev-route-v1")
    parser.add_argument("--family", choices=live.SOURCES, required=True)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
