"""Measure a matched on-demand second pass with a specified set of live sources."""
import argparse
from pathlib import Path

from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments import asr4_short_cache as cache
from experiments.asr4_challenger_score import require
from experiments.asr4_short_metrics import evaluate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


# Distinguish actual reduced second passes from substitutions in the full system.
PANELS = {
    "four": ("q17-terms", "q06-map", "q17-compact", "q17-terms-pad"),
    "six": ("q17-terms", "q06-map", "q17-compact", "q17-terms-pad", "q06-compact", "q06-pad"),
    "qwen": tuple(k for k in (*cache.CACHED, *cache.QWEN) if k.startswith("q")),
}


def compare(path, panel):
    history = bench.verify_prior()
    guarded, recipe = live.routing_inputs()
    sources = [k for k in recipe["sources"] if k in PANELS[panel]]
    require(set(sources) == set(PANELS[panel]), "Unrecognized sources")
    arms = ("full", "routed")
    jobs, _ = live.requests(guarded, recipe["sources"])
    subset = {a: {k: jobs[a][k] for k in sources} for a in arms}
    new, timing, hashes = bench.blocks(path / "live", guarded, subset)
    raw, previous, _ = cache.load("dev-short-v1", guarded)
    require(previous == history["cache_sha256"], "Changed historical sources")
    original = read_lines(live.PRIOR / "results/private/focused-parsed.jsonl")
    conditions, totals, changes = {}, {}, {}
    for arm in arms:
        groups = [v for v in timing.values() if v["arm"] == arm]
        totals[arm] = dict(seconds=sum(x["seconds"] for x in groups), requests=sum(x["requested"] for x in groups),
                           retries=sum(x["retries"] for x in groups))
        # No extra cached transcripts enter the reduced second pass.
        conditions[arm] = bench.select(guarded, new[arm], dict(sources=sources, recurring_only=[]), subset[arm])
        conditions["hybrid-" + arm] = bench.select(guarded, {**raw, **new[arm]}, recipe, jobs[arm])
    for key in sources:
        used = subset["routed"][key]
        changes[key] = dict(among_requested=sum(new["full"][key][i]["raw_text"] != new["routed"][key][i]["raw_text"]
                                                for i in used),
                            full_vs_saved=sum(a["raw_text"] != b["raw_text"]
                                              for a, b in zip(raw[key], new["full"][key], strict=True)))
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    quality = {k: evaluate(refs, conditions["hybrid-full" if k.startswith("hybrid") else "full"], v)
               for k, v in conditions.items()}
    shifts = {k.rstrip("-") or "reduced": bench.differences(conditions[k + "full"], conditions[k + "routed"])
              for k in ("", "hybrid-")}
    shifts["hybrid_vs_recorded"] = bench.differences(original, conditions["hybrid-full"])
    return dict(split="dev", batches=history["batches"], version=1, panel=panel, measured_sources=sources,
                hashes=hashes, script_sha256=sha256(Path(__file__)), evaluator_sha256=sha256(Path(bench.__file__)),
                times=timing, totals=totals, metrics=quality, changed_inputs=changes, changed_outputs=shifts), conditions


def run(name, panel, verify):
    path = live.root_for(name)
    dest = path / ("subset-" + panel)
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    data, predictions = compare(path, panel)
    if verify:
        require(data == read_json(dest / "summary.json"), "Different second-pass results")
        for k, rows in predictions.items():
            require(rows == read_lines(dest / "private" / f"{k}.jsonl"), "Changed paired predictions")
    else:
        bench.publish(dest, data, predictions)
    print(panel, data["totals"], data["changed_outputs"], flush=True)
    for k, metric in data["metrics"].items():
        print(k, [(metric[g]["tp"], metric[g]["fp"], metric[g]["f1"]) for g in ("overall", "short", "floors")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--panel", required=True, choices=PANELS)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
