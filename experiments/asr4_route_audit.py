"""Audit the recorded dev-only experiment and its aggregate speed and quality tables."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_metrics import score
from experiments.asr4_short_metrics import FLOORS, evaluate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

PLAN = Path(__file__).with_name("asr4_route_plan.json")
AC = live.root_for("dev-route-ac1")
PREVIOUS = live.root_for("dev-route-v1")
ARMS = ("full", "routed")
GATES = ("all-words", "combined")
PILOT = ("paired-q17", "subset-four", "floor-history")
RESULTS = ("benchmark", "subset-qwen", "base-check", "floor-full", "floor-routed", "demand-full", "demand-routed")


def power(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    require(rows and len({r["utc"] for r in rows}) == len(rows)
            and all(a["utc"] < b["utc"] and int(a["blocks"]) <= int(b["blocks"])
                    for a, b in zip(rows, rows[1:])), "Invalid power sample sequence")
    devices = [r["gpu"].split(",") for r in rows]
    return dict(samples=len(rows), status=dict(Counter(r["power"] for r in rows)),
                first_blocks=int(rows[0]["blocks"]), last_blocks=int(rows[-1]["blocks"]),
                charge=[float(rows[i]["charge"]) for i in (0, -1)],
                clock_mhz=[f(int(x[0]) for x in devices) for f in (min, max)],
                peak_celsius=max(int(x[3]) for x in devices))


def timing(baseline, demands):
    costs = baseline["totals"]
    out = {}
    for arm in ARMS:
        cpu = demands[arm]["timing"]
        t = costs[arm]
        measured = t["decode_s"] + t["planning_s"] + t["post_s"] + costs["common"]["combined_s"]
        require(measured == t["combined_s"] and math.isclose(t["rtf"], measured / baseline["audio_s"]),
                "Inconsistent live time")
        extra = {key: cpu["planning_s"] + cpu["recognition_s"] + cpu[key + "_selection_s"] for key in GATES}
        out[arm] = dict(extra_decode_s=t["decode_s"], extra_requests=t["requests"],
                        total_requests=t["requests"] + costs["common"]["requests"],
                        total_retries=t["retries"] + costs["common"]["retries"], focused_s=measured,
                        **{k: dict(cpu_s=v, seconds=measured + v, rtf=(measured + v) / baseline["audio_s"])
                           for k, v in extra.items()})
    fields = (*GATES, "extra_decode_s", "extra_requests", "total_requests", "focused_s")
    ratios = {}
    for k in fields:
        x, y = (out[arm][k]["seconds"] if k in GATES else out[arm][k] for arm in ARMS)
        require(all(math.isfinite(v) and v > 0 for v in (x, y)), "Invalid timing subtotal")
        ratios[k] = dict(saved=x-y, reduction=1-y/x, speedup=x/y)
    return dict(**out, comparisons=ratios)


def slices(refs, before, after, manifest):
    groups = {"single": [], "multi": [], "negative": []}
    added, lost = Counter(), Counter()
    for ref, old, new, meta in zip(refs, before, after, manifest, strict=True):
        require(ref["split"] == meta["split"] == "dev" and not meta["pilot"]
                and all(ref[k] == old[k] == new[k] == meta[k] for k in ("id", "match"))
                and old["sha256"] == meta["sha256"] == new["sha256"]
                and old["duration_ms"] == new["duration_ms"] == meta["end_ms"] - meta["start_ms"], "Input mismatch")
        if ref["status"] != "ok":
            continue
        gold, a, b = ({c["location"] for c in x["calls"]} for x in (ref, old, new))
        subset = "negative" if not gold else "single" if len(gold) == 1 else "multi"
        groups[subset].append((ref, new))
        added[meta["round"]] += len(((gold & b) - a) & FLOORS)
        lost[meta["round"]] += len(((gold & a) - b) & FLOORS)
    metrics = {}
    for key, rows in groups.items():
        if not rows:
            metrics[key] = {}
            continue
        targets, outputs = zip(*rows, strict=True)
        metrics[key] = {k: v for k, v in score(targets, outputs).items() if not isinstance(v, dict)}
    require(added, "Missing accepted rounds")
    influence = [added.total() - lost.total() - added[r] + lost[r] for r in added]
    return dict(**metrics, rounds=len(added), gaining_rounds=sum(v > 0 for v in added.values()),
                net_hits_without_one_round=[min(influence), max(influence)])


def check_pairs():
    old = bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    index = live.ROOT / "dataset/dev.jsonl"
    require(sha256(index) == live.cn.DEV_SHA, "Changed manifest")
    rows = [r for r in read_lines(index) if not r["pilot"]]
    live_report = read_json(AC / "benchmark/summary.json")
    demands, predictions = {}, {}
    for arm in ARMS:
        demand, broad = AC / f"demand-{arm}", AC / f"floor-{arm}"
        demands[arm] = info = read_json(demand / "summary.json")
        primary = AC / f"benchmark/private/{arm}.jsonl"
        require(info["mode"] == arm and info["input_sha256"] == sha256(primary), "Different primary")
        before = read_lines(primary)
        summary = read_json(broad / "summary.json")
        require(summary["probe_sha256"] == read_json(PREVIOUS / "floor-history/summary.json")["probe_sha256"],
                "Different broad comparison")
        predictions[arm] = dict(baseline=before)
        for gate in GATES:
            after = read_lines(demand / f"private/{gate}.jsonl")
            original = read_lines(broad / f"private/{gate}.jsonl")
            require(info["different_rows"][gate] == sum(x != y for x, y in zip(after, original, strict=True))
                    and info["metrics"][gate] == evaluate(refs, before, after), "Demand output mismatch")
            predictions[arm][gate] = after
    panel = {}
    for k, routed in predictions["routed"].items():
        full = predictions["full"][k]
        require(all(all(x[m] == y[m] for m in IDENTITY) for x, y in zip(full, routed, strict=True)), "Arm mismatch")
        drift = {m: sum(x[m] != y[m] for x, y in zip(full, routed, strict=True))
                 for m in ("text", "calls", "selected")}
        panel[k] = dict(drift=drift, slices=slices(refs, predictions["routed"]["baseline"], routed, rows))
    return dict(split=old["split"], batches=old["batches"], power=power(AC / "power.csv"),
                timing=timing(live_report, demands), analysis=panel)


def record():
    code = sorted({file for stem in ("asr4_floor_", "asr4_route_") for prefix in ("test_", "")
                   for file in PLAN.parent.glob(prefix + stem + "*.py")} | {live.cache.PLAN})
    inputs = {}
    for path, outputs, expected in ((AC, RESULTS, 25), (PREVIOUS, PILOT, 12)):
        blocks = sorted((path / "live").glob("*.json"))
        require(len(blocks) == expected, "Missing or unexpected live blocks")
        files = [*blocks, *(path / d / "summary.json" for d in outputs)]
        for d in outputs:
            files.extend(sorted((path / d / "private").glob("*.jsonl")))
        files.extend(sorted((path / "acoustic").glob("*.json")))
        files.append(path / ("power.csv" if path == AC else "stability.json"))
        inputs[path.name] = {f.relative_to(path).as_posix(): sha256(f) for f in files}
    return dict(version=1, split="dev", batches=["01", "02", "04"], recorded_run=AC.name,
                status="Exploratory record after development analysis. No authorization for held-out use.",
                prior_sha256=bench.HISTORICAL, files={p.name: sha256(p) for p in code},
                output_sha256=inputs, report=check_pairs())


def run(write):
    if write and (PLAN.exists() or PLAN.is_symlink()):
        raise FileExistsError(PLAN)
    data = record()
    if write:
        with PLAN.open("x", encoding="utf8", newline="\n") as dst:
            json.dump(data, dst, indent=2, allow_nan=False)
            dst.write("\n")
    else:
        require(data == read_json(PLAN), "Recorded development audit changed")
    print("Verified dev-only inputs, sources and paired outputs", len(data["files"]),
          {k: len(v) for k, v in data["output_sha256"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--record", action="store_true", dest="write")
    run(**vars(cli.parse_args()))
