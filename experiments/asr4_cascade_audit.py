"""Check recorded speech-only decisions and aggregate timings for the cascade study."""
import argparse
import json
from collections import Counter
from pathlib import Path

from experiments import asr4_cascade_common as common, asr4_cascade_decode as decode
from experiments import asr4_cascade_eval as scoring, asr4_cascade_probe as probe
from experiments import asr4_cascade_batch as batches
from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_parse import parse_short
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


PLAN = Path(__file__).with_name("asr4_cascade_plan.json")
CHECKPOINTS = ("q17", "q06")
FLOORS = {"b1", "b2"}


def floor_profile(path, rows, refs, baseline):
    """Count agreement with the only subsecond B2 separately from all other labels."""
    raw, votes = (read_lines(path / f"private/{k}.jsonl") for k in ("raw", "votes"))
    tasks = [(i, t) for i, r in enumerate(rows) if (t := probe.template(r["text"], r["duration_ms"]))]
    results = {}
    for (i, task), clip, labels in zip(tasks, raw, votes, strict=True):
        require(all(clip[k] == rows[i][k] for k in IDENTITY) and list(task) == clip["task"]
                and refs[i]["id"] == baseline[i]["id"] == rows[i]["id"], "Unpaired contrast")
        require(labels == {k: probe.compare(clip["scores"][k], clip["prior"][k]) for k in probe.MODES},
                "Different contrast scores")
        if refs[i]["status"] != "ok":
            continue
        target, before = ({c["location"] for c in x["calls"]} & FLOORS for x in (refs[i], baseline[i]))
        if target == {"b2"} and rows[i]["duration_ms"] < 1000:
            group = "short-b2"
        elif not target:
            group = "no-floor"
        elif target <= before:
            group = "already-detected"
        else:
            group = task[0] + "-miss-" + "-".join(sorted(target - before))
        count = results.setdefault(group, Counter())
        count["clips"] += 1
        free = [{c["location"] for c in parse_short(t)} & FLOORS for t in clip["free"]]
        count["any_free_floor"] += any(free)
        count["free_match_both"] += bool(target and all(t == target for t in free))
        for spelling in probe.MODES:
            for mode in ("two", "ten"):
                label = labels[spelling][mode]
                count[f"{spelling}-{mode}-{label or 'abstain'}"] += 1
        both = {labels[k]["ten"] for k in probe.MODES}
        count["both_spellings_hit"] += bool(target and both == target and len(target) == 1)
        count["both_spellings_wrong"] += bool(len(both) == 1 and "" not in both and not both <= target)
    return results


def summarize(name):
    folder = common.root(name)
    historical = bench.verify_prior()
    reference = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    anchor, old, _ = common.streams()
    current, seconds, drift = [], {}, {}
    for k, stream in zip(CHECKPOINTS, old, strict=True):
        rows, info = probe.primary_record(name, k)
        current.append(rows)
        seconds[k] = info["elapsed_s"]
        drift[k] = sum(x["raw_text"] != y["raw_text"] for x, y in zip(stream, rows, strict=True))
    require(common.requests(old) == common.requests(current), "Fresh Qwen pair changed Small requests")
    third, meta = common.load(name, "gated", anchor, current)
    full, full_info = common.load(name, "full", anchor, current)
    primary = common.reconstruct(current, third)
    h = read_json(folder / "results/summary.json")
    recorded = read_lines(folder / "results/private/primary.jsonl")
    require(primary == recorded and primary == common.reconstruct(current, full),
            "Different common decisions under fresh Qwen input")
    require(not any(drift.values()), "Recompute the evidence stage with the new Qwen strings")
    require(h["code"] == scoring.code_hashes() and h["reference_sha256"] == historical["reference_sha256"],
            "Incomplete or outdated cascade")
    devices = {info["device"], full_info["stats"]["device"], meta["stats"]["device"]}
    for k in CHECKPOINTS:
        devices.add(read_json(folder / f"primary-{k}/summary.json")["settings"]["device"])
    devices.update(v["device"] for v in h["stages"].values())
    require(len(devices) == 1, "Different GPUs")
    jobs = decode.schedule(primary, live.routing_inputs()[1], "enriched")
    require({k: len(v) for k, v in jobs.items()} == h["by_source"], "Changed extra schedule")
    baseline = read_lines(common.verified("demand-routed/private/all-words.jsonl"))
    probes = {k: floor_profile(folder / f"probe-{k}", primary, reference, baseline) for k in CHECKPOINTS}
    timing = h["timing"]
    shared = sum(seconds.values())
    primary_s = shared + meta["stats"]["elapsed_s"] + meta["planning_s"] + h["host"]["primary_s"]
    total = primary_s + timing["second_s"] + h["host"]["selection_s"] + h["host"]["recognition_s"] \
        + h["host"]["all-words_selection_s"]
    require(abs(total - (timing["total_s"] + shared - timing["shared_qwen_s"])) < 1e-6,
            "Time decomposition drift")
    amounts = dict(qwen_s=seconds, raw_changes=drift, primary_s=primary_s, total_s=total,
                   rtf=total/h["audio_s"], versus_prior_s=timing["prior_routed_s"]-total,
                   saved_ratio=1-total/timing["prior_routed_s"], requests=timing["requests"]+timing["second_requests"])
    sensitivity = read_json(folder / "batch-results/summary.json")
    require(sensitivity["parent_sha256"] == sha256(folder / "results/summary.json")
            and sensitivity["code_sha256"] == sha256(Path(batches.__file__)), "Different batch comparison")
    controls = {}
    for mode in batches.SIZES:
        arm = sensitivity["arms"][mode]
        seconds = primary_s + arm["second_s"] + h["host"]["recognition_s"] + arm["post_s"]
        controls[mode] = dict(seconds=seconds, rtf=seconds/h["audio_s"],
                              requests=timing["requests"]+arm["requests"],
                              saved_ratio=1-seconds/timing["prior_routed_s"],
                              shared_time_s=seconds-shared+timing["shared_qwen_s"])
    return dict(fresh=amounts, diagnostics=probes, controlled=controls)


def snapshot():
    folder = common.root(common.NAME)
    files = sorted(p for stem in ("asr4_cascade_", "test_asr4_cascade_")
                   for p in PLAN.parent.glob(stem + "*.py"))
    controls = ["small-gated", "small-full", "primary-q17", "primary-q06", "probe-q17", "probe-q06",
                "results", "replay", "batch-serial", "batch-restored", "batch-results", "quantity"]
    data = sorted((folder / "live").glob("*.json"))
    require(len(data) == 10, "Wrong number of timed groups")
    for label in controls:
        data.append(folder / label / "summary.json")
        data.extend(sorted((folder / label / "private").glob("*.jsonl")))
    return dict(version=1, split="dev", batches=["01", "02", "04"], name=common.NAME,
                prior_sha256=common.PRIOR, status="Post hoc development analysis. No held-out evaluation.",
                code_sha256={p.name: sha256(p) for p in files},
                files={p.relative_to(folder).as_posix(): sha256(p) for p in data},
                **summarize(common.NAME))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    record = snapshot()
    if args.record:
        with PLAN.open("x", encoding="utf8", newline="\n") as target:
            json.dump(record, target, indent=2, allow_nan=False)
            target.write("\n")
    else:
        require(read_json(PLAN) == record, "Cascade record changed")
    print("Verified development sources and outputs", len(record["code_sha256"]), len(record["files"]))
    print(record["fresh"])
