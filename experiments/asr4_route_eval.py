"""Verify and compare live full and on-demand passes against the previous dev run."""
import argparse
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

from experiments import asr4_route_decode as live
from experiments import asr4_short_cache as cache
from experiments import asr4_short_eval as previous
from experiments import asr4_short_whisper as wh
from experiments import asr4_team_eval as team
from experiments import asr4_trio as trio
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_select import _caption
from experiments.asr4_test_run import _frozen
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


HISTORICAL = "193755b3117c36ae24d313e410508a43aa0e95129d735fd84ec1d50d3a8b4da4"
FOCUSED = "ac616876d78ab725bb422add3021c29ff21ecaa36314c59c67b291a6ac601a0d"


def verify_prior():
    """Verify the historical matrix and data before reading new scores."""
    folder = live.PRIOR / "results"
    require(sha256(folder / "summary.json") == HISTORICAL
            and sha256(folder / "private/focused-parsed.jsonl") == FOCUSED, "Changed short-call record")
    saved = read_json(folder / "summary.json")
    plan = previous._plan()
    require(sha256(cache.PLAN) == saved["plan_sha256"] and saved["split"] == "dev"
            and saved["batches"] == ["01", "02", "04"] and saved["cache_sha256"] == plan["cache_sha256"],
            "Incompatible short-call inputs")
    require(sha256(team.PLAN) == cache.TEAM_PLAN and sha256(live.ROOT / "runs/dev-team-v1/summary.json")
            == cache.TEAM_SUMMARY, "Team experiment changed")
    team._check_plan()
    require(team.controls.verify_controls(live.ROOT) == saved["controls"], "Frozen matrix changed")
    require(sha256(live.ROOT / "runs/dev-v5/labels/references.jsonl") == saved["reference_sha256"],
            "Wrong development labels")
    return saved


def align(base, indices, clips):
    """Validate every decoded item, then insert empty alternatives for unrequested slots."""
    require(indices == sorted(set(indices)) and all(type(i) is int and 0 <= i < len(base) for i in indices),
            "Bad request positions")
    slots = [dict(**{k: r[k] for k in IDENTITY}, raw_text="") for r in base]
    for i, row in zip(indices, clips, strict=True):
        require(all(base[i][k] == row.get(k) for k in IDENTITY) and isinstance(row.get("raw_text"), str)
                and row.get("split", "dev") == "dev", "Invalid live caption identity")
        slots[i] = row
    return slots


def _validate_settings(group, info, weights, whisper_plan):
    check = {"language": "zh"} if group.startswith(("turbo", "small")) else {}
    if group.startswith(("turbo", "small")):
        checkpoint = wh.CHECKPOINTS[group.split("-")[0]]
        serial = group in ("small-E", "turbo")
        check.update(model=checkpoint.stem, weights={checkpoint.name: whisper_plan["checkpoints"][checkpoint.stem]},
                     precision="fp16", batch_size=1 if serial else 8, temperature=0)
        if serial:
            check.update(prompt_guard="length-v1", history=False, initial_prompt=whisper_plan["prompt"])
        else:
            prompts = wh.PROMPTS if group == "turbo-pair" else {"floor": wh.PROMPTS["floor"]}
            check.update(without_timestamps=True, sample_len=48, prompt_guard="length-or-list-v1",
                         prompts={f"{group.split('-')[0]}-{k}": v for k, v in prompts.items()})
    else:
        model = weights[group.split("-")[0]]
        context, mode, batch, retry = live.settings(group)
        check.update(weights=model["weights"], precision="bf16", model=model["model"], context=context,
                     batch_size=batch, transform=mode, guard="length-or-list-v1" if retry else None,
                     max_new_tokens=96, attention="sdpa")
        require(info["median_s"] > 0 and info["preprocess_s"] >= 0
                and abs(info["median_s"] + info["preprocess_s"] - info["elapsed_s"]) < 1e-6, "Wrong elapsed time")
    require(all(info[k] == v for k, v in check.items()) and all(
        math.isfinite(info[k]) and info[k] > 0 for k in ("elapsed_s", "load_s", "peak_allocated_mib")),
        "Configuration or timing drift")


def blocks(path, base, jobs):
    weights = read_json(trio.LOCK)["models"]
    whisper_plan = _frozen(live.ROOT / "runs/dev-v4")
    ordered = {}
    timing, hashes = {}, {}
    for arm, schedule in jobs.items():
        sources = {}
        expected = {("turbo-pair" if k in ("turbo-map", "turbo-floor") else k) for k in schedule}
        for group in sorted(expected):
            f = path / f"{arm}-{group}.json"
            hashes[f.name] = sha256(f)
            doc = read_json(f)
            require(doc["split"] == "dev" and doc["arm"] == arm and doc["group"] == group
                    and doc["manifest_sha256"] == live.cn.DEV_SHA and doc["guarded_sha256"] == cache.GUARDED
                    and doc["router_sha256"] == live.ROUTER and doc["runner_sha256"] == sha256(Path(live.__file__)),
                    "Wrong live input, runner or arm")
            if group.startswith(("turbo", "small")):
                require(doc["whisper_sha256"] == sha256(Path(__file__).with_name("asr4_route_whisper.py")),
                        "Whisper code changed")
            info = doc["summary"]
            _validate_settings(group, info, weights, whisper_plan)
            require(set(doc["clips"]) == ({"turbo-map", "turbo-floor"} if group == "turbo-pair" else {group}),
                    "Incomplete group")
            for k, clips in doc["clips"].items():
                sources[k] = align(base, schedule[k], clips)
            requested = sum(len(schedule[k]) for k in doc["clips"])
            require(info.get("calls", requested) == requested and 0 <= info["retries"] <= requested,
                    "Invalid request counts")
            if group.startswith(("turbo", "small")):
                counts = {k: len(schedule[k]) for k in doc["clips"]}
                retries = info["retries_by_source"]
                require(info["requests_by_source"] == counts and set(retries) == set(counts)
                        and all(0 <= retries[k] <= counts[k] for k in counts)
                        and sum(retries.values()) == info["retries"]
                        and info["encoded_clips"] == len(set().union(*(schedule[k] for k in counts))),
                        "Inconsistent shared encoder or fallback totals")
            timing[f.stem] = dict(arm=arm, group=group, requested=requested, retries=info["retries"],
                                   seconds=info["elapsed_s"], load_s=info["load_s"], device=info["device"],
                                   peak_mib=info["peak_allocated_mib"])
        ordered[arm] = {key: sources[key] for key in schedule}
    require(len({r["device"] for r in timing.values()}) == 1, "Mismatched devices")
    return ordered, timing, hashes


def select(base, sources, recipe, schedule):
    """Correct only decoded results. No cached stand-in for skipped requests."""
    keys = recipe["sources"]
    engine = Corrector()
    rows = []
    for key in keys:
        requests = schedule[key]
        corrected = previous._correct(key, (sources[key][i] for i in requests), engine)
        placed = [dict(**{k: row[k] for k in IDENTITY}, text="", raw_text="", calls=[], selected=key) for row in base]
        for i, caption in zip(requests, corrected, strict=True):
            placed[i] = caption
        rows.append(placed)
    restricted = [keys.index(k) for k in recipe["recurring_only"]]
    return previous._reparse(previous._select(base, rows, restricted=restricted))


def differences(a, b):
    pairs = list(zip(a, b, strict=True))
    require(all(x[k] == y[k] for x, y in pairs for k in IDENTITY), "Changed comparison order")
    return {k: sum(x[k] != y[k] for x, y in pairs) for k in ("raw_text", "text", "selected", "calls")}


def _verify_totals(saved, current):
    """CPU postprocessing is retimed on replay. All stored GPU times must reproduce."""
    for arm in ("common", "full", "routed"):
        a, b = saved["totals"][arm], current["totals"][arm]
        require(all(a[k] == b[k] for k in ("requests", "retries", "decode_s"))
                and all(math.isfinite(a[k]) and a[k] >= 0 for k in ("post_s", "planning_s"))
                and (arm == "routed" or a["planning_s"] == 0), "Invalid recorded stage totals")
        common = saved["totals"]["common"]["combined_s"] if arm != "common" else 0
        total = a["decode_s"] + a["planning_s"] + a["post_s"] + common
        require(a["combined_s"] == total and a["rtf"] == total / current["audio_s"],
                "Incorrect combined time or real-time factor")


def score_live(path):
    history = verify_prior()
    base, recipe = live.routing_inputs()
    _caption.cache_clear()
    jobs, route_s = live.requests(base, recipe["sources"])
    fresh, timings, hashes = blocks(path / "live", base, jobs)
    originals = read_lines(live.PRIOR / "results/private/focused-parsed.jsonl")
    t = perf_counter()
    common = list(team.reselect([fresh["common"][k] for k in live.COMMON], trio.ORDER, Corrector(),
                                read_json(team.PLAN)["selection"]["guarded"]))
    common_post = perf_counter() - t
    require(live.requests(common, recipe["sources"])[0] == jobs,
            "Primary changed routing decisions. A new benchmark is required.")
    predictions = {"common": common}
    audio_s = sum(x["duration_ms"] for x in base) / 1000
    stats = {}
    passes = {"full": [], "routed": []}
    for arm in ("routed", "full", "full", "routed"):
        _caption.cache_clear()
        t = perf_counter()
        rows = select(common, fresh[arm], recipe, jobs[arm])
        passes[arm].append(perf_counter() - t)
        require(predictions.setdefault(arm, rows) == rows, "Unstable live selection")
    for arm in ("common", "routed", "full"):
        post = common_post if arm == "common" else sum(passes[arm]) / 2
        blocks_used = [v for v in timings.values() if v["arm"] == arm]
        decode = sum(v["seconds"] for v in blocks_used)
        planning = route_s if arm == "routed" else 0
        total = decode + planning + post + (stats["common"]["combined_s"] if arm != "common" else 0)
        stats[arm] = dict(requests=sum(v["requested"] for v in blocks_used), retries=sum(v["retries"] for v in blocks_used),
                          decode_s=decode, planning_s=planning, post_s=post, combined_s=total, rtf=total / audio_s)
    # Scoring sees development answers only after every live prediction is final.
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    require(evaluate(refs, base, originals) == history["metrics"]["focused-parsed"], "Historical scores drifted")
    paired = {k: evaluate(refs, originals, v) for k, v in predictions.items()}
    paired["routed_against_full"] = evaluate(refs, predictions["full"], predictions["routed"])
    raw_changes = {}
    for key in recipe["sources"]:
        indices = jobs["routed"][key]
        raw_changes[key] = sum(fresh["routed"][key][i]["raw_text"] != fresh["full"][key][i]["raw_text"]
                               for i in indices)
    changes = dict(primary=differences(base, common), full_vs_saved=differences(originals, predictions["full"]),
                   routed_vs_full=differences(predictions["full"], predictions["routed"]))
    return dict(split="dev", version=1, batches=history["batches"], audio_s=audio_s, counts=history["status"],
                source_sha256=sha256(Path(__file__)), prior_sha256=HISTORICAL, hashes=hashes, times=timings, totals=stats,
                metrics=paired, drift=changes, raw_changes=raw_changes), predictions


def publish(path, summary, predictions):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "benchmark"
        private = stage / "private"
        private.mkdir(parents=True)
        for name, rows in predictions.items():
            write_jsonl(private / f"{name}.jsonl", rows)
        (stage / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf8")
        stage.rename(path)


def run(name, verify):
    path = live.root_for(name)
    target = path / "benchmark"
    if not verify and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    summary, predictions = score_live(path)
    if verify:
        saved = read_json(target / "summary.json")
        require(all(v == saved[k] for k, v in summary.items() if k != "totals"), "Live replay drift")
        _verify_totals(saved, summary)
        for k, rows in predictions.items():
            require(rows == read_lines(target / "private" / f"{k}.jsonl"), "Changed live predictions")
        print("Verified benchmark sources, cached live timings, outputs and paired scores")
    else:
        publish(target, summary, predictions)
        print(summary["totals"], summary["drift"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
