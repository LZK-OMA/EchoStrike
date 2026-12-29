"""Measure a selective third recognizer using the two preserved Qwen streams."""
import argparse
import re
from pathlib import Path
from time import perf_counter

from experiments import asr4_route_audit as audit, asr4_route_decode as live
from experiments import asr4_route_eval as bench, asr4_route_whisper as wh
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_team import visible_locations
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


PRIOR = "a9d102076675d8ab7863a63cd41e9de291cfcb59085a3261fcae24d74bbb1daf"
NAME = "dev-cascade-v1"
KEY = "small-E"
REPEAT = re.compile(r"(.{1,5})\1")
PEOPLE = re.compile(r"[一二三四五两俩仨1-5](?:个|名|人)")


def root(name):
    if not re.fullmatch("dev-cascade-[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Expected a dev-cascade-* name")
    path = live.ROOT / "runs" / name
    if path.is_symlink():
        raise ValueError("Unexpected run link")
    return path


def prior():
    require(sha256(audit.PLAN) == PRIOR, "Changed prior record")
    plan = read_json(audit.PLAN)
    require(plan["batches"] == ["01", "02", "04"] and plan["split"] == "dev"
            and all(sha256(audit.PLAN.parent / k) == v for k, v in plan["files"].items()),
            "Wrong development setup")
    return plan["output_sha256"][audit.AC.name]


def verified(key):
    path = audit.AC / key
    require(sha256(path) == prior()[key], "Changed upstream artifact")
    return path


def streams():
    anchor, _ = live.routing_inputs()
    two = live.COMMON[:2]
    hashes = prior()
    for k in two:
        f = f"live/common-{k}.json"
        require(sha256(audit.AC / f) == hashes[f], "Changed Qwen source")
    jobs = dict(common={k: list(range(len(anchor))) for k in two})
    blocks, times, _ = bench.blocks(audit.AC / "live", anchor, jobs)
    return anchor, [blocks["common"][k] for k in two], times


def need_small(first, second):
    """Ask for a tie breaker on disagreement with a repeated, counted or place cue."""
    x, y = normalize(first), normalize(second)
    if x == y:
        return False
    return bool(not x or not y or REPEAT.search(x) or REPEAT.search(y)
                or PEOPLE.search(x) or PEOPLE.search(y)
                or visible_locations(first) != visible_locations(second))


def requests(sources):
    engine = Corrector()
    return [i for i, (a, b) in enumerate(zip(*sources, strict=True))
            if need_small(engine.correct(a["raw_text"])[0], engine.correct(b["raw_text"])[0])]


def reconstruct(pair, third):
    return list(bench.team.reselect([*pair, third], bench.trio.ORDER, Corrector(),
                                    read_json(bench.team.PLAN)["selection"]["guarded"]))


def samples(anchor):
    manifest, waves = live.cn.load_dev(live.ROOT / "dataset")
    for a, b in zip(manifest, anchor, strict=True):
        require(all(a[k] == b[k] for k in ("match", "id", "sha256"))
                and a["end_ms"] - a["start_ms"] == b["duration_ms"], "Unexpected development audio")
    return waves


def decode(name, arm):
    out = root(name) / ("small-" + arm)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    anchor, pair, _ = streams()
    waves = samples(anchor)
    start = perf_counter()
    positions = requests(pair) if arm == "gated" else list(range(len(anchor)))
    gate_s = perf_counter() - start if arm == "gated" else 0.
    require(positions and arm in ("gated", "full"), "Empty or unknown pass")
    out.parent.mkdir(exist_ok=True)

    def emit(stage, key, texts, stats):
        require(stage == "common" and key == KEY and stats["calls"] == len(positions), "Wrong third pass")
        rows = [dict(**{k: anchor[i][k] for k in IDENTITY}, raw_text=t)
                for i, t in zip(positions, texts[KEY], strict=True)]
        summary = dict(split="dev", arm=arm, batches=["01", "02", "04"], manifest_sha256=live.cn.DEV_SHA,
                       code_sha256=sha256(Path(__file__)), prior_sha256=PRIOR, stats=stats, planning_s=gate_s)
        bench.publish(out, summary, {"small": rows})
        print(arm, len(rows), stats["elapsed_s"], gate_s, flush=True)

    wh.measure("small", waves, {"common": {KEY: positions}}, emit)


def load(name, arm, anchor, pair):
    out = root(name) / ("small-" + arm)
    data = read_json(out / "summary.json")
    require(data["arm"] == arm and data["split"] == "dev" and data["batches"] == ["01", "02", "04"]
            and data["manifest_sha256"] == live.cn.DEV_SHA and data["prior_sha256"] == PRIOR
            and data["code_sha256"] == sha256(Path(__file__)), "Wrong Small experiment")
    info = data["stats"]
    bench._validate_settings(KEY, info, {}, wh._frozen(live.ROOT / "runs/dev-v4"))
    positions = requests(pair) if arm == "gated" else list(range(len(anchor)))
    require(info["calls"] == info["encoded_clips"] == len(positions)
            and info["requests_by_source"] == {KEY: len(positions)}
            and info["retries_by_source"] == {KEY: info["retries"]}
            and 0 <= info["retries"] <= len(positions)
            and ((arm == "full" and data["planning_s"] == 0)
                 or (arm == "gated" and 0 < data["planning_s"] < float("inf"))), "Invalid Small timing")
    return bench.align(anchor, positions, read_lines(out / "private/small.jsonl")), data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--arm", required=True, choices=("gated", "full"))
    decode(**vars(cli.parse_args()))
