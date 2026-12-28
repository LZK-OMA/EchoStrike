"""Analyze perturbations of repeated dev speech. Do not pool perturbed clips into quality."""
import json
from pathlib import Path

from experiments import asr4_challenger as cn, asr4_floor_ctc as ctc
from experiments import asr4_floor_probe as probe, asr4_floor_stress as stress
from experiments import asr4_route_decode as live, asr4_route_eval as bench
from experiments.asr4_challenger_score import require
from experiments.asr4_floor_eval import _indexed
from experiments.asr4_floor_select import Alternative, choose, contrast
from experiments.asr4_short_metrics import FLOORS
from experiments.asr4_short_parse import parse_short
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


def classify(original, n, scores, prior, free, engine):
    forced = contrast(scores, prior, n)
    broad = contrast(scores, prior, n, all_words=True)
    views = [Alternative(f"tiny-{i}", engine.correct(t)[0]) for i, t in enumerate(free)]
    picked = choose(original["text"], original["duration_ms"], [], [], views, forced)
    return dict(pair=forced.text if forced else "", broad=broad.text if broad else "",
                chosen=picked[1].text if picked else "")


def summarize(path):
    guarded, _ = live.routing_inputs()
    original = read_lines(live.PRIOR / "results/private/focused-parsed.jsonl")
    require(sha256(live.PRIOR / "results/private/focused-parsed.jsonl") == bench.FOCUSED, "Changed baseline")
    samples = [r for r in guarded if stress.triggered(r["text"]) and probe.units(r["text"], r["duration_ms"])]
    source = path / "acoustic/stress-tiny.json"
    data = read_json(source)
    require(data["split"] == "dev" and data["manifest_sha256"] == cn.DEV_SHA
            and data["source_sha256"] == sha256(Path(stress.__file__))
            and data["input_sha256"] == sha256(Path(ctc.__file__))
            and data["probe_sha256"] == sha256(Path(probe.__file__))
            and tuple(data["tests"]) == stress.TESTS, "Stress inputs changed")
    records = _indexed(data["clips"], samples)
    old_probe = read_json(path / "acoustic/probe-tiny.json")
    require(data["weights"] == old_probe["weights"] and data["prior"] == old_probe["prior"],
            "Different weights or reference scores")
    prior = {c["id"]: c for c in old_probe["clips"]}
    engine = Corrector()
    trials = {}
    for row in original:
        record = records.get(row["id"])
        if not record:
            continue
        n = record["n"]
        require(set(record["trials"]) == set(stress.TESTS) and n == prior[row["id"]]["n"],
                "Missing perturbation")
        scored = {}
        for key, exp in record["trials"].items():
            scored[key] = classify(row, n, exp["scores"], data["prior"][str(n)], exp["free"], engine)
        clean = prior[row["id"]]
        require(scored["original"] == classify(row, n, clean["scores"], data["prior"][str(n)], clean["free"], engine),
                "Inconsistent repeated decoding")
        trials[row["id"]] = scored
    refs = live.ROOT / "runs/dev-v5/labels/references.jsonl"
    summary = read_json(live.PRIOR / "results/summary.json")
    require(sha256(live.PRIOR / "results/summary.json") == bench.HISTORICAL
            and sha256(refs) == summary["reference_sha256"], "Wrong development references")
    output = {}
    for ref, base in zip(read_lines(refs), original, strict=True):
        if ref["status"] != "ok" or ref["id"] not in trials:
            continue
        gold = FLOORS.intersection(c["location"] for c in ref["calls"])
        current = {c["location"] for c in base["calls"]}
        if len(gold) != 1 or current:
            continue
        place = next(iter(gold))
        result = output.setdefault(place, dict(clips=0, tests={k: {} for k in stress.TESTS}))
        result["clips"] += 1
        for key, methods in trials[ref["id"]].items():
            bucket = result["tests"][key]
            for method, utterance in methods.items():
                stats = bucket.setdefault(method, dict(hit=0, other=0, abstain=0))
                labels = {c["location"] for c in parse_short(utterance)}
                stats["hit" if place in labels else "other" if labels else "abstain"] += 1
    return dict(split="dev", inputs=len(records), variations=list(stress.TESTS), sensitivity=output,
                sha256=sha256(source), elapsed_s=data["elapsed_s"], script_sha256=sha256(Path(__file__)))


if __name__ == "__main__":
    folder = live.root_for("dev-route-v1")
    report = summarize(folder)
    dest = folder / "stability.json"
    if dest.exists():
        require(read_json(dest) == report, "Changed perturbation results")
    else:
        with dest.open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(dest)
