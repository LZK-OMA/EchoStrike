"""Aggregate development alternatives and sensitivity without pooling transformed views."""
import argparse
from pathlib import Path
from time import perf_counter

from experiments import asr4_fast_eval as ev, asr4_fast_probe as probes, asr4_fast_stress as stress
from experiments import asr4_fast_select as select
from experiments.asr4_fast_decode import root, NAME, live, bench
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_metrics import evaluate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def align(rows, jobs, records):
    aligned = {}
    for (i, task), item in zip(jobs, records, strict=True):
        require(all(rows[i][k] == item[k] for k in IDENTITY) and (tuple(item["task"]) if "task" in item
                else item["n"]) == task, "Different diagnostic input")
        aligned[i] = item
    return aligned


def apply(primary, base, panels, views, padding, prior, mode):
    tasks = list(probes.tasks(primary))
    models = {key: align(primary, tasks, records) for key, records in panels.items()}
    jobs = [(i, n) for i, r in enumerate(base) if (n := stress.trigger(r["text"], r["duration_ms"]))]
    stress_rows = align(base, jobs, views)
    retries = align(base, jobs, [dict(x, n=n) for (_, n), x in zip(jobs, padding, strict=True)])
    output = list(base)
    for i, task in tasks:
        row = base[i]
        if row["text"] != primary[i]["text"] or mode == "motion" and task[0] != "phrase":
            continue
        signals = {k: m[i] for k, m in models.items()}
        speed = None
        if i in stress_rows:
            repeated = stress_rows[i]
            speed = dict(views=repeated["tests"]["original"]["views"], prior=prior[str(repeated["n"])],
                         retry=retries[i]["tests"]["original"]["views"])
        choice = select.recover(row["text"], row["duration_ms"], row["calls"], signals, speed, mode == "all")
        if choice:
            reason, text, calls = choice
            output[i] = dict(**{k: row[k] for k in IDENTITY}, selected="medium" if reason == "motion"
                             else "tiny-contrast", reason=reason, text=text, calls=calls)
    return output


def run(name, verify):
    folder = root(name)
    out = folder / "comparison"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    def rows(group, key):
        return read_lines(folder / group / "private" / (key + ".jsonl"))

    groups = ["results", "quantity", "stress", "padding", *("probe-" + k for k in probes.MODELS)]
    files = {k: folder / k / "summary.json" for k in groups}
    meta = {k: read_json(p) for k, p in files.items()}
    require(all(m["split"] == "dev" and m["batches"] == ev.BATCHES for m in meta.values()), "Wrong split")
    device = meta["results"]["stages"]["common-q17-team"]["device"]
    require(all(meta["probe-"+k]["meta"]["device"] == device for k in probes.MODELS) and
            all(t["device"] == device for t in meta["quantity"]["times"].values()), "Mismatched GPUs")
    panels = {k: rows("probe-" + k, "raw") for k in ("small", "medium", "base")}
    primary = rows("results", "primary")
    base = rows("results", "all-words")
    classifier = rows("quantity", "quantity")
    trials = rows("stress", "raw")
    padding = rows("padding", "raw")
    prior = meta["stress"]["prior"]
    outputs = dict(fast=base, conditional=rows("results", "combined"), quantity=classifier)
    host = {}
    for mode in ("motion", "repeat", "both", "all"):
        start = perf_counter()
        outputs[mode] = apply(primary, classifier if mode in ("both", "all") else base,
                              panels, trials, padding, prior, mode)
        host[mode] = perf_counter() - start
    if verify:
        host = read_json(out / "summary.json")["host"]
    require(all(0 < v < float("inf") for v in host.values()), "Invalid selection timing")
    timing = meta["results"]["timing"]
    # Charge the entire Small, Medium and Base panels for every extension
    # that reads them, even if few rows supply a final decision.
    panel_s = sum(meta["probe-" + k]["meta"]["seconds"] for k in panels)
    speed_s = meta["stress"]["routing"] + meta["stress"]["seconds"]["original"] + meta["padding"]["seconds"]
    q = meta["quantity"]
    q_s = q["routing"] + sum(t["seconds"] for t in q["times"].values())
    costs = {k: timing["warm_s"] + panel_s + speed_s + (q_s if k in ("both", "all") else 0) + t
             for k, t in host.items()}
    costs.update(fast=timing["warm_s"], quantity=timing["warm_s"] + q_s)
    reference = ev.baseline()
    bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    manifest = [r for r in read_lines(live.ROOT / "dataset/dev.jsonl") if not r["pilot"]]
    scores = {k: evaluate(refs, reference, v) for k, v in outputs.items()}
    slices = {k: ev.scoring.audit.slices(refs, reference, v, manifest) for k, v in outputs.items()}
    tests = []
    by_id = {(r["match"], r["id"]): r for r in refs}
    for row, retry in zip(trials, padding, strict=True):
        ref = by_id[row["match"], row["id"]]
        if ref["status"] != "ok":
            continue
        checks = {k: stress.vote(item["views"], prior[str(row["n"])], row["n"])
                  for k, item in row["tests"].items()}
        tests.append(dict(targets=[c["location"] for c in ref["calls"]], short=row["duration_ms"] < 1000,
                          decisions={k: [select._FLOOR.get(v[m][:2], "") for m in ("wide", "single", "choice")]
                                     + [select._FLOOR.get(retry["tests"][k]["choice"][:2], "")]
                                     for k, v in checks.items()}))
    decisions = {}
    for checkpoint in probes.MODELS:
        block = rows("probe-" + checkpoint, "votes")
        stats = dict(no_floor=0, any_two=0, any_ten=0, short_b2=[])
        for (i, _), v in zip(probes.tasks(primary), block, strict=True):
            if refs[i]["status"] != "ok":
                continue
            targets = {c["location"] for c in refs[i]["calls"]} & {"b1", "b2"}
            if not targets:
                stats["no_floor"] += 1
                for method in ("two", "ten"):
                    stats["any_" + method] += any(x[method] for x in v.values())
            elif targets == {"b2"} and primary[i]["duration_ms"] < 1000:
                stats["short_b2"].append([v[key]["two"] for key in ("hanzi", "digits")])
        decisions[checkpoint] = stats
    result = dict(split="dev", batches=ev.BATCHES, code=sha256(Path(__file__)), rule=sha256(Path(select.__file__)),
                  sources={k: sha256(p) for k, p in files.items()}, scores=scores, slices=slices, host=host,
                  seconds=costs, rtf={k: s / timing["audio_s"] for k, s in costs.items()}, tests=tests,
                  panels=decisions, extra=dict(quantity=q_s, panels=panel_s, speed=speed_s))
    ev.scoring.emit(out, result, outputs, verify)
    for k, v in scores.items():
        print(k, [v["overall"][x] for x in ("tp", "fp", "fn", "edits", "lost", "joint_lost")],
              v["floors"]["tp"], costs.get(k))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
