"""Retry a missing free cue after removing only contiguous digital silence at onset."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_fast_stress as stress
from experiments.asr4_fast_stress import cpu, fast, read_lines, require, scoring, sha256, read_json, IDENTITY


def retry(wave, decision):
    if decision["choice"]:
        return 0
    votes = decision["labels"]
    if not votes[0] or votes.count(votes[0]) < 2 or any(v and v != votes[0] for v in votes):
        return 0
    active = np.flatnonzero(wave)
    if not len(active) or active[0] < 640 or len(wave) - active[0] < 1600:
        return 0
    return int(active[0])


def resolve(first, second):
    if first["choice"]:
        return first["choice"]
    if second and second["choice"] == first["labels"][0]:
        return second["choice"]
    return ""


def run(name, verify):
    folder = fast.root(name)
    dest = folder / "padding"
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    meta = read_json(folder / "stress/summary.json")
    rows = read_lines(folder / "results/private/all-words.jsonl")
    trials = read_lines(folder / "stress/private/raw.jsonl")
    waves = fast.common.samples(rows)
    jobs = [(i, n) for i, r in enumerate(rows) if (n := stress.trigger(r["text"], r["duration_ms"]))]
    if verify:
        raw = iter(read_lines(dest / "private/raw.jsonl"))
    else:
        (score, _, transcribe), prior, info = cpu.load_models()
        require(prior == meta["prior"] and info["weights"] == meta["meta"]["weights"], "Different Tiny model")
    records = []
    total = 0.
    for (i, n), trial in zip(jobs, trials, strict=True):
        identity = {k: rows[i][k] for k in IDENTITY}
        require(all(trial[k] == v for k, v in identity.items()) and trial["n"] == n, "Wrong trial")
        if verify:
            row = next(raw)
            require(all(row[k] == v for k, v in identity.items()) and set(row["tests"]) == set(stress.TESTS),
                    "Changed padding trial")
        else:
            row = dict(**identity, tests={})
        prior = meta["prior"][str(n)]
        for key in stress.TESTS:
            wave = stress.variant(waves[i], key)
            first = stress.vote(trial["tests"][key]["views"], prior, n)
            start = perf_counter()
            cut = retry(wave, first)
            if not verify:
                views = {}
                if cut:
                    for view in stress.VIEWS:
                        features, free = transcribe(stress.variant(wave[cut:], view))
                        views[view] = dict(free=free, scores=score(features, n))
                row["tests"][key] = dict(cut=cut, views=views, seconds=perf_counter() - start)
            item = row["tests"][key]
            require(item["cut"] == cut and bool(item["views"]) == bool(cut)
                    and 0 < item["seconds"] < float("inf"), "Unexpected trim or timing")
            second = stress.vote(item["views"], prior, n) if cut else None
            choice = resolve(first, second)
            if verify:
                require(choice == item["choice"], "Changed retry")
            else:
                item["choice"] = choice
            if key == "original":
                total += item["seconds"]
        records.append(row)
        print([v["choice"] for v in row["tests"].values()], flush=True)
    if verify:
        require(next(raw, None) is None, "Extra padding rows")
    summary = dict(split="dev", batches=["01", "02", "04"], code=sha256(Path(__file__)),
                   source=sha256(folder / "stress/private/raw.jsonl"), seconds=total,
                   retries=sum(bool(x["cut"]) for r in records for x in r["tests"].values()))
    scoring.emit(dest, summary, dict(raw=records), verify)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
