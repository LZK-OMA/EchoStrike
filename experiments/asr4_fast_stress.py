"""Rescore unresolved B-like repeats across speed views and external perturbations."""
import argparse
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_fast_decode as fast, asr4_floor_stress as stress
from experiments import asr4_floor_demand as cpu, asr4_cascade_eval as scoring
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_select import contrast
from experiments.asr4_team import unsafe
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

VIEWS = ("original", "slower", "faster")
TESTS = (*stress.TESTS, "lead", "tail", "noise30", "noise20")


def variant(wave, key):
    if key in stress.TESTS:
        return stress.modify(wave, key)
    if key in ("lead", "tail"):
        return np.pad(wave, (2560, 0) if key == "lead" else (0, 2560))
    if key not in ("noise20", "noise30"):
        raise ValueError("Unknown perturbation")
    noise = np.random.default_rng(42).standard_normal(len(wave)).astype(np.float32)
    scale = np.linalg.norm(wave) / np.linalg.norm(noise) * 10 ** (-int(key[-2:]) / 20)
    return np.clip(wave + scale * noise, -1., 1.).astype(np.float32)


def trigger(text, ms):
    if not 0 < ms <= 1800 or re.search("[?？]", text):
        return 0
    if not re.fullmatch(r"(b|比|哔|逼|别)\1{1,2}", normalize(text)):
        return 0
    return cpu.probe.units(text, ms)


def vote(records, prior, n):
    """Two agreeing speed views, no opposite acoustic choice and no missing original preference."""
    require(set(records) == set(VIEWS), "Missing speed view")
    labels, cues, wide = [], [], []
    for key in VIEWS:
        item = records[key]
        free = item["free"]
        require(isinstance(free, list) and len(free) == 2 and all(isinstance(t, str) for t in free),
                "Invalid free pair")
        best = contrast(item["scores"], prior, n)
        strict = contrast(item["scores"], prior, n, all_words=True)
        labels.append(best.text if best else "")
        wide.append(strict.text if strict else "")
        cues.append(len({normalize(t) for t in free}) == 1 and
                    all("b" in normalize(t) and not unsafe(t) and "�" not in t for t in free))
    first = labels[0]
    valid = (first and all(not t or t == first for t in labels)
             and sum(t == first and cue for t, cue in zip(labels, cues)) >= 2)
    return dict(choice=first if valid else "", single=first if cues[0] else "",
                wide=wide[0] if cues[0] else "", labels=labels, cues=cues)


def run(name, verify):
    folder = fast.root(name)
    out = folder / "stress"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    source = folder / "results/private/all-words.jsonl"
    rows = read_lines(source)
    if verify:
        saved = read_json(out / "summary.json")
        raw = iter(read_lines(out / "private/raw.jsonl"))
        prior, meta = saved["prior"], saved["meta"]
        require(meta["weights"] == sha256(cpu.probe.CHECKPOINTS["small"].with_name("tiny.pt")),
                "Different Tiny weights")
    else:
        waves = fast.common.samples(rows)
        (score, _, transcribe), prior, meta = cpu.load_models()
    start = perf_counter()
    jobs = [(i, n) for i, r in enumerate(rows) if (n := trigger(r["text"], r["duration_ms"]))]
    routing = perf_counter() - start
    records, votes = [], []
    for i, n in jobs:
        identity = {k: rows[i][k] for k in IDENTITY}
        if verify:
            row = next(raw)
            require(all(row[k] == v for k, v in identity.items()) and row["n"] == n
                    and set(row["tests"]) == set(TESTS), "Mismatched stress record")
        else:
            row = dict(**identity, n=n, tests={})
        decisions = {}
        for key in TESTS:
            if not verify:
                wave = variant(waves[i], key)
                start = perf_counter()
                views = {}
                for view in VIEWS:
                    features, free = transcribe(variant(wave, view))
                    views[view] = dict(free=free, scores=score(features, n))
                row["tests"][key] = dict(views=views, seconds=perf_counter() - start)
            item = row["tests"][key]
            require(0 < item["seconds"] < float("inf"), "Invalid stress duration")
            decisions[key] = vote(item["views"], prior[str(n)], n)
        records.append(row)
        votes.append(decisions)
        print(len(records), "/", len(jobs), decisions["original"], flush=True)
    if verify:
        require(next(raw, None) is None, "Extra trials")
        routing = saved["routing"]
    require(0 < routing < float("inf"), "Invalid route time")
    summary = dict(split="dev", batches=["01", "02", "04"], meta=meta, prior=prior, routing=routing,
                   code=sha256(Path(__file__)), source=sha256(source), inputs=len(records),
                   seconds={k: sum(r["tests"][k]["seconds"] for r in records) for k in TESTS})
    scoring.emit(out, summary, dict(raw=records, votes=votes), verify)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
