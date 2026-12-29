"""Paired floor rescue experiments on preserved or freshly decoded dev captions."""
import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from experiments import asr4_challenger as cn
from experiments import asr4_floor_ctc as ctc
from experiments import asr4_floor_probe as probe
from experiments import asr4_route_decode as live
from experiments import asr4_route_eval as benchmark
from experiments import asr4_short_eval as previous
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_select import Alternative, choose, contrast
from experiments.asr4_short_metrics import evaluate, FLOORS
from experiments.asr4_short_parse import parse_short
from experiments.asr4_short_whisper import CHECKPOINTS
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


VIEWS = ("turbo", "turbo-map")
RECIPES = {
    "mixed-only": dict(motion=False, classifier=False, acoustic=False),
    "motion-only": dict(mixed=False, classifier=False, acoustic=False),
    "classifier-only": dict(mixed=False, motion=False, acoustic=False),
    "contrast-only": dict(mixed=False, motion=False, classifier=False),
    "open": dict(acoustic=False),
    "all-words": {},
    "combined": {},
}


def _indexed(rows, expected):
    index = {}
    for new, old in zip(rows, expected, strict=True):
        require(all(new[k] == old[k] for k in IDENTITY) and new["id"] not in index, "Unpaired floor probe")
        index[new["id"]] = new
    return index


def load_probes(folder, guarded):
    def read(path):
        data = read_json(path)
        require(data["split"] == "dev" and data["manifest_sha256"] == cn.DEV_SHA
                and data["input_sha256"] == sha256(Path(ctc.__file__)), "Changed speech experiment")
        hashes[path.name] = sha256(path)
        return data

    hashes = {}
    selected = [r for r in guarded if ctc.eligible(r["text"])]
    sweeps = {}
    times = {}
    for speed in ctc.SPEEDS:
        path = folder / f"ctc-{speed}.json"
        data = read(path)
        cn.check_weights(cn.SENSE, data["weights"])
        require(data["speed"] == speed and data["model"] == cn.SENSE and data["provider"] == "cpu",
                "Bad CTC variant")
        sweeps[path.stem] = _indexed(data["clips"], selected)
        times[path.stem] = data["elapsed_s"]
    data = read(folder / "probe-tiny.json")
    require(data["decoder_sha256"] == sha256(Path(probe.__file__)) and data["model"] == "tiny"
            and sha256(CHECKPOINTS["small"].with_name("tiny.pt")) == data["weights"]
            and tuple(data["words"]) == probe.WORDS and tuple(data["contexts"]) == probe.CONTEXTS
            and tuple(data["prompts"]) == probe.FREE, "Changed contrast set")
    repeated = [r for r in guarded if probe.units(r["text"], r["duration_ms"])]
    scored = _indexed(data["clips"], repeated)
    times["probe-tiny"] = data["elapsed_s"]
    for row in repeated:
        details = scored[row["id"]]
        require(details["n"] == probe.repetitions(row["text"])
                and len(details["free"]) == (len(probe.FREE) if ctc.eligible(row["text"]) else 0),
                "Unexpected repeat or prompt count")
    return sweeps, scored, data["prior"], hashes, times


def evidence(r, sweeps, scored, prior, engine):
    key = r["id"]
    ctc_views = [Alternative(name, engine.correct(c[key]["raw_text"])[0]) for name, c in sweeps.items() if key in c]
    record = scored.get(key)
    if not record:
        return ctc_views, [], None
    n = record["n"]
    free = [Alternative(f"tiny-{i}", engine.correct(t)[0]) for i, t in enumerate(record["free"])]
    forced = contrast(record["scores"], prior[str(n)], n)
    return ctc_views, free, forced


def select_floor(rows, views, inputs, **options):
    for original, sources, additional in zip(rows, views, inputs, strict=True):
        result = choose(original["text"], original["duration_ms"], sources, *additional, **options)
        if not result:
            yield original
            continue
        reason, chosen = result
        text = chosen.text
        calls = parse_short(text)
        before, after = ({(c["location"], c["count"]) for c in seq} for seq in (original["calls"], calls))
        require(before < after and all(k in FLOORS for k, _ in after - before), "Lost evidence or new non-floor")
        yield dict(**{k: original[k] for k in IDENTITY}, text=text, calls=calls, selected=chosen.source,
                   reason=reason)


def _load(path, mode, guarded, recipe, saved):
    if mode == "history":
        folder = live.PRIOR / "results/private"
        prior = read_lines(folder / "focused-parsed.jsonl")
        engine = Corrector()
        raw, hashes, _ = live.cache.load("dev-short-v1", guarded)
        require(hashes == saved["cache_sha256"], "Historical ASR sources changed")
        selected = {k: list(previous._correct(k, raw[k], engine)) for k in recipe["sources"]}
        restricted = [recipe["sources"].index(k) for k in recipe["recurring_only"]]
        require(previous._reparse(previous._select(guarded, list(selected.values()), restricted=restricted)) == prior,
                "Historical selection drift")
    else:
        prior = read_lines(path / "benchmark/private" / f"{mode}.jsonl")
        schedule, _ = live.requests(guarded, recipe["sources"])
        fresh, _, hashes = benchmark.blocks(path / "live", guarded, schedule)
        previous_live = read_json(path / "benchmark/summary.json")
        require(hashes == previous_live["hashes"], "Live captions changed")
        common = read_lines(path / "benchmark/private/common.jsonl")
        require(live.requests(common, recipe["sources"])[0] == schedule, "Live route changed")
        require(benchmark.select(common, fresh[mode], recipe, schedule[mode]) == prior, "Live selection drift")
        engine = Corrector()
        selected = {k: list(previous._correct(k, fresh[mode][k], engine)) for k in VIEWS}
    _indexed(prior, guarded)
    views = [[Alternative(k, selected[k][i]["text"]) for k in VIEWS] for i in range(len(prior))]
    return prior, views


def _audit(refs, before, after):
    changes = []
    for ref, a, b in zip(refs, before, after, strict=True):
        if ref["status"] != "ok" or a == b:
            continue
        gold, old, new = ({c["location"] for c in r["calls"]} for r in (ref, a, b))
        changes.append(dict(id=ref["id"], match=ref["match"], reason=b["reason"], source=b["selected"],
                            gained=sorted((gold & new) - old), extra=sorted(new - gold),
                            lost=sorted((gold & old) - new)))
    return changes


def summarize(path, mode):
    saved = benchmark.verify_prior()
    guarded, recipe = live.routing_inputs()
    base, views = _load(path, mode, guarded, recipe, saved)
    sweeps, scored, prior, hashes, times = load_probes(path / "acoustic", guarded)
    engine = Corrector()
    inputs = [evidence(b, sweeps, scored, prior, engine) for b in guarded]
    predictions = {"baseline": base}
    for label, options in RECIPES.items():
        variants = inputs
        if label == "all-words":
            variants = []
            for row, (alternatives, free, _) in zip(guarded, inputs, strict=True):
                rec = scored.get(row["id"])
                forced = (contrast(rec["scores"], prior[str(rec["n"])], rec["n"], all_words=True)
                          if rec else None)
                variants.append((alternatives, free, forced))
        predictions[label] = list(select_floor(base, views, variants, **options))
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    metrics = {key: evaluate(refs, base, rows) for key, rows in predictions.items()}
    final = predictions["combined"]
    changes = _audit(refs, base, final)
    require(sum(len(x["gained"]) for x in changes) == metrics["combined"]["overall"]["gained"],
            "Paired floor accounting failed")
    negative = [i for i, r in enumerate(refs) if r["status"] == "ok"
                and re.search("别|不要", normalize(r["transcript"]))
                and not any(c["location"] in FLOORS for c in r["calls"])]
    remaining = []
    for i, (r, p) in enumerate(zip(refs, final, strict=True)):
        if r["status"] == "ok":
            for k in FLOORS & {c["location"] for c in r["calls"]} - {c["location"] for c in p["calls"]}:
                remaining.append(dict(match=p["match"], id=p["id"], location=k, duration_ms=p["duration_ms"]))
    require(len(remaining) == metrics["combined"]["floors"]["fn"], "Miss partition drift")
    report = dict(split="dev", mode=mode, batches=saved["batches"], reference_sha256=saved["reference_sha256"],
                  prior_sha256=benchmark.HISTORICAL, probe_sha256=hashes, elapsed_s=times,
                  source_sha256={p: sha256(Path(__file__).with_name(p)) for p in (
                      "asr4_floor_select.py", "asr4_floor_eval.py", "asr4_floor_ctc.py", "asr4_floor_probe.py")},
                  metrics=metrics, negative_checks=len(negative), negative_changes=sum(base[i] != final[i] for i in negative),
                  remaining=dict(Counter(r["location"] for r in remaining)), changes=dict(Counter(x["reason"] for x in changes)),
                  ctc_count=len(next(iter(sweeps.values()))), repeated_count=len(scored))
    return report, dict(**predictions, changes=changes, remaining=remaining)


def run(name, mode, verify):
    path = live.root_for(name)
    target = path / f"floor-{mode}"
    if not verify and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    data, outputs = summarize(path, mode)
    if verify:
        require(read_json(target / "summary.json") == data, "Changed floor results")
        for k, rows in outputs.items():
            require(read_lines(target / "private" / f"{k}.jsonl") == rows, "Changed floor output")
    else:
        benchmark.publish(target, data, outputs)
    print(mode, data["changes"], data["remaining"], data["negative_changes"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--mode", choices=("history", "full", "routed"), required=True)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
