"""Compare paired development policies. Separate cached sensitivity from fresh timing."""
import argparse
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments import asr4_cascade_common as common, asr4_cascade_decode as decode
from experiments import asr4_cascade_evidence as evidence, asr4_floor_demand as cpu
from experiments import asr4_route_audit as audit, asr4_route_eval as bench
from experiments import asr4_route_decode as live, asr4_short_eval as short
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_select import Alternative
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_select import _caption
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


GATES = ("all-words", "combined")


def upstream(arm):
    anchor, recipe = live.routing_inputs()
    jobs = {arm: live.requests(anchor, recipe["sources"])[0][arm]}
    blocks, times, hashes = bench.blocks(audit.AC / "live", anchor, jobs)
    manifest = common.prior()
    require(all(manifest[f"live/{k}"] == v for k, v in hashes.items()), "Changed comparison source")
    return blocks[arm], times


def prepare(primary, pair, third, raw, recipe, jobs):
    """Restrict all voting and correction to the requested subset."""
    engine = Corrector()
    views = [{} for _ in primary]
    for key, stream in zip(live.COMMON, [*pair, third], strict=True):
        for row, view in zip(short._correct(key, stream, engine), views, strict=True):
            if row["text"]:
                view[key] = row["text"]
    candidates = []
    for key, ids in jobs.items():
        slots = [dict(**{k: b[k] for k in IDENTITY}, text="", raw_text="", calls=[], selected=key) for b in primary]
        for i, item in zip(ids, short._correct(key, (raw[key][j] for j in ids), engine), strict=True):
            slots[i] = item
            views[i][key] = item["text"]
        candidates.append(slots)
    restricted = [list(jobs).index(k) for k in recipe["recurring_only"] if k in jobs]
    focused = short._reparse(short._select(primary, candidates, restricted=restricted))
    floor_views = [[Alternative(k, v[k]) for k in cpu.ev.VIEWS if k in v] for v in views]
    tasks = [(cpu.route(a["text"], b["text"], a["duration_ms"]), cpu.probe.units(a["text"], a["duration_ms"]))
             for a, b in zip(primary, focused, strict=True)]
    return focused, floor_views, views, tasks


def extend(rows, views):
    """Keep an intact caption. A parser-only change must retain the selected text."""
    for row, alternatives in zip(rows, views, strict=True):
        pick = evidence.refine(row["text"], row["duration_ms"], alternatives)
        if not pick:
            yield row
            continue
        why, key, text, calls = pick
        expected = row["text"] if key == "primary" else alternatives[key]
        old, new = ({(c["location"], c["count"]) for c in seq} for seq in (row["calls"], calls))
        require(text == expected and old < new and len(new) == len(calls)
                and all(c is None and loc not in ("b1", "b2") for loc, c in new-old),
                "Evidence lost an existing warning or introduced an unsupported number")
        chosen = row["selected"] if key == "primary" else key
        yield dict(**{k: row[k] for k in IDENTITY}, selected=chosen, reason=why, text=text, calls=calls)


def finalize(prepared, items, prior, gate):
    focused, turbo, views, _ = prepared
    signals = cpu.assemble(items, prior, Corrector(), all_words=gate == "all-words")
    floors = list(cpu.ev.select_floor(focused, turbo, signals))
    return floors, list(extend(floors, views))


def replay_cpu(prepared):
    focused, _, _, tasks = prepared
    previous = read_json(common.verified("demand-routed/summary.json"))
    probes = read_lines(common.verified("demand-routed/private/probes.jsonl"))
    return cpu.restore(focused, tasks, probes), previous["silence"]


def compare(a, b):
    require(all(all(x[k] == y[k] for k in IDENTITY) for x, y in zip(a, b, strict=True)), "Mismatched outputs")
    return {k: sum(x[k] != y[k] for x, y in zip(a, b, strict=True)) for k in ("text", "calls", "selected")}


def diagnostics(name, pair, anchor, reference, refs):
    """Full, gated and no third-stream ablations on identical first and second captions."""
    third, info = common.load(name, "full", anchor, pair)
    partial, sparse = common.load(name, "gated", anchor, pair)
    require(info["stats"]["device"] == sparse["stats"]["device"], "Mixed Small devices")
    positions = common.requests(pair)
    old = read_json(common.verified("live/common-small-E.json"))["clips"]["small-E"]
    empty = bench.align(anchor, [], [])
    ablations = {"first-only": ([pair[0], empty], empty), "two": (pair, empty),
                 "full": (pair, third), "gated": (pair, partial)}
    results = {}
    for label, (decoded, small) in ablations.items():
        trial = common.reconstruct(decoded, small)
        results[label] = dict(drift=compare(reference, trial), scores=evaluate(refs, reference, trial))
    return dict(results=results, gated_vs_full=sum(partial[i]["raw_text"] != third[i]["raw_text"] for i in positions),
                full_vs_old=sum(x["raw_text"] != y["raw_text"] for x, y in zip(third, old, strict=True)),
                timings={k: dict(seconds=r["stats"]["elapsed_s"], requests=r["stats"]["calls"],
                                 retries=r["stats"]["retries"], planning_s=r["planning_s"])
                         for k, r in (("full", info), ("gated", sparse))})


def simulation(name, verify):
    out = common.root(name) / "replay"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    anchor, pair, _ = common.streams()
    partial, _ = common.load(name, "gated", anchor, pair)
    primary = decode.primary(name)
    _, recipe = live.routing_inputs()
    results = {}
    for arm in ("full", "routed"):
        sources, _ = upstream(arm)
        for policy in decode.POLICIES:
            jobs = decode.schedule(primary, recipe, policy)
            if arm == "full" and policy == "original":
                jobs = {k: list(range(len(primary))) for k in recipe["sources"]}
            if arm == "routed" and policy == "enriched":
                # The previous routed arm lacks the new evidence requests.
                continue
            old_third = partial
            if policy == "original":
                old_third = read_json(common.verified("live/common-small-E.json"))["clips"]["small-E"]
            batch = prepare(primary, pair, old_third, sources, recipe, jobs)
            original, expanded = finalize(batch, *replay_cpu(batch), "all-words")
            results[f"{arm}-{policy}"] = (jobs, original, expanded)
    bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    baseline = read_lines(common.verified("demand-routed/private/all-words.jsonl"))
    tables = {}
    for k, (jobs, before, after) in results.items():
        if k.endswith("-original"):
            comparison = read_lines(common.verified(f"demand-{k.split('-')[0]}/private/all-words.jsonl"))
            require(before == comparison, "Parent decisions changed")
        tables[k] = dict(requests=sum(map(len, jobs.values())), counts={m: len(v) for m, v in jobs.items()},
                         change=compare(baseline, before), scores=evaluate(refs, baseline, before),
                         expanded=evaluate(refs, baseline, after))
        print(k, tables[k]["requests"], tables[k]["change"], tables[k]["expanded"]["overall"]["tp"], flush=True)
    summary = dict(split="dev", batches=["01", "02", "04"], cached=True, tables=tables, code=code_hashes(),
                   common=diagnostics(name, pair, anchor, primary, refs))
    emit(out, summary, {}, verify)


def code_hashes():
    return {Path(m.__file__).name: sha256(Path(m.__file__)) for m in (common, decode, evidence)} | {
        Path(__file__).name: sha256(Path(__file__)), "prior": common.PRIOR}


def emit(out, data, outputs, verify):
    if verify:
        require(read_json(out / "summary.json") == data, "Changed summary")
        for k, rows in outputs.items():
            require(read_lines(out / f"private/{k}.jsonl") == rows, "Changed predictions")
    else:
        bench.publish(out, data, outputs)


def fresh(name, verify):
    folder = common.root(name)
    out = folder / "results"
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    anchor, pair, earlier = common.streams()
    third, info = common.load(name, "gated", anchor, pair)
    _, recipe = live.routing_inputs()
    times = {}
    start = perf_counter()
    primary = common.reconstruct(pair, third)
    _caption.cache_clear()
    jobs = decode.schedule(primary, recipe, "enriched")
    times["primary_s"] = perf_counter() - start
    require(primary == read_lines(common.verified("benchmark/private/common.jsonl")), "Primary drift")
    raw, stages, hashes = decode.load(folder / "live", primary, {"routed": jobs})
    require(len({v["device"] for v in [*earlier.values(), *stages.values()]} | {info["stats"]["device"]}) == 1,
            "Different devices")
    start = perf_counter()
    prepared = prepare(primary, pair, third, raw, recipe, jobs)
    times["selection_s"] = perf_counter() - start
    focused, _, _, tasks = prepared
    if verify:
        recorded = read_json(out / "summary.json")
        times = recorded["host"]
        items = cpu.restore(focused, tasks, read_lines(out / "private/probes.jsonl"))
        silence = recorded["silence"]
    else:
        waves = common.samples(anchor)
        models, silence, metadata = cpu.load_models()
        times.update(metadata)
        start = perf_counter()
        items = cpu.response(waves, tasks, *models)
        times["recognition_s"] = perf_counter() - start
    predictions = dict(primary=primary, focused=focused)
    for gate in GATES:
        start = perf_counter()
        before, after = finalize(prepared, items, silence, gate)
        if not verify:
            times[gate + "_selection_s"] = perf_counter() - start
        predictions[gate] = before
        predictions[gate + "-extra"] = after
    cpu.check_time(dict(times, planning_s=times["primary_s"]))
    require(0 < times["selection_s"] < float("inf"), "Wrong host time")
    # Score only after model requests, predictions and all gates have been finalized.
    old = bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    baseline = read_lines(common.verified("demand-routed/private/all-words.jsonl"))
    parent = read_json(common.verified("benchmark/summary.json"))
    manifest = [r for r in read_lines(live.ROOT / "dataset/dev.jsonl") if not r["pilot"]]
    outputs = dict(predictions)
    outputs["probes"] = [dict(**{k: b[k] for k in IDENTITY}, **item)
                         for b, item in zip(focused, items, strict=True) if item]
    scores = {k: evaluate(refs, baseline, v) for k, v in predictions.items()}
    subset = {g: audit.slices(refs, baseline, predictions[g], manifest)
              for g in ("all-words", "all-words-extra", "combined-extra")}
    post = {g: dict(reasons=dict(Counter(b["reason"] for a, b in zip(predictions[g], predictions[g+"-extra"],
                    strict=True) if a != b)), drift=compare(baseline, predictions[g])) for g in GATES}
    shared_s = sum(r["seconds"] for r in earlier.values())
    extra_s = sum(r["seconds"] for r in stages.values())
    small_s = info["stats"]["elapsed_s"]
    common_s = shared_s + small_s + info["planning_s"] + times["primary_s"]
    total = common_s + extra_s + times["selection_s"] + times["recognition_s"] + times["all-words_selection_s"]
    reference = read_json(audit.PLAN)["report"]["timing"]["routed"]["all-words"]["seconds"]
    previous, _ = upstream("full")
    differences = {k: sum(raw[k][i]["raw_text"] != previous[k][i]["raw_text"] for i in ids)
                   for k, ids in jobs.items()}
    elapsed = dict(shared_qwen_s=shared_s, small_s=small_s, common_s=common_s, planning_s=info["planning_s"],
                   requests=info["stats"]["calls"] + sum(x["requested"] for x in earlier.values()),
                   second_s=extra_s, second_requests=sum(map(len, jobs.values())), cpu_clips=len(outputs["probes"]),
                   total_s=total, rtf=total/parent["audio_s"], prior_routed_s=reference, reduction=1-total/reference)
    require(all(math.isfinite(x) for x in elapsed.values()), "Non-finite elapsed time")
    data = dict(version=1, split="dev", batches=old["batches"], code=code_hashes(), status=old["status"],
                primary_sha256=sha256(folder / "small-gated/summary.json"), reference_sha256=old["reference_sha256"],
                audio_s=parent["audio_s"], stages=stages, hashes=hashes, timing=elapsed, host=times, silence=silence,
                raw_differences=differences, by_source={k: len(v) for k, v in jobs.items()}, scores=scores,
                selection=post, slices=subset)
    emit(out, data, outputs, verify)
    print(elapsed, post, flush=True)
    for label, table in scores.items():
        print(label, {s: (table[s]["tp"], table[s]["fp"], table[s]["edits"]) for s in ("overall", "short", "floors")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=common.NAME)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    (simulation if args.replay else fresh)(args.name, args.verify)
