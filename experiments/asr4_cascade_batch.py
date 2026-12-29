"""Check batch sensitivity of one prompt without changing the grammar or other decodes."""
import argparse
from pathlib import Path
from time import perf_counter

from experiments import asr4_cascade_common as common, asr4_cascade_decode as decode
from experiments import asr4_cascade_eval as scoring, asr4_route_eval as bench, asr4_route_decode as live
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_metrics import evaluate
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


KEY = "q17-terms"
SIZES = {"serial": 1, "restored": 12}


def positions(primary, recipe, mode):
    if mode not in SIZES:
        raise ValueError("Unknown batch sensitivity arm")
    if mode == "restored":
        return [i for i, x in enumerate(primary) if KEY in live.routes(x["text"], x["duration_ms"], recipe["sources"])]
    return decode.schedule(primary, recipe, "enriched")[KEY]


def measure(name):
    folder = common.root(name)
    primary = decode.primary(name)
    _, recipe = live.routing_inputs()
    pending = []
    for mode in SIZES:
        path = folder / ("batch-" + mode)
        if path.exists():
            load(path, primary, recipe, mode)
        else:
            pending.append(mode)
    if not pending:
        return
    waves = common.samples(primary)
    model = live.short.MODELS["q17"]
    recognize, info, cuda = live.cn.backend(model, live.ROOT / "models" / model, 12)
    require(info["weights"] == read_json(live.trio.LOCK)["models"]["q17"]["weights"], "Changed Qwen weights")
    context, transform, _, guard = live.settings(KEY)
    for mode in pending:
        ids = positions(primary, recipe, mode)
        print(mode, len(ids), flush=True)
        start = perf_counter()
        inputs = [waves[i] for i in ids]
        prep = perf_counter() - start
        texts, timing = live.cn.measure(inputs, recognize, context, SIZES[mode], cuda, guard=guard)
        clips = [dict(**{k: primary[i][k] for k in IDENTITY}, raw_text=t)
                 for i, t in zip(ids, texts, strict=True)]
        summary = dict(split="dev", batches=["01", "02", "04"], mode=mode, manifest_sha256=live.cn.DEV_SHA,
                       code_sha256=sha256(Path(__file__)), prior=common.PRIOR,
                       settings=dict(**info, **timing, model=model, context=context, transform=transform,
                                     preprocess_s=prep, elapsed_s=timing["median_s"]+prep))
        bench.publish(folder / ("batch-" + mode), summary, {"source": clips})
        print("Saved", mode, summary["settings"]["elapsed_s"], flush=True)


def load(path, primary, recipe, mode):
    require(not path.is_symlink(), "Invalid batch output link")
    summary = read_json(path / "summary.json")
    require(summary["split"] == "dev" and summary["mode"] == mode and summary["batches"] == ["01", "02", "04"]
            and summary["code_sha256"] == sha256(Path(__file__)) and summary["prior"] == common.PRIOR
            and summary["manifest_sha256"] == live.cn.DEV_SHA, "Changed batch inputs")
    info = summary["settings"]
    context, transform, _, guard = live.settings(KEY)
    require(info["context"] == context and info["transform"] == transform == "original" and guard
            and info["guard"] == "length-or-list-v1" and info["batch_size"] == SIZES[mode]
            and info["model"] == live.short.MODELS["q17"] and info["precision"] == "bf16"
            and info["weights"] == read_json(live.trio.LOCK)["models"]["q17"]["weights"]
            and info["attention"] == "sdpa" and info["max_new_tokens"] == 96
            and 0 < info["median_s"] <= info["elapsed_s"] < float("inf")
            and info["elapsed_s"] == info["preprocess_s"]+info["median_s"], "Changed batch settings")
    ids = positions(primary, recipe, mode)
    rows = bench.align(primary, ids, read_lines(path / "private/source.jsonl"))
    require(0 <= info["retries"] <= len(ids), "Wrong retry count")
    return ids, rows, info


def run(name, verify):
    folder = common.root(name)
    dest = folder / "batch-results"
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    if not verify:
        measure(name)
    parent = read_json(folder / "results/summary.json")
    anchor, pair, _ = common.streams()
    third, _ = common.load(name, "gated", anchor, pair)
    primary = decode.primary(name)
    _, recipe = live.routing_inputs()
    main = decode.schedule(primary, recipe, "enriched")
    raw, stats, digests = decode.load(folder / "live", primary, {"routed": main})
    require(parent["hashes"] == digests and parent["code"] == scoring.code_hashes(), "Changed other passes")
    original = stats["routed-" + KEY]
    items = read_lines(folder / "results/private/probes.jsonl")
    old_sources, _ = scoring.upstream("routed")
    old = read_lines(common.verified("demand-routed/private/all-words.jsonl"))
    labels, outputs = {}, {}
    if verify:
        saved = read_json(dest / "summary.json")
    for mode in SIZES:
        ids, stream, info = load(folder / ("batch-" + mode), primary, recipe, mode)
        require(info["device"] == original["device"] and set(main[KEY]) <= set(ids), "Invalid pairing")
        t = perf_counter()
        jobs = decode.schedule(primary, recipe, "enriched")
        if mode == "restored":
            jobs[KEY] = positions(primary, recipe, mode)
        prepared = scoring.prepare(primary, pair, third, dict(raw, **{KEY: stream}), recipe, jobs)
        host = perf_counter() - t
        signals = scoring.cpu.restore(prepared[0], prepared[-1], items)
        t = perf_counter()
        before, after = scoring.finalize(prepared, signals, parent["silence"], "all-words")
        host += perf_counter() - t
        if verify:
            host = saved["arms"][mode]["post_s"]
        require(0 < host < float("inf"), "Bad host time")
        second_s = parent["timing"]["second_s"] - original["seconds"] + info["elapsed_s"]
        labels[mode] = dict(prompt_s=info["elapsed_s"], post_s=host, retries=info["retries"],
                            second_s=second_s, requests=sum(map(len, jobs.values())),
                            vs_narrow=sum(stream[i]["raw_text"] != raw[KEY][i]["raw_text"] for i in main[KEY]),
                            vs_parent=sum(stream[i]["raw_text"] != old_sources[KEY][i]["raw_text"] for i in ids))
        outputs[mode + "-before"] = before
        outputs[mode] = after
        outputs[mode + "-conditional"] = scoring.finalize(prepared, signals, parent["silence"], "combined")[1]
    bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    index = [x for x in read_lines(live.ROOT / "dataset/dev.jsonl") if not x["pilot"]]
    scores = {k: evaluate(refs, old, v) for k, v in outputs.items()}
    subsets = {m: scoring.audit.slices(refs, old, outputs[m], index) for m in SIZES}
    result = dict(version=1, split="dev", batches=["01", "02", "04"], code_sha256=sha256(Path(__file__)),
                  parent_sha256=sha256(folder / "results/summary.json"), arms=labels, scores=scores, slices=subsets)
    scoring.emit(dest, result, outputs, verify)
    for label, values in labels.items():
        print(label, values, [scores[label]["overall"][k] for k in ("tp", "fp", "fn", "edits", "gained", "lost")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=common.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
