"""Real CPU timing of conditional floor probes after focused caption selection.

Only the gated subset is decoded. This stage reads original development audio
and complete first/second-pass hypotheses, never clip-level reference text.
"""
import argparse
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from experiments import asr4_challenger as cn, asr4_floor_ctc as ctc
from experiments import asr4_floor_probe as probe, asr4_floor_eval as ev
from experiments import asr4_floor_select as rules, asr4_route_decode as live
from experiments import asr4_route_eval as bench, asr4_short_eval as previous
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import unsafe, visible_locations
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


def route(guarded, caption, duration_ms):
    """Apply necessary text conditions before requesting expensive evidence."""
    if duration_ms <= 0:
        raise ValueError("Expected a positive duration")
    if not caption or rules._QUESTION.search(caption) or not ctc.eligible(guarded):
        return ()
    text = normalize(caption)
    if rules._MIXED.fullmatch(text) and not unsafe(caption) and len(rules._places(caption) & rules.FLOORS) == 1:
        return ("ctc",)
    if parse_short(caption) or visible_locations(caption) or not probe.units(guarded, duration_ms):
        return ()
    if rules._QUANTIFIED.fullmatch(text) and not unsafe(caption):
        return ("free",)
    if rules._MONO.fullmatch(text) and probe.repetitions(caption) == probe.repetitions(guarded):
        return ("free", "pair")
    return ()


def response(samples, schedule, scores, classifier, transcribe):
    """No silent fallback to an earlier cache. Every requested span is freshly decoded."""
    output = []
    for wave, (jobs, count) in zip(samples, schedule, strict=True):
        item = {}
        if "ctc" in jobs:
            item["ctc"] = {f"ctc-{s}": classifier(wave if s == 100 else resample_poly(wave, 100, s))
                           for s in ctc.SPEEDS}
        if "free" in jobs:
            features, item["free"] = transcribe(wave)
            if "pair" in jobs:
                item["scores"] = scores(features, count)
                item["n"] = count
        output.append(item)
    return output


def load_models():
    import torch
    import whisper

    torch.set_num_threads(1)
    weights = probe.CHECKPOINTS["small"].with_name("tiny.pt")
    digest = sha256(weights)
    require(digest == whisper._MODELS["tiny"].split("/")[-2], "Wrong Whisper checkpoint")
    start = perf_counter()
    predict, info = ctc.backend()
    model = whisper.load_model(str(weights), device="cpu").eval()
    tokenizer = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")
    load_s = perf_counter() - start

    @torch.inference_mode()
    def transcribe(wave):
        x = whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels)
        features = model.encoder(x[None])
        texts = []
        for prompt in probe.FREE:
            options = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0., prompt=prompt,
                                               without_timestamps=True, fp16=False, sample_len=16)
            texts.append(whisper.decode(model, features, options)[0].text.strip())
        return features, texts

    @torch.inference_mode()
    def scores(features, n):
        return probe.inspect(model, tokenizer, features, n)

    start = perf_counter()
    quiet = np.zeros(16000, dtype=np.float32)
    predict(quiet)
    silence, _ = transcribe(quiet)
    prior = {str(n): scores(silence, n) for n in (2, 3)}
    return (scores, predict, transcribe), prior, dict(load_s=load_s, setup_s=perf_counter() - start,
        torch=torch.__version__, whisper=whisper.__version__, ctc=info, weights=digest)


def assemble(items, prior, engine, all_words=False):
    for x in items:
        frame = [rules.Alternative(k, engine.correct(t)[0]) for k, t in x.get("ctc", {}).items()]
        free = [rules.Alternative(f"tiny-{i}", engine.correct(t)[0]) for i, t in enumerate(x.get("free", []))]
        forced = None
        if "scores" in x:
            forced = rules.contrast(x["scores"], prior[str(x["n"])], x["n"], all_words=all_words)
        yield frame, free, forced


def _load(folder, mode):
    guarded, recipe = live.routing_inputs()
    if mode == "history":
        main = live.PRIOR / "results/private/focused-parsed.jsonl"
        require(sha256(main) == bench.FOCUSED, "Wrong previous development selections")
        raw, hashes, _ = live.cache.load("dev-short-v1", guarded)
        require(hashes == previous._plan()["cache_sha256"], "Changed historical sources")
    else:
        main = folder / "benchmark/private" / f"{mode}.jsonl"
        jobs, _ = live.requests(guarded, recipe["sources"])
        blocks, _, hashes = bench.blocks(folder / "live", guarded, jobs)
        require(hashes == read_json(folder / "benchmark/summary.json")["hashes"], "Changed live audio caches")
        fresh = list(bench.team.reselect([blocks["common"][k] for k in live.COMMON], bench.trio.ORDER, Corrector(),
                                       read_json(bench.team.PLAN)["selection"]["guarded"]))
        require(fresh == read_lines(folder / "benchmark/private/common.jsonl")
                and live.requests(fresh, recipe["sources"])[0] == jobs, "Changed primary or schedule")
        require(all((ctc.eligible(a["text"]), probe.units(a["text"], a["duration_ms"]))
                    == (ctc.eligible(b["text"]), probe.units(b["text"], b["duration_ms"]))
                    for a, b in zip(guarded, fresh, strict=True)), "Different broad probe population")
        guarded = fresh
        raw = blocks[mode]
    focused = read_lines(main)
    if mode != "history":
        require(focused == bench.select(guarded, raw, recipe, jobs[mode]), "Changed focused output")
    engine = Corrector()
    views = [list(previous._correct(k, raw[k], engine)) for k in ev.VIEWS]
    alternatives = [[rules.Alternative(k, row["text"]) for k, row in zip(ev.VIEWS, pair, strict=True)]
                    for pair in zip(*views, strict=True)]
    manifest, samples = cn.load_dev(live.ROOT / "dataset")
    for r, g, b in zip(manifest, guarded, focused, strict=True):
        require(all(r[k] == g[k] == b[k] for k in ("match", "id", "sha256"))
                and g["duration_ms"] == b["duration_ms"] == r["end_ms"] - r["start_ms"], "Changed input order")
    return guarded, focused, alternatives, samples, sha256(main)


def restore(focused, schedule, records):
    """Check stored probe identities and job boundaries before replaying either gate."""
    requested = [(b, jobs, n) for b, (jobs, n) in zip(focused, schedule, strict=True) if jobs]
    items = []
    for (row, jobs, n), record in zip(requested, records, strict=True):
        require(all(row[k] == record.get(k) for k in IDENTITY), "Wrong demand probe identity")
        data = {k: v for k, v in record.items() if k not in IDENTITY}
        expected = set(jobs) - {"pair"}
        if "pair" in jobs:
            expected.update(("scores", "n"))
            require(data.get("n") == n, "Changed phrase length")
        require(set(data) == expected, "Unexpected demand payload")
        if "ctc" in jobs:
            require(set(data["ctc"]) == {f"ctc-{s}" for s in ctc.SPEEDS}
                    and all(isinstance(t, str) for t in data["ctc"].values()), "Missing CTC results")
        if "free" in jobs:
            require(isinstance(data["free"], list) and len(data["free"]) == len(probe.FREE)
                    and all(isinstance(t, str) for t in data["free"]), "Missing free decodes")
        items.append(data)
    stream = iter(items)
    return [next(stream) if jobs else {} for jobs, _ in schedule]


def check_time(timing):
    for k in ("planning_s", "load_s", "setup_s", "recognition_s", "combined_selection_s", "all-words_selection_s"):
        require(math.isfinite(timing[k]) and timing[k] > 0, "Invalid CPU time")
    require(timing["ctc"]["provider"] == "cpu" and timing["ctc"]["threads"] == 1, "Different CTC backend")
    cn.check_weights(cn.SENSE, timing["ctc"]["weights"])
    require(timing["weights"] == sha256(probe.CHECKPOINTS["small"].with_name("tiny.pt")), "Tiny weights changed")


def run(name, mode, verify=False):
    folder = live.root_for(name)
    dest = folder / f"demand-{mode}"
    if dest.is_symlink() or (not verify and dest.exists()):
        raise FileExistsError(dest)
    guarded, focused, views, samples, digest = _load(folder, mode)
    if verify:
        saved = read_json(dest / "summary.json")
        prior, timing = saved["silence"], saved["timing"]
    else:
        models, prior, timing = load_models()
    start = perf_counter()
    schedule = [(route(g["text"], b["text"], b["duration_ms"]), probe.units(g["text"], g["duration_ms"]))
                for g, b in zip(guarded, focused, strict=True)]
    if verify:
        items = restore(focused, schedule, read_lines(dest / "private/probes.jsonl"))
    else:
        timing["planning_s"] = perf_counter() - start
        start = perf_counter()
        items = response(samples, schedule, *models)
        timing["recognition_s"] = perf_counter() - start
    predictions = {}
    for key in ("combined", "all-words"):
        start = perf_counter()
        evidence = assemble(items, prior, Corrector(), all_words=key == "all-words")
        predictions[key] = list(ev.select_floor(focused, views, evidence))
        if not verify:
            timing[key + "_selection_s"] = perf_counter() - start
    check_time(timing)

    history = bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    comparison = folder / f"floor-{mode}/private"
    scores, changes = {}, {}
    for k, rows in predictions.items():
        scores[k] = evaluate(refs, focused, rows)
        reference = read_lines(comparison / f"{k}.jsonl")
        changes[k] = sum(a != b for a, b in zip(rows, reference, strict=True))
    selected = [dict(**{k: b[k] for k in IDENTITY}, **x) for b, x in zip(focused, items, strict=True) if x]
    requests = dict(Counter(task for jobs, _ in schedule for task in jobs))
    data = dict(version=1, split="dev", batches=history["batches"], mode=mode, input_sha256=digest,
                code_sha256=sha256(Path(__file__)), counts=requests, timing=timing, clips=len(focused),
                extra_clips=len(selected), different_rows=changes, metrics=scores, silence=prior)
    outputs = dict(**predictions, probes=selected)
    if verify:
        require(saved == data, "Demand report changed")
        for key, rows in outputs.items():
            require(rows == read_lines(dest / "private" / f"{key}.jsonl"), "Demand decisions changed")
    else:
        bench.publish(dest, data, outputs)
    print(mode, requests, timing["recognition_s"], changes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-ac1")
    cli.add_argument("--mode", default="routed", choices=("history", "full", "routed"))
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
