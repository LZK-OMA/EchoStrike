"""Independent Base checkpoint and alternative numeral spellings for short calls.

A sensitivity analysis only. No output from here enters a recognizer or selector.
"""
import argparse
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_challenger as cn, asr4_floor_probe as probe
from experiments import asr4_floor_stress as stress, asr4_route_decode as live, asr4_route_eval as bench
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_select import contrast
from experiments.asr4_short_parse import parse_short
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def trial(text, duration_ms):
    """Only complete repeats and isolated classifier confusions are evaluated."""
    if not 0 < duration_ms <= 1800 or re.search("[?？]", text):
        return
    if stress.triggered(text):
        n = probe.units(text, duration_ms)
        if n:
            return "repeat", n
    match = re.fullmatch(r"(big|(?:b|比|哔|逼|第)[一二12]?个)\1?", normalize(text))
    if match:
        return "quantity", len(normalize(text)) // len(match[1])


def vocabulary(kind, n, digits):
    if kind not in ("repeat", "quantity") or n not in ((2, 3) if kind == "repeat" else (1, 2)):
        raise ValueError("Unexpected cross-check")
    a, b = ("B1", "B2") if digits else ("B一", "B二")
    if kind == "repeat":
        words = [a, b, *probe.WORDS[2:]]
    else:
        words = [a + "一个", b + "一个", "B一个", "第一个", "比个", "一个", "别个", "B", "big", "B点一个"]
    return [w * n for w in words]


def schedules(rows):
    for i, row in enumerate(rows):
        task = trial(row["text"], row["duration_ms"])
        if task:
            yield i, task


def _recognize(rows, jobs):
    import torch
    import whisper
    torch.set_num_threads(1)
    weights = probe.CHECKPOINTS["small"].with_name("base.pt")
    digest = sha256(weights)
    require(digest == whisper._MODELS["base"].split("/")[-2], "Unexpected Whisper Base weights")
    manifest, samples = cn.load_dev(live.ROOT / "dataset")
    for a, b in zip(manifest, rows, strict=True):
        require(all(a[k] == b[k] for k in ("id", "match", "sha256"))
                and a["end_ms"] - a["start_ms"] == b["duration_ms"], "Input drift")
    model = whisper.load_model(str(weights), device="cpu").eval()
    tok = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")

    def encode(wave):
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels)
        return model.encoder(mel[None])

    def score(features, kind, n):
        output = {}
        for label in ("hanzi", "digits"):
            words = vocabulary(kind, n, label == "digits")
            output[label] = [probe.scores(model, features, tok, ctx, words) for ctx in probe.CONTEXTS]
        return output

    start = perf_counter()
    records = []
    with torch.inference_mode():
        silence = encode(np.zeros(16000, dtype=np.float32))
        prior = {f"{kind}-{n}": score(silence, kind, n) for kind, n in sorted(set(t for _, t in jobs))}
        for i, (kind, n) in jobs:
            features = encode(samples[i])
            free = []
            for prompt in probe.FREE:
                options = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0., prompt=prompt,
                                                   without_timestamps=True, fp16=False, sample_len=16)
                free.append(whisper.decode(model, features, options)[0].text.strip())
            records.append(dict(**{k: rows[i][k] for k in IDENTITY}, kind=kind, n=n, free=free,
                                scores=score(features, kind, n)))
            print("Base", len(records), "/", len(jobs), flush=True)
    return records, dict(weights=digest, prior=prior, elapsed_s=perf_counter() - start,
                         torch=torch.__version__, whisper=whisper.__version__)


def preference(scores, prior, n):
    # Both lists put B1 and B2 first. Use the same checks for one classifier
    # as for two repeats. Only the floor label is read from contrast().
    def vote(all_words):
        item = contrast(scores, prior, max(n, 2), all_words=all_words)
        return ("b1" if item.text.startswith("B一") else "b2") if item else ""
    return dict(two=vote(False), ten=vote(True))


def run(name, verify):
    root = live.root_for(name)
    dest = root / "base-check"
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    rows, _ = live.routing_inputs()
    jobs = list(schedules(rows))
    if verify:
        old = read_json(dest / "summary.json")
        records = read_lines(dest / "private/base.jsonl")
        info = old["model"]
        require(info["weights"] == sha256(probe.CHECKPOINTS["small"].with_name("base.pt"))
                and np.isfinite(info["elapsed_s"]) and info["elapsed_s"] > 0, "Different Base checkpoint or time")
    else:
        records, info = _recognize(rows, jobs)
    votes = []
    for (i, (kind, n)), r in zip(jobs, records, strict=True):
        require(all(r[k] == rows[i][k] for k in IDENTITY) and (kind, n) == (r["kind"], r["n"])
                and len(r["free"]) == len(probe.FREE), "Different Base inputs")
        choices = {key: preference(r["scores"][key], info["prior"][f"{kind}-{n}"][key], n)
                   for key in ("hanzi", "digits")}
        labels = [{c["location"] for c in parse_short(t)} & {"b1", "b2"} for t in r["free"]]
        choices["free"] = [sorted(s) for s in labels]
        votes.append(choices)
    history = bench.verify_prior()
    refs = read_lines(live.ROOT / "runs/dev-v5/labels/references.jsonl")
    main = read_lines(live.PRIOR / "results/private/focused-parsed.jsonl")
    tallies = {}
    for (i, (kind, _)), v in zip(jobs, votes, strict=True):
        if refs[i]["status"] != "ok":
            continue
        gold, old_calls = ({c["location"] for c in a["calls"]} & {"b1", "b2"} for a in (refs[i], main[i]))
        missing = gold - old_calls
        subset = kind + ("-negative" if not gold else "-known" if not missing
                         else "-miss-" + "-".join(sorted(missing)))
        result = tallies.setdefault(subset, Counter())
        result["clips"] += 1
        for fmt in ("hanzi", "digits"):
            for mode, vote in v[fmt].items():
                result[f"{fmt}-{mode}-{vote or 'abstain'}"] += 1
        result["free-both-hit"] += bool(gold and all(set(x) == gold for x in v["free"]))
        result["free-any-floor"] += any(v["free"])
    summary = dict(split="dev", batches=history["batches"], inputs=len(jobs), model=info, groups=tallies,
                   code_sha256=sha256(Path(__file__)), probe_sha256=sha256(Path(probe.__file__)),
                   manifest_sha256=cn.DEV_SHA)
    outputs = dict(base=records, decisions=votes)
    if verify:
        require(old == summary and read_lines(dest / "private/decisions.jsonl") == votes, "Changed Base analysis")
    else:
        bench.publish(dest, summary, outputs)
    print(tallies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", default="dev-route-ac1")
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
