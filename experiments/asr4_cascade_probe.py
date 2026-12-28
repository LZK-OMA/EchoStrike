"""Score complete short utterances with Qwen, including competing non-floor words.

Diagnostic only. Recognition and the fixed-vocabulary comparison never consume
references. Every template is obtained from a guarded caption or a fixed lexicon.
"""
import argparse
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_cascade_common as common, asr4_cascade_decode as cascade
from experiments import asr4_floor_crosscheck as checks, asr4_route_eval as bench, asr4_route_decode as live
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


CONTEXTS = ("CS2 沙二 B1 B2 B点 B通 A小 A大 别 不要 比较",
            "CS2 沙二 B2 B1 B点 B通 A小 A大 别 不要 比较")
MODES = ("hanzi", "digits")


def template(text, ms):
    if not 0 < ms <= 1800 or re.search("[?？]", text):
        return
    role = checks.trial(text, ms)
    if role:
        return (*role, "", "")
    token = normalize(text)
    if token in ("b", "不要"):
        return "single-control", 1, "", ""
    repeated = re.fullmatch(r"(([\u3400-\u9fff1-5]{0,4})b([\u3400-\u9fff1-5]{0,4}))\1", token)
    if repeated and (repeated[2] or repeated[3]) and not re.match("[一二12]", repeated[3]):
        return "phrase", 2, repeated[2], repeated[3]


def words(task, digits):
    kind, n, left, right = task
    if kind in ("repeat", "quantity"):
        return checks.vocabulary(kind, n, digits)
    first = ["B1", "B2"] if digits else ["B一", "B二"]
    rest = ["B", "别", "不要", "比较", "B点", "B通", "A小", "A大"]
    if kind == "phrase":
        rest = ["B", "比", "逼", "哔", "必", "别", "B点", "B通"]
    return [(left + w + right) * n for w in [*first, *rest]]


def _setup(checkpoint):
    import torch
    from qwen_asr import Qwen3ASRModel
    name = live.short.MODELS[checkpoint]
    folder = live.ROOT / "models" / name
    assets = {p.name: sha256(p) for p in folder.iterdir() if p.suffix in (".json", ".txt", ".safetensors")}
    live.cn.check_weights(name, assets)
    require(assets == read_json(live.trio.LOCK)["models"][checkpoint]["weights"]
            and torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need pinned GPU model")
    start = perf_counter()
    net = Qwen3ASRModel.from_pretrained(str(folder.resolve()), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", max_inference_batch_size=12, max_new_tokens=96,
        local_files_only=True, use_safetensors=True)
    net.model.eval()
    torch.cuda.synchronize()
    return net, dict(model=name, weights=assets, torch=torch.__version__, device=torch.cuda.get_device_name(),
                     load_s=perf_counter() - start)


def _score(net, wave, context, options):
    """Teacher-forced log probability including the end token, excluding prompt and pad."""
    import torch
    tokenizer = net.processor.tokenizer
    prefix = net._build_text_prompt(context=context, force_language="Chinese")
    batch = net.processor(text=[prefix], audio=[wave], return_tensors="pt", padding=True)
    batch = batch.to(net.model.device).to(net.model.dtype)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    require(end == 151645, "Unexpected stop token")
    targets = [tokenizer.encode(w, add_special_tokens=False) + [end] for w in options]
    width = max(map(len, targets))
    ids = torch.tensor([v + [end] * (width-len(v)) for v in targets], device=net.model.device)
    lengths = torch.tensor([len(v) for v in targets], device=net.model.device)
    mask = torch.arange(width, device=net.model.device)[None] < lengths[:, None]
    inputs = {k: v.repeat(len(options), *([1] * (v.ndim-1))) for k, v in batch.items()}
    inputs["input_ids"] = torch.cat([inputs["input_ids"], ids[:, :-1]], dim=1)
    attention = inputs["attention_mask"]
    inputs["attention_mask"] = torch.cat([attention, mask[:, :-1].to(attention.dtype)], dim=1)
    logits = net.model.thinker(**inputs, use_cache=False, return_dict=True).logits[:, -width:]
    selected = logits.float().log_softmax(-1).gather(-1, ids[:, :, None]).squeeze(-1)
    return (selected * mask).sum(1).tolist()


def compare(captions, prior, margin=2.):
    values, quiet = np.asarray(captions, float), np.asarray(prior, float)
    if (values.shape != (2, 10) or quiet.shape != values.shape or not np.isfinite(values).all()
            or not np.isfinite(quiet).all() or not np.isfinite(margin) or margin < 0):
        raise ValueError("Bad scores")
    lift = values - quiet
    best = int(lift[0, :2].argmax())
    gap = float((lift[:, best] - lift[:, 1-best]).min())
    others = float((lift[:, best] - lift[:, 2:].max(axis=1)).min())
    label = ""
    if gap >= margin and (values[:, best] > values[:, 1-best]).all() and lift[:, best].min() > 0:
        label = ("b1", "b2")[best]
    return dict(two=label, ten=label if others > 0 else "", gap=gap, advantage=others)


def repeat_primary(folder, checkpoint, rows, waves, model, info):
    """Charge a fresh reference stream to both arms, outside the independent probe."""
    import torch
    key = "q17-team" if checkpoint == "q17" else "q06-terms"
    context, transform, size, guard = live.settings(key)
    require(transform == "original" and size == 12 and guard, "Unexpected primary settings")
    dest = folder / ("primary-" + checkpoint)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)

    def transcribe(batch, prompt):
        with torch.inference_mode():
            answers = model.transcribe(audio=[(w, 16000) for w in batch], context=prompt,
                                       language="Chinese", return_time_stamps=False)
        return [r.text.strip() for r in answers]

    texts, timing = live.cn.measure(waves, transcribe, context, size, torch.cuda, guard=guard)
    outputs = [dict(**{k: b[k] for k in IDENTITY}, raw_text=t) for b, t in zip(rows, texts, strict=True)]
    params = dict(**info, **timing, context=context, transform=transform, precision="bf16",
                  max_new_tokens=96, attention="sdpa", preprocess_s=0., elapsed_s=timing["median_s"])
    data = dict(split="dev", batches=["01", "02", "04"], manifest_sha256=live.cn.DEV_SHA, key=key,
                settings=params, code_sha256=sha256(Path(__file__)))
    bench.publish(dest, data, {"primary": outputs})
    print(key, timing["median_s"], flush=True)


def primary_record(name, checkpoint):
    dest = common.root(name) / ("primary-" + checkpoint)
    data = read_json(dest / "summary.json")
    key = "q17-team" if checkpoint == "q17" else "q06-terms"
    require(data["split"] == "dev" and data["batches"] == ["01", "02", "04"] and data["key"] == key
            and data["manifest_sha256"] == live.cn.DEV_SHA and data["code_sha256"] == sha256(Path(__file__)),
            "Wrong primary record")
    bench._validate_settings(key, data["settings"], read_json(live.trio.LOCK)["models"], {})
    rows = read_lines(dest / "private/primary.jsonl")
    anchor, _ = live.routing_inputs()
    bench.align(anchor, list(range(len(anchor))), rows)
    return rows, data["settings"]


def recognize(name, checkpoint, rows, tasks):
    import torch
    waves = common.samples(rows)
    model, info = _setup(checkpoint)
    output = []
    if (common.root(name) / ("primary-" + checkpoint)).exists():
        primary_record(name, checkpoint)
    else:
        repeat_primary(common.root(name), checkpoint, rows, waves, model, info)
    model.max_new_tokens = 48

    def score(wave, task):
        return {key: [_score(model, wave, context, words(task, key == "digits")) for context in CONTEXTS]
                for key in MODES}

    with torch.inference_mode():
        quiet = np.zeros(16000, dtype=np.float32)
        _score(model, quiet, CONTEXTS[0], words(tasks[0][1], False))
        torch.cuda.synchronize()
        start = perf_counter()
        priors = {task: score(quiet, task) for task in sorted(set(t for _, t in tasks))}
        for i, task in tasks:
            free = [model.transcribe(audio=[(waves[i], 16000)], context=ctx, language="Chinese",
                                     return_time_stamps=False)[0].text.strip() for ctx in CONTEXTS]
            found = score(waves[i], task)
            output.append(dict(**{k: rows[i][k] for k in IDENTITY}, free=free, task=list(task),
                               scores=found, prior=priors[task]))
            print(checkpoint, len(output), "/", len(tasks), flush=True)
        torch.cuda.synchronize()
        info["elapsed_s"] = perf_counter() - start
    return output, info


def run(name, checkpoint, verify=False):
    dest = common.root(name) / ("probe-" + checkpoint)
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    rows = cascade.primary(name)
    tasks = [(i, t) for i, r in enumerate(rows) if (t := template(r["text"], r["duration_ms"]))]
    if verify:
        primary_record(name, checkpoint)
        saved = read_json(dest / "summary.json")
        raw, info = read_lines(dest / "private/raw.jsonl"), saved["model"]
        require(info["model"] == live.short.MODELS[checkpoint] and 0 < info["elapsed_s"] < float("inf")
                and info["weights"] == read_json(live.trio.LOCK)["models"][checkpoint]["weights"],
                "Changed recognition metadata")
    else:
        raw, info = recognize(name, checkpoint, rows, tasks)
    votes = []
    for (i, task), result in zip(tasks, raw, strict=True):
        require(all(rows[i][k] == result[k] for k in IDENTITY) and tuple(result["task"]) == task
                and len(result["free"]) == 2 and all(isinstance(x, str) for x in result["free"]),
                "Probe identity mismatch")
        votes.append({k: compare(result["scores"][k], result["prior"][k]) for k in MODES})
    summary = dict(version=1, split="dev", batches=["01", "02", "04"], inputs=len(tasks), model=info,
                   code_sha256=sha256(Path(__file__)), manifest_sha256=live.cn.DEV_SHA, prior_sha256=common.PRIOR)
    if verify:
        require(saved == summary and votes == read_lines(dest / "private/votes.jsonl"), "Probe replay drift")
    else:
        bench.publish(dest, summary, dict(raw=raw, votes=votes))
    print(checkpoint, len(votes), "complete probes", info["elapsed_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", default=common.NAME)
    parser.add_argument("--checkpoint", choices=("q06", "q17"), required=True)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
