"""Frozen addendum for one held-out run. No independent test entry point."""
import gc
import json
import math
import os
import tempfile
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from experiments import asr4_challenger as chinese
from experiments.asr4_data import split_rows
from experiments.asr4_select import select_clips
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


PROJECT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name("asr4_trio_plan.json")
ORDER = ["Qwen3-ASR-1.7B-guard-team", "Qwen3-ASR-0.6B-guard-terms", "Whisper-small-E"]
KEYS = ("q17", "q06")
ROWS = ("q17", "qwen", "trio")


def frozen(root, original_sha):
    """Require identical repository and private copies of the pre-test decision."""
    dev = root / "runs/dev-cn1"
    digest = sha256(LOCK)
    if sha256(dev / "trio-plan.json") != digest:
        raise ValueError("Trio plan changed since the development freeze")
    plan = read_json(LOCK)
    if (plan["whisper_plan_sha256"] != original_sha or plan["order"] != ORDER
            or plan["primary"] != "trio" or set(plan["models"]) != set(KEYS)):
        raise ValueError("Wrong trio source order, primary or Whisper plan")
    for folder, section in ((PROJECT, "source_sha256"), (root / "runs", "development_sha256")):
        for name, expected in plan[section].items():
            if sha256(folder / name) != expected:
                raise ValueError(f"Trio dependency changed: {name}")
    for key, name, hint in zip(KEYS, ORDER[:2], ("team", "terms"), strict=True):
        info = plan["models"][key]
        if (f"{info['model']}-{info['variant']}" != name or info["context"] != chinese.context(hint)
                or info["guard"] != "length-or-list-v1" or info["batch_size"] != 12
                or info["language"] != "zh" or info["repeats"] != 1 or info["precision"] != "bf16"
                or info["dictionary_sha256"] != chinese.DICTIONARY_SHA):
            raise ValueError(f"Wrong trio settings: {key}")
        chinese.check_weights(info["model"], info["weights"])
    return plan, digest


def readiness(plan, directory):
    """Disk-only check. No torch import or access to test audio or labels."""
    checks = {}
    mismatches = []
    for package, expected in plan["packages"].items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != expected:
            mismatches.append(f"{package}=={expected}")
    checks["trio_runtime"] = not mismatches
    for key in KEYS:
        config = plan["models"][key]
        path = directory / config["model"]
        files = (p for p in path.iterdir() if p.is_file()) if path.is_dir() else ()
        actual = {p.name: sha256(p) for p in files if p.suffix in (".safetensors", ".txt", ".json")}
        checks[config["model"]] = actual == config["weights"]
    return checks, mismatches


def environment():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from qwen_asr import Qwen3ASRModel

    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
            or not callable(Qwen3ASRModel.from_pretrained)):
        raise RuntimeError("The frozen Qwen comparison requires BF16 and local Transformers inference")


def _release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _identity(row):
    return dict(match=row["match"], id=row["id"], sha256=row["sha256"],
                duration_ms=row["end_ms"] - row["start_ms"])


def _audio(dataset, rows):
    waves = []
    for r in rows:
        path = dataset / r["audio"]
        if sha256(path) != r["sha256"]:
            raise ValueError("Held-out waveform changed")
        samples, rate = sf.read(path, dtype="float32")
        if (samples.ndim != 1 or rate != 16000 or not np.isfinite(samples).all()
                or abs(len(samples) - 16 * (r["end_ms"] - r["start_ms"])) > 1):
            raise ValueError("Incompatible held-out waveform")
        waves.append(samples)
    return waves


def _validate(cache, rows, manifest, config):
    info = cache["summary"]
    expected = dict(**config, split="test", manifest_sha256=manifest)
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong test cache: {config['model']}")
    if (type(info["retries"]) is not int or not 0 <= info["retries"] <= len(rows)
            or info["empty"] != sum(not c["raw_text"] for c in cache["clips"])
            or not all(type(info[k]) in (int, float) and math.isfinite(info[k]) and info[k] > 0
                       for k in ("median_s", "audio_s", "peak_allocated_mib"))
            or not math.isfinite(info["load_s"]) or info["load_s"] < 0
            or abs(info["audio_s"] - sum(r["end_ms"] - r["start_ms"] for r in rows) / 1000)
               > len(rows) / 16000):
        raise ValueError("Invalid Qwen timing or retry count")
    for row, clip in zip(rows, cache["clips"], strict=True):
        if (not isinstance(clip["raw_text"], str)
                or any(clip[k] != v for k, v in _identity(row).items())):
            raise ValueError("Mismatched Qwen test clips")


def decode(dataset, rows, manifest, config, directory, output):
    """Decode one source. Only the audio list is passed to the recognizer."""
    waves = _audio(dataset, rows)
    model, batch = config["model"], config["batch_size"]
    _release()
    try:
        recognize, info, cuda = chinese.backend(model, directory / model, batch)
        if any(config.get(k) != v for k, v in info.items() if k != "load_s"):
            raise ValueError("Qwen assets or inference environment changed")
        try:
            texts, timing = chinese.measure(waves, recognize, config["context"], batch, cuda, guard=True)
        finally:
            del recognize
    finally:
        _release()
    summary = dict(split="test", manifest_sha256=manifest, model=model, variant=config["variant"],
                   context=config["context"], dictionary_sha256=chinese.DICTIONARY_SHA, language="zh",
                   **info, **timing)
    cache = dict(summary=summary, clips=[dict(**_identity(r), raw_text=t)
                                       for r, t in zip(rows, texts, strict=True)])
    _validate(cache, rows, manifest, config)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "cache.json"
        staged.write_text(json.dumps(cache, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
        staged.rename(output)


def _select(sources, output):
    """Write all three prefixes together, with no reference labels in scope."""
    engine = Corrector()
    times = dict(audio_s=sources[0]["summary"]["audio_s"], selection_s={},
                 decode_s={k: s["summary"]["median_s"]
                           for k, s in zip((*KEYS, "whisper"), sources, strict=True)})
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "predictions"
        staged.mkdir()
        for n, name in enumerate(ROWS, 1):
            clips = [s["clips"] for s in sources[:n]]
            start = perf_counter()
            chosen = list(select_clips(clips, ORDER[:n], engine))
            times["selection_s"][name] = perf_counter() - start
            write_jsonl(staged / f"{name}.jsonl", chosen)
        (staged / "timing.json").write_text(json.dumps(times, indent=2, allow_nan=False) + "\n", encoding="utf8")
        staged.rename(output)


def stages(step, dataset, run, base, plan, directory):
    """Resume each GPU pass separately. Recheck skipped caches before selection."""
    manifest = base["test_manifest_sha256"]
    if sha256(dataset / "test.jsonl") != manifest:
        raise ValueError("Changed held-out manifest")
    rows = split_rows(dataset, "test")
    if len(rows) != sum(base["test_batches"].values()) or sorted({r["round"] for r in rows}) != base["test_rounds"]:
        raise ValueError("Unexpected test coverage")
    sources = []
    for key in KEYS:
        name = f"qwen/{key}.json"
        config = plan["models"][key]
        step(name, decode, dataset=dataset, rows=rows, manifest=manifest, config=config,
             directory=directory, output=run / name)
        result = read_json(run / name)
        _validate(result, rows, manifest, config)
        sources.append(result)
    # The original scorer already verified every real retry against paired A and B.
    sources.append(read_json(run / "E/small.json"))
    step("trio", _select, sources=sources, output=run / "trio")
