"""Verify the development-only inputs for the short-call supplement."""
import math
from pathlib import Path

from experiments import asr4_challenger as cn, asr4_short_decode as qwen
from experiments import asr4_short_whisper as whisper, asr4_short_repeat as repeat
from experiments import asr4_team_eval as team, asr4_trio as trio
from experiments.asr4_challenger_score import IDENTITY, WHISPER, require
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


ROOT = qwen.ROOT
PLAN = Path(__file__).with_name("asr4_short_plan.json")
TEAM_SUMMARY = "f641d5899703e351b3927505c94c9fed6e4ad7bd179b60577a3bca23795a852f"
TEAM_PLAN = "7d4a88898ed35d47b7039f6bd0b0e220a75326e7edfc097f347fb54c2371aada"
GUARDED = "6e85934073fe984f98ee1469c3e5579e70c1039ebc2bfbf9baa5388128960b92"
CACHED = ("q17-terms", "q06-map", "turbo")
QWEN = ("q06-compact", "q06-pad", "q06-slow", "q06-spoken", "q17-compact", "q17-terms-pad")
WHISPER_NEW = ("turbo-map", "turbo-floor", "small-map", "small-floor")
REPEAT = tuple("q06-" + name for name in repeat.PROBES)
NEW = QWEN + WHISPER_NEW + REPEAT


def replay():
    folder = ROOT / "runs/dev-team-v1"
    require(sha256(team.PLAN) == sha256(folder / "team-plan.json") == TEAM_PLAN
            and sha256(folder / "summary.json") == TEAM_SUMMARY
            and sha256(folder / "private/guarded.jsonl") == GUARDED, "Team development record changed")
    data, rows, _ = team._summary(ROOT, True)
    require(len(data["controls"]) == 25 and data == read_json(folder / "summary.json"),
            "Original matrix or team scores changed")
    for name, clips in rows.items():
        require(clips == read_lines(folder / "private" / f"{name}.jsonl"), f"Changed team captions: {name}")
    return data, rows


def _align(anchor, clips):
    for a, b in zip(anchor, clips, strict=True):
        require(b.get("split", "dev") == "dev" and all(a[k] == b.get(k) for k in IDENTITY)
                and isinstance(b.get("raw_text"), str), "Changed development audio, order or text type")


def _check(key, cache, anchor, models, weights):
    info, clips = cache["summary"], cache["clips"]
    model, variant = key.split("-", 1)
    _align(anchor, clips)
    expected = dict(split="dev", manifest_sha256=cn.DEV_SHA, dictionary_sha256=cn.DICTIONARY_SHA,
                    variant=variant, language="zh", repeats=1)
    if key in WHISPER_NEW:
        path = whisper.CHECKPOINTS[model]
        module = whisper
        expected.update(model=path.stem, weights={path.name: weights[path.stem]}, precision="fp16",
                        transform="original", context=whisper.PROMPTS[variant], batch_size=8,
                        sample_len=48, temperature=0, without_timestamps=True)
    else:
        if key in REPEAT:
            module = repeat
            prompt = repeat.PROBES[variant]
            mode = "repeat" if variant == "repeat" else "original"
        else:
            module = qwen
            vocab, mode = qwen.SETTINGS[variant]
            prompt = qwen.CONTEXTS[vocab]
        expected.update(model=qwen.MODELS[model], weights=models[model]["weights"], precision="bf16",
                        transform=mode, context=prompt, batch_size=24 if model == "q06" else 12,
                        max_new_tokens=96, attention="sdpa", guard="length-or-list-v1")
    expected.update(decoder_sha256=sha256(Path(module.__file__)))
    require(all(info.get(k) == val for k, val in expected.items()), f"Unexpected decoder settings for {key}")
    require(abs(info["original_audio_s"] - sum(r["duration_ms"] for r in anchor) / 1000) <= len(anchor) / 16000
            and math.isfinite(info["median_s"]) and info["median_s"] > 0
            and 0 <= info["retries"] <= len(anchor), f"Bad timing or retry count for {key}")


def _check_repeat(data, singles, digest):
    require(data["summary"]["fallback_sha256"] == digest, "Changed repetition fallback")
    for clip, single in zip(data["clips"], singles, strict=True):
        require((clip["raw_text"], clip["repeated"]) == repeat.recover(
            clip["pair_text"], single["raw_text"], clip["duration_ms"]), "Repetition postprocessing drift")
    require(sum(r["repeated"] for r in data["clips"]) == data["summary"]["recovered"],
            "Repetition total changed")


def load(name, anchor):
    folder = qwen.cache_dir(name)
    runs = ROOT / "runs"
    legacy = read_json(team.PLAN)["extra_development_caches"]
    inputs = {}
    digests = {}
    for alias, key in zip(CACHED[:2], ("Qwen3-ASR-1.7B-guard-terms", "Qwen3-ASR-0.6B-map"), strict=True):
        path = runs / "dev-cn1/cache" / (key + ".json")
        digests[alias] = sha256(path)
        require(digests[alias] == legacy[key], "Unexpected old Qwen captions")
        inputs[alias] = read_json(path)["clips"]
    path = runs / "dev-v4/verified/large-v3-turbo-E.jsonl"
    digests["turbo"] = sha256(path)
    require(digests["turbo"] == WHISPER["large-v3-turbo", "E"], "Changed Turbo E")
    inputs["turbo"] = read_lines(path)
    for rows in inputs.values():
        _align(anchor, rows)

    models = read_json(trio.LOCK)["models"]
    weights = read_json(runs / "dev-v4/test-plan.json")["checkpoints"]
    metadata = {}
    for key in NEW:
        path = folder / (key + ".json")
        digests[key] = sha256(path)
        cache = read_json(path)
        _check(key, cache, anchor, models, weights)
        if key == "q06-repeat":
            _check_repeat(cache, inputs["q06-digits"], digests["q06-digits"])
        inputs[key] = cache["clips"]
        metadata[key] = cache["summary"]
    return inputs, digests, metadata
