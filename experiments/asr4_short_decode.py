"""Local Qwen passes for short Mandarin callouts. Development audio only."""
import argparse
import json
import re
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from experiments import asr4_challenger as cn
from experiments.prepare_asr4 import sha256
from src.nlu.parser import DICTIONARY


ROOT = Path(__file__).resolve().parents[1] / "outputs/ASR4-Dust2"
MODELS = {"q06": cn.QWEN[0], "q17": cn.QWEN[1]}
# The same vocabulary is supplied for every clip, without examples or counts.
COMPACT = "CS2 沙二 B1 B2 B1层 B2层 B通 B洞 B门 B小 B包点 A大 A小 A门 A包点 小道 警家 中门 中路 匪口 沙地 L位 狙"
CONTEXTS = {
    "compact": COMPACT,
    "spoken": "CS2 沙二游戏报点，地点有B1、B2、B一层、B二层、B通、B门、B包点、A大、A小、A门、小道、中路、中门、警家、沙地、L位。",
    "terms": cn.context("terms"),
    "team": cn.context("team"),
}
# Each setting changes at most the waveform and the fixed vocabulary.
SETTINGS = {
    "compact": ("compact", "original"),
    "spoken": ("spoken", "original"),
    "pad": ("compact", "pad"),
    "slow": ("compact", "slow"),
    "terms-pad": ("terms", "pad"),
    "team-pad": ("team", "pad"),
}


def transform(wave, mode):
    """No neighbouring audio. Keep the original duration for identity and scoring."""
    if mode == "original":
        return wave
    if mode == "slow":
        wave = resample_poly(wave, 10, 9).astype(np.float32)
    elif mode != "pad":
        raise ValueError("Unknown waveform transform")
    return np.pad(wave, (2560, 3840))  # 160 ms leading and 240 ms trailing silence


def cache_dir(name):
    if not re.fullmatch(r"dev-short-[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Use a dev-short-* directory")
    return ROOT / "runs" / name / "cache"


def run(name, model, variants, batch_size):
    if not variants or len(set(variants)) != len(variants) or not 1 <= batch_size <= 32:
        raise ValueError("Invalid variants or batch size")
    output = cache_dir(name)
    paths = {v: output / f"{model}-{v}.json" for v in variants}
    for target in paths.values():
        if target.is_symlink() or target.exists():
            raise FileExistsError(target)
    if sha256(DICTIONARY) != cn.DICTIONARY_SHA:
        raise ValueError("Unexpected glossary")
    rows, waves = cn.load_dev(ROOT / "dataset")
    checkpoint = MODELS[model]
    print(f"Loading {checkpoint} for {len(rows)} development clips", flush=True)
    recognize, info, cuda = cn.backend(checkpoint, ROOT / "models" / checkpoint, batch_size)
    output.mkdir(parents=True, exist_ok=True)
    for variant, target in paths.items():
        vocab, mode = SETTINGS[variant]
        print(model, variant, flush=True)
        start = perf_counter()
        inputs = [transform(wave, mode) for wave in waves]
        preprocessing = perf_counter() - start
        texts, timing = cn.measure(inputs, recognize, CONTEXTS[vocab], batch_size, cuda, guard=True)
        summary = dict(split="dev", manifest_sha256=cn.DEV_SHA, dictionary_sha256=cn.DICTIONARY_SHA,
                       decoder_sha256=sha256(Path(__file__)), model=checkpoint, variant=variant,
                       language="zh", context=CONTEXTS[vocab], transform=mode, preprocess_s=preprocessing,
                       original_audio_s=sum(map(len, waves)) / 16000, **info, **timing)
        clips = [dict(match=r["match"], id=r["id"], sha256=r["sha256"], raw_text=t,
                      duration_ms=r["end_ms"] - r["start_ms"]) for r, t in zip(rows, texts, strict=True)]
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp) / "cache.json"
            staged.write_text(json.dumps(dict(summary=summary, clips=clips), ensure_ascii=False,
                                         allow_nan=False) + "\n", encoding="utf8")
            staged.rename(target)
        print(target.name, timing, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-short-v1")
    cli.add_argument("--model", required=True, choices=MODELS)
    cli.add_argument("--variants", required=True, nargs="+", choices=SETTINGS)
    cli.add_argument("--batch-size", type=int, default=12)
    run(**vars(cli.parse_args()))
