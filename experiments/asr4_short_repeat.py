"""Fixed site/floor vocabulary and a within-clip repetition probe on dev audio."""
import argparse
import json
import re
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_challenger as cn
from experiments.asr4_short_decode import ROOT, MODELS, cache_dir
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.nlu.parser import DICTIONARY


DIGITS = "CS2 沙二，B1、B2、B通、B门、B包、B小、A大、A小、中路、警家、斜坡、沙地、小道、X箱、L位。"
CONTRAST = "CS2 地图位置：B、B1、B2、B一、B二、B点、B洞、B门、B小、A、A大、A小、A点、警家、匪口、沙地、斜坡、小道、X箱、L位。"
PROBES = {"contrast": CONTRAST, "digits": DIGITS, "repeat": DIGITS}


def repeated(wave):
    return np.concatenate((wave, np.zeros(2880, dtype=wave.dtype), wave))


def recover(pair, fallback, duration_ms):
    """Keep a complete repeated unit only at an explicit punctuation boundary."""
    for cut in re.finditer(r"[，,。！!？?、；;.\n]+\s*", pair):
        left, right = pair[:cut.end()].strip(), pair[cut.end():].strip()
        if (normalize(left) and normalize(left) == normalize(right)
                and bool(re.search("[?？]", left)) == bool(re.search("[?？]", right))
                and not cn.echo(left, duration_ms)):
            return left, True
    return fallback, False


def run(name, model, batch_size):
    output = cache_dir(name)
    if not 1 <= batch_size <= 32 or sha256(DICTIONARY) != cn.DICTIONARY_SHA:
        raise ValueError("Invalid batch size or glossary")
    paths = {key: output / f"{model}-{key}.json" for key in PROBES}
    for target in paths.values():
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    rows, waves = cn.load_dev(ROOT / "dataset")
    checkpoint = MODELS[model]
    recognize, info, cuda = cn.backend(checkpoint, ROOT / "models" / checkpoint, batch_size)
    output.mkdir(parents=True, exist_ok=True)
    original = []
    for variant, prompt in PROBES.items():
        doubled = variant == "repeat"
        start = perf_counter()
        inputs = [repeated(w) for w in waves] if doubled else waves
        elapsed = perf_counter() - start
        print(variant, flush=True)
        decoded, timing = cn.measure(inputs, recognize, prompt, batch_size, cuda, guard=True)
        if variant == "digits":
            original = decoded
        clips = []
        for i, (row, text) in enumerate(zip(rows, decoded, strict=True)):
            duration = row["end_ms"] - row["start_ms"]
            clip = dict(match=row["match"], id=row["id"], sha256=row["sha256"], duration_ms=duration,
                        raw_text=text)
            if doubled:
                value, accepted = recover(text, original[i], duration)
                clip.update(pair_text=text, repeated=accepted, raw_text=value)
            clips.append(clip)
        summary = dict(split="dev", manifest_sha256=cn.DEV_SHA, dictionary_sha256=cn.DICTIONARY_SHA,
                       decoder_sha256=sha256(Path(__file__)), model=checkpoint, variant=variant, language="zh",
                       context=prompt, transform="repeat" if doubled else "original", preprocess_s=elapsed,
                       original_audio_s=sum(map(len, waves)) / 16000, **info, **timing)
        if doubled:
            summary.update(fallback_sha256=sha256(paths["digits"]), recovered=sum(c["repeated"] for c in clips))
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp) / "cache.json"
            staged.write_text(json.dumps(dict(summary=summary, clips=clips), ensure_ascii=False,
                                         allow_nan=False) + "\n", encoding="utf8")
            staged.rename(paths[variant])
        print(variant, timing, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-short-v1")
    cli.add_argument("--model", choices=MODELS, default="q06")
    cli.add_argument("--batch-size", type=int, default=24)
    run(**vars(cli.parse_args()))
