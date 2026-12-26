"""Offline Chinese ASR comparison. Only the original development split is eligible."""
import argparse
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from experiments.asr4_data import split_rows
from experiments.prepare_asr4 import sha256
from src.asr.prompt import map_prompt
from src.asr.whisper import excessive_prompt_text
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY, CallParser, _normalize

DEV_SHA = "3b386f83c451381907a83e9d956223024c16dce45ca7cffc622b6351f03a6b55"
DICTIONARY_SHA = "1018baff83515c619898dbce4a12aefa7d2d752d2e18f97cf1c4bc3fbcc7f6da"
QWEN = ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B")
SENSE = "SenseVoiceSmall-int8"
LEXICON = CallParser()
WEIGHTS = {
    QWEN[0]: {
        "model.safetensors": "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
    },
    QWEN[1]: {
        "model-00001-of-00002.safetensors": "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
        "model-00002-of-00002.safetensors": "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
    },
    SENSE: {
        "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    },
}


def check_weights(model, hashes):
    actual = {k: v for k, v in hashes.items() if k.endswith((".safetensors", ".onnx")) or k == "tokens.txt"}
    if actual != WEIGHTS[model]:
        raise ValueError(f"Wrong checkpoint for {model}")


def load_dev(dataset):
    if sha256(dataset / "dev.jsonl") != DEV_SHA:
        raise ValueError("Expected the frozen development manifest")
    rows = split_rows(dataset, "dev")
    if len(rows) != 435 or any(r["split"] != "dev" or r["round"] == 1 or r["round"] % 3 == 0
                               for r in rows):
        raise ValueError("Unexpected development rounds or clip count")
    waves = []
    for r in rows:
        path = dataset / r["audio"]
        if sha256(path) != r["sha256"]:
            raise ValueError("Changed development waveform")
        wave, rate = sf.read(path, dtype="float32")
        if (rate != 16000 or wave.ndim != 1 or not np.isfinite(wave).all()
                or abs(len(wave) - (r["end_ms"] - r["start_ms"]) * 16) > 1):
            raise ValueError("Invalid development waveform")
        waves.append(wave)
    return rows, waves


def context(variant):
    if variant == "plain":
        return ""
    if variant == "map":
        return map_prompt(DICTIONARY)
    if variant == "terms":
        return " ".join(p["name"] for p in read_json(DICTIONARY)["locations"])
    if variant == "team":
        # One fixed vocabulary for every clip, with local aliases and generic
        # gameplay terms. Never supply a whole example claim or a target count.
        names = [p["name"] for p in read_json(DICTIONARY)["locations"]]
        aliases = ["小道", "B洞", "匪口", "平台", "后花", "Xbox", "A点", "B点"]
        gear = ["狙", "大狙", "AK", "AWP", "包匪", "架枪", "残血", "一滴", "下包", "回防"]
        return " ".join(["CS2", "沙二", *names, *aliases, *gear])
    raise ValueError("Unexpected context")


def backend(model, directory, batch_size):
    if model == SENSE:
        import sherpa_onnx

        weights = directory / "model.int8.onnx"
        tokens = directory / "tokens.txt"
        hashes = {p.name: sha256(p) for p in (weights, tokens)}
        check_weights(model, hashes)
        start = perf_counter()
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(weights), tokens=str(tokens), language="zh", use_itn=False,
            num_threads=4, provider="cpu")
        info = dict(load_s=perf_counter() - start, weights=hashes, precision="int8",
                    package=version("sherpa-onnx"), device="cpu", threads=4, itn=False)

        def recognize(batch, prompt):
            if prompt:
                raise ValueError("SenseVoice uses plain input")
            streams = [recognizer.create_stream() for _ in batch]
            for s, wave in zip(streams, batch, strict=True):
                s.accept_waveform(16000, wave)
            recognizer.decode_streams(streams)
            return [s.result.text.strip() for s in streams]

        return recognize, info, None
    if model not in QWEN or directory.name != model:
        raise ValueError("Use a local directory named after the Qwen checkpoint")
    # Use the local Transformers backend with no network fallback or remote model code.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This comparison requires BF16 on a local CUDA device")
    hashes = {p.name: sha256(p) for p in sorted(directory.iterdir())
              if p.is_file() and p.suffix in (".safetensors", ".json", ".txt")}
    check_weights(model, hashes)
    start = perf_counter()
    qwen = Qwen3ASRModel.from_pretrained(
        str(directory.resolve()), dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=batch_size, max_new_tokens=96,
        attn_implementation="sdpa", local_files_only=True, use_safetensors=True)
    torch.cuda.synchronize()
    info = dict(load_s=perf_counter() - start, weights=hashes, precision="bf16",
                package=version("qwen-asr"), torch=torch.__version__, transformers=version("transformers"),
                device=torch.cuda.get_device_name(), max_new_tokens=96, attention="sdpa")

    def recognize(batch, prompt):
        with torch.inference_mode():
            result = qwen.transcribe(audio=[(wave, 16000) for wave in batch],
                                     context=prompt, language="Chinese", return_time_stamps=False)
        return [r.text.strip() for r in result]

    return recognize, info, torch.cuda


def echo(text, duration_ms):
    """A clipped word list can be shorter than the original length guard."""
    if excessive_prompt_text(text, duration_ms):
        return True
    names = {LEXICON.aliases[m[0]] for m in LEXICON.locations.finditer(_normalize(text))}
    return len(names) >= 5


def measure(waves, recognize, prompt, batch_size, cuda, guard=False):
    # Each clip has its own input, including in a padded batch. Preserve manifest order.
    recognize(waves[:1], prompt)
    if cuda:
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
    texts, retries = [], []
    start = perf_counter()
    for offset in range(0, len(waves), batch_size):
        batch = waves[offset:offset + batch_size]
        result = recognize(batch, prompt)
        if len(result) != len(batch) or any(not isinstance(t, str) for t in result):
            raise ValueError("Incompatible recognition output")
        if guard:
            retries.extend(offset + j for j, (t, wave) in enumerate(zip(result, batch))
                           if echo(t, round(len(wave) / 16)))
        texts.extend(result)
        if len(texts) // 50 != offset // 50:
            print(f"{len(texts)}/{len(waves)}", flush=True)
    for start_at in range(0, len(retries), batch_size):
        indices = retries[start_at:start_at + batch_size]
        fallback = recognize([waves[i] for i in indices], "")
        for i, text in zip(indices, fallback, strict=True):
            if not isinstance(text, str):
                raise ValueError("Incompatible fallback")
            texts[i] = text
    if cuda:
        cuda.synchronize()
    elapsed = perf_counter() - start
    return texts, dict(median_s=elapsed, audio_s=sum(map(len, waves)) / 16000,
                       peak_allocated_mib=cuda.max_memory_allocated() / 1024**2 if cuda else None,
                       empty=sum(not t for t in texts), batch_size=batch_size, repeats=1,
                       guard="length-or-list-v1" if guard else None, retries=len(retries))


def run(dataset, model, directory, variants, batch_size, output):
    if batch_size < 1 or not variants or len(set(variants)) != len(variants):
        raise ValueError("Expected a positive batch size and distinct variants")
    if model == SENSE and variants != ["plain"]:
        raise ValueError("SenseVoice uses plain input")
    if "guard-plain" in variants:
        raise ValueError("The guard requires a prompt")
    if sha256(DICTIONARY) != DICTIONARY_SHA:
        raise ValueError("Expected the original map glossary")
    hints = {variant: context(variant.removeprefix("guard-")) for variant in variants}
    files = {v: output / f"{model}-{v}.json" for v in variants}
    for file in files.values():
        if file.exists() or file.is_symlink():
            raise FileExistsError(file)
    rows, waves = load_dev(dataset)
    print(f"Loading {model} for {len(rows)} development clips", flush=True)
    recognize, info, cuda = backend(model, directory, batch_size)
    output.mkdir(parents=True, exist_ok=True)
    for variant, prompt in hints.items():
        print(model, variant, flush=True)
        texts, timing = measure(waves, recognize, prompt, batch_size, cuda, variant.startswith("guard-"))
        summary = dict(split="dev", manifest_sha256=DEV_SHA, dictionary_sha256=DICTIONARY_SHA,
                       model=model, variant=variant, context=prompt, language="zh", **info, **timing)
        clips = [dict(match=r["match"], id=r["id"], sha256=r["sha256"], raw_text=text,
                      duration_ms=r["end_ms"] - r["start_ms"]) for r, text in zip(rows, texts, strict=True)]
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            cache = Path(tmp) / "sealed.json"
            cache.write_text(json.dumps(dict(summary=summary, clips=clips), ensure_ascii=False,
                                        allow_nan=False) + "\n", encoding="utf8")
            cache.rename(files[variant])
        print(files[variant].name, timing, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", choices=[*QWEN, SENSE], required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=[
        "plain", "map", "terms", "team", "guard-terms", "guard-team", "guard-map"], default=["plain"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
