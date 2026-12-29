"""Batched local Whisper development probes with two fixed Mandarin glossaries."""
import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

from experiments import asr4_challenger as cn
from experiments.asr4_short_decode import ROOT, cache_dir
from experiments.asr4_test_run import _frozen
from experiments.prepare_asr4 import sha256


PROMPTS = {
    "map": "CS2 沙二，A大，A小，A门，B1，B2，B洞，B通，B门，B包点，警家，中路，中门，匪口，沙地，小道，狙。",
    "floor": "CS2 沙二，B1，B2，B1层，B2层，B门，B通，B包点，B小，A小，A大。",
}
CHECKPOINTS = {"small": ROOT.parents[3] / "hw3/models/small.pt",
               "turbo": Path.home() / "AppData/Local/EchoStrike/models/large-v3-turbo.pt"}


def _decode_batch(features, decode, prompt, durations):
    """Reject list echoes and length outliers using the original clip duration."""
    texts = decode(features, prompt)
    retry = [i for i, (text, ms) in enumerate(zip(texts, durations, strict=True)) if cn.echo(text, ms)]
    if retry:
        for i, text in zip(retry, decode(features[retry], ""), strict=True):
            texts[i] = text
    return texts, len(retry)


def run(name, checkpoint, batch_size):
    if not 1 <= batch_size <= 16:
        raise ValueError("Invalid Whisper batch size")
    folder = cache_dir(name)
    files = {key: folder / f"{checkpoint}-{key}.json" for key in PROMPTS}
    for target in files.values():
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    plan = _frozen(ROOT / "runs/dev-v4")
    weights = CHECKPOINTS[checkpoint]
    digest = sha256(weights)
    if digest != plan["checkpoints"][weights.stem]:
        raise ValueError("Whisper checkpoint changed")
    rows, waves = cn.load_dev(ROOT / "dataset")
    import torch
    import whisper

    start = perf_counter()
    model = whisper.load_model(str(weights), device="cuda")
    model.eval()
    torch.cuda.synchronize()
    load_s = perf_counter() - start

    def encode(batch):
        # Per-clip mel computation keeps the dynamic range independent.
        mels = [whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels,
                                            device="cuda") for wave in batch]
        return model.encoder(torch.stack(mels).half())

    def decode(features, prompt):
        options = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0.0,
                                          prompt=prompt or None, without_timestamps=True, fp16=True, sample_len=48)
        return [x.text.strip() for x in whisper.decode(model, features, options)]

    outputs = {key: [] for key in PROMPTS}
    retries = dict.fromkeys(PROMPTS, 0)
    elapsed = dict.fromkeys(PROMPTS, 0.0)
    encoder_s = 0.0
    with torch.inference_mode():
        decode(encode(waves[:1]), PROMPTS["map"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(rows), batch_size):
            batch = waves[offset:offset + batch_size]
            durations = [r["end_ms"] - r["start_ms"] for r in rows[offset:offset + batch_size]]
            start = perf_counter()
            features = encode(batch)
            torch.cuda.synchronize()
            encoder_s += perf_counter() - start
            for key, prompt in PROMPTS.items():
                start = perf_counter()
                texts, count = _decode_batch(features, decode, prompt, durations)
                torch.cuda.synchronize()
                elapsed[key] += perf_counter() - start
                retries[key] += count
                outputs[key].extend(texts)
            if (offset + len(batch)) // 100 != offset // 100:
                print(checkpoint, offset + len(batch), "/", len(rows), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    for key, target in files.items():
        summary = dict(split="dev", manifest_sha256=cn.DEV_SHA, dictionary_sha256=cn.DICTIONARY_SHA,
                       decoder_sha256=sha256(Path(__file__)), model=weights.stem, weights={weights.name: digest},
                       context=PROMPTS[key], language="zh", precision="fp16", batch_size=batch_size,
                       variant=key, transform="original", without_timestamps=True, sample_len=48,
                       temperature=0, torch=torch.__version__, package=whisper.__version__,
                       device=torch.cuda.get_device_name(), load_s=load_s, shared_encoder_s=encoder_s,
                       decoder_s=elapsed[key], median_s=encoder_s + elapsed[key], repeats=1,
                       original_audio_s=sum(map(len, waves)) / 16000, retries=retries[key],
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2)
        clips = [dict(match=r["match"], id=r["id"], sha256=r["sha256"], raw_text=t,
                      duration_ms=r["end_ms"] - r["start_ms"])
                 for r, t in zip(rows, outputs[key], strict=True)]
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "cache.json"
            staged.write_text(json.dumps(dict(summary=summary, clips=clips), ensure_ascii=False,
                                         allow_nan=False) + "\n", encoding="utf8")
            staged.rename(target)
        print(target.name, summary["median_s"], "s", retries[key], "retries", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-short-v1")
    cli.add_argument("--checkpoint", choices=CHECKPOINTS, required=True)
    cli.add_argument("--batch-size", default=8, type=int)
    run(**vars(cli.parse_args()))
