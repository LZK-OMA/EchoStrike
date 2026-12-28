"""Perturb repeated B-like inputs while keeping the original routing trigger fixed."""
import argparse
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from experiments import asr4_challenger as cn, asr4_floor_probe as probe
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_ctc import publish
from experiments.asr4_route_decode import ROOT, root_for, routing_inputs
from experiments.asr4_short_whisper import CHECKPOINTS
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256


TESTS = ("original", "half-gain", "louder", "pad", "slower", "faster")


def triggered(text):
    return bool(re.fullmatch(r"(b|比|哔|逼|别|不要|比较)\1{1,2}", normalize(text)))


def modify(wave, name):
    if name == "original":
        return wave
    if name == "half-gain":
        return wave * .5
    if name == "louder":
        return np.clip(wave * 1.5, -1., 1.)
    if name == "pad":
        return np.pad(wave, (1280, 1280))
    if name in ("slower", "faster"):
        return resample_poly(wave, 100, 95 if name == "slower" else 105)
    raise ValueError("Unknown acoustic perturbation")


def run(name):
    import torch
    import whisper
    torch.set_num_threads(1)
    path = root_for(name) / "acoustic"
    path.mkdir(parents=True, exist_ok=True)
    out = path / "stress-tiny.json"
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    weights = CHECKPOINTS["small"].with_name("tiny.pt")
    digest = sha256(weights)
    require(digest == whisper._MODELS["tiny"].split("/")[-2], "Unexpected Tiny checkpoint")
    guarded, _ = routing_inputs()
    rows, waves = cn.load_dev(ROOT / "dataset")
    selected = []
    for b, r, wave in zip(guarded, rows, waves, strict=True):
        require(all(b[k] == r[k] for k in ("match", "id", "sha256"))
                and b["duration_ms"] == r["end_ms"] - r["start_ms"], "Invalid dev input")
        if triggered(b["text"]) and probe.units(b["text"], b["duration_ms"]):
            selected.append((b, wave))
    model = whisper.load_model(str(weights), device="cpu").eval()
    enc = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")

    def encode(samples):
        x = whisper.log_mel_spectrogram(whisper.pad_or_trim(samples), n_mels=model.dims.n_mels)
        return model.encoder(x[None])

    def free(x, prompt):
        opt = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0., prompt=prompt,
                                      without_timestamps=True, fp16=False, sample_len=16)
        return whisper.decode(model, x, opt)[0].text.strip()

    result = []
    with torch.inference_mode():
        silence = encode(np.zeros(16000, dtype=np.float32))
        prior = {str(n): probe.inspect(model, enc, silence, n) for n in (2, 3)}
        start = perf_counter()
        for i, (b, wave) in enumerate(selected):
            n = probe.units(b["text"], b["duration_ms"])
            data = {}
            for treatment in TESTS:
                x = encode(modify(wave, treatment))
                data[treatment] = dict(scores=probe.inspect(model, enc, x, n),
                                       free=[free(x, context) for context in probe.FREE])
            result.append(dict(**{k: b[k] for k in IDENTITY}, n=n, trials=data))
            print(i + 1, "/", len(selected), "utterances", flush=True)
    elapsed = perf_counter() - start
    publish(out, result, model="tiny", weights=digest, tests=TESTS, elapsed_s=elapsed, prior=prior,
            probe_sha256=sha256(Path(probe.__file__)), source_sha256=sha256(Path(__file__)))
    print(out.name, elapsed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    run(**vars(cli.parse_args()))
