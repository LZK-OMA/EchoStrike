"""Independent SenseVoice frame-level probes on likely B utterances in development."""
import argparse
import json
import re
import tempfile
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from experiments import asr4_challenger as cn
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_route_decode import ROOT, PRIOR, root_for, routing_inputs
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.correction.phonetics import syllables


SPEEDS = (100, 94, 106, 80, 125)
_LABIAL = re.compile(r"(?:b(?:i|ie|iao|ian|ing)|di|pi)[1-5]?")


def eligible(primary):
    """A loose onset trigger. No labels, player identity or other utterances."""
    text = normalize(primary)
    return "b" in text or "不要" in text or any(_LABIAL.fullmatch(x) for x in syllables(text))


def inputs():
    base, _ = routing_inputs()
    rows, waves = cn.load_dev(ROOT / "dataset")
    for r, b in zip(rows, base, strict=True):
        require(all(r[k] == b[k] for k in ("id", "match", "sha256"))
                and r["end_ms"] - r["start_ms"] == b["duration_ms"], "Unexpected input order")
    return [(dict((k, b[k]) for k in IDENTITY), w) for b, w in zip(base, waves, strict=True)
            if eligible(b["text"])]


def filters():
    def mel(x):
        return 1127 * np.log1p(x / 700)
    freq = mel(np.linspace(0, 8000, 257))
    edges = np.linspace(mel(20), mel(8000), 82)
    return np.maximum(0, 1 - np.abs(freq[:, None] - edges[1:-1]) / (edges[1] - edges[0]))


_BANK = filters()
_WINDOW = np.hanning(400) ** .85


def features(samples, mu, inv):
    """25 ms windows, 10 ms hop, 80 log bands, seven frames stacked every six."""
    frames = np.lib.stride_tricks.sliding_window_view(samples * 32768., 400)[::160].copy()
    frames -= frames.mean(1, keepdims=True)
    frames -= .97 * np.c_[frames[:, 0], frames[:, :-1]]
    spectrum = abs(np.fft.rfft(frames * _WINDOW, n=512)) ** 2
    x = np.log(np.maximum(spectrum @ _BANK, 1e-7))
    idx = np.arange(0, len(x), 6)[:, None] + np.arange(-3, 4)
    feats = x[np.clip(idx, 0, len(x) - 1)].reshape(len(idx), -1)
    return (feats.astype(np.float32) + mu) * inv


def greedy(logits, tokens):
    """Collapse equal runs before discarding CTC blanks. Retain repeats across blanks."""
    return "".join(tokens[k] for k, _ in groupby(logits.argmax(axis=1)) if k).replace("▁", " ").strip()


def backend():
    import onnxruntime as ort
    folder = ROOT / "models/sensevoice-2024"
    hashes = {k: sha256(folder / k) for k in ("model.int8.onnx", "tokens.txt")}
    cn.check_weights(cn.SENSE, hashes)
    config = ort.SessionOptions()
    config.intra_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "model.int8.onnx"), config, providers=["CPUExecutionProvider"])
    tokens = {}
    for line in (folder / "tokens.txt").read_text(encoding="utf8").splitlines():
        word, number = line.rsplit(" ", 1)
        tokens[int(number)] = word
    meta = session.get_modelmeta().custom_metadata_map
    mu, inv = [np.fromstring(meta[k], sep=",", dtype=np.float32) for k in ("neg_mean", "inv_stddev")]
    require(mu.shape == inv.shape == (560,) and meta["model_type"] == "sense_voice_ctc"
            and meta["lfr_window_size"] == "7" and meta["lfr_window_shift"] == "6", "Unexpected frame model")

    def predict(samples):
        x = features(samples, mu, inv)
        feed = dict(x=x[None, :, :], x_length=np.array([len(x)], np.int32),
                    language=np.array([meta["lang_zh"]], np.int32),
                    text_norm=np.array([meta["without_itn"]], np.int32))
        # Four fixed task tags precede the content frames.
        logits = session.run(None, feed)[0][0][4:]
        return greedy(logits, tokens)

    return predict, dict(weights=hashes, model=cn.SENSE, package=ort.__version__, provider="cpu", threads=1)


def publish(path, rows, **details):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    data = dict(split="dev", manifest_sha256=cn.DEV_SHA, input_sha256=sha256(Path(__file__)), clips=rows, **details)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "cache.json"
        stage.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
        stage.rename(path)


def run(name):
    path = root_for(name) / "acoustic"
    path.mkdir(parents=True, exist_ok=True)
    paths = {speed: path / f"ctc-{speed}.json" for speed in SPEEDS}
    for target in paths.values():
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    samples = inputs()
    predict, info = backend()
    predict(samples[0][1])
    for speed, target in paths.items():
        start = perf_counter()
        clips = [dict(identity, raw_text=predict(wave if speed == 100 else resample_poly(wave, 100, speed)))
                 for identity, wave in samples]
        elapsed = perf_counter() - start
        publish(target, clips, speed=speed, elapsed_s=elapsed, **info)
        print(target.name, len(clips), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", default="dev-route-v1")
    run(**vars(parser.parse_args()))
