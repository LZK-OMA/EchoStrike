"""Local Mandarin contrast sets and natural decoding on repeated dev utterances."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_challenger as cn
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_floor_ctc import eligible, publish
from experiments.asr4_route_decode import root_for, routing_inputs, ROOT
from experiments.asr4_short_whisper import CHECKPOINTS
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256


# Both floor numbers, class competitors, site, open negation and distractors.
WORDS = ("B一", "B二", "B", "别", "不要", "比较", "B点", "B通", "A小", "A大")
CONTEXTS = ("CS2 沙二，B一，B二，B点，B通，A小，A大，别，不要。",
            "CS2 沙二，B二，B一，B点，B通，A小，A大，别，不要。")
FREE = ("CS2 沙二游戏，B2，B1，B洞，B通，警家，中路。", "CS2 沙二游戏，B1，B2，B洞，B通，警家，中路。")


def repetitions(text):
    token = normalize(text)
    for n in (2, 3):
        word = token[:len(token) // n]
        if 1 <= len(word) <= 4 and word * n == token:
            return n
    return 0


def units(primary, duration_ms):
    return repetitions(primary) if 0 < duration_ms <= 1800 else 0


def scores(model, encoded, tokenizer, prompt, hypotheses):
    """Log probability of each complete utterance including its end token."""
    import torch
    prefix = [tokenizer.sot_prev] + tokenizer.encode(" " + prompt) + list(tokenizer.sot_sequence_including_notimestamps)
    targets = [tokenizer.encode(t) + [tokenizer.eot] for t in hypotheses]
    size = max(map(len, targets))
    tokens = torch.tensor([t + [tokenizer.eot] * (size - len(t)) for t in targets])
    decoder_input = torch.cat([torch.tensor([prefix] * len(targets)), tokens[:, :-1]], dim=1)
    mask = torch.arange(size)[None, :] < torch.tensor(list(map(len, targets)))[:, None]
    logits = model.logits(decoder_input, encoded.expand(len(targets), -1, -1))[:, len(prefix)-1:]
    selected = logits.log_softmax(-1).gather(-1, tokens[:, :, None]).squeeze(-1)
    return (selected * mask).sum(1).tolist()


def inspect(model, tokenizer, features, n):
    return [scores(model, features, tokenizer, prompt, [w * n for w in WORDS]) for prompt in CONTEXTS]


def run(name, checkpoint):
    import torch
    import whisper
    dest = root_for(name) / "acoustic"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"probe-{checkpoint}.json"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    weights = CHECKPOINTS["small"].with_name(f"{checkpoint}.pt")
    digest = sha256(weights)
    require(digest == whisper._MODELS[checkpoint].split("/")[-2], "Unexpected local checkpoint")
    base, _ = routing_inputs()
    rows, waves = cn.load_dev(ROOT / "dataset")
    samples = []
    for primary, row, wave in zip(base, rows, waves, strict=True):
        require(all(primary[k] == row[k] for k in ("id", "match", "sha256"))
                and primary["duration_ms"] == row["end_ms"] - row["start_ms"], "Changed development input")
        n = units(primary["text"], primary["duration_ms"])
        if n:
            samples.append((dict((k, primary[k]) for k in IDENTITY), n, eligible(primary["text"]), wave))
    model = whisper.load_model(str(weights), device="cpu").eval()
    enc = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")

    def encode(wave):
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels)
        return model.encoder(mel[None])

    def free(features, prompt):
        options = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0., prompt=prompt,
                                          without_timestamps=True, fp16=False, sample_len=16)
        return whisper.decode(model, features, options)[0].text.strip()

    clips = []
    with torch.inference_mode():
        silence = encode(np.zeros(16000, dtype=np.float32))
        prior = {str(n): inspect(model, enc, silence, n) for n in (2, 3)}
        print(checkpoint, len(samples), "repetitions", flush=True)
        start = perf_counter()
        for i, (identity, n, likely, wave) in enumerate(samples, 1):
            features = encode(wave)
            result = inspect(model, enc, features, n)
            captions = [free(features, prompt) for prompt in FREE] if likely else []
            clips.append(dict(**identity, n=n, scores=result, free=captions))
            if i % 20 == 0:
                print(checkpoint, i, "/", len(samples), flush=True)
    elapsed = perf_counter() - start
    publish(target, clips, model=checkpoint, weights=digest, package=whisper.__version__, torch=torch.__version__,
            prior=prior, words=WORDS, contexts=CONTEXTS, prompts=FREE, elapsed_s=elapsed,
            decoder_sha256=sha256(Path(__file__)), device="cpu")
    print(target.name, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-route-v1")
    cli.add_argument("--checkpoint", choices=("tiny", "base"), default="tiny")
    run(**vars(cli.parse_args()))
