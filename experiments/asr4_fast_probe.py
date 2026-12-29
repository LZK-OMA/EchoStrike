"""Independent Whisper comparisons on speech-only dev challenge sets."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import asr4_fast_decode as fast, asr4_floor_probe as tiny
from experiments import asr4_cascade_probe as probe
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

MODELS = {**tiny.CHECKPOINTS, "base": tiny.CHECKPOINTS["small"].with_name("base.pt"),
          "medium": tiny.CHECKPOINTS["turbo"].with_name("medium.pt")}


def likelihood(model, encoded, tokenizer, prompt, hypotheses):
    """One teacher-forced score per entire phrase, including EOT."""
    import torch
    prefix = [tokenizer.sot_prev, *tokenizer.encode(" " + prompt), *tokenizer.sot_sequence_including_notimestamps]
    targets = [tokenizer.encode(t) + [tokenizer.eot] for t in hypotheses]
    size = max(map(len, targets))
    device = encoded.device
    ids = torch.tensor([t + [tokenizer.eot] * (size - len(t)) for t in targets], device=device)
    tokens = torch.cat([torch.tensor([prefix] * len(targets), device=device), ids[:, :-1]], 1)
    mask = torch.arange(size, device=device)[None] < torch.tensor(list(map(len, targets)), device=device)[:, None]
    logits = model.logits(tokens, encoded.expand(len(targets), -1, -1))[:, len(prefix)-1:]
    return (logits.float().log_softmax(-1).gather(-1, ids[:, :, None]).squeeze(-1) * mask).sum(1).tolist()


def tasks(rows):
    for i, row in enumerate(rows):
        task = probe.template(row["text"], row["duration_ms"])
        if task:
            yield i, task


def decode(rows, jobs, checkpoint):
    import torch
    import whisper
    waves = fast.common.samples(rows)
    path = MODELS[checkpoint]
    digest = sha256(path)
    require(digest == whisper._MODELS[path.stem].split("/")[-2], "Wrong checkpoint")
    model = whisper.load_model(str(path), device="cuda").eval()
    tokenizer = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")

    def encode(wave):
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels, device="cuda")
        return model.encoder(mel[None].half())

    def score(x, task):
        return {m: [likelihood(model, x, tokenizer, prompt, probe.words(task, m == "digits"))
                    for prompt in tiny.CONTEXTS] for m in probe.MODES}

    def free(x):
        return [whisper.decode(model, x, whisper.DecodingOptions(
            language="zh", task="transcribe", temperature=0., prompt=p, without_timestamps=True,
            fp16=True, sample_len=16))[0].text.strip() for p in tiny.FREE]

    records = []
    with torch.inference_mode():
        silence = encode(np.zeros(16000, dtype=np.float32))
        free(silence)
        score(silence, jobs[0][1])
        torch.cuda.synchronize()
        start = perf_counter()
        priors = {t: score(silence, t) for t in sorted(set(t for _, t in jobs))}
        for i, task in jobs:
            x = encode(waves[i])
            records.append(dict(**{k: rows[i][k] for k in IDENTITY}, task=list(task), free=free(x),
                                scores=score(x, task), prior=priors[task]))
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    return records, dict(seconds=elapsed, checkpoint=checkpoint, digest=digest, device=torch.cuda.get_device_name(),
                         precision="fp16", torch=torch.__version__, whisper=whisper.__version__)


def run(name, checkpoint, verify):
    folder = fast.root(name)
    out = folder / ("probe-" + checkpoint)
    if not verify and (out.exists() or out.is_symlink()):
        raise FileExistsError(out)
    source = folder / "results/private/primary.jsonl"
    rows = read_lines(source)
    jobs = list(tasks(rows))
    if verify:
        records = read_lines(out / "private/raw.jsonl")
        meta = read_json(out / "summary.json")["meta"]
        require(meta["checkpoint"] == checkpoint and meta["digest"] == sha256(MODELS[checkpoint])
                and 0 < meta["seconds"] < float("inf"), "Wrong probe metadata")
    else:
        records, meta = decode(rows, jobs, checkpoint)
    votes = []
    for (i, task), record in zip(jobs, records, strict=True):
        require(all(rows[i][k] == record[k] for k in IDENTITY) and tuple(record["task"]) == task
                and len(record["free"]) == 2 and all(isinstance(v, str) for v in record["free"]), "Probe drift")
        votes.append({m: probe.compare(record["scores"][m], record["prior"][m]) for m in probe.MODES})
    summary = dict(split="dev", batches=["01", "02", "04"], meta=meta, source=sha256(source),
                   code=sha256(Path(__file__)), inputs=len(records))
    from experiments.asr4_cascade_eval import emit
    emit(out, summary, dict(raw=records, votes=votes), verify)
    print(checkpoint, len(records), meta["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--checkpoint", required=True, choices=MODELS)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
