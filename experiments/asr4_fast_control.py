"""Same-model paired timing control for the Qwen echo stop on dev speech."""
import argparse
from pathlib import Path
from time import perf_counter

from experiments import asr4_fast_decode as fast, asr4_cascade_eval as scoring
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

KEY = "q06-terms"
ARMS = ("full", "early")


def sample(total, batch=12):
    """One intact batch in four, starting with the first. Skip the final partial batch."""
    return [list(range(i, i + batch)) for i in range(0, total - batch + 1, 4 * batch)]


def paired(rows, waves, batches):
    import torch
    from transformers import StoppingCriteriaList
    from qwen_asr.inference.utils import normalize_audios, parse_asr_output
    net, meta = fast.probe._setup("q06")
    context = fast.live.settings(KEY)[0]
    prefix = net._build_text_prompt(context=context, force_language="Chinese")
    output = []
    with torch.inference_mode():
        for b, ids in enumerate(batches):
            audio = normalize_audios([(waves[i], 16000) for i in ids])
            durations = [round(len(w) / 16) for w in audio]
            inputs = net.processor(text=[prefix] * len(audio), audio=audio, return_tensors="pt", padding=True)
            inputs = inputs.to(net.model.device).to(net.model.dtype)
            offset = inputs["input_ids"].shape[1]

            def texts(seq):
                raw = net.processor.batch_decode(seq[:, offset:], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
                return [parse_asr_output(s, user_language="Chinese")[1].strip() for s in raw]

            def stop(seq, scores, **kwargs):
                if (seq.shape[1] - offset) % fast.STEP:
                    return False
                return torch.tensor(fast.early_flags(texts(seq), durations), dtype=torch.bool, device=seq.device)

            if not b:
                net.model.generate(**inputs, max_new_tokens=12, stopping_criteria=StoppingCriteriaList([stop]))
            record = dict(clips=[{k: rows[i][k] for k in IDENTITY} for i in ids])
            for mode in ARMS[::(-1 if b % 2 else 1)]:
                opts = dict(stopping_criteria=StoppingCriteriaList([stop])) if mode == "early" else {}
                torch.cuda.synchronize()
                start = perf_counter()
                seq = net.model.generate(**inputs, max_new_tokens=96, **opts).sequences
                txt = texts(seq)
                torch.cuda.synchronize()
                record[mode] = dict(seconds=perf_counter() - start, steps=seq.shape[1] - offset, texts=txt)
            output.append(record)
    return output, meta


def checked(texts, clips):
    """An echo goes to retry. Keep an empty transcription distinct from rejection."""
    flags = fast.early_flags(texts, [c["duration_ms"] for c in clips])
    return [None if flag else t for flag, t in zip(flags, texts, strict=True)]


def summarize(rows, batches, records):
    result = {k: dict(seconds=0., steps=0, retries=0) for k in ARMS}
    changes = 0
    for ids, row in zip(batches, records, strict=True):
        require(row["clips"] == [{k: rows[i][k] for k in IDENTITY} for i in ids], "Control order changed")
        pairs = []
        for arm in ARMS:
            x = row[arm]
            require(0 < x["steps"] <= 96 and 0 < x["seconds"] < float("inf"), "Invalid control time")
            for k in ("seconds", "steps"):
                result[arm][k] += x[k]
            kept = checked(x["texts"], row["clips"])
            result[arm]["retries"] += kept.count(None)
            pairs.append(kept)
        changes += sum(a != b for a, b in zip(*pairs, strict=True))
    return dict(arms=result, clips=sum(map(len, batches)), batches=len(batches), changed=changes)


def run(name, verify):
    folder = fast.root(name)
    out = folder / "control"
    rows, _ = fast.live.routing_inputs()
    batches = sample(len(rows))
    if verify:
        records = read_lines(out / "private/paired.jsonl")
        meta = read_json(out / "summary.json")["meta"]
    else:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        records, meta = paired(rows, fast.common.samples(rows), batches)
    require(meta["weights"] == read_json(fast.live.trio.LOCK)["models"]["q06"]["weights"], "Unexpected checkpoint")
    summary = dict(split="dev", batches=["01", "02", "04"], code=sha256(Path(__file__)), meta=meta,
                   decoder=sha256(Path(fast.__file__)), results=summarize(rows, batches, records))
    scoring.emit(out, summary, dict(paired=records), verify)
    print(summary["results"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=fast.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
