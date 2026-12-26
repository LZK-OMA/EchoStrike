"""Decode one split without consulting any human references or player states."""
import argparse
import json
import tempfile
from pathlib import Path

import soundfile as sf

from experiments.asr4_data import BATCHES, split_rows
from experiments.compare_models import benchmark
from experiments.prepare_asr4 import sha256
from src.asr.prompt import map_prompt
from src.nlu.parser import DICTIONARY


def decode(dataset, split, model, output, prompt=False, repeats=1, guard_prompt=False):
    if guard_prompt and not prompt:
        raise ValueError("Prompt fallback requires --prompt")
    if output.exists() or repeats < 1:
        raise ValueError("Use a new cache path and at least one pass")
    rows = split_rows(dataset, split)
    waves = []
    for row in rows:
        path = dataset / row["audio"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Clip changed: {row['id']}")
        samples, rate = sf.read(path, dtype="float32")
        duration = row["end_ms"] - row["start_ms"]
        if rate != 16000 or samples.ndim != 1 or abs(len(samples) - duration * 16) > 1:
            raise ValueError(f"Bad waveform: {row['id']}")
        waves.append(samples)
    hint = map_prompt(DICTIONARY) if prompt else None
    print(model.stem, split, "E" if guard_prompt else "B" if prompt else "A", len(rows), flush=True)
    texts, stats = benchmark(model, waves, repeats, hint, guard_prompt=guard_prompt,
                             progress=lambda i, n: print(f"{model.stem} {i}/{n}", flush=True))
    stats.update(split=split, manifest_sha256=sha256(dataset / f"{split}.jsonl"),
                 dictionary_sha256=sha256(DICTIONARY), batch_size=1, language="zh",
                 temperature=0, history=False, precision="fp16")
    clips = [dict(match=r["match"], id=r["id"], sha256=r["sha256"],
                  duration_ms=r["end_ms"] - r["start_ms"], raw_text=t)
             for r, t in zip(rows, texts, strict=True)]
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        cache = Path(tmp) / "output.json"
        cache.write_text(json.dumps(dict(summary=stats, clips=clips), ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf8")
        cache.rename(output)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=BATCHES, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", action="store_true")
    parser.add_argument("--guard-prompt", action="store_true", help="Measure E with real selective retries")
    parser.add_argument("--repeats", type=int, default=1)
    print(json.dumps(decode(**vars(parser.parse_args())), indent=2))
