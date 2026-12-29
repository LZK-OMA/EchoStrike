"""Compare Whisper checkpoints offline on independently transcribed voice clips."""
import argparse
import hashlib
import json
import statistics
import time
import unicodedata
from pathlib import Path

import soundfile as sf
from opencc import OpenCC
from rapidfuzz.distance import Levenshtein

from src.asr.prompt import map_prompt
from src.asr.whisper import WhisperBaseline

PILOT_DICTIONARY = Path(__file__).with_name("pilot-locations-v1.0.json")
T2S = OpenCC("t2s")


def normalize(text):
    text = T2S.convert(unicodedata.normalize("NFKC", text)).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def load_clips(index, references):
    """Use the original review export. Fail on a partial or ambiguous join."""
    clips = json.loads(index.read_text(encoding="utf-8-sig"))
    lookup = {(c["player"], c["start_ms"], c["end_ms"]): c for c in clips}
    if len(lookup) != len(clips) or not clips:
        raise ValueError("Expected unique, nonempty clips")
    rows, waves = [], []
    seen = set()
    for line in references.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        ref = json.loads(line)
        key = (ref["speaker"], ref["start_ms"], ref["end_ms"])
        clip = lookup.pop(key, None)
        if clip is None or ref["id"] in seen or ref["side"] != clip["side"]:
            raise ValueError(f"Unmatched or duplicate reference: {ref['id']}")
        seen.add(ref["id"])
        wav = (index.parent / clip["file"]).resolve()
        if not wav.is_relative_to(index.parent.resolve()):
            raise ValueError("Clip path escapes audio directory")
        samples, sr = sf.read(wav, dtype="float32")
        if sr != 16000 or samples.ndim != 1 or len(samples) != (key[2] - key[1]) * 16:
            raise ValueError(f"Unexpected audio format or timing: {ref['id']}")
        waves.append(samples)
        rows.append({
            "id": ref["id"], "speaker": ref["speaker"], "side": ref["side"],
            "file": clip["file"], "onset_ms": clip["onset_ms"], "duration_ms": key[2] - key[1],
            "reference": ref["transcript"], "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
        })
    if lookup:
        raise ValueError("Missing references")
    return rows, waves


def score(rows):
    scored = [row for row in rows if not row["review"]]
    edits = sum(row["edits"] for row in scored)
    chars = sum(len(normalize(row["reference"])) for row in scored)
    return dict(n=len(scored), exact=sum(row["edits"] == 0 for row in scored),
                edits=edits, chars=chars, cer=edits / chars if chars else None)


def benchmark(checkpoint, waves, repeats, prompt=None, *, progress=None, guard_prompt=False):
    import torch
    import whisper

    if Path(checkpoint).stem not in ("small", "medium", "large-v3-turbo"):
        raise ValueError("Expected the original multilingual Whisper checkpoint name")
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != whisper._MODELS[checkpoint.stem].split("/")[-2]:
        raise ValueError("Checkpoint SHA-256 does not match the installed Whisper release")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPU comparison")
    recognize = WhisperBaseline(checkpoint, "cuda", initial_prompt=prompt, guard_prompt=guard_prompt)
    start = time.perf_counter()
    recognize.load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    # Load and warm up on one fixed waveform. Independent decoding prevents history carryover.
    recognize(waves[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    retries = []
    predictions = None
    for _ in range(repeats):
        recognize.retries = 0
        start = time.perf_counter()
        result = []
        for i, wave in enumerate(waves, 1):
            result.append(recognize(wave))
            if progress and i % 50 == 0:
                progress(i, len(waves))
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        retries.append(recognize.retries)
        if predictions is not None and result != predictions:
            raise RuntimeError("Transcripts changed between identical decoding passes")
        predictions = result
    elapsed = statistics.median(seconds)
    duration = sum(len(w) for w in waves) / 16000
    stats = {
        "model": checkpoint.stem, "sha256": digest, "gpu": torch.cuda.get_device_name(),
        "initial_prompt": prompt, "load_s": load_s,
        "torch": torch.__version__, "whisper": whisper.__version__,
        "audio_s": duration, "passes_s": seconds, "median_s": elapsed,
        "rtf": elapsed / duration,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "empty": sum(not text for text in predictions),
    }
    if guard_prompt:
        stats.update(prompt_guard="length-v1", retry_counts=retries)
    return predictions, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True, help="Pilot clips.json next to WAVs")
    parser.add_argument("--references", type=Path, required=True, help="Review JSONL, one match")
    parser.add_argument("--review", nargs="*", default=[], help="Uncertain IDs excluded from CER")
    parser.add_argument("--locations", nargs="*", required=True, help="IDs containing location terms")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, help="Optional map locations.json for initial_prompt")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON file")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.output.exists():
        parser.error("Use a new output file and a positive repeat count")
    rows, waves = load_clips(args.clips, args.references)
    if not set(args.review + args.locations) <= {r["id"] for r in rows}:
        parser.error("Unknown ID in the scoring split")
    prompt = map_prompt(args.dictionary) if args.dictionary else None
    texts, stats = benchmark(args.model, waves, args.repeats, prompt)
    for row, text in zip(rows, texts, strict=True):
        review = row["id"] in args.review
        row.update(prediction=text, review=review, location=row["id"] in args.locations,
                   edits=None if review else Levenshtein.distance(
                       normalize(row["reference"]), normalize(text)))
    stats["all"] = score(rows)
    stats["location"] = score([row for row in rows if row["location"]])
    stats["other"] = score([row for row in rows if not row["location"]])
    stats["short"] = score([row for row in rows if row["duration_ms"] < 1000])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"summary": stats, "clips": rows}, out, ensure_ascii=False, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
