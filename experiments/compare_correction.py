"""Paired A/C and B/D pilot comparison from cached Whisper predictions."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from experiments.compare_models import PILOT_DICTIONARY, normalize, score
from src.asr.prompt import map_prompt
from src.correction import Corrector
from src.nlu.parser import DICTIONARY


MODELS = ("small", "medium", "large-v3-turbo")
SHARED = ("sha256", "reference", "review", "location", "speaker", "side", "onset_ms", "duration_ms")


def edits(reference, text):
    return Levenshtein.distance(normalize(reference), normalize(text))


def load_runs(baseline, prompted, dictionary=DICTIONARY):
    """Check all six inputs before scoring or creating any outputs."""
    expected = None
    runs = {}
    for model in MODELS:
        for group, root, prompt in (("A", baseline, None), ("B", prompted, map_prompt(dictionary))):
            raw = (root / f"{model}.json").read_bytes()
            data = json.loads(raw.decode("utf-8-sig"))
            meta, clips = data["summary"], data["clips"]
            if meta["model"] != model or meta.get("initial_prompt") != prompt:
                raise ValueError(f"Wrong model or prompt in {group}/{model}")
            if group == "B":
                prev = runs[model, "A"]["summary"]
                for key in ("sha256", "torch", "gpu", "whisper", "audio_s"):
                    if meta[key] != prev[key]:
                        raise ValueError(f"Unpaired {key} for {model}")
            index = {r["id"]: tuple(r[k] for k in SHARED) for r in clips}
            if not index or len(index) != len(clips):
                raise ValueError("Empty input or duplicate clip IDs")
            if expected is None:
                expected = index
            if index != expected:
                raise ValueError(f"Different clips, references or groups in {group}/{model}")
            duration = sum(r["duration_ms"] for r in clips) / 1000
            if duration <= 0 or not math.isclose(meta["audio_s"], duration):
                raise ValueError("Incorrect audio duration")
            for row in clips:
                actual = None if row["review"] else edits(row["reference"], row["prediction"])
                if row["edits"] != actual:
                    raise ValueError(f"Stale cached score for {row['id']}")
            if score(clips) != meta["all"]:
                raise ValueError("Cached aggregate differs from individual predictions")
            data["input_sha256"] = hashlib.sha256(raw).hexdigest()
            runs[model, group] = data
    return runs


def predict(texts, parser, corrector):
    """The inference boundary accepts only predictions, never annotations."""
    rows = []
    for raw in texts:
        text, decisions = corrector.correct(raw) if corrector else (raw, [])
        rows.append(dict(raw_text=raw, text=text, calls=parser.parse(text), decisions=decisions))
    return rows


def evaluate(data, group, parser, corrector):
    clips, meta = data["clips"], data["summary"]
    texts = [r["prediction"] for r in clips]
    results = predict(texts, parser, corrector)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        repeated = predict(texts, parser, corrector)
        times.append(time.perf_counter() - start)
        if results != repeated:
            raise RuntimeError("Nondeterministic post-processing")
    for result, row in zip(results, clips, strict=True):
        after = None if row["review"] else edits(row["reference"], result["text"])
        result.update(id=row["id"], sha256=row["sha256"], reference=row["reference"],
                      duration_ms=row["duration_ms"], location=row["location"], review=row["review"],
                      before_edits=row["edits"], edits=after)
    scored = [r for r in results if not r["review"]]
    diffs = [r["edits"] - r["before_edits"] for r in scored]
    post = statistics.median(times)
    stats = dict(model=meta["model"], group=group, source="B" if group in "BD" else "A",
                 input_sha256=data["input_sha256"], checkpoint_sha256=meta["sha256"],
                 torch=meta["torch"], whisper=meta["whisper"], gpu=meta["gpu"],
                 initial_prompt=meta.get("initial_prompt"), dictionary_version=parser.version,
                 correction=corrector.config if corrector else None,
                 audio_s=meta["audio_s"], asr_s=meta["median_s"], post_passes_s=times,
                 post_s=post, rtf=(meta["median_s"] + post) / meta["audio_s"],
                 total=len(results), empty=sum(not r["text"] for r in results),
                 changed=sum(r["text"] != r["raw_text"] for r in scored),
                 replacements=sum(d["reason"] == "report_match" for r in scored for d in r["decisions"]),
                 improved=sum(d < 0 for d in diffs), tied=diffs.count(0), worse=sum(d > 0 for d in diffs),
                 calls=sum(len(r["calls"]) for r in scored),
                 all=score(results), location=score([r for r in scored if r["location"]]),
                 other=score([r for r in scored if not r["location"]]),
                 short=score([r for r in scored if r["duration_ms"] < 1000]))
    return {"summary": stats, "clips": results}


def aggregate(stats):
    keys = ("model", "group", "source", "total", "empty", "changed", "replacements",
            "improved", "tied", "worse", "calls", "audio_s", "asr_s", "post_s", "rtf")
    row = {key: stats[key] for key in keys}
    for subset in ("all", "location", "other", "short"):
        row.update({f"{subset}_{k}": v for k, v in stats[subset].items()})
    return row


def run(baseline, prompted, output, corrector):
    if output.exists():
        raise FileExistsError("Use a new output directory")
    parser = corrector.parser
    runs = load_runs(baseline, prompted, parser.dictionary)
    results = {}
    for model in MODELS:
        for group, source in (("A", "A"), ("B", "B"), ("C", "A"), ("D", "B")):
            results[model, group] = evaluate(runs[model, source], group, parser,
                                             corrector if group in "CD" else None)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for (model, group), result in results.items():
        path = output / group / f"{model}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(aggregate(result["summary"]))
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", required=True, type=Path, help="A cache directory")
    cli.add_argument("--prompted", required=True, type=Path, help="B cache directory")
    cli.add_argument("--output", required=True, type=Path, help="New private output directory")
    cli.add_argument("--max-distance", type=float, default=0.18)
    cli.add_argument("--min-margin", type=float, default=0.10)
    cli.add_argument("--dictionary", type=Path, default=PILOT_DICTIONARY)
    args = cli.parse_args()
    try:
        corrector = Corrector(args.dictionary, max_distance=args.max_distance, min_margin=args.min_margin)
        rows = run(args.baseline, args.prompted, args.output, corrector)
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))
    for row in rows:
        print("{model} {group} edits={all_edits}/{all_chars} improved={improved} "
              "worse={worse} calls={calls} RTF={rtf:.5f}".format(**row))


if __name__ == "__main__":
    main()
