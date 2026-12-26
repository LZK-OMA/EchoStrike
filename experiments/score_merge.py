"""Recompute window and playback metrics from a saved compare_merge run, offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from experiments.compare_merge import evaluate, read_json
from experiments.compare_models import PILOT_DICTIONARY
from src.asr.merge import align_words
from src.correction import Corrector


def playback(windows, independent, predictions, corrector):
    """Apply production fallback and per-clip correction without altering the two arms."""
    rows = []
    for window, base, pred in zip(windows, independent, predictions, strict=True):
        ids = [r["id"] for r in window]
        if ids != base["ids"] or ids != pred["ids"]:
            raise ValueError("Unpaired outputs")
        info = pred["alignment"]
        if info["status"] != "independent":
            if align_words(window, pred["raw"], info["words"]) != pred["mapped"]:
                raise ValueError("Alignment changed since decoding")
        texts = pred["mapped"] if pred["mapped"] is not None else base["mapped"]
        for uid, raw in zip(ids, texts, strict=True):
            rows.append(dict(ids=[uid], corrected=corrector.correct(raw)[0]))
    return rows


def summarize(results, references, dictionary=PILOT_DICTIONARY):
    inputs = read_json(results / "inputs.json")
    if hashlib.sha256(references.read_bytes()).hexdigest() != inputs["reference_sha256"]:
        raise ValueError("Reference revision does not match the saved run")
    refs = [json.loads(s) for s in references.read_text("utf-8-sig").splitlines() if s.strip()]
    labels = {r["id"]: r for r in refs}
    windows = inputs["windows"]
    singles = [[clip] for w in windows for clip in w]
    corrector = Corrector(dictionary)
    rows = []
    with (results / "summary.csv").open(encoding="utf-8", newline="") as handle:
        models = sorted({r["model"] for r in csv.DictReader(handle)})
    for model in models:
        data = read_json(results / f"{model}.json")
        if data["config"]["correction"] != corrector.config:
            raise ValueError("Correction settings or dictionary changed")
        baseline = data["predictions"]["independent"]
        for saved in data["summary"]:
            pred = data["predictions"][saved["arm"]]
            per_clip = playback(windows, baseline, pred, corrector)
            row = {k: saved[k] for k in ("model", "arm", "clips", "decodes", "unassigned",
                                          "input_s", "median_s", "rtf")}
            for field in ("raw", "corrected"):
                for key in ("transcript", "alternative"):
                    prefix = field + ("_alt" if key == "alternative" else "")
                    for subset, scores in evaluate(windows, labels, pred, field, key).items():
                        if key == "alternative" and subset == "short":
                            continue
                        for metric, value in scores.items():
                            if saved[f"{prefix}_{subset}_{metric}"] != value:
                                raise ValueError("Saved window scores do not reproduce")
                        if key == "transcript":
                            row[f"{field}_{subset}_edits"] = scores["edits"]
            for key in ("transcript", "alternative"):
                scores = evaluate(singles, labels, per_clip, "corrected", key)["all"]
                prefix = "playback" if key == "transcript" else "playback_alt"
                for k in ("n", "chars", "edits", "cer"):
                    row[f"{prefix}_{k}"] = scores[k]
            rows.append(row)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, required=True)
    cli.add_argument("--references", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dictionary", type=Path, default=PILOT_DICTIONARY)
    args = cli.parse_args()
    rows = summarize(args.results, args.references, args.dictionary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
