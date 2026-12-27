"""Check saved scores and publish aggregate tables without exporting player data.

The command line only rehearses publication from the development snapshot.
The test runner calls publish() after completing the frozen test matrix.
"""
import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from experiments.asr4_metrics import score
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


METRICS = ("n", "tp", "fp", "fn", "precision", "recall", "f1", "negatives",
           "false_alarms", "false_alarm_rate", "edits", "chars", "cer", "empty",
           "joint_correct", "joint_total", "joint_accuracy")
TIMING = ("audio_s", "load_s", "decode_s", "post_s", "rtf", "peak_mib", "retries", "changed")
MODELS = ("small", "medium", "large-v3-turbo")
PAIRS = {"A": "C", "B": "D"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _conditions(matrix):
    keys = [(m, g) for m, groups in matrix.items() for g in groups]
    _require(keys and len(keys) == len(set(keys)) and all(
        m in MODELS and g in set("ABCDE") for m, g in keys), "Invalid plan matrix")
    return keys


def _check_timing(item, predictions):
    """All clips are timed, including those omitted from quality scoring."""
    seconds = sum(p["duration_ms"] for p in predictions) / 1000
    audio = item["audio_s"]
    _require(audio > 0 and abs(audio - seconds) <= len(predictions) / 16000,
             "Timing denominator differs from clip durations")
    if item["decode_s"] is None:
        _require(item["group"] == "E" and all(item[k] is None for k in
                 ("load_s", "rtf", "peak_mib", "cache_sha256")), "Unexpected cached timing")
        return
    _require(item["decode_s"] > 0 and item["post_s"] >= 0
             and item["rtf"] is not None
             and math.isclose(item["rtf"], (item["decode_s"] + item["post_s"]) / audio),
             "Inconsistent RTF")


def _row(kind, model, group, item, baseline, merged=None):
    row = dict(condition=kind, model=model, group=group)
    row.update({key: item[key] for key in METRICS})
    for field in ("short", "location", "other"):
        row.update({f"{field}_{k}": item[field][k] for k in ("n", "edits", "chars", "cer")})
    row.update({k: item[k] if merged is None else None for k in TIMING})
    for field in ("cer", "f1", "false_alarm_rate", "joint_accuracy"):
        a, b = item[field], baseline[field]
        row[f"delta_{field}"] = None if a is None or b is None else a - b
    for k in ("merged_windows", "unassigned_windows", "unassigned_clips"):
        row[k] = merged[k] if merged else None
    for arm in ("independent", "merged"):
        for key in ("n", "chars", "edits", "cer"):
            field = "raw" if group in PAIRS else "corrected"
            row[f"{arm}_multi_{key}"] = merged[arm][field]["merged_only"][key] if merged else None
    return row


def _windows(run, plan, snapshot, split, paired):
    if split == "dev":
        path = run / "paired-windows.json"
        _require(sha256(path) == plan["development_windows_sha256"], "Development windows changed")
        bundle = read_json(path)
        _require(bundle["references_sha256"] == snapshot["references_sha256"], "Wrong window labels")
        for item in bundle["results"]:
            yield item["model"], item["group"], item["summary"]
        return
    window_hash = sha256(run / "windows/inputs.json")
    for model, group in _conditions(plan["merged"]):
        if group not in PAIRS:
            continue
        cache = run / group / f"{model}.json"
        path = run / ("merge" if group == "A" else "merge-B") / f"{model}.json"
        record = read_json(path)
        _require(record["references_sha256"] == snapshot["references_sha256"]
                 and record["inputs_sha256"] == window_hash
                 and record["baseline_sha256"] == sha256(cache) == paired[model, group]["cache_sha256"]
                 and record["baseline"] == read_json(cache)["summary"]
                 and record["correction"] == plan["correction"]
                 and record["joint_word_timestamps"] is True, f"Unpaired window run {path.name}")
        yield model, group, record["summary"]


def aggregate(run, split):
    """Only numeric metrics and allowlisted names cross the publication boundary."""
    run = Path(run)
    _require(split in ("dev", "test"), "Unknown split")
    plan = read_json(run / "test-plan.json")
    snapshot = read_json(run / "labels/snapshot.json")
    source = run / "labels/references.jsonl"
    report = read_json(run / "verified/summary.json")
    _require(snapshot["split"] == split and report["snapshot"] == snapshot
             and sha256(source) == snapshot["references_sha256"], "Mismatched split or labels")
    _require(all(plan[k] == report[k] for k in ("checkpoints", "correction", "environment"))
             and snapshot["dictionary_sha256"] == plan["correction"]["dictionary_sha256"],
             "Scoring configuration differs from plan")
    if split == "test":
        _require(snapshot["manifest_sha256"] == plan["test_manifest_sha256"]
                 and snapshot["rounds"] == plan["test_rounds"]
                 and {k: v["n"] for k, v in snapshot["files"].items()} == plan["test_batches"]
                 and "parser_on_transcripts" not in report, "Unexpected test inputs")
    else:
        _require(plan["development_scores_sha256"] == sha256(run / "verified/summary.json")
                 and plan["dev_reference_sha256"] == sha256(source), "Development scores changed")

    refs = read_lines(source)
    _require(Counter(r["status"] for r in refs) == Counter(snapshot["status"]), "Wrong label status totals")
    _require(len(refs) == snapshot["all"]["clips"] and all(x["split"] == split for x in refs),
             "Incomplete reference set")
    expected = _conditions(plan["independent"])
    pairs = {(r["model"], r["group"]): r for r in report["results"]}
    _require(len(pairs) == len(report["results"]) and set(pairs) == set(expected),
             "Incomplete or duplicate independent group")
    rows = []
    for model, group in expected:
        item = pairs[model, group]
        predictions = read_lines(run / "verified" / f"{model}-{group}.jsonl")
        recomputed = score(refs, predictions)
        _check_timing(item, predictions)
        _require(all(item[k] == v for k, v in recomputed.items()), f"Inconsistent {model} {group}")
        _require(item["n"] == snapshot["usable"]["clips"] and item["tp"] + item["fn"] == snapshot["calls"]
                 and item["joint_total"] == snapshot["with_count"]
                 and item["negatives"] == snapshot["without_calls"], "Unstable metric denominators")
        if split == "test" and item["decode_s"] is not None:
            _require(bool(item["cache_sha256"]), "Missing test cache hash")
            raw = "A" if group in "AC" else "B" if group in "BD" else "E"
            _require(sha256(run / raw / f"{model}.json") == item["cache_sha256"], "Cache hash mismatch")
        rows.append(_row("clip", model, group, item, pairs[model, "A"]))
    primary = (plan["primary_model"], plan["primary_group"])
    _require(primary in pairs and pairs[primary]["rtf"] is not None and not plan["primary_merge"],
             "Primary result has no measured timing")
    merged = {}
    for model, base, result in _windows(run, plan, snapshot, split, pairs):
        _require(base in PAIRS and result["clips"] == len(refs)
                 and 0 <= result["unassigned_windows"] <= result["merged_windows"],
                 "Inconsistent window coverage")
        for mode, group in (("raw", base), ("corrected", PAIRS[base])):
            key = model, group
            _require(key in pairs and key not in merged, "Unknown or duplicate window group")
            prior = result["independent"]["playback"][mode]
            after = result["merged"]["playback"][mode]
            _require(all(prior[k] == pairs[key][k] for k in (*METRICS, "short", "location", "other"))
                     and all(after[k] == prior[k] for k in ("n", "chars", "joint_total", "negatives"))
                     and after["tp"] + after["fn"] == snapshot["calls"], "Unpaired playback denominator")
            merged[key] = _row("merged", model, group, after, prior, result)
    wanted = _conditions(plan["merged"])
    _require(set(merged) == set(wanted), "Incomplete merge matrix")
    rows.extend(merged[k] for k in wanted)
    for row in rows:
        _require(all(v is None or type(v) in (int, float) for k, v in row.items()
                     if k not in ("condition", "model", "group")), "Unexpected non-numeric metric")
    return dict(split=split, primary=" ".join(primary), rows=rows,
                status={k: int(snapshot["status"].get(k, 0)) for k in ("ok", "review", "exclude")})


def _pct(value):
    return "N/A" if value is None else f"{value:.2%}"


def markdown(data):
    title = "Held-out test | Whisper comparison" if data["split"] == "test" else "Development rehearsal"
    status = data["status"]
    primary = next(r for r in data["rows"] if r["condition"] == "clip"
                   and f"{r['model']} {r['group']}" == data["primary"])
    lines = [f"# EchoStrike | {title}", ""]
    if data["split"] == "test":
        lines.extend(["This table covers the original Whisper study. See the "
                      "[three-source comparison](../trio-report/results.md) for the overall primary result.", ""])
    lines += [f"The fixed primary configuration is **{data['primary']}**, independently decoded. "
             f"Quality metrics use {status['ok']} accepted clips. "
             f"{status['review']} pending and {status['exclude']} excluded clips are outside scoring.", "",
             f"The primary system recovered **{primary['tp']} of {primary['tp'] + primary['fn']}** "
             f"reported locations (F1 {_pct(primary['f1'])}). It triggered {primary['false_alarms']} "
             f"false alarms in {primary['negatives']} negative clips. "
             f"Joint accuracy was {_pct(primary['joint_accuracy'])} and CER was {_pct(primary['cer'])}. "
             f"Decoding and text processing took {primary['decode_s'] + primary['post_s']:.3f} seconds "
             f"for {primary['audio_s']:.3f} seconds of audio across all clips.", "",
             "A uses plain recognition. B adds map prompting. C and D correct A and B respectively. "
             "E retries unusually long B outputs without the prompt before correction.", "",
             "N/A indicates no eligible observations or no measured time. Merged playback restores "
             "independent predictions when word timing fails. Its incremental run time is omitted.", ""]
    for kind, heading in (("clip", "Independent clips"), ("merged", "Merged playback")):
        lines += [f"## {heading}", "", "| Model | Group | TP / FP / FN | P | R | F1 | Alarms / negatives | "
                  "Edits / chars | CER | Joint hits / total | RTF |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in data["rows"]:
            if r["condition"] != kind:
                continue
            rtf = "N/A" if r["rtf"] is None else f"{r['rtf']:.3f}"
            lines.append(f"| {r['model']} | {r['group']} | {r['tp']} / {r['fp']} / {r['fn']} | "
                         f"{_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | "
                         f"{r['false_alarms']} / {r['negatives']} | {r['edits']} / {r['chars']} | "
                         f"{_pct(r['cer'])} | {r['joint_correct']} / {r['joint_total']} | {rtf} |")
        lines.append("")
    lines.append("The CSV includes short-clip and location subsets, timing, window fallback counts and "
                 "paired deltas. Independent deltas use the same model's A result. Merged deltas use "
                 "the corresponding independent group. Rates in CSV use fractions.")
    return "\n".join(lines) + "\n"


def _write(data, target):
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "tables"
        tmp.mkdir()
        (tmp / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (tmp / "results.md").write_text(markdown(data), encoding="utf8")
        with (tmp / "conditions.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data["rows"][0]))
            writer.writeheader()
            writer.writerows(data["rows"])
        if target.exists() or target.is_symlink():
            if (target.is_symlink() or not target.is_dir()
                    or {f.name for f in target.iterdir()} != {f.name for f in tmp.iterdir()}
                    or not all((target / f.name).is_file() and not (target / f.name).is_symlink()
                               and sha256(target / f.name) == sha256(f) for f in tmp.iterdir())):
                raise FileExistsError(f"Preserving different report at {target}")
        else:
            tmp.rename(target)
    return target


def publish(run_dir):
    """Called only by the formal runner. Never substitute development results."""
    return _write(aggregate(run_dir, "test"), Path(run_dir) / "report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(_write(aggregate(args.development, "dev"), args.output))
