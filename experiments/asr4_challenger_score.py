"""Compare local challengers to sealed Whisper predictions on development clips only."""
import argparse
import csv
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from experiments.asr4_challenger import DICTIONARY_SHA, WEIGHTS, check_weights, context
from experiments.asr4_metrics import score
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


# Pin the old predictions as well as their scores. Even a swap of two texts
# with equal edit counts would invalidate paired or round-level comparisons.
DEV_SUMMARY = "469d008895698abc2981523ccfd6cc930073d9a21359592972328bc44d9c0781"
WHISPER = {
    ("small", "A"): "a229443eabb07115dd97bf5f94fb0e98d76e092386327fa3148fcfe5350ce7c3",
    ("medium", "A"): "ed20f892fa8fcd2f84add5af20e2c0a1e817aca0b50886c8ad58016c055b94c2",
    ("large-v3-turbo", "A"): "f14277542cfef56bb9f27cee87aa807c30f27890a3727441d28ba08b8a367371",
    ("small", "C"): "beb7687db2709e13b8cd873bd6bdaf37ec9212d1a81ce2a9b071da9718ed63a5",
    ("medium", "C"): "1d48422e19ad7ed74d68042998c386d96bb13213fa104891128d9cd81bb14965",
    ("large-v3-turbo", "C"): "f876da69c6539cb716e7ca5781ce5dfcea55b0000b14f8bfaad832492325dff2",
    ("large-v3-turbo", "E"): "6ab3a3466708691ba7012faa0503cafb3b4d4b361dbf68bb1e0e738c6700b26f",
    ("small", "E"): "e310d448cd38f14bd13ab9f64e85a1029a32649454c227e698985eeccb603175",
}
IDENTITY = ("match", "id", "duration_ms", "sha256")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def _baselines(dev, engine):
    verified = dev / "verified"
    source = dev / "labels/references.jsonl"
    require(sha256(verified / "summary.json") == DEV_SUMMARY, "Expected the sealed dev-v4 summary")
    report = read_json(verified / "summary.json")
    snapshot = read_json(dev / "labels/snapshot.json")
    require(snapshot == report["snapshot"] and snapshot["split"] == "dev"
            and set(snapshot["files"]) == {"01", "02", "04"}
            and sha256(source) == snapshot["references_sha256"]
            and engine.config == report["correction"], "Changed development inputs")
    refs = read_lines(source)
    require(len(refs) == snapshot["all"]["clips"] and all(r["split"] == "dev" for r in refs),
            "Incomplete development references")
    records = {(x["model"], x["group"]): x for x in report["results"]}
    predictions = {}
    for key, digest in WHISPER.items():
        file = verified / f"{key[0]}-{key[1]}.jsonl"
        require(sha256(file) == digest, "Modified baseline predictions")
        pred = predictions[key] = read_lines(file)
        stats = score(refs, pred)
        require(all(records[key][k] == v for k, v in stats.items()), "Different baseline scoring")
        for ref, row in zip(refs, pred, strict=True):
            require(all(row[k] == ref[k] for k in ("id", "match")), "Out-of-order baseline")
    return snapshot, refs, predictions, records


def _validate(cache, snapshot, anchor):
    info, clips = cache["summary"], cache["clips"]
    require(info["split"] == "dev" and info["manifest_sha256"] == snapshot["manifest_sha256"],
            "Incompatible split or manifest")
    for name in (info["model"], info["variant"]):
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name),
                "Use a public model and variant name")
    if info["model"] in WEIGHTS:
        check_weights(info["model"], info.get("weights", {}))
        require(info["dictionary_sha256"] == DICTIONARY_SHA and info["language"] == "zh"
                and info["context"] == context(info["variant"].removeprefix("guard-"))
                and info.get("guard") == ("length-or-list-v1" if info["variant"].startswith("guard-") else None),
                "Incompatible glossary or retry policy")
    for old, new in zip(anchor, clips, strict=True):
        require(all(old[k] == new[k] for k in IDENTITY) and isinstance(new["raw_text"], str),
                "Incompatible audio, ordering or text")
    require(type(info["batch_size"]) is int and info["batch_size"] > 0, "Invalid batch size")
    for k in ("load_s", "median_s", "audio_s", "peak_allocated_mib"):
        value = info[k]
        if k == "peak_allocated_mib" and value is None:
            continue
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid timing")
    require(info["median_s"] > 0 and info["audio_s"] > 0
            and abs(info["audio_s"] - sum(c["duration_ms"] for c in clips) / 1000) <= len(clips) / 16000,
            "Wrong timing denominator")


def _process(clips, engine, stage, candidate):
    parser = candidate if stage == "candidate" else engine.parser.parse
    output = []
    start = perf_counter()
    for c in clips:
        text = c["raw_text"]
        if stage != "raw":
            text = engine.correct(text)[0]
        output.append(dict(match=c["match"], id=c["id"], duration_ms=c["duration_ms"],
                           text=text, calls=parser(text)))
    return output, perf_counter() - start


def _count(row):
    return Counter(c["location"] for c in row["calls"])


def _ratio(a, b):
    return a / b if b else None


def _difference(a, b):
    return None if a is None or b is None else a - b


def _analysis(refs, pred, groups):
    """One-to-one matches per clip, script subsets and omission sensitivity."""
    stats = score(refs, pred)
    row = {k: v for k, v in stats.items() if not isinstance(v, dict)}
    for subset in ("location", "other", "short", "han", "mixed"):
        if subset in stats:
            s = stats[subset]
        else:
            ix = groups[subset]
            s = score([refs[i] for i in ix], [pred[i] for i in ix])
        for k in ("n", "edits", "chars", "cer"):
            row[f"{subset}_{k}"] = s[k]

    # Subtract additive counts, never average percentages across rounds.
    omitted = []
    for ix in groups["rounds"].values():
        r = score([refs[i] for i in ix], [pred[i] for i in ix])
        tp, fp, fn, edits, chars = (row[k] - r[k] for k in ("tp", "fp", "fn", "edits", "chars"))
        omitted.append(dict(cer=_ratio(edits, chars), f1=_ratio(2 * tp, 2 * tp + fp + fn)))
    hits = [_count(a) & _count(b) for a, b in zip(refs, pred, strict=True) if a["status"] == "ok"]
    accepted = [a for a in refs if a["status"] == "ok"]
    # In dev-v4 a location occurs at most once within any reference clip.
    require(all(len(_count(a)) == len(a["calls"]) for a in accepted),
            "Repeated location would make the count strata ambiguous")
    presence = [c["location"] in recovered for a, recovered in zip(accepted, hits, strict=True)
                for c in a["calls"] if c["count"] is None]
    row.update(presence_hits=sum(presence), presence_total=len(presence),
               numbered_location_hits=row["tp"] - sum(presence))
    return row, hits, omitted


def _groups(refs, snapshot):
    groups = dict(han=[], mixed=[], rounds=defaultdict(list))
    for i, ref in enumerate(refs):
        number = int(ref["id"].split("-")[0].removeprefix("r"))
        groups["rounds"][number].append(i)
        if ref["status"] == "ok":
            text = normalize(ref["transcript"])
            if re.search(r"[\u3400-\u9fff]", text):
                groups["mixed" if re.search("[a-z]", text) else "han"].append(i)
    require(sorted(groups["rounds"]) == snapshot["rounds"], "Unexpected development rounds")
    return groups


def _paired(result, plain, selected):
    row, hits, omissions = result
    baseline, prior, old_omissions = selected
    row["gained"] = sum((a - b).total() for a, b in zip(hits, prior, strict=True))
    row["lost"] = sum((b - a).total() for a, b in zip(hits, prior, strict=True))
    for k in ("cer", "f1", "joint_accuracy", "false_alarm_rate"):
        row[f"delta_{k}_vs_A"] = _difference(row[k], plain[0][k])
        row[f"delta_{k}_vs_E"] = _difference(row[k], baseline[k])
    for k in ("cer", "f1"):
        diffs = [_difference(a[k], b[k]) for a, b in zip(omissions, old_omissions, strict=True)]
        values = [x for x in diffs if x is not None]
        row[f"loo_{k}_n"] = len(values)
        row[f"loo_{k}_wins"] = sum(x < 0 if k == "cer" else x > 0 for x in values)
        row[f"loo_{k}_delta_min"] = min(values, default=None)
        row[f"loo_{k}_delta_max"] = max(values, default=None)
    return row


def compare(dev, caches, candidate=None):
    engine = Corrector()
    snap, refs, old, records = _baselines(Path(dev), engine)
    groups = _groups(refs, snap)
    plain = _analysis(refs, old["small", "A"], groups)
    primary = _analysis(refs, old["small", "E"], groups)
    rows = []

    def add(model, variant, stage, preds, timing, post):
        stats = _paired(_analysis(refs, preds, groups), plain, primary)
        decode, duration = timing["decode_s"], timing["audio_s"]
        rows.append(dict(model=model, variant=variant, stage=stage, **stats,
                         batch_size=timing.get("batch_size", 1), load_s=timing["load_s"],
                         peak_mib=timing["peak_mib"], audio_s=duration, decode_s=decode, post_s=post,
                         decode_rtf=decode / duration if decode is not None else None,
                         rtf=(decode + post) / duration if decode is not None else None))

    for (model, group), clips in old.items():
        record = records[model, group]
        name = "Whisper-" + model
        variant = "A" if group == "C" else group
        add(name, variant, "raw" if group == "A" else "corrected", clips, record, record["post_s"])
        if candidate and group in ("C", "E"):
            preds, elapsed = _process(clips, engine, "candidate", candidate)
            require(all(p["text"] == c["text"] for p, c in zip(preds, clips, strict=True)),
                    "Correction differs from selected baseline")
            add(name, variant, "candidate", preds, record, elapsed)
    seen = set()
    for path in caches:
        cache = read_json(path)
        _validate(cache, snap, old["small", "A"])
        info = cache["summary"]
        key = info["model"], info["variant"]
        require(key not in seen and key not in {(r["model"], r["variant"]) for r in rows},
                "Duplicate condition")
        seen.add(key)
        timing = dict(batch_size=info["batch_size"], audio_s=info["audio_s"], decode_s=info["median_s"],
                      load_s=info["load_s"], peak_mib=info["peak_allocated_mib"])
        for stage in (("raw", "corrected", "candidate") if candidate else ("raw", "corrected")):
            preds, elapsed = _process(cache["clips"], engine, stage, candidate)
            add(*key, stage, preds, timing, elapsed)
    require(seen, "No challenger supplied")
    return dict(split="dev", clips=len(refs), accepted=snap["usable"]["clips"],
                rounds=len(groups["rounds"]), rows=rows)


def _pct(value):
    return "N/A" if value is None else f"{value:.2%}"


def _fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def _points(value):
    return "N/A" if value is None else f"{100 * value:+.2f} pp"


def markdown(data):
    first = data["rows"][0]
    lines = ["# EchoStrike | Development comparison", "",
             f"All systems use the same {data['clips']} clips from {data['rounds']} development rounds. "
             f"Quality metrics cover {data['accepted']} accepted clips. This is an exploratory comparison. "
             "There are no held-out results.", "",
             "## Recognition before post-processing", "",
             "Compare Whisper A to plain raw variants for model effects. A map variant may also use "
             "context. Guarded variants retry overly long captions or lists of at least five locations "
             "without context. The mixed subset contains both Han and Latin letters in the reference, including "
             "map labels. Han excludes Latin letters. Digits are allowed in both. Short means under 1 s. "
             f"Subset CER uses {first['han_n']} Han clips, {first['mixed_n']} mixed clips, "
             f"{first['short_n']} short clips and {first['location_n']} clips with a location.", "",
             "| Model / variant | Edits / chars | CER | Han | Mixed | Short | With location | Empty | Batch | Decode RTF |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        if r["stage"] == "raw":
            lines.append(f"| {r['model']} / {r['variant']} | {r['edits']} / {r['chars']} | "
                         f"{_pct(r['cer'])} | {_pct(r['han_cer'])} | {_pct(r['mixed_cer'])} | "
                         f"{_pct(r['short_cer'])} | {_pct(r['location_cer'])} | {r['empty']} | "
                         f"{r['batch_size']} | {_fmt(r['decode_rtf'])} |")
    lines += ["", "## Enemy reports and transcript quality", "",
              "Raw uses the frozen parser. Corrected adds phonetic correction. A corrected corresponds "
              "to group C in the original comparison. Candidate uses the "
              "same correction with exploratory parsing rules. Whisper E uses guarded map prompting. "
              "Whisper-small E corrected is the selected baseline. RTF includes text processing on "
              "all clips. Batch sizes can differ. N/A denotes missing timing or an undefined rate.", "",
              "| Model / variant / stage | TP / FP / FN | P | R | F1 | Alarms / negatives | Joint / numbered | CER | RTF |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        lines.append(f"| {r['model']} / {r['variant']} / {r['stage']} | {r['tp']} / {r['fp']} / {r['fn']} | "
                     f"{_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | "
                     f"{r['false_alarms']} / {r['negatives']} | {r['joint_correct']} / {r['joint_total']} | "
                     f"{_pct(r['cer'])} | {_fmt(r['rtf'])} |")
    lines += ["", "## Location recovery by type of warning", "",
              "A presence warning means at least one opponent. The numbered location column checks "
              "the place alone. Joint hits require the exact count as well.", "",
              "| Model / variant / stage | Presence | Numbered location | Joint hits |",
              "|---|---|---|---|"]
    for r in data["rows"]:
        if r["stage"] == "candidate" or (r["model"], r["variant"], r["stage"]) == (
                "Whisper-small", "E", "corrected"):
            lines.append(f"| {r['model']} / {r['variant']} / {r['stage']} | "
                         f"{r['presence_hits']} / {r['presence_total']} | "
                         f"{r['numbered_location_hits']} / {r['joint_total']} | "
                         f"{r['joint_correct']} / {r['joint_total']} |")
    lines += ["", "## Paired changes relative to Whisper-small E corrected", "",
              "Gains and losses count matched locations in the same clips. Deltas are differences in "
              "percentage points. Each omission drops one entire round and recomputes both pooled "
              "metrics. Wins count strict improvements among defined pairs. These overlapping subsets "
              "measure sensitivity to one round. They do not estimate generalization.", "",
              "| Model / variant / stage | Gained | Lost | F1 delta | CER delta | F1 wins | CER wins |",
              "|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        lines.append(f"| {r['model']} / {r['variant']} / {r['stage']} | {r['gained']} | {r['lost']} | "
                     f"{_points(r['delta_f1_vs_E'])} | {_points(r['delta_cer_vs_E'])} | "
                     f"{r['loo_f1_wins']} / {r['loo_f1_n']} | {r['loo_cer_wins']} / {r['loo_cer_n']} |")
    lines += ["", "The CSV and JSON use fractions and include subset counts, timing, memory, paired "
              "differences from Small A and E and the range of paired differences across omissions.", ""]
    return "\n".join(lines)


def publish(data, output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (folder / "results.md").write_text(markdown(data), encoding="utf8")
        with (folder / "conditions.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data["rows"][0]))
            writer.writeheader()
            writer.writerows(data["rows"])
        folder.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--caches", nargs="+", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--candidate", action="store_true")
    args = cli.parse_args()
    parse = None
    if args.candidate:
        from experiments.asr4_candidates import parse_candidate as parse
    publish(compare(args.dev, args.caches, parse), args.output)
    print(args.output / "results.md")
