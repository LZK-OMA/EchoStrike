"""Replay team warning experiments on pinned development caches only."""
import argparse
import csv
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from experiments import asr4_team_controls as controls
from experiments.asr4_challenger import echo
from experiments.asr4_challenger_score import IDENTITY, _analysis, _groups, _paired, _validate, require
from experiments.asr4_metrics import score
from experiments.asr4_results import METRICS
from experiments.asr4_team import parse_team, visible_locations
from experiments.asr4_team_select import choose_team
from experiments.asr4_trio import ORDER
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


ROOT = Path(__file__).resolve().parents[1] / "outputs/ASR4-Dust2"
PLAN = Path(__file__).with_name("asr4_team_plan.json")
BASE, FIXED, SELECTED = "frozen", "fixed", "guarded"


def _check_plan():
    plan = read_json(PLAN)
    require(plan["version"] == 1 and plan["split"] == "dev" and plan["batches"] == ["01", "02", "04"]
            and plan["order"] == ORDER and plan["audit_sha256"] == controls.AUDIT_SHA256
            and plan["rescore_sha256"] == controls.RESCORE_SHA256, "Unexpected team development plan")
    require(set(plan["source_sha256"]) == {"asr4_team.py", "asr4_team_select.py", "asr4_team_controls.py",
                                           "asr4_team_eval.py"}, "Incomplete supplement source list")
    for name, digest in plan["source_sha256"].items():
        require(sha256(PLAN.with_name(name)) == digest, f"Team supplement changed: {name}")
    return plan


def _extra_sources(root, plan, anchor):
    snapshot = read_json(root / "runs/dev-v5/labels/snapshot.json")
    for name, digest in plan["extra_development_caches"].items():
        path = root / "runs/dev-cn1/cache" / f"{name}.json"
        require(sha256(path) == digest, "Changed exploratory development cache")
        data = read_json(path)
        _validate(data, snapshot, anchor)
        require(name == data["summary"]["model"] + "-" + data["summary"]["variant"],
                "Wrong exploratory model or context")
        yield data["clips"]


def reselect(sources, names, engine, limit):
    """Only raw text and duration go to the selector. Identity stays here."""
    require(len(sources) == len(names) >= 3, "Expected the frozen trio first")
    for clips in zip(*sources, strict=True):
        first = clips[0]
        require(all(c[k] == first[k] for c in clips for k in IDENTITY), "Unpaired team inputs")
        raw = [c["raw_text"] for c in clips]
        i, text, calls = choose_team(raw, first["duration_ms"], engine, max_distance=limit)
        selected = names[i] if i >= 0 else "abstain"
        source = raw[i] if i >= 0 else ""
        require(text == engine.correct(source)[0] and calls == parse_team(text),
                "Expected one intact caption and its own calls")
        yield dict(**{k: first[k] for k in IDENTITY}, text=text, raw_text=source, calls=calls, selected=selected)


def _conditions(root, plan, sources, engine, extra):
    # The caller has verified a byte-pinned original and recreated every selection.
    old = read_lines(root / "runs/dev-cn1/private/recommended.jsonl")
    fixed = [dict(row, calls=parse_team(row["text"])) for row in old]
    predictions = {BASE: old, FIXED: fixed}
    for name, limit in plan["selection"].items():
        predictions[name] = list(reselect(sources, ORDER, engine, limit))
    predictions["no-repeat-repair"] = [
        dict(row, calls=parse_team(row["text"], repeated_repairs=False)) for row in predictions[SELECTED]]
    if extra:
        extended = [*sources, *_extra_sources(root, plan, sources[-1])]
        names = [*ORDER, *plan["extra_development_caches"]]
        predictions["extra"] = list(reselect(extended, names, engine, plan["selection"][SELECTED]))
    return predictions


def _trio_mentions(sources, engine):
    """Reference-free diagnostic index, never used to compose a prediction."""
    for clips in zip(*sources, strict=True):
        yield set().union(*(visible_locations(engine.correct(c["raw_text"])[0]) for c in clips
                            if not echo(c["raw_text"], c["duration_ms"])))


def _locations(row):
    return {c["location"] for c in row["calls"]}


def _joint(row):
    return {(c["location"], c["count"]) for c in row["calls"] if c["count"] is not None}


def _audit(refs, old, rows, available):
    """Partition every miss and record paired changes in a private file."""
    for r, a, b, trio in zip(refs, old, rows, available, strict=True):
        require(all(a[k] == b[k] for k in IDENTITY) and all(a[k] == r[k] for k in ("match", "id")),
                "Out-of-order team comparison")
        if r["status"] != "ok":
            continue
        gold, prior, now = map(_locations, (r, a, b))
        require(all(len(_locations(x)) == len(x["calls"]) for x in (r, a, b)),
                "Repeated location in paired comparison")
        missing = gold - now
        present = missing & visible_locations(b["text"])
        other = (missing - present) & trio
        unavailable = missing - present - other
        truth = normalize(r["transcript"])
        delta = (Levenshtein.distance(truth, normalize(b["text"]))
                 - Levenshtein.distance(truth, normalize(a["text"])))
        yield dict(match=r["match"], id=r["id"], gained=sorted((gold & now) - prior),
                   lost=sorted((gold & prior) - now), extra=sorted(now - gold),
                   visible_miss=sorted(present), other_trio_miss=sorted(other),
                   absent_trio_miss=sorted(unavailable), joint_gained=sorted((_joint(r) & _joint(b)) - _joint(a)),
                   joint_lost=sorted((_joint(r) & _joint(a)) - _joint(b)),
                   missed_counts=sorted(_joint(r) - _joint(b)),
                   unsupported_counts=sorted(_joint(b) - _joint(r)),
                   text_changed=a["text"] != b["text"], edits_delta=delta)


def _subsets(refs, old, changes):
    keys = {x["id"] for x in changes}
    indices = {"short": [], "single": [], "multi": [], "added": [], "negative": []}
    for i, (ref, pred) in enumerate(zip(refs, old, strict=True)):
        if ref["status"] != "ok":
            continue
        if pred["duration_ms"] < 1000:
            indices["short"].append(i)
        n = len(ref["calls"])
        indices["negative" if not n else "single" if n == 1 else "multi"].append(i)
        if ref["id"] in keys:
            indices["added"].append(i)
    require(len(indices["added"]) == len(keys) == len(changes), "Mismatched revision audit")
    return indices


def _per_location(refs, audits):
    """Keep rare locations and wrong-location alarms visible, including B floors."""
    expected = Counter(loc for r in refs if r["status"] == "ok" for loc in _locations(r))
    for name, audit in audits.items():
        errors = {key: Counter(loc for item in audit for loc in item[key])
                  for key in ("extra", "visible_miss", "other_trio_miss", "absent_trio_miss")}
        for loc in sorted(expected.keys() | errors["extra"].keys()):
            missing = {key: counts[loc] for key, counts in errors.items() if key != "extra"}
            fn = sum(missing.values())
            yield dict(condition=name, location=loc, targets=expected[loc],
                       tp=expected[loc] - fn, fp=errors["extra"][loc], fn=fn, **missing)


def _evaluate(refs, predictions, available, snapshot, changes):
    groups = _groups(refs, snapshot)
    old = predictions[BASE]
    subsets = _subsets(refs, old, changes)
    exact = [i for i in subsets["added"] if normalize(refs[i]["transcript"]) == normalize(old[i]["text"])]
    base = _analysis(refs, old, groups)
    fixed = _analysis(refs, predictions[FIXED], groups)
    require(all(a == dict(b, calls=a["calls"]) for a, b in zip(old, predictions[FIXED], strict=True))
            and fixed[0]["edits"] == base[0]["edits"], "Parser-only captions changed")
    rows, strata, audits = [], [], {}
    for name, pred in predictions.items():
        analysis = _analysis(refs, pred, groups)
        # The historical helper updates its input row in place.
        paired = _paired(analysis, base, base).copy()
        step = _paired(analysis, fixed, fixed)
        audit = audits[name] = list(_audit(refs, old, pred, available))

        def total(key):
            return sum(len(x[key]) for x in audit)

        require(total("gained") == paired["gained"] and total("lost") == paired["lost"]
                and total("extra") == paired["fp"]
                and sum(total(k) for k in ("visible_miss", "other_trio_miss", "absent_trio_miss")) == paired["fn"]
                and sum(x["edits_delta"] for x in audit) == paired["edits"] - base[0]["edits"],
                f"Inconsistent paired audit for {name}")
        row = dict(condition=name, **{k: paired[k] for k in (*METRICS, "presence_hits", "presence_total",
                   "numbered_location_hits", "gained", "lost")}, gained_vs_fixed=step["gained"],
                   lost_vs_fixed=step["lost"], changed=sum(x["text_changed"] for x in audit),
                   improved=sum(x["edits_delta"] < 0 for x in audit),
                   worsened=sum(x["edits_delta"] > 0 for x in audit))
        for k in ("joint_gained", "joint_lost", "visible_miss", "other_trio_miss", "absent_trio_miss",
                  "unsupported_counts"):
            row[k] = total(k)
        for baseline, result in ((BASE, paired), (FIXED, step)):
            row.update({f"{k}_vs_{baseline}": v for k, v in result.items() if k.startswith("loo_")})
        for subset, indices in subsets.items():
            stats = score([refs[i] for i in indices], [pred[i] for i in indices])
            strata.append(dict(condition=name, subset=subset, **{k: stats[k] for k in METRICS}))
            if subset == "added":
                row.update(added_hits=stats["tp"], added_targets=stats["tp"] + stats["fn"])
                row["added_exact_clips"] = len(exact)
                row["added_exact_complete"] = sum(_locations(refs[i]) == _locations(pred[i]) for i in exact)
        rows.append(row)
    return rows, strata, audits


def _summary(root, extra):
    plan = _check_plan()
    verified = controls.verify_controls(root)
    v5 = root / "runs/dev-v5"
    engine = Corrector()
    sources = controls.load_sources(root)
    predictions = _conditions(root, plan, sources, engine, extra)
    available = list(_trio_mentions(sources, engine))

    # Scoring starts only after producing all systems. The separate clean-text
    # diagnostic is never supplied to any selection or ASR prediction step.
    snapshot = read_json(v5 / "labels/snapshot.json")
    refs = read_lines(v5 / "labels/references.jsonl")
    changes = read_lines(v5 / "changes.jsonl")
    rows, strata, audits = _evaluate(refs, predictions, available, snapshot, changes)
    accepted = [r for r in refs if r["status"] == "ok"]
    clean = score(accepted, [
        dict(match=r["match"], id=r["id"], duration_ms=t["duration_ms"], text=r["transcript"],
             calls=parse_team(r["transcript"])) for r, t in zip(refs, predictions[BASE], strict=True)
        if r["status"] == "ok"])
    baseline = next(c for c in verified if c["condition"] == "selection/trio")
    require(all(rows[0][k] == baseline[k] for k in METRICS), "Trio baseline drift")
    data = dict(split="dev", version=plan["version"], batches=plan["batches"], status=snapshot["status"],
                rounds=len(snapshot["rounds"]), reference_sha256=snapshot["references_sha256"],
                plan_sha256=sha256(PLAN), controls=verified, rows=rows, subsets=strata,
                locations=list(_per_location(refs, audits)),
                source_counts={k: dict(Counter(x["selected"] for x in v)) for k, v in predictions.items()},
                clean_text_diagnostic={k: clean[k] for k in METRICS if k not in ("cer", "chars", "edits", "empty")})
    return data, predictions, audits


def _markdown(data):
    lines = ["# Dust II team warnings | Development supplement", "",
             "Batches 01, 02 and 04. Cached captions only. The team clarified the convention after "
             "annotation review. These comparisons use the same accepted v5 clips. "
             "All 25 original conditions, including the frozen primary, are unchanged.", "",
             "| Condition | TP / FP / FN | Precision | Recall | F1 | Alarms | Joint | CER | + / − vs frozen |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        lines.append(f"| {r['condition']} | {r['tp']} / {r['fp']} / {r['fn']} | {r['precision']:.2%} | "
                     f"{r['recall']:.2%} | {r['f1']:.2%} | {r['false_alarms']} / {r['negatives']} | "
                     f"{r['joint_correct']} / {r['joint_total']} | {r['cer']:.2%} | {r['gained']} / {r['lost']} |")
    lines += ["", "## Misses by lexical evidence", "",
              "| Condition | In selected caption | In another trio caption only | Absent from all three |",
              "|---|---|---|---|"]
    for r in data["rows"]:
        lines.append(f"| {r['condition']} | {r['visible_miss']} | {r['other_trio_miss']} | "
                     f"{r['absent_trio_miss']} |")
    lines += ["", "The diagnostic searches for the expected location using dictionary aliases and "
              "scoped short forms. It ignores question and intent filters. Other trio captions pass "
              "the original echo check. The optional extra row still uses the original trio for comparison.",
              "", "See conditions.csv for paired changes, subsets.csv for short, single, multi, added "
              "and negative clips, locations.csv for map-level errors, and controls.csv for the reproduced historical matrix. "
              "The private directory contains clip-level data. Keep it local.", ""]
    return "\n".join(lines)


def _publish(folder, data, predictions, audits):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        dest = Path(temp) / "team"
        private = dest / "private"
        private.mkdir(parents=True)
        for name, rows in predictions.items():
            write_jsonl(private / f"{name}.jsonl", rows)
            write_jsonl(private / f"{name}-audit.jsonl", audits[name])
        for filename, key in (("conditions", "rows"), ("controls", "controls"), ("subsets", "subsets"),
                              ("locations", "locations")):
            with (dest / f"{filename}.csv").open("x", newline="", encoding="utf8") as out:
                writer = csv.DictWriter(out, fieldnames=list(data[key][0]))
                writer.writeheader()
                writer.writerows(data[key])
        (dest / "team-plan.json").write_bytes(PLAN.read_bytes())
        require(sha256(dest / "team-plan.json") == data["plan_sha256"], "Plan changed during replay")
        (dest / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (dest / "results.md").write_text(_markdown(data), encoding="utf8")
        dest.rename(folder)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-team-v1", help="Fresh dev-team-* directory under runs")
    cli.add_argument("--extra", action="store_true", help="Also evaluate three additional development caches")
    args = cli.parse_args(argv)
    if not re.fullmatch(r"dev-team-[a-z0-9][a-z0-9_-]*", args.name):
        cli.error("Use a fresh dev-team-* directory name")
    folder = ROOT / "runs" / args.name
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    _publish(folder, *_summary(ROOT, args.extra))
    print(folder / "results.md")


if __name__ == "__main__":
    main()
