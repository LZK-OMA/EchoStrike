"""Replay dev-v5 controls, compare complete captions, and publish private diagnostics."""
import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from experiments import asr4_short_cache as cache, asr4_team_eval as team
from experiments.asr4_challenger import echo
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_decode import ROOT, cache_dir
from experiments.asr4_short_metrics import FLOORS, evaluate
from experiments.asr4_short_parse import parse_short
from experiments.asr4_short_select import choose_index, recurring
from experiments.asr4_team import parse_team, visible_locations
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector


def _plan():
    plan = read_json(cache.PLAN)
    require(plan["split"] == "dev" and plan["batches"] == ["01", "02", "04"]
            and plan["version"] == 1 and tuple(plan["cache_sha256"]) == cache.CACHED + cache.NEW
            and plan["prior_summary_sha256"] == cache.TEAM_SUMMARY, "Unexpected short-call development plan")
    expected = {f"asr4_short_{part}.py" for part in (
        "decode", "whisper", "repeat", "cache", "select", "parse", "metrics", "eval")}
    require(set(plan["source_sha256"]) == expected, "Short-call source inventory changed")
    for name, digest in plan["source_sha256"].items():
        require(sha256(cache.PLAN.with_name(name)) == digest, f"Changed supplement code: {name}")
    return plan


def _correct(key, clips, engine):
    for c in clips:
        raw = c["raw_text"]
        text = "" if echo(raw, c["duration_ms"]) else engine.correct(raw)[0]
        yield dict(**{k: c[k] for k in IDENTITY}, raw_text=raw, text=text, calls=parse_team(text),
                   selected=key, **({"repeated": c["repeated"]} if "repeated" in c else {}))


def _select(primary, sources, *, restricted=(), **kwargs):
    """Align by identity, hand off only strings and the pre-transform duration."""
    for main, *candidates in zip(primary, *sources, strict=True):
        require(all(row[k] == main[k] for row in candidates for k in IDENTITY), "Unpaired alternatives")
        # A failed repetition probe just copied the digits caption. Give it no second vote.
        texts = [r["text"] if r.get("repeated", True) else "" for r in candidates]
        for i in restricted:
            if not recurring(main["text"], texts[i]):
                texts[i] = ""
        index = choose_index(main["text"], texts, main["duration_ms"], **kwargs)
        yield main if index < 0 else candidates[index]


def _reparse(rows):
    return [dict(row, calls=parse_short(row["text"])) for row in rows]


def _conditions(prior, raw, recipes):
    engine = Corrector()
    primary = prior["guarded"]
    sources = {k: list(_correct(k, rows, engine)) for k, rows in raw.items()}
    result = {k: prior[k] for k in ("frozen", "fixed", "guarded")}
    result.update(sources)
    result["parser-only"] = _reparse(primary)
    for name, recipe in recipes.items():
        keys = recipe["sources"]
        require(name not in result and keys and len(keys) == len(set(keys)), "Duplicated experiment or source")
        restricted = [keys.index(k) for k in recipe.get("recurring_only", [])]
        result[name] = list(_select(primary, [sources[k] for k in keys], restricted=restricted,
                                    **recipe.get("options", {})))
        if recipe.get("reparse"):
            result[name + "-parsed"] = _reparse(result[name])
    return result


def _evidence(primary, rows):
    for main, *alts in zip(primary, *rows, strict=True):
        yield set().union(*(visible_locations(x["text"]) for x in [main, *alts]))


def _assess(refs, prior, predictions, recipes):
    primary = prior["guarded"]
    metrics = {key: evaluate(refs, primary, rows) for key, rows in predictions.items()}
    for key in ("parser-only", *(name + "-parsed" for name, r in recipes.items() if r.get("reparse"))):
        parent = "guarded" if key == "parser-only" else key.removesuffix("-parsed")
        require(all(a == dict(b, calls=a["calls"]) for a, b in zip(predictions[parent], predictions[key], strict=True))
                and metrics[key]["overall"]["edits"] == metrics[parent]["overall"]["edits"],
                f"Parser changed captions: {key}")
    audits, coverage = {}, {}
    for name, recipe in recipes.items():
        evidence = list(_evidence(primary, [predictions[k] for k in recipe["sources"]]))
        for key in (name, name + "-parsed") if recipe.get("reparse") else (name,):
            logs = []
            counts = {}
            for scope in ("overall", "short", "floors", "short_floors"):
                counts[scope] = dict(visible=0, alternative=0, absent=0)
            for a, p in zip(team._audit(refs, primary, predictions[key], evidence),
                            (r for r, ref in zip(predictions[key], refs, strict=True) if ref["status"] == "ok"),
                            strict=True):
                a["source"] = p["selected"]
                a["duration_ms"] = p["duration_ms"]
                for old, new in (("visible_miss", "visible"), ("other_trio_miss", "alternative"),
                                 ("absent_trio_miss", "absent")):
                    places = a[new] = a.pop(old)
                    for scope, totals in counts.items():
                        if scope.startswith("short") and a["duration_ms"] >= 1000:
                            continue
                        totals[new] += len(FLOORS.intersection(places)) if scope.endswith("floors") else len(places)
                logs.append(a)
            for scope, totals in counts.items():
                require(sum(totals.values()) == metrics[key][scope]["fn"], "Incomplete miss partition")
            for field in ("gained", "lost", "joint_gained", "joint_lost"):
                require(sum(len(a[field]) for a in logs) == metrics[key]["overall"][field], "Paired change drift")
            audits[key] = logs
            coverage[key] = counts
    return metrics, audits, coverage


def _summary(name):
    plan = _plan()
    previous, prior = cache.replay()
    raw, digests, metadata = cache.load(name, prior["guarded"])
    if name == plan["recorded_run"]:
        require(digests == plan["cache_sha256"], "Recorded development captions changed")
    predictions = _conditions(prior, raw, plan["recipes"])
    refs = read_lines(ROOT / "runs/dev-v5/labels/references.jsonl")
    metrics, audits, coverage = _assess(refs, prior, predictions, plan["recipes"])
    for key in ("frozen", "fixed", "guarded"):
        old = next(r for r in previous["rows"] if r["condition"] == key)
        require(all(metrics[key]["overall"][k] == old[k] for k in team.METRICS), "Control score drift")
    data = dict(version=plan["version"], split="dev", batches=previous["batches"], status=previous["status"],
                rounds=previous["rounds"], reference_sha256=previous["reference_sha256"],
                plan_sha256=sha256(cache.PLAN), cache_sha256=digests, decoders=metadata,
                controls=previous["controls"], team_controls=previous["rows"], metrics=metrics, coverage=coverage,
                changes={k: dict(Counter(a["source"] for a in logs if a["text_changed"]))
                         for k, logs in audits.items()})
    return data, predictions, audits


def _table(data):
    lines = ["# Short calls and B floors on dev-v5", "",
             "All 435 inputs are from 01, 02 and 04. Only the 396 accepted clips contribute to quality. "
             "Changes are paired against guarded. Floor false positives include off-target positive clips.", "",
             "| Condition | TP / FP / FN | F1 | CER | Short F1 | Short CER | B1 | B2 | Floor FP | Joint | Alarms | + / − |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, stats in data["metrics"].items():
        a, s = stats["overall"], stats["short"]
        lines.append(f"| {key} | {a['tp']} / {a['fp']} / {a['fn']} | {a['f1']:.2%} | {a['cer']:.2%} | "
                     f"{s['f1']:.2%} | {s['cer']:.2%} | {stats['b1']['tp']} / 19 | {stats['b2']['tp']} / 8 | "
                     f"{stats['floors']['fp']} | {a['joint_correct']} / {a['joint_total']} | "
                     f"{a['false_alarms']} / {a['negatives']} | {a['gained']} / {a['lost']} |")
    lines += ["", "Only rows ending in -parsed and parser-only use the additional grammar. "
              "See metrics.csv for all seven slices, including exact counts, swaps and lexical mentions. "
              "The private subdirectory contains clip-level material and must stay local.", ""]
    return "\n".join(lines)


def _publish(folder, data, predictions, audits):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp) / "results"
        private = dest / "private"
        private.mkdir(parents=True)
        for key, rows in predictions.items():
            write_jsonl(private / f"{key}.jsonl", rows)
        for key, rows in audits.items():
            write_jsonl(private / f"{key}-audit.jsonl", rows)
        metrics = [dict(condition=key, scope=scope, **stats) for key, groups in data["metrics"].items()
                   for scope, stats in groups.items()]
        for name, rows in (("metrics", metrics), ("controls", data["controls"]), ("team", data["team_controls"])):
            with (dest / (name + ".csv")).open("x", newline="", encoding="utf8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (dest / "plan.json").write_bytes(cache.PLAN.read_bytes())
        require(sha256(dest / "plan.json") == data["plan_sha256"], "Plan changed during scoring")
        (dest / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (dest / "results.md").write_text(_table(data), encoding="utf8")
        dest.rename(folder)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default="dev-short-v1")
    cli.add_argument("--verify", action="store_true", help="Replay and compare every file to the stored result")
    args = cli.parse_args(argv)
    folder = cache_dir(args.name).parent / "results"
    if args.verify:
        if not folder.is_dir() or folder.is_symlink():
            raise FileNotFoundError(folder)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            check = Path(tmp) / "replay"
            _publish(check, *_summary(args.name))
            for path in check.rglob("*"):
                if path.is_file():
                    require(sha256(path) == sha256(folder / path.relative_to(check)), f"Replay changed {path.name}")
        print("Verified development tables, captions and paired audits.")
    else:
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        _publish(folder, *_summary(args.name))
        print(folder / "results.md")


if __name__ == "__main__":
    main()
