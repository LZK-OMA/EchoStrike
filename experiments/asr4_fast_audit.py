"""Replay the development record without loading recognizers or invoking formal evaluation."""
import argparse
import json
from pathlib import Path

from experiments import asr4_fast_decode as fast, asr4_fast_eval as ev, asr4_fast_probe as probes
from experiments import asr4_fast_control as control, asr4_fast_quantity as quantity
from experiments import asr4_fast_stress as stress, asr4_fast_padding as padding, asr4_fast_compare as compare
from experiments.asr4_challenger_score import require
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json

PLAN = Path(__file__).with_name("asr4_fast_plan.json")


def quality_check(metrics, baseline):
    for key in ("overall", "floors", "short", "short_floors", "b1", "b2", "long"):
        new, old = metrics[key], baseline[key]
        require(not new["lost"] and not new["joint_lost"] and not new["worsened"]
                and all(new[k] <= old[k] for k in ("fp", "edits", "false_alarms", "unsupported_counts",
                                                   "b1_as_b2", "b2_as_b1", "mention_fp")),
                "Development regression in " + key)


def snapshot():
    name = fast.NAME
    folder = fast.root(name)
    ev.run(name, True)
    control.run(name, True)
    quantity.run(name, True)
    for checkpoint in probes.MODELS:
        probes.run(name, checkpoint, True)
    stress.run(name, True)
    padding.run(name, True)
    compare.run(name, True)
    main = read_json(folder / "results/summary.json")
    paired = read_json(folder / "comparison/summary.json")
    require(not any(main["drift"].values()) and all(not t["changed"] and not t["skipped"]
            for t in main["raw"].values()), "Restored response drift")
    for key, scores in paired["scores"].items():
        quality_check(scores, paired["scores"]["fast"])
    files = sorted(p for p in folder.rglob("*") if p.suffix in (".json", ".jsonl"))
    code = sorted(p for prefix in ("asr4_fast_", "test_asr4_fast") for p in PLAN.parent.glob(prefix + "*.py"))
    return dict(version=1, split="dev", batches=ev.BATCHES, name=name, prior=ev.PARENT,
                status="Exploratory development only. One short B2 recording. No formal evaluation.",
                code={p.name: sha256(p) for p in code},
                files={p.relative_to(folder).as_posix(): sha256(p) for p in files},
                timing=main["timing"], seconds=paired["seconds"], rtf=paired["rtf"],
                comparison=read_json(folder / "control/summary.json")["results"],
                metrics={k: {s: {m: v[s][m] for m in ("tp", "fp", "fn", "edits", "joint_correct")}
                             for s in ("overall", "short", "floors", "b1", "b2")} for k, v in paired["scores"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    data = snapshot()
    if args.record:
        with PLAN.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        require(read_json(PLAN) == data, "Changed record")
    print("Verified", len(data["code"]), "sources and", len(data["files"]), "private artifacts")
