"""Build private replay bundles from the audited dev-fast-v1 recommendation."""
import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from experiments.asr4_replay import export_round
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector

PLAN = Path(__file__).with_name("asr4_fast_plan.json")
RECOMMENDED = "comparison/private/both.jsonl"
ALIASES = {"Qwen3-ASR-1.7B-guard-team": "q17-team",
           "Qwen3-ASR-0.6B-guard-terms": "q06-terms", "Whisper-small-E": "small-E"}
SCORED = {("tiny-contrast", "site-repeat"), ("whisper-contrast", "acoustic")}


def candidates(folder, files):
    """Index free decodes by source, match and clip. Never substitute a supporting vote."""
    index = {}

    def add(source, row, raw):
        key = source, row["match"], row["id"]
        if key in index or not isinstance(raw, str) or type(row["duration_ms"]) is not int:
            raise ValueError(f"Duplicate or invalid candidate: {key}")
        index[key] = row["sha256"], row["duration_ms"], raw

    def checked(name):
        path = folder / name
        if sha256(path) != files[name]:
            raise ValueError(f"Changed development cache: {name}")
        return path

    for name in files:
        if name.startswith(("common-", "routed-")) and name.endswith(".json"):
            for source, clips in read_json(checked(name))["clips"].items():
                for row in clips:
                    add(source, row, row["raw_text"])
    for row in read_lines(checked("results/private/probes.jsonl")):
        for source, raw in row.get("ctc", {}).items():
            add(source, row, raw)
        for i, raw in enumerate(row.get("free", [])):
            add(f"tiny-{i}", row, raw)
    # Both selectors return the first free decode after checking the second.
    for row in read_lines(checked("quantity/private/raw.jsonl")):
        for model in ("q06", "q17"):
            add(model + "-free", row, row[model]["free"][0])
    for row in read_lines(checked("probe-medium/private/raw.jsonl")):
        add("medium", row, row["free"][0])
    return index


def adapt(predictions, index):
    engine = Corrector()
    for row in predictions:
        selected = row["selected"]
        if (selected, row.get("reason")) in SCORED:
            if "raw_text" in row:
                raise ValueError("Scored hypothesis unexpectedly has a transcript")
            # The frozen exporter requires a string. Keep the distinction from
            # a genuine empty decode in explicit metadata for the viewer.
            yield dict(row, raw_text="", raw_status="unavailable")
            continue
        source = ALIASES.get(selected, selected)
        key = source, row["match"], row["id"]
        if key not in index:
            raise ValueError(f"Missing selected candidate: {key}")
        digest, duration, raw = index[key]
        if (digest != row["sha256"] or duration != row["duration_ms"]
                or ("raw_text" in row and row["raw_text"] != raw)):
            raise ValueError(f"Candidate mismatch: {key}")
        if "raw_text" in row:
            yield dict(row, raw_status="original")
            continue
        text = raw if source in ("medium", "q06-free", "q17-free") else engine.correct(raw)[0]
        if text != row["text"]:
            raise ValueError(f"Candidate does not reproduce the selected caption: {key}")
        yield dict(row, raw_text=raw, raw_status="recovered")


def attach_sources(bundle, predictions):
    """The frozen exporter allowlists caption fields. Add only display metadata."""
    path = bundle / "utterances.jsonl"
    rows = read_lines(path)
    for row in rows:
        pred = predictions[row["match"], row["id"]]
        row.update({k: pred[k] for k in ("raw_status", "selected", "reason") if k in pred})
    pending = bundle / "captions.tmp"
    write_jsonl(pending, rows)
    pending.replace(path)


def build(root, name, rounds):
    if not re.fullmatch(r"dev-viewer-[a-z0-9][a-z0-9_-]*", name) or not rounds:
        raise ValueError("Choose a fresh dev-viewer-* name and at least one development round")
    output = root / "runs" / name
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    plan = read_json(PLAN)
    if (plan["name"], plan["split"], plan["batches"]) != ("dev-fast-v1", "dev", ["01", "02", "04"]):
        raise ValueError("Expected the audited development plan")
    folder = root / "runs" / plan["name"]
    source = folder / RECOMMENDED
    if sha256(source) != plan["files"][RECOMMENDED]:
        raise ValueError("Changed recommended predictions")
    rows = list(adapt(read_lines(source), candidates(folder, plan["files"])))
    report = dict(source=plan["name"], source_sha256=plan["files"][RECOMMENDED],
                  raw_status=Counter(r["raw_status"] for r in rows), rounds=[])
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "viewer"
        stage.mkdir()
        compatible = stage / "compatible.jsonl"
        write_jsonl(compatible, rows)
        by_key = {(r["match"], r["id"]): r for r in rows}
        for number in rounds:
            bundle = stage / f"replay-r{number:02d}"
            # Validates the entire dev split before writing any single round.
            result = export_round(root / "dataset", root / "replay", compatible, number, bundle)
            attach_sources(bundle, by_key)
            report["rounds"].append(result)
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        stage.rename(output)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path("outputs/ASR4-Dust2"))
    cli.add_argument("--name", default="dev-viewer-v1")
    cli.add_argument("--round", type=int, nargs="+", dest="rounds", default=[7])
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
