"""Reproduce the 25 original ASR-4 conditions on dev-v5 from local caches only."""
from pathlib import Path

from experiments import asr4_test_run as frozen, asr4_trio as trio
from experiments.asr4_challenger_score import _validate, require
from experiments.asr4_metrics import score
from experiments.asr4_results import METRICS, PAIRS
from experiments.asr4_select import select_clips
from experiments.asr4_windows import _summarize
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.asr.merge import plan_windows
from src.audio.extract import read_json
from src.correction import Corrector


AUDIT_SHA256 = "8418a2c34db094b7f2467e05a072fbb152755fc7498565e90a40a4bfdc163271"
RESCORE_SHA256 = "f13d26c78d9cc974689766081db4fa40de9692580e8e52e0b1d3f0cb15958fdd"
PRIOR = ("tp", "fp", "fn", "f1", "negatives", "false_alarms", "cer", "joint_accuracy")


def _checked(path, digest):
    require(sha256(path) == digest, f"Changed development input: {path.name}")
    return path


def _manifest(root, snapshot):
    require(snapshot["split"] == "dev" and set(snapshot["files"]) == {"01", "02", "04"},
            "Expected only development batches")
    path = _checked(root / "dataset/dev.jsonl", snapshot["manifest_sha256"])
    rows = [r for r in read_lines(path) if not r["pilot"]]
    require(len(rows) == snapshot["all"]["clips"] and all(r["split"] == "dev" for r in rows),
            "Incomplete development manifest")
    return rows


def _aligned(rows, clips):
    for row, clip in zip(rows, clips, strict=True):
        require(all(row[k] == clip[k] for k in ("match", "id", "sha256"))
                and row["end_ms"] - row["start_ms"] == clip["duration_ms"],
                "Development cache identity, order or duration changed")


def load_sources(root: Path) -> list[list[dict]]:
    """Load the three frozen inputs in selector order, without reference text."""
    runs = root / "runs"
    snapshot = read_json(runs / "dev-v5/labels/snapshot.json")
    manifest = _manifest(root, snapshot)
    digests = read_json(trio.LOCK)["development_sha256"]
    name = "dev-v4/verified/small-E.jsonl"
    small = read_lines(_checked(runs / name, digests[name]))
    _aligned(manifest, small)
    sources = []
    for model in trio.ORDER[:2]:
        name = f"dev-cn1/cache/{model}.json"
        cache = read_json(_checked(runs / name, digests[name]))
        _validate(cache, snapshot, small)
        sources.append(cache["clips"])
    return [*sources, small]


def _check_revision(old, new):
    """A TP difference measures new hits only for a strictly additive revision."""
    for a, b in zip(old, new, strict=True):
        require(a["split"] == b["split"] == "dev" and all(
            a[k] == b[k] for k in ("match", "id", "status", "transcript", "has_location")),
            "Incompatible development references")
        if a["calls"] != b["calls"]:
            require(a["status"] == "ok" and not a["calls"]
                    and all(c["count"] is None for c in b["calls"]),
                    "Expected only new presence warnings on previously negative clips")


def _row(condition, old, new, recorded):
    require(all(old[k] == recorded[k] for k in METRICS), f"Cannot reproduce v4 {condition}")
    return dict(condition=condition, **{k: new[k] for k in METRICS},
                **{f"v4_{k}": old[k] for k in PRIOR}, added_hits=new["tp"] - old["tp"],
                added_targets=(new["tp"] + new["fn"]) - (old["tp"] + old["fn"]))


def verify_controls(root: Path) -> list[dict]:
    """Fail closed before reporting a supplement if any original control drifts."""
    v4, cn, v5 = (root / "runs" / name for name in ("dev-v4", "dev-cn1", "dev-v5"))
    audit = read_json(_checked(v5 / "annotation-audit.json", AUDIT_SHA256))
    saved = read_json(_checked(v5 / "rescore/summary.json", RESCORE_SHA256))
    frozen._frozen(v4)
    _, digest = trio.frozen(root, frozen.PLAN_SHA256)
    require(digest == audit["trio_plan_sha256"] and frozen.PLAN_SHA256 == audit["whisper_plan_sha256"],
            "Unexpected original plans")
    for base, entries in ((v5, audit["sha256"]), (root, saved["development_sources_sha256"])):
        for name, digest in entries.items():
            _checked(base / name, digest)

    manifest = _manifest(root, read_json(v5 / "labels/snapshot.json"))
    old = read_lines(_checked(v4 / "labels/references.jsonl", saved["prior_reference_sha256"]))
    new = read_lines(_checked(v5 / "labels/references.jsonl", saved["reference_sha256"]))
    _check_revision(old, new)
    rows = []
    for item in read_json(v4 / "verified/summary.json")["results"]:
        key = f"{item['model']}-{item['group']}"
        clips = read_lines(v4 / "verified" / f"{key}.jsonl")
        _aligned(manifest, clips)
        rows.append(_row(f"clip/{key}", score(old, clips), score(new, clips), item))

    engine = Corrector()
    sources = load_sources(root)
    stages = read_json(cn / "recommended/summary.json")["rows"]
    for n, (key, item) in enumerate(zip(trio.ROWS, stages, strict=True), 1):
        clips = list(select_clips(sources[:n], trio.ORDER[:n], engine))
        rows.append(_row(f"selection/{key}", score(old, clips), score(new, clips), item))
        if key == "trio":
            require(clips == read_lines(cn / "private/recommended.jsonl"), "Changed trio selections")

    # Re-run the original word alignment and independent fallback. Scoring joint
    # window text directly would change the unit of evaluation.
    windows = plan_windows(manifest)
    for item in read_json(v4 / "paired-windows.json")["results"]:
        path = root / item["source"].replace("\\", "/")
        predictions = read_json(_checked(path, item["sha256"]))["predictions"]
        before, after = (_summarize(windows, {r["id"]: r for r in refs}, predictions, engine)
                         for refs in (old, new))
        require(before == item["summary"], "Changed v4 window playback")
        base = item["group"]
        for mode, group in (("raw", base), ("corrected", PAIRS[base])):
            rows.append(_row(f"merged/{item['model']}-{group}", before["merged"]["playback"][mode],
                             after["merged"]["playback"][mode], item["summary"]["merged"]["playback"][mode]))
    require(rows == saved["rows"], "Cannot reproduce the dev-v5 control table")
    return rows
