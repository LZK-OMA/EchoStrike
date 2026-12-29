"""Recompute aggregate dev-fast-v1 metrics and trace missed location mentions offline."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.asr4_data import split_rows
from experiments.asr4_metrics import _index, score
from experiments.asr4_team import visible_locations
from experiments.asr4_viewer_adapter import PLAN, RECOMMENDED, adapt, candidates
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def review(manifest, references, predictions, index, seconds):
    """Use references only after selection. Emit no identifiers, captions or audio paths."""
    clips = _index(manifest, "clip")
    refs = _index(references, "reference")
    preds = _index(predictions, "prediction")
    if not clips or clips.keys() != refs.keys() or clips.keys() != preds.keys():
        raise ValueError("Different development populations")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid warm time")
    raw = defaultdict(list)
    for (_, match, uid), (digest, duration, text) in index.items():
        clip = clips.get((match, uid))
        if not clip or digest != clip["sha256"] or duration != clip["end_ms"] - clip["start_ms"]:
            raise ValueError("Candidate identity mismatch")
        raw[match, uid].append(text)
    misses = Counter(selected=0, raw_only=0, absent=0)
    counts = Counter(exact=0, different=0, omitted=0, missed_location=0, unsupported=0)
    groups = defaultdict(list)
    audio_ms = 0
    for key, clip in clips.items():
        ref, pred = refs[key], preds[key]
        duration = clip["end_ms"] - clip["start_ms"]
        if (clip["split"] != "dev" or ref["split"] != "dev" or pred.get("split", "dev") != "dev"
                or clip["pilot"] or pred["sha256"] != clip["sha256"] or duration <= 0
                or type(pred["duration_ms"]) is not int or pred["duration_ms"] != duration):
            raise ValueError("Invalid development clip")
        audio_ms += duration
        groups[clip["round"]].append(key)
        if ref["status"] != "ok":
            continue
        found = {c["location"]: c["count"] for c in pred["calls"]}
        if (len(found) != len(pred["calls"])
                or len({c["location"] for c in ref["calls"]}) != len(ref["calls"])):
            raise ValueError("Expected unique locations within each clip")
        for call in ref["calls"]:
            place, count = call["location"], call["count"]
            if place not in found:
                if place in visible_locations(pred["text"]):
                    misses["selected"] += 1
                elif any(place in visible_locations(t) for t in raw[key]):
                    misses["raw_only"] += 1
                else:
                    misses["absent"] += 1
                counts["missed_location"] += count is not None
            elif count is None:
                counts["unsupported"] += found[place] is not None
            elif found[place] is None:
                counts["omitted"] += 1
            else:
                counts["exact" if found[place] == count else "different"] += 1

    metrics = score(references, predictions)
    omitted = []
    for keys in groups.values():
        remaining = clips.keys() - set(keys)
        result = score([refs[k] for k in remaining], [preds[k] for k in remaining])
        if result["f1"] is not None:
            omitted.append(result["f1"])
    return dict(split="dev", rounds=len(groups), clips=len(clips), audio_s=audio_ms / 1000,
                warm_s=seconds, rtf=seconds / (audio_ms / 1000), metrics=metrics,
                missed_mentions=misses, counts=counts, omissions=len(omitted),
                f1_without_one_round=[min(omitted), max(omitted)] if omitted else None)


def run(root, viewer=None):
    plan = read_json(PLAN)
    if (plan["split"], plan["batches"], plan["name"]) != ("dev", ["01", "02", "04"], "dev-fast-v1"):
        raise ValueError("Expected the audited development plan")
    folder = root / "runs" / plan["name"]

    def checked(name):
        path = folder / name
        if sha256(path) != plan["files"][name]:
            raise ValueError(f"Changed development artifact: {name}")
        return path

    labels = root / "runs/dev-v5/labels/references.jsonl"
    if sha256(labels) != read_json(checked("results/summary.json"))["reference_sha256"]:
        raise ValueError("Changed development references")
    saved = read_json(checked("comparison/summary.json"))
    index = candidates(folder, plan["files"])
    rows = read_lines(checked(RECOMMENDED))
    if viewer is not None:
        if not re.fullmatch(r"dev-viewer-[a-z0-9][a-z0-9_-]*", viewer):
            raise ValueError("Expected a dev-viewer-* export")
        exported = read_lines(root / "runs" / viewer / "compatible.jsonl")
        if exported != list(adapt(rows, index)):
            raise ValueError("Viewer predictions differ from the recommended selection")
        rows = exported
    result = review(split_rows(root / "dataset", "dev"), read_lines(labels), rows, index,
                    saved["seconds"]["both"])
    expected = saved["scores"]["both"]["overall"]
    if (any(expected[k] != v for k, v in result["metrics"].items() if not isinstance(v, dict))
            or not math.isclose(plan["rtf"]["both"], result["rtf"])
            or result["counts"]["unsupported"] != expected["unsupported_counts"]):
        raise ValueError("Recomputed development metrics differ from the record")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=Path("outputs/ASR4-Dust2"))
    cli.add_argument("--viewer", help="Also verify a local dev-viewer-* copy before scoring")
    print(json.dumps(run(**vars(cli.parse_args())), allow_nan=False, indent=2))
