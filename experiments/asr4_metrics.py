"""Score aligned ASR-4 clips without audio, model or dictionary access."""
from collections import Counter

from rapidfuzz.distance import Levenshtein

from experiments.compare_models import normalize


def _index(rows, name):
    result = {}
    for row in rows:
        key = row.get("match"), row.get("id")
        if not all(isinstance(part, str) and part.strip() for part in key):
            raise ValueError(f"Missing {name} match or id")
        if key in result:
            raise ValueError(f"Duplicate {name}: {key}")
        result[key] = row
    return result


def _counts(calls):
    locations, numbered = Counter(), Counter()
    for call in calls:
        place, count = call["location"], call["count"]
        if not isinstance(place, str) or not place.strip():
            raise ValueError("Missing call location")
        locations[place] += 1
        if count is not None:
            if type(count) is not int or count <= 0:
                raise ValueError("Expected a positive integer or null for count")
            numbered[place, count] += 1
    return locations, numbered


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(references, predictions):
    """Join all supplied rows by (match, id), then score only accepted clips.

    Location mentions determine CER groups. Only explicit calls count towards
    detection and joint accuracy. The short group overlaps the other groups.
    """
    refs = _index(references, "reference")
    preds = _index(predictions, "prediction")
    if refs.keys() != preds.keys():
        missing, extra = refs.keys() - preds.keys(), preds.keys() - refs.keys()
        raise ValueError(f"Prediction mismatch: {len(missing)} missing, {len(extra)} extra")

    groups = {name: dict(n=0, edits=0, chars=0) for name in ("all", "location", "other", "short")}
    tp = fp = fn = false_alarms = negatives = joint_correct = joint_total = empty = 0
    for key, ref in refs.items():
        if ref["status"] in ("review", "exclude"):
            continue
        if ref["status"] != "ok" or type(ref["has_location"]) is not bool:
            raise ValueError(f"Invalid reference status or location flag: {key}")
        pred = preds[key]
        truth, text = normalize(ref["transcript"]), normalize(pred["text"])
        empty += not pred["text"].strip()
        edits = Levenshtein.distance(truth, text)
        subsets = ["all", "location" if ref["has_location"] else "other"]
        if pred["duration_ms"] < 1000:
            subsets.append("short")
        for name in subsets:
            groups[name]["n"] += 1
            groups[name]["edits"] += edits
            groups[name]["chars"] += len(truth)

        expected, numbered = _counts(ref["calls"])
        found, recovered = _counts(pred["calls"])
        hits = (expected & found).total()
        tp += hits
        fp += found.total() - hits
        fn += expected.total() - hits
        if not expected:
            negatives += 1
            false_alarms += bool(found)
        joint_correct += (numbered & recovered).total()
        joint_total += numbered.total()

    for group in groups.values():
        group["cer"] = _ratio(group["edits"], group["chars"])
    return dict(
        **groups["all"], location=groups["location"], other=groups["other"], short=groups["short"],
        empty=empty, tp=tp, fp=fp, fn=fn, precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn), false_alarms=false_alarms, negatives=negatives,
        false_alarm_rate=_ratio(false_alarms, negatives), joint_correct=joint_correct,
        joint_total=joint_total, joint_accuracy=_ratio(joint_correct, joint_total),
    )
