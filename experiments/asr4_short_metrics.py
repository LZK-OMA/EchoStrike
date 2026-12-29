"""Paired short-clip and B-floor diagnostics for aligned development outputs."""
from collections import Counter
from functools import lru_cache
import re

from rapidfuzz.distance import Levenshtein

from experiments.asr4_metrics import _counts, _ratio, score
from experiments.asr4_team import visible_locations
from experiments.compare_models import normalize


FLOORS = frozenset(("b1", "b2"))
_PAIR_FIELDS = ("gained", "lost", "joint_gained", "joint_lost", "unsupported_counts",
                "changed", "improved", "worsened", "mention_gained", "mention_lost",
                "mention_tp", "mention_fp", "mention_fn", "b1_as_b2", "b2_as_b1",
                "mention_b1_as_b2", "mention_b2_as_b1")


def _aligned(refs, baseline, predictions):
    """Check every identity, including excluded clips, before forming any subset."""
    rows = []
    seen = set()
    for ref, old, new in zip(refs, baseline, predictions, strict=True):
        key = ref.get("match"), ref.get("id")
        if (not all(isinstance(v, str) and v.strip() for v in key) or key in seen
                or any((r.get("match"), r.get("id")) != key for r in (old, new))):
            raise ValueError("Duplicate, missing or out-of-order development identity")
        seen.add(key)
        if (ref.get("split") != "dev" or any(r.get("split", "dev") != "dev" for r in (old, new))
                or ref.get("status") not in ("ok", "review", "exclude")):
            raise ValueError("Expected development references and predictions")
        if (type(old.get("duration_ms")) is not int or type(new.get("duration_ms")) is not int
                or old["duration_ms"] <= 0 or not isinstance(old.get("sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", old["sha256"])
                or any(old[k] != new.get(k) or ref.get(k, old[k]) != old[k]
                       for k in ("sha256", "duration_ms"))):
            raise ValueError("Changed or missing development audio hash or duration")
        if ref["status"] == "ok":
            rows.append((ref, old, new))
    return rows


@lru_cache(maxsize=4096)
def _mentions(text):
    # Use the same lexical rules for both strings, including the classifier
    # exception in B一个. Questions and friendly plans still count as mentions.
    return FLOORS.intersection(visible_locations(text))


def _swaps(tally, target, found, scope, prefix=""):
    # A missed member of a true two-floor call is an omission, not a swap.
    for src, dst in (("b1", "b2"), ("b2", "b1")):
        if src in scope and src in target and src not in found and dst in found and dst not in target:
            tally[f"{prefix}{src}_as_{dst}"] += 1


def _project(row, scope):
    if scope is None:
        return row
    return dict(row, calls=[c for c in row["calls"] if c["location"] in scope])


def _group(rows, scope=None):
    refs, preds = [], []
    paired = Counter(dict.fromkeys(_PAIR_FIELDS, 0))
    floors = FLOORS if scope is None else scope
    for ref, old, new in rows:
        a, b, c = (_project(row, scope) for row in (ref, old, new))
        refs.append(a)
        preds.append(c)
        (gold, exact), (before, prior), (after, now) = (_counts(row["calls"]) for row in (a, b, c))
        paired["gained"] += ((after & gold) - (before & gold)).total()
        paired["lost"] += ((before & gold) - (after & gold)).total()
        paired["joint_gained"] += ((now & exact) - (prior & exact)).total()
        paired["joint_lost"] += ((prior & exact) - (now & exact)).total()
        # Distinguish inventing a count on a presence warning from a wrong
        # location or a disagreement with a known number.
        unknown = {x["location"] for x in a["calls"] if x["count"] is None}
        paired["unsupported_counts"] += sum(n for (loc, _), n in now.items() if loc in unknown)
        _swaps(paired, {x["location"] for x in ref["calls"]}, {x["location"] for x in new["calls"]}, floors)

        if old["text"] != new["text"]:
            truth = normalize(ref["transcript"])
            delta = (Levenshtein.distance(truth, normalize(new["text"]))
                     - Levenshtein.distance(truth, normalize(old["text"])))
            paired["changed"] += 1
            paired["improved"] += delta < 0
            paired["worsened"] += delta > 0

        target, previous, found = map(_mentions, (ref["transcript"], old["text"], new["text"]))
        _swaps(paired, target, found, floors, "mention_")
        paired["mention_tp"] += len(floors & target & found)
        paired["mention_fp"] += len((floors & found) - target)
        paired["mention_fn"] += len((floors & target) - found)
        paired["mention_gained"] += len((floors & target & found) - previous)
        paired["mention_lost"] += len((floors & target & previous) - found)

    tp, fp, fn = (paired["mention_" + k] for k in ("tp", "fp", "fn"))
    metrics = {k: v for k, v in score(refs, preds).items() if not isinstance(v, dict)}
    return dict(**metrics, **paired, mention_precision=_ratio(tp, tp + fp),
                mention_recall=_ratio(tp, tp + fn), mention_f1=_ratio(2 * tp, 2 * tp + fp + fn))


def evaluate(refs, baseline, predictions):
    """Compare one candidate against a fixed baseline using original durations.

    Floor groups filter calls on both sides and keep all eligible clips, so a
    floor warning on an unrelated positive clip is a floor false alarm. CER and
    edit changes use complete captions. Mention metrics measure unique floor
    names per clip independently of intent. Swaps belong to the target floor.
    """
    rows = _aligned(refs, baseline, predictions)
    short = [r for r in rows if r[1]["duration_ms"] < 1000]
    long = [r for r in rows if r[1]["duration_ms"] >= 1000]
    return dict(overall=_group(rows), short=_group(short), long=_group(long),
                floors=_group(rows, FLOORS), short_floors=_group(short, FLOORS),
                b1=_group(rows, {"b1"}), b2=_group(rows, {"b2"}))
