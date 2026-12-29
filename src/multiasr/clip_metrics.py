"""按一段语音中完整的敌情报点打分，独立于冻结的点位评测。"""
from collections import Counter

from experiments.asr4_metrics import _counts, _index


def compare(expected, predicted):
    """保留重复地点的次数。允许调整顺序，禁止用其他片段补足。"""
    places, known = _counts(expected)
    found, numbers = _counts(predicted)
    hits = (places & found).total()
    aligned = bool(places) and places == found
    return Counter(
        accepted=1, positives=int(bool(places)), negatives=int(not places),
        false_alarms=int(not places and bool(found)),
        locations=int(aligned),
        explicit=int(aligned and not known - numbers),
        exact=int(aligned and known == numbers),
        tp=hits, fp=found.total() - hits, fn=places.total() - hits,
        joint=(known & numbers).total(), known=known.total(),
        extra_counts=(numbers - known).total(),
    )


def summarize(totals):
    def ratio(num, denom):
        return num / denom if denom else None

    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    return dict(totals, accuracy=ratio(totals["exact"], totals["positives"]),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn),
                false_alarm_rate=ratio(totals["false_alarms"], totals["negatives"]))


def score_clips(references, predictions):
    """只用预先确认的正例作整段准确率分母，另外统计负例与待复核数量。"""
    refs = _index(references, "reference")
    preds = _index(predictions, "prediction")
    if refs.keys() != preds.keys():
        raise ValueError("Unpaired clip predictions")
    totals = Counter()
    for key, ref in refs.items():
        pred = preds[key]
        for field in ("sha256", "duration_ms"):
            if field in ref and ref[field] != pred.get(field):
                raise ValueError("Clip identity mismatch")
        if ref["status"] in ("review", "exclude"):
            totals[ref["status"]] += 1
        elif ref["status"] == "ok":
            totals.update(compare(ref["calls"], pred["calls"]))
        else:
            raise ValueError("Invalid annotation status")
    return summarize(totals)
