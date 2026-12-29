"""按语音段复算报点正确率。输入为本地 JSONL，输出只含汇总数。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.asr4_metrics import _index, score
from src.multiasr.clip_metrics import compare, score_clips, summarize


def load_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(references, predictions, previous=None, *, cer=False):
    """分组在全部片段配对成功后进行。两次预测共用同一套分母。"""
    result = {"all": score_clips(references, predictions)}
    index = _index(predictions, "prediction")
    prior = None
    if previous is not None:
        result["previous"] = score_clips(references, previous)
        prior = _index(previous, "previous")
    if cer:
        result["transcription"] = score(references, predictions)
    groups = {k: Counter() for k in ("under_1s", "at_least_1s", "at_least_2s", "multi")}
    changes = Counter()
    for item in references:
        key = item["match"], item["id"]
        prediction = index[key]
        ms = prediction["duration_ms"]
        if type(ms) is not int or ms <= 0:
            raise ValueError("Expected a positive duration in milliseconds")
        if prior is not None and (ms != prior[key]["duration_ms"]
                                  or prediction.get("sha256") != prior[key].get("sha256")):
            raise ValueError("Compared different audio")
        if item["status"] != "ok":
            continue
        stats = compare(item["calls"], prediction["calls"])
        groups["under_1s" if ms < 1000 else "at_least_1s"].update(stats)
        if ms >= 2000:
            groups["at_least_2s"].update(stats)
        if len(item["calls"]) >= 2:
            groups["multi"].update(stats)
        if prior is not None:
            old = compare(item["calls"], prior[key]["calls"])
            if item["calls"]:
                changes["recovered"] += int(stats["exact"] > old["exact"])
                changes["lost"] += int(stats["exact"] < old["exact"])
            else:
                changes["new_false_alarms"] += int(stats["false_alarms"] > old["false_alarms"])
                changes["removed_false_alarms"] += int(stats["false_alarms"] < old["false_alarms"])
    if prior is not None:
        result["changes"] = dict(changes)
    result.update({k: summarize(v) for k, v in groups.items() if v})
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("references", type=Path, help="独立保存的语义参考")
    cli.add_argument("predictions", type=Path, help="与参考逐段对应的最终报点")
    cli.add_argument("--previous", type=Path, help="同一批语音的旧版报点，可选")
    cli.add_argument("--cer", action="store_true", help="仅在具有逐字参考及地名标记时启用")
    args = cli.parse_args()
    result = evaluate(load_rows(args.references), load_rows(args.predictions),
                      load_rows(args.previous) if args.previous else None, cer=args.cer)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
