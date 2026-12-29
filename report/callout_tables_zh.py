"""在正式评测完成后，从已封存的预测复算整段报点。仅读取本地文件，输出汇总表。"""
import argparse
from pathlib import Path

from experiments.asr4_data import BATCHES
from experiments.asr4_metrics import _index
from experiments.asr4_results import METRICS, aggregate
from experiments.asr4_test_run import _verify_outputs
from experiments.asr4_trio_report import _collect
from experiments.blind_pages import read_lines
from experiments.callout_score import evaluate
from src.audio.extract import read_json
from src.correction import Corrector


def restore(groups, arms, baseline, corrector, corrected):
    """沿用原合并实验的回放口径。无法分配单词时间时，整窗回到独立解码。"""
    by_id = {p["id"]: p for p in baseline}
    if len(by_id) != len(baseline) or len({p["match"] for p in baseline}) != 1:
        raise ValueError("Expected one match with unique clip ids")
    result = []
    for ids, left, right in zip(groups, arms["independent"], arms["merged"], strict=True):
        if not ids or ids != left["ids"] or ids != right["ids"]:
            raise ValueError("Window identity mismatch")
        if left["mapped"] != [by_id[key]["raw_text"] for key in ids]:
            raise ValueError("Independent window differs from its decoder")
        texts = left["mapped"] if right["mapped"] is None else right["mapped"]
        for key, text in zip(ids, texts, strict=True):
            if corrected:
                text = corrector.correct(text)[0]
            result.append(dict(by_id[key], text=text, calls=corrector.parser.parse(text)))
    if _index(result, "restored").keys() != _index(baseline, "baseline").keys():
        raise ValueError("Incomplete playback")
    return result


def checked(refs, preds, metrics, identity, *, cer=True):
    pairs = _index(preds, "scored")
    if {k: (v["sha256"], v["duration_ms"]) for k, v in pairs.items()} != identity:
        raise ValueError("Inconsistent recording or duration")
    result = evaluate(refs, preds, cer=cer)
    if metrics and any(result["transcription"][k] != metrics[k] for k in METRICS):
        raise ValueError("Playback disagrees with the original evaluation")
    return result


def player_batch(refs, predictions, baseline, expected):
    """用已封存的整批参考选样，在原始基线记录中核对录音身份，禁止按预测筛选。"""
    keys = _index(refs, "batch")
    clips = _index(baseline, "baseline")
    if len(keys) != expected or not keys or not keys.keys() <= clips.keys():
        raise ValueError("Incomplete batch references or baseline")
    identity = {k: (clips[k]["sha256"], clips[k]["duration_ms"]) for k in keys}
    return checked(refs, predictions, None, identity, cer=False)


def collect(run, player=None, batch=None):
    if batch is not None and (batch not in BATCHES["test"] or player is None):
        raise ValueError("Select a complete held-out batch and provide its player predictions")
    status = read_json(run / "status.json")
    if status["state"] != "completed" or status["primary"] != "trio":
        raise ValueError("Only completed frozen runs can be summarized")
    _verify_outputs(run, status)
    if batch is not None:
        sizes = read_json(run / "test-plan.json")["test_batches"]
        refs = read_lines(run / "labels" / batch / "references.jsonl")
        baseline = read_lines(run / "verified/small-E.jsonl")
        result = player_batch(refs, read_lines(player), baseline, sizes[batch])
        return {f"指定批次 {batch}（单列）": result}
    original = aggregate(run, "test")
    comparison = _collect(run)
    if (original != read_json(run / "report/summary.json")
            or comparison != read_json(run / "trio-report/summary.json")):
        raise ValueError("Published aggregate mismatch")
    refs = read_lines(run / "labels/references.jsonl")
    base = read_lines(run / "verified/small-E.jsonl")
    identity = {k: (v["sha256"], v["duration_ms"]) for k, v in _index(base, "baseline").items()}
    groups = read_json(run / "windows/inputs.json")["groups"]
    corrector = Corrector()
    values = {}
    for row in original["rows"]:
        mode, model, group = row["condition"], row["model"], row["group"]
        if mode == "clip":
            preds = read_lines(run / "verified" / f"{model}-{group}.jsonl")
        else:
            source, folder = ("A", "merge") if group in "AC" else ("B", "merge-B")
            baseline = read_lines(run / "verified" / f"{model}-{source}.jsonl")
            arms = read_json(run / folder / f"{model}.json")["predictions"]
            preds = restore(groups, arms, baseline, corrector, group in "CD")
        name = ("逐段" if mode == "clip" else "合并") + f" {model} {group}"
        values[name] = checked(refs, preds, row, identity)
    names = {"q17": "单路 Qwen 1.7B", "qwen": "双路 Qwen", "trio": "冻结三路"}
    for row in comparison["rows"]:
        key = row["condition"]
        if key != "small-E":
            preds = read_lines(run / "trio" / f"{key}.jsonl")
            values[names[key]] = checked(refs, preds, row, identity)
    if len(values) != 25:
        raise ValueError("Expected 25 unique frozen configurations")
    if player is not None:
        values["播放器全量（单列）"] = checked(refs, read_lines(player), None, identity)
    return values


def table(values):
    def pct(v):
        return "—" if v is None else f"{v:.2%}"

    yield "| 条件 | 整段 | 正确率 | 点位对 / 多 / 漏 | 精确率 | 召回率 | F1 | 地点人数 | 负例误报 | CER |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, result in values.items():
        m = result["all"]
        yield (f"| {name} | {m['exact']}/{m['positives']} | {pct(m['accuracy'])} | "
               f"{m['tp']} / {m['fp']} / {m['fn']} | {pct(m['precision'])} | {pct(m['recall'])} | "
               f"{pct(m['f1'])} | {m['joint']}/{m['known']} | {m['false_alarms']}/{m['negatives']} | "
               f"{pct(result.get('transcription', {}).get('cer'))} |")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("run", type=Path, help="已完成的 ASR-4 正式运行目录")
    cli.add_argument("--player", type=Path, help="同批录音独立封存的播放器 bound.jsonl")
    cli.add_argument("--batch", choices=BATCHES["test"], help="配合 --player 只复算指定批次的报点指标")
    args = cli.parse_args()
    if args.batch is not None and args.player is None:
        cli.error("--batch 需要指定 --player")
    print("\n".join(table(collect(**vars(args)))))
