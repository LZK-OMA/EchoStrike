"""用已经切好的 ASR-4 音频独立复算播放器报点，不读取文字参考或其他模型的预测。"""
import argparse
import json
import os
import re
import tempfile
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from experiments.asr4_data import split_rows
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.multiasr.pipeline import attach_prediction, link_round, validated_sync
from src.multiasr.review import ReviewReplay, ReviewVerifier

IDENTITY = ("match", "id", "round", "speaker", "source", "start_ms", "onset_ms", "end_ms", "sha256")


def clips(dataset, split):
    """模型只接收波形，编号和时钟用于识别完成后的配对。"""
    rows = sorted(split_rows(dataset, split), key=lambda r: (r["round"], r["start_ms"], r["id"]))
    return [dict({k: r[k] for k in (*IDENTITY, "audio")}, duration_ms=r["end_ms"] - r["start_ms"]) for r in rows]


def exclude_known(rows, manifest):
    """划入开发的批次仅按录音摘要剔除，不加载文字参考，也不改变原分割文件。"""
    keys = manifest.read_text(encoding="utf-8-sig").splitlines()
    excluded = set(keys)
    if (not keys or len(keys) != len(excluded) or
            not all(re.fullmatch("[0-9a-f]{64}", k) for k in keys)):
        raise ValueError("排除清单需要每行一条不重复的小写 SHA-256")
    if not excluded.issubset({r["sha256"] for r in rows}):
        raise ValueError("排除清单中有不属于本次输入的录音")
    remaining = [r for r in rows if r["sha256"] not in excluded]
    if not remaining:
        raise ValueError("排除后无可用的录音")
    return remaining


def waveform(dataset, row):
    path = (dataset / row["audio"]).resolve()
    if (not path.is_relative_to((dataset / "audio").resolve()) or path.suffix != ".wav"
            or sha256(path) != row["sha256"]):
        raise ValueError("Unexpected audio path or digest")
    samples, hz = sf.read(path, dtype="float32")
    if (hz != 16000 or samples.ndim != 1 or not np.isfinite(samples).all()
            or not 0 < row["duration_ms"] < 30000 or abs(len(samples) - 16 * row["duration_ms"]) > 1):
        raise ValueError("Invalid audio format or length")
    return samples


def align_clip(row, offset, rd):
    """旧切片校时后仍保留整段音频。回合外的开口时间只留作审计。"""
    if row["round"] != rd["round"]:
        raise ValueError("Wrong round for clip")
    result = dict(row)
    for field in ("start_ms", "onset_ms", "end_ms"):
        if row[field] is not None:
            result[field] += offset
    onset = result["onset_ms"]
    if onset is not None and not rd["start_ms"] <= onset < rd["end_ms"]:
        result["outside_onset_ms"] = onset
        result["onset_ms"] = None
    return result


def caller_context(rows, raw, view, sync, offset):
    """先按回合关联已说完的语音。相对报点只接收说话人自己的状态。"""
    rounds = {rd["round"]: rd for rd in view.match["rounds"]}
    batch = []
    for item, pred in zip(rows, raw, strict=True):
        if item["match"] != view.match["match"]:
            raise ValueError("Wrong prediction identity")
        batch.append(align_clip(attach_prediction(item, pred), offset, rounds[item["round"]]))
    match = dict(view.match, sync=sync)
    locator = ReviewVerifier(match, view.regions, {})
    linked, final = [], []
    for n, items in groupby(batch, key=lambda r: r["round"]):
        group = link_round(list(items), match["teams"])
        frames = view.frames(n)
        for row in group:
            speaker = row["speaker"]
            if row["onset_ms"] is None:
                window = []
            elif sync.get("verified"):
                frame = locator._frame_at(frames, row["onset_ms"])[0]
                # 对可能用到上次存活位置的相对地名，保留截至开口的本回合说话人轨迹。
                if (frame and frame["players"].get(speaker, {}).get("alive") is False
                        and ("包点" in row["text"] or "箱子" in row["text"]
                             or any(c["location"] == "car" for c in row["calls"]))):
                    window = [f for f in frames if f["time"] <= row["onset_ms"]]
                else:
                    window = [frame] if frame else []
            else:
                window = frames
            # 烟雾是场景坐标。只在有烟雾指代时传入中心点，剥离投掷者等身份。
            own = [dict(time=f["time"], players={speaker: f["players"][speaker]}
                        if speaker in f["players"] else {},
                        smokes=[dict(xyz=s["xyz"], pos=s["pos"]) for s in f.get("smokes", ())]
                        if "烟" in row["text"] and sync.get("verified") else []) for f in window]
            linked.append(row)
            final.append(ReviewVerifier(match, view.regions, {n: own}).bind_home(row))
    return linked, final


def recording_clock(dataset, view, anchors):
    summary = read_json(dataset / "summary.json")
    if summary["match"] != view.match["match"] or summary["sync"] != view.match["sync"]:
        raise ValueError("Mismatched recording or audio clock")
    manifest = dataset / "match.json"
    if manifest.exists():
        metadata = read_json(manifest)
        if any(metadata.get(k) != view.match.get(k) for k in ("match", "sync", "teams", "rounds", "sample_ms")):
            raise ValueError("音频清单与回放的队伍、回合或时钟不匹配")
    if anchors is None:
        return summary["sync"], 0
    if summary["sync"].get("verified") or summary["sync"].get("offset_ms", 0) != 0:
        raise ValueError("Cannot recalibrate already aligned clips")
    sync = validated_sync(view.match, summary["input_sha256"], read_json(anchors))
    return sync, sync["offset_ms"]


def run(root, split, output, anchors=None, domain_profile=None, exclude_sha256=None, whisper_dir=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from src.multiasr.models import LocalModels
    from src.multiasr.recognize import recognize

    torch.set_num_threads(1)
    dataset, view = root / "dataset", ReviewReplay(root / "replay")
    sync, offset = recording_clock(dataset, view, anchors)
    rows = clips(dataset, split)
    total = len(rows)
    if exclude_sha256 is not None:
        exclusion = sha256(exclude_sha256)
        rows = exclude_known(rows, exclude_sha256)
        if sha256(exclude_sha256) != exclusion:
            raise ValueError("排除清单在读取期间发生变动")
    waves = [waveform(dataset, row) for row in rows]
    models = LocalModels(whisper_dir, domain_profile=domain_profile)
    inputs = [{k: row[k] for k in (*IDENTITY, "duration_ms")} for row in rows]
    start = perf_counter()
    raw, requests = recognize(inputs, waves, models)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    linked, final = caller_context(rows, raw, view, sync, offset)
    seconds = sum(r["duration_ms"] for r in rows) / 1000
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "batch"
        dest.mkdir()
        for name, data in (("raw", raw), ("linked", linked), ("bound", final)):
            write_jsonl(dest / (name + ".jsonl"), data)
        report = dict(split=split, clips=len(rows), audio_s=seconds, recognition_s=elapsed,
                      rtf=elapsed / seconds, requests=requests, retries=models.retries,
                      offset_applied_ms=offset, outside_onsets=sum("outside_onset_ms" in r for r in linked),
                      manifest_sha256=sha256(dataset / (split + ".jsonl")),
                      predictions_sha256=sha256(dest / "bound.jsonl"))
        if domain_profile is not None:
            report["profile_sha256"] = models.profile_digest
        if exclude_sha256 is not None:
            report.update(excluded=total-len(rows), exclusions_sha256=exclusion)
        (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        dest.rename(output)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True, help="含 dataset 和 replay 的本地 ASR-4 数据目录")
    cli.add_argument("--output", type=Path, required=True, help="全新的本地输出目录")
    cli.add_argument("--split", choices=("dev", "test"), required=True, help="仅在获准正式评测后使用 test")
    cli.add_argument("--anchors", type=Path, help="尚未校时的原始分段可提供四个实测锚点")
    cli.add_argument("--domain-profile", type=Path, help="已训练的本地沙二领域参数目录")
    cli.add_argument("--whisper-dir", type=Path, help="包含五个本地 Whisper .pt 模型的目录")
    cli.add_argument("--exclude-sha256", type=Path, help="已转作开发的录音摘要清单，每行一条")
    report = run(**vars(cli.parse_args()))
    print(f"识别完成，共 {report['clips']} 段。最终报点保存在 bound.jsonl。")


if __name__ == "__main__":
    main()
