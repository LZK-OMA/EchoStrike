"""Freeze Dust II clips and whole-round splits before any listening or inference."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import soundfile as sf

from src.asr.pipeline import cut_round
from src.audio.extract import demo_tracks, read_json, select_round


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def split_rounds(match):
    if match["map"] != "de_dust2" or set(match["teams"]) != {"alpha", "bravo"}:
        raise ValueError("需要沙二双队比赛清单")
    plan = {}
    previous_end = 0
    for number, item in enumerate(match["rounds"], 1):
        if item["round"] != number or item["start_ms"] < previous_end:
            raise ValueError("回合须从 1 开始连续编号，时间范围不得重叠")
        previous_end = item["end_ms"]
        # Keep the exposed pilot in dev. Sample both halves without reading labels.
        plan[number] = "test" if number % 3 == 0 else "dev"
    if "test" not in plan.values():
        raise ValueError("至少需要 3 个完整回合")
    return plan


def summarize(rows):
    return dict(clips=len(rows), duration_ms=sum(r["end_ms"] - r["start_ms"] for r in rows),
                speakers=len({r["speaker"] for r in rows}),
                short_clips=sum(r["end_ms"] - r["start_ms"] < 1000 for r in rows),
                overlapping_clips=sum(r["overlap"] for r in rows),
                boundary_clips=sum(r["boundary"] for r in rows))


def extract(match, tracks, output):
    plan = split_rounds(match)
    (output / "audio").mkdir()
    by_split = {"dev": [], "test": []}
    rounds = []
    seen = {}
    for number, split in plan.items():
        batch = []
        reports = []
        for team in match["teams"]:
            rows, info = cut_round(match, team, number, tracks, output, save_tracks=False)
            reports.extend(info)
            _, start, end, _ = select_round(match, team, number)
            for row in rows:
                path = output / row["audio"]
                audio = sf.info(path)
                if (audio.samplerate, audio.channels, audio.subtype) != (16000, 1, "PCM_16") or (
                    abs(audio.frames - 16 * (row["end_ms"] - row["start_ms"])) > 1
                    or not start <= row["start_ms"] <= row["onset_ms"] < row["end_ms"] <= end
                ):
                    raise ValueError(f"音频格式或边界异常 {row['id']}")
                digest = sha256(path)
                if seen.setdefault(digest, split) != split:
                    raise ValueError("发现跨集合重复音频，停止生成")
                # Approximate same-team overlap without counting leading/trailing padding.
                active_end = max(row["onset_ms"] + 1, row["end_ms"] - 220)
                overlap = any(other["speaker"] != row["speaker"]
                              and other["onset_ms"] < active_end
                              and row["onset_ms"] < max(other["onset_ms"] + 1, other["end_ms"] - 220)
                              for other in rows)
                row.update(team=team, split=split, pilot=number == 1, sha256=digest,
                           overlap=overlap, boundary=row["start_ms"] == start or row["end_ms"] == end)
            batch.extend(rows)
        batch.sort(key=lambda r: (r["onset_ms"], r["id"]))
        by_split[split].extend(batch)
        rounds.append(dict(round=number, split=split, tracks=reports, **summarize(batch)))
    summary = dict(match=match["match"], sync=match["sync"], rounds=rounds,
                   policy="R01 pilot/dev; multiples of 3 test; remaining rounds dev")
    for split, rows in by_split.items():
        if not rows:
            raise ValueError(f"{split} 无片段")
        path = output / f"{split}.jsonl"
        write_jsonl(path, rows)
        summary[split] = dict(rounds=[n for n in plan if plan[n] == split],
                              sha256=sha256(path), **summarize(rows))
    summary["new_dev"] = summarize([r for r in by_split["dev"] if not r["pilot"]])
    return summary


def prepare(args):
    if args.output.exists():
        raise ValueError("请指定新的私有目录")
    match = read_json(args.replay / "match.json")
    split_rounds(match)
    roster = read_json(args.replay / "private/roster.json")
    members = [p for team in match["teams"] for p in select_round(match, team, 1)[0]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "dataset"
        root.mkdir()
        with demo_tracks(args.demo, args.extractor, roster, members) as tracks:
            summary = extract(match, tracks, root)
        summary["input_sha256"] = sha256(args.demo)
        summary["extractor_sha256"] = sha256(args.extractor)
        for name, data in [("match", match), ("summary", summary)]:
            (root / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        root.rename(args.output)
    return summary


def main():
    parser = argparse.ArgumentParser(description="按完整回合切分沙二双队原声，不运行 ASR")
    for name in ("demo", "extractor", "replay", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    summary = prepare(parser.parse_args())
    for r in summary["rounds"]:
        print(f"R{r['round']:02} {r['split']:4} {r['clips']:3} clips  {r['duration_ms']/1000:6.2f}s")
    for name in ("dev", "new_dev", "test"):
        print(name, summary[name])


if __name__ == "__main__":
    main()
