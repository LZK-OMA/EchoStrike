"""Run with python -m src.asr from the repository root."""
import argparse
import json
import subprocess
import zipfile
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf

from src.audio.extract import demo_tracks, read_json, select_round
from src.nlu.parser import DICTIONARY
from .pipeline import export_round
from .prompt import map_prompt
from .whisper import WhisperBaseline


def main():
    parser = argparse.ArgumentParser(description="导出一支队伍一个回合的离线字幕")
    parser.add_argument("--match", type=Path, required=True, help="复盘侧 match.json")
    parser.add_argument("--team", required=True, help="match.json 中的队伍键")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="新的本地结果目录")
    parser.add_argument("--model", type=Path, required=True, help="本地 Whisper 权重文件")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--calls", action="store_true", help="解析沙二字幕中的敌情点位与人数")
    parser.add_argument("--map-prompt", action="store_true", help="使用沙二固定地图提示")
    parser.add_argument("--guard-prompt", action="store_true", help="提示后文本过长时关闭提示重试一次")
    parser.add_argument("--correct", action="store_true", help="对明确报点启用加权拼音纠错")
    parser.add_argument("--merge-short", action="store_true", help="合并同一玩家同回合的短句，保留原始停顿")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--demo", type=Path, help="DEMO 或单录像 ZIP")
    sources.add_argument("--tracks", type=Path, help="已保留静音的整场分轨目录，如 p01.wav")
    sources.add_argument("--external", type=Path, help="单队外部混音 WAV")
    parser.add_argument("--extractor", type=Path, help="csgove 可执行文件")
    parser.add_argument("--roster", type=Path, help="本地匿名编号到 SteamID64 的 JSON 映射")
    args = parser.parse_args()
    if args.guard_prompt and not args.map_prompt:
        parser.error("--guard-prompt 需要 --map-prompt")
    if args.demo and not (args.extractor and args.roster):
        parser.error("--demo 需要 --extractor 和 --roster")
    if args.output.exists():
        parser.error("结果目录已存在，请指定新目录以避免覆盖")
    if not args.model.is_file():
        parser.error("请指定已下载的本地 Whisper 权重文件")
    if args.external and not args.external.is_file():
        parser.error("外部音轨不存在")

    try:
        match = read_json(args.match)
        members, *_ = select_round(match, args.team, args.round)
        source = "demo"
        if args.demo:
            inputs = demo_tracks(args.demo, args.extractor, read_json(args.roster), members)
        elif args.external:
            source = "external"
            inputs = nullcontext({None: args.external})
        else:
            if not args.tracks.is_dir():
                parser.error("分轨目录不存在")
            inputs = nullcontext({p: args.tracks / f"{p}.wav" for p in members})

        if args.map_prompt and match.get("map") != "de_dust2":
            parser.error("地图提示仅支持 de_dust2")
        prompt = map_prompt(DICTIONARY) if args.map_prompt else None
        recognize = WhisperBaseline(args.model, args.device, initial_prompt=prompt,
                                    guard_prompt=args.guard_prompt)
        with inputs as tracks:
            report = export_round(match, args.team, args.round, tracks,
                                  args.output, recognize, source, with_calls=args.calls,
                                  with_correction=args.correct, merge_short=args.merge_short)
        report.update(model=args.model.stem, device=recognize.device, language="zh",
                      temperature=0, initial_prompt=prompt, condition_on_previous_text=False)
        if args.guard_prompt:
            report["prompt_guard"] = dict(rule="length-v1", retries=recognize.retries)
        (args.output / "match.json").write_text(
            json.dumps(match, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output / "run.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"片段 {report['clips']}，空转写 {report['empty_predictions']}")
        for track in report["tracks"]:
            print(track["speaker"] or "team", track["status"], track["clips"])
    except subprocess.TimeoutExpired:
        parser.error("分轨超时，请检查提取器和录像")
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile, sf.SoundFileError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
