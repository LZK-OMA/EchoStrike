"""Run with python -m src.demo_parser INPUT --output NEW_DIRECTORY."""

import argparse
import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from demoparser2 import DemoParser

from .export import export


@contextmanager
def demo_file(source):
    if source.suffix.lower() == ".dem":
        yield source.resolve(strict=True)
    elif source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive, tempfile.TemporaryDirectory() as temp:
            demos = [
                entry
                for entry in archive.infolist()
                if not entry.is_dir() and entry.filename.lower().endswith(".dem")
            ]
            if len(demos) != 1:
                raise ValueError("ZIP 中必须恰好有一份 .dem 录像")
            path = Path(temp) / "match.dem"
            with archive.open(demos[0]) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            yield path
    else:
        raise ValueError("只接受 .dem 文件或包含一份录像的 .zip 文件")


def run(source, output, match_id):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,31}", match_id):
        raise ValueError("请使用匿名比赛编号，例如 m01")
    if output.exists():
        raise ValueError("输出目录已存在，请指定新目录，避免覆盖已有结果")
    with demo_file(source) as path:
        with path.open("rb") as handle:
            if handle.read(8) != b"PBDEMS2\0":
                raise ValueError("不是有效的 CS2 DEMO 文件")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staging = Path(temp) / "bundle"
            staging.mkdir()
            report = export(DemoParser(str(path)), staging, match_id)
            staging.rename(output)
    return report


def main():
    cli = argparse.ArgumentParser(description="导出沙二正式回合、匿名阵容和玩家状态")
    cli.add_argument("source", type=Path, help=".dem 或单录像 ZIP")
    cli.add_argument("--output", type=Path, required=True, help="新的本地输出目录")
    cli.add_argument("--match-id", default="m01", help="匿名比赛编号，默认 m01")
    args = cli.parse_args()
    try:
        checks = run(args.source, args.output, args.match_id)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, KeyError) as error:
        cli.error(str(error))
    print(f"{len(checks['rounds'])} 个正式回合，实测 {checks['tick_rate_hz']:.3f} tick/s，尚未校时")
    for row in checks["rounds"]:
        print(
            "R{round:02d}  {frames}/{expected_frames} 帧，{records} 条状态，"
            "不完整 {incomplete_frames} 帧（含整帧缺失 {missing_frames}）".format(**row)
        )
    print("身份映射 private/roster.json 和真实比赛数据请仅保存在本机。")


if __name__ == "__main__":
    main()
