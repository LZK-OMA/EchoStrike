"""EchoStrike 本地入口。只设置资源路径，识别、校时和回放均调用锁定版本。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import webbrowser

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
MODELS = ROOT / "models"
TOOLS = BASE / "tools"
EXE = TOOLS / "csgove/csgove.exe"
MATCHES = ("m01", "m02", "m03")
VIEWS = (*MATCHES, "m01-extra")
REPORT = BASE / "report/EchoStrike.zh-CN.team.pdf"
CACHE = ROOT / "outputs/local-cache"
RUNS = ROOT / "outputs/local-runs"
CALLER = Path.cwd()


def bundled_python():
    return Path(sys.executable).resolve() == (BASE / "python/python.exe").resolve()


def validate_python():
    if bundled_python():
        if not sys.flags.isolated or any(not Path(p).resolve().is_relative_to(ROOT) for p in sys.path):
            raise RuntimeError("Python 搜索路径未隔离，请检查 data/local/python/python312._pth。")
    elif sys.prefix == sys.base_prefix:
        raise RuntimeError(r"请在项目根目录运行 py -3.12 -m venv .venv，再双击启动网页.vbs。")


def init():
    validate_python()
    os.chdir(ROOT)
    (CACHE / "tmp").mkdir(exist_ok=True, parents=True)
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"):
        os.environ.pop(key, None)
    os.environ.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=str(CACHE / "hf"), NUMBA_CACHE_DIR=str(CACHE / "numba"),
                      TORCH_HOME=str(CACHE / "torch"), TMP=str(CACHE / "tmp"), TEMP=str(CACHE / "tmp"),
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def user_path(s):
    return (CALLER / Path(str(s).strip().strip('"')).expanduser()).resolve()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files_for_check():
    for rel, entry in read(BASE / "assets.json").items():
        yield ROOT / rel, entry["bytes"], entry["sha256"]
    for rel, entry in read(BASE / "matches.json")["files"].items():
        yield ROOT / rel, entry["bytes"], entry["sha256"]
    for rel, (n, sha) in read(BASE / "runtime-files.json").items():
        yield BASE / rel, n, sha
    for rel, entry in read(BASE / "app-files.json").items():
        yield ROOT / rel, entry["bytes"], entry["sha256"]


def check(full=False):
    def validate(t):
        f, n, sha = t
        try:
            if (not f.is_relative_to(ROOT) or ".." in f.parts or not f.is_file() or
                    f.stat().st_size != n or (full and digest(f) != sha)):
                return f
        except OSError:
            return f
        return None
    items = list(files_for_check())
    print("正在逐个核对 SHA-256，请稍候。" if full else "正在检查项目文件和大小。", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        bad = [p for p in pool.map(validate, items) if p]
    if bad:
        for path in bad[:15]:
            print("缺少或与记录不同", path)
        raise RuntimeError(f"有 {len(bad)} 个文件需要检查，未改动任何内容。")
    print(f"文件检查通过，共 {len(items):,} 个文件。")
    print("本地 Python", sys.version.split()[0], "· Whisper 5 个 · Qwen3-ASR 2 个 · SenseVoice · 沙二领域模型")
    for name, data in read(BASE / "matches.json")["summary"].items():
        print(f"{name:10s}  {data['rounds']:2d} 回合   {data['recordings']:3d} 段语音   校时 {data['offset_ms']:+d} ms")
    if full:
        recognition_environment()
        import whisper
        from src.multiasr.domain_profile import check_profile
        from src.multiasr.models import LocalModels
        check_profile(MODELS / "domain")
        model_files = LocalModels(MODELS / "whisper").paths
        assets = read(BASE / "assets.json")
        for p in model_files.values():
            if assets[p.relative_to(ROOT).as_posix()]["sha256"] != whisper._MODELS[p.stem].split("/")[-2]:
                raise RuntimeError("Whisper 版本不匹配。" + p.name)
        print("模型配置与运行依赖已核对。")


def recognition_environment():
    # 仅调整当前进程里的两个资源根目录，保留原有权重校验和评分规则。
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("多模型识别需要支持 BF16 的 NVIDIA 显卡和驱动。现成回放和报告无需显卡。")
    print("显卡", torch.cuda.get_device_name(0), "· PyTorch", torch.__version__, flush=True)
    # A frozen helper derives a legacy checkpoint name from a fourth ancestor.
    # At a drive root there are fewer ancestors. Only its import needs this base;
    # LocalModels receives the real models/whisper directory explicitly.
    if len(ROOT.parents) < 2:
        from experiments import asr4_short_decode
        original = asr4_short_decode.ROOT
        try:
            asr4_short_decode.ROOT = CACHE / "ASR4-Dust2"
            from experiments import asr4_short_whisper
        finally:
            asr4_short_decode.ROOT = original
    from experiments import asr4_route_decode, asr4_floor_ctc
    asr4_route_decode.ROOT = ROOT
    asr4_floor_ctc.ROOT = ROOT
    import demoparser2, onnx, onnxruntime, whisper, soundfile
    from qwen_asr import Qwen3ASRModel
    from src.multiasr import models, voice_frames
    if models.phrases.live.ROOT != ROOT or voice_frames.ctc.ROOT != ROOT:
        raise RuntimeError("模型路径与当前版本不一致。")
    if bundled_python():
        for m in (torch, demoparser2, onnx, onnxruntime, whisper, soundfile):
            if not Path(m.__file__).resolve().is_relative_to(BASE / "python"):
                raise RuntimeError("加载了非项目依赖 " + m.__name__)


def port_number(x):
    n = int(x)
    if not 0 <= n < 65536:
        raise argparse.ArgumentTypeError("请指定 0 到 65535 之间的端口。")
    return n


def play(folder, port=0, auto_open=False):
    from src.multiasr import review
    if not (folder / "match.json").is_file():
        raise ValueError("回放目录里没有 match.json。请选择场次或有效目录。")
    print("回放目录", folder, flush=True)
    player = review.ReviewReplay(folder)
    if review.OVERVIEW.is_file():
        review.ASSETS["/" + review.OVERVIEW.name] = (review.OVERVIEW.name, "image/png")
    with review.ThreadingHTTPServer(("127.0.0.1", port), review.handler(player)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        print("仅本机可访问。按 Ctrl+C 停止回放。", flush=True)
        if auto_open:
            webbrowser.open(url)
        server.serve_forever()


def run(args):
    from src.multiasr.pipeline import build
    known = args.source in MATCHES
    src = (BASE / "demos" / (args.source + ".zip")) if known else user_path(args.source)
    if not src.is_file() or src.suffix.lower() not in (".dem", ".zip"):
        raise ValueError("请选择一份 .dem 文件、单场 ZIP，或输入 m01、m02、m03。")
    if args.round < 1:
        raise ValueError("回合从 1 开始。")
    match = args.match_id or (args.source if known else "custom")
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,31}", match):
        raise ValueError("比赛编号须以英文字母开头，限 32 位字母、数字、下划线或连字符。")
    if known and match != args.source:
        raise ValueError("已有比赛的编号必须与校时文件一致。")
    anchors = user_path(args.anchors) if args.anchors else (BASE / "calibration" / (match + ".json") if known else None)
    if anchors is not None and not anchors.is_file():
        raise ValueError("没有找到指定的校时文件。")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = user_path(args.output) if args.output else RUNS / f"{match}-{args.team}-r{args.round:02d}-{stamp}"
    if out.exists() or out.is_symlink():
        raise FileExistsError("输出目录已存在，请使用新目录。")
    if not EXE.is_file():
        raise FileNotFoundError("缺少项目内的 csgove.exe。")
    print("读取", src.name, "·", args.team, "· 回合", args.round, flush=True)
    print("输出", out, flush=True)
    if anchors is None:
        print("新比赛尚未校时。仍可查看字幕和原声，待校时后再核对人数。", flush=True)
    recognition_environment()
    result = build(src, out, args.team, args.round, extractor=EXE, match_id=match,
                   whisper_dir=MODELS / "whisper", anchors=anchors, domain_profile=MODELS / "domain")
    print(f"已导出 {result['clips']} 段语音、{result['calls']} 条报点、{result['frames']} 帧。", flush=True)
    print("使用方案", result["recipe"], "· 校时", result["sync"]["verified"], flush=True)
    if args.serve or args.open:
        play(out, args.port, args.open)


def main(args):
    cli = argparse.ArgumentParser(description="EchoStrike · 中文报点与本机回放", allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    c = commands.add_parser("check", help="核对文件。加 --full 校验摘要与识别环境")
    c.add_argument("--full", action="store_true")
    p = commands.add_parser("play", help="回放 m01、m02、m03、m01-extra 或本地目录")
    p.add_argument("view")
    r = commands.add_parser("run", help="识别一个新回合，自动加载项目内全部模型")
    r.add_argument("source", help="m01、m02、m03 或 .dem / ZIP 路径")
    r.add_argument("--round", required=True, type=int)
    r.add_argument("--team", default="both", choices=("both", "alpha", "bravo"))
    r.add_argument("--anchors", help="新录像已实测的四点校时 JSON")
    r.add_argument("--match-id", help="新录像编号，默认 custom")
    r.add_argument("--output", help="可选的新目录，默认自动生成")
    r.add_argument("--serve", action="store_true", help="识别后启动播放器")
    for cmd in (p, r):
        cmd.add_argument("--port", type=port_number, default=0, help="默认自动选择空闲端口")
        cmd.add_argument("--open", action="store_true", help="启动播放器并打开本机浏览器")
    commands.add_parser("report", help="用默认阅读器打开中文小组报告")
    ns = cli.parse_args(args)
    if ns.command == "check":
        check(ns.full)
    elif ns.command == "play":
        folder = BASE / "replay" / ns.view if ns.view in VIEWS else user_path(ns.view)
        play(folder, ns.port, ns.open)
    elif ns.command == "report":
        if not REPORT.is_file():
            raise FileNotFoundError("未找到中文报告。")
        os.startfile(REPORT)
    elif ns.command == "run":
        run(ns)


def menu():
    print("\nEchoStrike   沙二中文报点与二维复盘\n")
    print("  1   第一场    15 回合")
    print("  2   第二场    23 回合")
    print("  3   第三场    16 回合")
    print("  4   第一场补充回放    8 回合")
    print("  5   识别一个回合（需要支持 BF16 的 NVIDIA 显卡）")
    print("  6   查看中文小组报告")
    print("  7   检查文件")
    print("  0   退出\n")
    choice = input("请选择 0–7　").strip()
    if choice in ("1", "2", "3", "4"):
        return main(["play", VIEWS[int(choice)-1], "--open"])
    if choice == "5":
        source = input("场次 m01 / m02 / m03，或拖入新录像　").strip().strip('"')
        number = input("回合号　").strip()
        team = input("队伍 alpha / bravo / both（回车选 both）　").strip() or "both"
        return main(["run", source, "--round", number, "--team", team, "--open"])
    if choice == "6":
        return main(["report"])
    if choice == "7":
        main(["check"])
        input("按回车键退出。")
        return
    if choice not in ("", "0"):
        raise ValueError("请从菜单中选择一项。")


if __name__ == "__main__":
    try:
        init()
        if len(sys.argv) == 1:
            menu()
        else:
            main(sys.argv[1:])
    except KeyboardInterrupt:
        print("\n已停止。")
    except (OSError, RuntimeError, ValueError, ImportError, EOFError, KeyError, subprocess.SubprocessError) as error:
        print("运行未完成。", error, file=sys.stderr)
        raise SystemExit(1)
