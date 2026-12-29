"""Build a private, single-round Dust II replay with fresh multi-model ASR."""
import argparse
import os
import subprocess
import zipfile
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("source", type=Path, help="CS2 .dem or a ZIP containing one .dem")
    cli.add_argument("--team", choices=("alpha", "bravo", "both"), required=True)
    cli.add_argument("--round", type=int, dest="number", required=True)
    cli.add_argument("--match-id", default="m01")
    cli.add_argument("--anchors", type=Path, help="Completed sync-template.json for this DEMO and match ID")
    cli.add_argument("--output", type=Path, required=True, help="New private folder")
    inputs = cli.add_mutually_exclusive_group()
    inputs.add_argument("--extractor", type=Path,
                        default=Path(__file__).resolve().parents[3] / "local-data/dust2-pilot/extractor/win32-x64/csgove.exe")
    inputs.add_argument("--tracks", type=Path, help="Full-length WAV files named by anonymous player ID")
    cli.add_argument("--whisper-dir", type=Path, help="Local tiny, base, small, medium and large-v3-turbo .pt files")
    cli.add_argument("--domain-profile", type=Path, help="本地沙二领域参数目录，不提供则运行无适配参数的版本")
    cli.add_argument("--serve", action="store_true", help="Start the local viewer after export")
    cli.add_argument("--port", type=int, default=8765)
    args = vars(cli.parse_args())
    serve, port = args.pop("serve"), args.pop("port")
    if not 0 <= port <= 65535:
        cli.error("Invalid port")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    try:
        from .pipeline import build
        report = build(**args)
        print(f"语音 {report['clips']} 段，报点 {report['calls']} 条，地图 {report['frames']} 帧")
        for t in report["tracks"]:
            if t["status"] != "ok":
                print(t["speaker"], t["status"])
        print(f'python -B -m src.multiasr.review "{args["output"]}"', flush=True)
        if serve:
            from .review import serve as serve_review
            serve_review(args["output"], port)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired,
            zipfile.BadZipFile) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
