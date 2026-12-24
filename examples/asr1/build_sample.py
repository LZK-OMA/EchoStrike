"""Create a replay fixture with test tones and scripted captions. No real voices."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from src.asr.pipeline import export_round
from src.audio.extract import read_json

HERE = Path(__file__).resolve().parent


def build(output):
    match = read_json(HERE / "match.json")
    expected = [json.loads(s) for s in (HERE / "utterances.jsonl").read_text("utf-8").splitlines()]
    lines = iter(row["raw_text"] for row in expected)
    with tempfile.TemporaryDirectory() as tmp:
        tracks = {}
        for speaker, frequency, intervals in [
            ("p01", 440, [(1400, 2000), (3000, 3400)]),
            ("p02", 660, [(1600, 2200)]),
            ("p03", 0, []),  # silent, p04 has no track
            ("p05", 880, [(1600, 2000)]),  # opposing team
        ]:
            samples = np.zeros(5 * 16000, dtype="float32")
            for start, end in intervals:
                t = np.arange((end - start) * 16) / 16000
                samples[start * 16:end * 16] = 0.25 * np.sin(2 * np.pi * frequency * t)
            path = Path(tmp) / f"{speaker}.wav"
            sf.write(path, samples, 16000)
            tracks[speaker] = path

        report = export_round(match, "alpha", 1, tracks, output, lambda _: next(lines), "staged")
    shutil.copyfile(HERE / "match.json", output / "match.json")
    report["model"] = "scripted-test-tones"
    (output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    actual = [json.loads(s) for s in (output / "utterances.jsonl").read_text("utf-8").splitlines()]
    if actual != expected:
        raise ValueError("联调样例与约定的时间或字段不一致")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
