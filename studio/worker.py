"""One sequential GPU worker. Exchange only local, anonymous round job IDs over a pipe."""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
import json
import sys
from time import perf_counter
import traceback

from .storage import LIBRARY, MODELS, audio_path, clip_path, dump, read, valid_id
from .weights import WeightDigests


class StageLog:
    """Forward ordinary output to its log. Only known stage IDs enter the UI."""
    stages = (("common ", "initial"), ("routed ", "review"),
              ("floor check ", "terms"), ("领域复听 ", "domain"))

    def __init__(self, log, pipe):
        self.log, self.pipe = log, pipe
        self.last = self.prefix = ""

    def write(self, text):
        written = self.log.write(text)
        for line in text.splitlines(keepends=True):
            self.prefix = (self.prefix + line)[:32]
            if line.endswith(("\n", "\r")):
                for prefix, stage in self.stages:
                    if self.prefix.startswith(prefix) and stage != self.last:
                        print(dump({"progress": stage}), file=self.pipe, flush=True)
                        self.last = stage
                        break
                self.prefix = ""
        return written

    def __getattr__(self, key):
        return getattr(self.log, key)


def recognize_batch(folder, numbers, cache):
    """Use all original model passes. Apply team context inside each round only."""
    import soundfile as sf
    import numpy as np
    from src.multiasr import pipeline as p

    start = perf_counter()
    stats = cache.stats()
    match = read(folder / "match.json")
    valid = {rd["round"] for rd in match["rounds"]}
    if not numbers or len(set(numbers)) != len(numbers) or not set(numbers) <= valid:
        raise ValueError("无效回合")
    clips, waves = [], []
    for n in numbers:
        for row in read(clip_path(folder, n)):
            if row["round"] != n or row["match"] != match["match"]:
                raise ValueError("语音与回合不符")
            path = audio_path(folder, row)
            if p.sha256(path) != row["sha256"]:
                raise ValueError("语音切片校验失败")
            wave, sr = sf.read(path, dtype="float32")
            if (sr != 16000 or wave.ndim != 1 or not np.isfinite(wave).all()
                    or abs(len(wave) - 16 * row["duration_ms"]) > 1):
                raise ValueError("音频格式与时间范围不一致")
            clips.append(row)
            waves.append(wave)
    predictions, requests, retries = p._infer(clips, waves, MODELS / "whisper", MODELS / "domain")
    grouped = defaultdict(list)
    for c, pred in zip(clips, predictions, strict=True):
        grouped[c["round"]].append(p.attach_prediction(c, pred))
    rows = {n: p.link_round(grouped[n], match["teams"]) for n in numbers}
    return dict(rows=rows, report=dict(
        rounds=numbers, recipe="fast-both-domain", clips=len(clips), requests=requests, retries=retries,
        profile_sha256=p.sha256(MODELS / "domain/profile.json"), audio_s=sum(len(w) for w in waves)/16000,
        verification={k: round(val - stats[k], 4) for k, val in cache.stats().items()},
        elapsed_s=round(perf_counter() - start, 4)))


def main():
    pipe = sys.stdout
    sys.stdout = sys.stderr
    from data.local import start
    start.init()
    start.recognition_environment()
    with WeightDigests().in_worker() as cache:
        for raw in sys.stdin:
            try:
                request = json.loads(raw)
                if not valid_id(request["id"]):
                    raise ValueError("无效比赛编号")
                numbers = request["rounds"]
                log = StageLog(sys.stderr, pipe) if request.get("progress") else sys.stderr
                with redirect_stdout(log):
                    data = recognize_batch(LIBRARY / "matches" / request["id"], numbers, cache)
                msg = dump(data)
            except Exception:
                traceback.print_exc()
                msg = dump({"error": "语音识别未完成，请检查模型、显存和本地工作日志。"})
            print(msg, file=pipe, flush=True)


if __name__ == "__main__":
    main()
