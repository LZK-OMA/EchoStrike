"""从明确提供的本地开发清单训练可选的小型领域参数，不扫描比赛目录。"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import soundfile as sf

from experiments.prepare_asr4 import sha256
from src.multiasr.domain_words import NAMES
from src.multiasr.lexicon import compact


def transcription(text):
    return compact(text).replace("B1", "B一").replace("B2", "B二")


def dataset(manifest):
    """清单内音频限定在所在目录下。参考数量未知时传 null。"""
    root = manifest.resolve().parent
    records, waves, seen = [], [], set()
    with manifest.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            if row.get("split") not in ("dev", "synthetic") or row.get("status", "ok") != "ok":
                raise ValueError(f"第 {line_no} 行未声明为可用的开发或合成样本")
            text = transcription(row["transcript"])
            if not text or len(text) > 128:
                raise ValueError(f"第 {line_no} 行转写长度错误")
            calls = row.get("calls")
            if calls is not None:
                if not isinstance(calls, list) or len({c["location"] for c in calls}) != len(calls):
                    raise ValueError("报点列表含重复地点")
                for call in calls:
                    n = call["count"]
                    if (call["location"] not in NAMES.keys() | {"short_b", "home"} or
                            n is not None and not (type(n) is int and 1 <= n <= 5)):
                        raise ValueError("未知地点或无效人数")
            path = (root / row["audio"]).resolve()
            if (not path.is_relative_to(root) or path.suffix.lower() != ".wav" or
                    row["sha256"] in seen or sha256(path) != row["sha256"]):
                raise ValueError(f"第 {line_no} 行音频越界、重复或校验失败")
            seen.add(row["sha256"])
            wave, hz = sf.read(path, dtype="float32")
            if hz != 16000 or wave.ndim != 1 or not 800 < len(wave) < 480000 or not np.isfinite(wave).all():
                raise ValueError("需要 16 kHz 单声道短录音")
            records.append(dict(split=row["split"], transcript=text, calls=calls))
            waves.append(wave)
    if not any(r["split"] == "dev" for r in records):
        raise ValueError("训练清单中没有开发语音")
    return records, waves


def fit_adapter(folder, key, adapter, records, views, seed=740):
    """同一次训练保留中期和末期参数。合成语音可选，仅作一次预训练。"""
    import torch
    from safetensors.torch import save_file

    real = [i for i, r in enumerate(records) if r["split"] == "dev"]
    synth = [i for i, r in enumerate(records) if r["split"] == "synthetic"]
    small = key == "q06"
    epochs, rate, block, limit = (5, .00026, 24, 1700) if small else (4, .00015, 11, 740)
    targets = [r["transcript"] for r in records]
    sizes = [len(adapter.tokenizer.encode(s, add_special_tokens=False))+1 for s in targets]
    params = list(adapter.weights.values())

    def optimize(ids, rounds, initial, serial):
        random.seed(19929 if initial else seed)
        torch.manual_seed(19929 if initial else seed)
        schedule = []
        for _ in range(rounds):
            group = []
            for i in ids:
                j = 0 if initial else random.choices(range(4), weights=(3, 1, 1, 1))[0]
                group.append((views[j][i], targets[i], sizes[i]))
            groups = train_batches(group, block, limit, len(adapter.left)+len(adapter.right))
            schedule.append(groups)
        steps = sum(map(len, schedule))
        warmup = min(12, max(2, steps//15))
        opt = torch.optim.AdamW(params, lr=rate, weight_decay=.02, betas=(.9, .95), fused=True)
        step = 0
        for epoch, groups in enumerate(schedule, 1):
            adapter.model.train()
            for batch in groups:
                frames, texts, _ = zip(*batch)
                opt.zero_grad(set_to_none=True)
                loss, _ = adapter.losses(frames, texts)
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.param_groups[0]["lr"] = rate*min(1, (step+1)/warmup)*(.6+.4*math.cos(math.pi*step/steps))
                opt.step()
                step += 1
            print(key, "合成" if initial else "开发", epoch, "轮", len(ids), "段", flush=True)
            if not initial and epoch in (rounds-2, rounds):
                path = folder / f"{key}.{serial}.safetensors"
                if path.exists():
                    raise FileExistsError(path)
                save_file({k: w.detach().cpu().contiguous() for k, w in adapter.weights.items()}, str(path))
                serial += 1
        return serial

    def reset(start):
        torch.manual_seed(start)
        for name, param in adapter.weights.items():
            if name.endswith(".u"):
                torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
            else:
                torch.nn.init.zeros_(param)

    if synth:
        reset(19929)
        optimize(synth, 1, True, 0)
    else:
        reset(seed)
    count = optimize(real, epochs, False, 0)
    if not small and synth:
        # 再保留只用真人语音的一支。评判时两支共享同一模型家族的总权重。
        reset(seed)
        count = optimize(real, epochs, False, count)
    return count


def train_batches(group, size, limit, prompt):
    def width(item):
        return prompt + len(item[0]) + item[2]

    order = sorted(group, key=lambda item: width(item) + random.random()*17)
    blocks, buf, max_width = [], [], 0
    for item in order:
        n = width(item)
        if buf and (len(buf) == size or max(n, max_width)*(len(buf)+1) > limit):
            blocks.append(buf)
            buf, max_width = [], 0
        buf.append(item)
        max_width = max(n, max_width)
    if buf:
        blocks.append(buf)
    random.shuffle(blocks)
    return blocks


def train(records, waves, dest):
    import torch
    from experiments.asr4_cascade_probe import _setup
    from experiments.callout_fit_frames import train_head
    from src.multiasr.domain_adapter import SpeechAdapter
    from src.multiasr.domain_frames import normalized
    from src.multiasr.domain_profile import finish_profile, speech_views, variation
    from src.multiasr.voice_frames import VoiceFrames

    torch.set_num_threads(2)
    counts = {}
    actual = [i for i, r in enumerate(records) if r["split"] == "dev"]
    _, frames = speech_views(VoiceFrames(hidden=True), waves, augment=actual)
    counts["sense"] = train_head(dest, "sense", records, frames)
    del frames
    for key in ("q06", "q17"):
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = _setup(key)
        adapter = SpeechAdapter(model)
        views = [adapter.encode(waves)]
        for j in range(1, 4):
            view = views[0].copy()
            for i, h in zip(actual, adapter.encode([variation(waves[k], j) for k in actual]), strict=True):
                view[i] = h
            views.append(view)
        counts[key] = fit_adapter(dest, key, adapter, records, views)
        del adapter, model
        if key == "q17":
            x = [[normalized(h) for h in view] for view in views]
            counts["encoder"] = train_head(dest, "encoder", records, x)
        del views
    return finish_profile(dest, counts)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True, help="仅含授权开发与合成语音的 JSONL 清单")
    parser.add_argument("--output", type=Path, required=True, help="新的本地参数目录")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("输出目录必须是新目录")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    records, waves = dataset(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "profile"
        dest.mkdir()
        digest = train(records, waves, dest)
        dest.rename(args.output)
    print("领域参数清单 SHA-256", digest)


if __name__ == "__main__":
    main()
