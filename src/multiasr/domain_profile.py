"""可选的本地领域模型。每一阶段只接收波形或本段模型输出。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly

from experiments.prepare_asr4 import sha256
from .domain_score import Reading, refine_domain, refine_speed
from .domain_words import NAMES
from .radio_scores import condition

_FORMAT = "dust2-speech-v1"
_GROUPS = ("q06", "q17", "sense", "encoder")


def finish_profile(folder, counts):
    """只登记固定文件名和内容摘要，清单内不包含本地路径、玩家或参考转写。"""
    tables = {group: [sha256(folder / f"{group}.{i}.safetensors") for i in range(counts[group])]
              for group in _GROUPS}
    with (folder / "profile.json").open("x", encoding="utf8") as f:
        json.dump({"format": _FORMAT, "weights": tables}, f, indent=2)
    return check_profile(folder)


def check_profile(folder):
    root = Path(folder).resolve(strict=True)
    index = root / "profile.json"
    if index.is_symlink() or not index.is_file() or index.stat().st_size > 65536:
        raise ValueError("缺少有效的本地领域配置")
    data = json.loads(index.read_text(encoding="utf8"))
    hashes = data.get("weights") if isinstance(data, dict) else None
    if (not isinstance(hashes, dict) or set(hashes) != set(_GROUPS) or
            data.get("format") != _FORMAT):
        raise ValueError("本地领域模型格式不匹配")
    paths = {}
    for group in _GROUPS:
        expected = hashes[group]
        if not isinstance(expected, list) or not 1 <= len(expected) <= 24:
            raise ValueError("领域模型参数组数量错误")
        files = []
        for i, digest in enumerate(expected):
            p = root / f"{group}.{i}.safetensors"
            if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or
                    p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size <= 32*1024**2 or
                    sha256(p) != digest):
                raise ValueError("领域参数缺失或摘要不一致，无法加载 " + p.name)
            files.append(p)
        paths[group] = files
    return paths, sha256(index)


def variation(x, j, *, sense=False):
    if j == 0:
        return x
    if j in (1, 2):
        return resample_poly(x, 100, 90 if j == 1 else 110)
    if j == 3:
        return np.pad(resample_poly(condition(x), 100, 90 if sense else 96), (480, 0))
    raise ValueError("不存在此语速")


def heads(paths, views):
    from safetensors.torch import load_file
    from .domain_frames import PLACES, PlaceHead

    sums = []
    for p in paths:
        state = load_file(str(p))
        classes = len(state["ctc.bias"])-1
        if not len(PLACES) <= classes <= 4096:
            raise ValueError("无效的地点词表长度")
        model = PlaceHead(views[0][0].shape[-1], classes)
        model.load_state_dict(state)
        if not (model.std > 0).all():
            raise ValueError("无效的特征方差")
        sums.append(model.measure(views))
    return np.mean(sums, axis=0)


def speech_views(voice, waves, *, augment=None):
    import torch
    from .domain_frames import normalized

    def run(x):
        text, audio = voice.hidden_frames(x)
        return Reading("ctc", text), normalized(torch.from_numpy(audio))

    readings = [[] for _ in waves]
    views = []
    selected = list(range(len(waves))) if augment is None else list(augment)
    with ThreadPoolExecutor(max_workers=2) as workers:
        for j in range(4):
            # 合成音频已做过信道增强，训练时只给实录增加语速变体。
            ids = selected if j else range(len(waves))
            frames = views[0].copy() if j else [None] * len(waves)
            results = workers.map(run, (variation(waves[k], j, sense=True) for k in ids))
            for i, (read, h) in zip(ids, results, strict=True):
                readings[i].append(read)
                frames[i] = h
            views.append(frames)
    return readings, views


def qwen_views(adapter, waves, key):
    """速度变换仅给发音复核和训练使用，不更改实际分段时钟。"""
    return [adapter.encode([variation(w, j) for w in waves]) for j in range(4 if key == "q17" else 1)]


def decode_variants(adapter, key, paths, frames, readings):
    from safetensors.torch import load_file

    for file in paths:
        adapter.load(load_file(str(file)))
        for values, decoded in zip(readings, adapter.decode(frames, key), strict=True):
            if decoded:
                values.append(decoded)


def _transcribe(key, paths, waves, readings, selected, faster):
    from experiments.asr4_cascade_probe import _setup
    from .domain_adapter import SpeechAdapter
    from .domain_frames import normalized

    net, _ = _setup(key)
    adapter = SpeechAdapter(net)
    views = qwen_views(adapter, waves, key)
    decode_variants(adapter, key, paths[key], views[0], readings)
    if selected:
        # 大模型已为地点评分做过变速编码，复用对应帧。两种速度分别计票。
        frames = ([views[2][i] for i in selected] if key == "q17" else
                  adapter.encode([variation(waves[i], 2) for i in selected]))
        decode_variants(adapter, key, paths[key], frames, [faster[i] for i in selected])
    if key == "q17":
        return heads(paths["encoder"], [[normalized(z) for z in view] for view in views])


@dataclass(frozen=True)
class Evidence:
    readings: tuple
    peaks: dict
    roles: dict
    repeats: dict | None = None
    faster: tuple = ()
    ctc_peaks: dict | None = None
    ctc_roles: dict | None = None


def evidence(readings, scores, faster=None, *, ctc=None):
    from .domain_frames import PLACES

    def values(s, pos):
        return {k: float(s[i, pos]) for i, k in enumerate(PLACES) if k in NAMES}

    if faster is None:
        faster = [()] * len(readings)
    if ctc is None:
        ctc = [None] * len(readings)
    return [Evidence(tuple(group), values(s, 0), values(s, 1), values(s, 8), tuple(fast),
                     values(single, 0) if single is not None else None,
                     values(single, 1) if single is not None else None)
            for group, s, fast, single in zip(readings, scores, faster, ctc, strict=True)]


def observe(paths, voice, waves):
    """不同规模的解码器轮流加载。始终使用同一组已经核验的离线模型。"""
    from .models import release

    if not waves:
        return []
    readings, sense = speech_views(voice, waves)
    lexical = heads(paths["sense"], sense)
    del sense
    selected = [i for i, wave in enumerate(waves)
                if 4800 <= len(wave) <= 25600 and lexical[i, :, 0].max() >= .2]
    faster = [[] for _ in waves]
    for key in ("q06", "q17"):
        print("领域复听", key, len(waves), flush=True)
        extra = _transcribe(key, paths, waves, readings, selected, faster)
        release()
    scores = (lexical + extra)*.5
    # 重复发音须得到两种独立的声学编码器支持，保留较弱一方的证据。
    scores[:, :, 8] = np.minimum(lexical[:, :, 8], extra[:, :, 8])
    return evidence(readings, scores, faster, ctc=lexical)


def combine(row, original, measurement):
    from .domain_spans import eligible

    source = [Reading("original", original[k]) for k in ("q17-team", "q06-terms") if original.get(k)]
    normal = [*source, *measurement.readings]
    prior = refine_domain(row, normal, measurement.peaks, measurement.roles, measurement.repeats)
    if measurement.faster and not prior["calls"] and eligible(prior):
        return refine_speed(prior, normal, measurement.faster, measurement.peaks, measurement.roles)
    return prior


def candidates(rows):
    """具备明确独立地点和人数的报点通常无需再占用 GPU。"""
    return [i for i, row in enumerate(rows)
            if not row["calls"] or row.get("refinement") == "phonetic-report" or
            len(row["calls"]) == 1 and row.get("duration_ms", 0) >= 1000 or
            any(c["count"] is None for c in row["calls"])]


def finish_domain(rows, original, models, waves, requests):
    from .domain_spans import boundaries, eligible, extend_segments
    from .phonetic_rescue import hear_phrase

    indices = candidates(rows)
    requests["domain-check"] = len(indices)
    out = rows.copy()
    if not indices:
        return out
    batch = [waves[i] for i in indices]
    pieces = []
    if getattr(models, "domain_segments", False):
        for i in indices:
            if eligible(rows[i]):
                for a, b in boundaries(waves[i]):
                    pieces.append((i, a, b))
                    batch.append(waves[i][a*16:b*16])
        requests["domain-spans"] = len(pieces)
    # 整段和子段共用一次模型加载。只向模型提交音频，不传说话人、坐标或标签。
    features = list(models.domain_evidence(batch))
    if len(features) != len(batch):
        raise ValueError("领域复听结果与输入语音数量不符")
    parts = {i: [] for i in indices}
    for (i, start, end), obs in zip(pieces, features[len(indices):], strict=True):
        parts[i].append((start, end, obs))
    for i, obs in zip(indices, features[:len(indices)], strict=True):
        prior = combine(rows[i], original[i], obs)
        result = extend_segments(prior, original[i], obs, parts[i])
        out[i] = hear_phrase(result, obs)
    return out
