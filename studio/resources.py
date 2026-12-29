"""Lightweight upload checks. Never load model weights or import the GPU stack here."""
from importlib.util import find_spec
from pathlib import Path

from .storage import ROOT, read


MODULES = (
    "demoparser2", "pandas", "numpy", "scipy", "soundfile", "torch", "whisper",
    "qwen_asr", "transformers", "accelerate", "huggingface_hub", "safetensors",
    "onnx", "onnxruntime", "pypinyin", "rapidfuzz", "opencc",
)


def _present(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _domain_files(folder):
    profile = folder / "profile.json"
    if not _present(profile) or profile.stat().st_size > 65536:
        raise ValueError
    data = read(profile)
    weights = data["weights"]
    groups = ("q06", "q17", "sense", "encoder")
    if data["format"] != "dust2-speech-v1" or not isinstance(weights, dict) or set(weights) != set(groups):
        raise ValueError
    names = []
    for group in groups:
        parts = weights[group]
        if not isinstance(parts, list) or not 1 <= len(parts) <= 24:
            raise ValueError
        names.extend(f"{group}.{i}.safetensors" for i in range(len(parts)))
    return names


def missing_resources(root=ROOT):
    """Return project-relative setup hints, without exposing local account paths."""
    missing = []

    def check(label, directory, names):
        absent = [name for name in names if not _present(root / directory / name)]
        if absent:
            detail = "，缺少 " + "、".join(absent) if len(absent) != len(names) else ""
            missing.append(f"{label}（{directory}/{detail}）")

    check("语音分轨工具", "data/local/tools/csgove",
          ("csgove.exe", "opus.dll", "tier0.dll", "vaudio_celt.dll"))
    check("Whisper", "models/whisper",
          ("tiny.pt", "base.pt", "small.pt", "medium.pt", "large-v3-turbo.pt"))
    check("SenseVoice", "models/sensevoice-2024", ("model.int8.onnx", "tokens.txt"))

    # The recognition recipe already records each Qwen checkpoint and its shards.
    plan = "experiments/asr4_trio_plan.json"
    try:
        models = read(root / plan)["models"]
        for key, name in (("q06", "Qwen3-ASR-0.6B"), ("q17", "Qwen3-ASR-1.7B")):
            files = models[key]["weights"]
            if not isinstance(files, dict) or not files or any(Path(f).name != f for f in files):
                raise ValueError
            check(name, "models/" + name, files)
    except (OSError, KeyError, TypeError, ValueError):
        missing.append(f"Qwen 模型清单缺失或无效（{plan}）")
    if not _present(root / "experiments/asr4_short_plan.json"):
        missing.append("识别配置（experiments/asr4_short_plan.json）")
    try:
        check("自训练参数", "models/domain", _domain_files(root / "models/domain"))
    except (OSError, KeyError, TypeError, ValueError):
        missing.append("自训练模型清单缺失或无效（models/domain/profile.json）")

    packages = [name for name in MODULES if find_spec(name) is None]
    if packages:
        missing.append("Python 依赖（见 experiments/requirements-domain.txt），缺少 " + "、".join(packages))
    return missing
