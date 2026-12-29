"""Small, atomic on-disk records. Each match is restartable without a database."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "local"
MODELS = ROOT / "models"
EXTRACTOR = LOCAL / "tools/csgove/csgove.exe"
_collection = os.environ.get("ECHOSTRIKE_COLLECTION", "studio")
if not re.fullmatch(r"studio(?:-[a-z0-9-]{1,27})?", _collection):
    raise RuntimeError("无效的比赛库目录")
LIBRARY = ROOT / "outputs" / _collection
NAMES = {"m01": "第一场比赛", "m02": "第二场比赛", "m03": "第三场比赛"}


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, obj, *, jsonlines=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".pending-", encoding="utf-8",
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            if jsonlines:
                for row in obj:
                    stream.write(dump(row) + "\n")
            else:
                stream.write(dump(obj) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        # A short simultaneous read can deny replace on Windows.
        for i in range(6):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if i == 5:
                    raise
                time.sleep(.02 * (i + 1))
    finally:
        temp.unlink(missing_ok=True)


def clip_path(folder, number):
    return folder / "parts" / f"r{number:02d}.clips.json"


def result_path(folder, number):
    return folder / "parts" / f"r{number:02d}.result.json"


def audio_path(folder, row):
    uid = row["id"]
    if not re.fullmatch(r"r[0-9]+-[a-zA-Z0-9_-]+", uid) or row["audio"] != f"audio/{uid}.wav":
        raise ValueError("语音编号与相对路径不一致")
    target = folder / row["audio"]
    if target.resolve() != target.absolute():
        raise ValueError("语音路径不能跳转到其他目录")
    return target


def valid_id(key):
    return isinstance(key, str) and bool(re.fullmatch(r"(?:m0[123]|u-[a-f0-9]{20})", key))


def source_file(folder, meta):
    key = folder.name
    if not valid_id(key) or meta["id"] != key:
        raise ValueError("无效的比赛目录")
    return LOCAL / "demos" / (key + ".zip") if key in NAMES else folder / "recording.dem"


def calibration(digest):
    for name in NAMES:
        path = LOCAL / "calibration" / (name + ".json")
        try:
            if path.is_file() and read(path)["demo_sha256"] == digest:
                return path
        except (OSError, KeyError, TypeError, ValueError):
            # A damaged optional preset must not block an unrelated upload.
            continue
    return None
