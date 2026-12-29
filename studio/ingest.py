"""Stream one local upload. Use the content of the DEMO, never its name, as identity."""
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zipfile
import zlib

from .storage import LIBRARY

MAX_UPLOAD = 1024**3
MAX_EXPANDED = 2 * MAX_UPLOAD


def accept(stream, length, name, register):
    if not 0 < length <= MAX_UPLOAD:
        raise ValueError("请选择不超过 1 GiB 的非空录像。")
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    ext = Path(name).suffix.lower()
    if ext not in (".zip", ".dem"):
        raise ValueError("支持 .dem 或只含一场比赛的 .zip。")
    title = re.sub(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", "", Path(name).stem).strip()[:84]
    with TemporaryDirectory(dir=LIBRARY, prefix=".upload-") as temp:
        folder = Path(temp)
        incoming = folder / ("upload" + ext)
        demo = folder / "upload.dem"
        digest = hashlib.sha256()
        with incoming.open("xb") as dest:
            left = length
            while left:
                data = stream.read(min(1024**2, left))
                if not data:
                    raise ValueError("传输中断，文件不完整。")
                dest.write(data)
                if ext == ".dem":
                    digest.update(data)
                left -= len(data)
        if ext == ".zip":
            try:
                with zipfile.ZipFile(incoming) as archive:
                    entries = [e for e in archive.infolist()
                               if not e.is_dir() and e.filename.lower().endswith(".dem")]
                    if len(entries) != 1:
                        raise ValueError("压缩包中需要恰好一份 .dem 录像。")
                    member = entries[0]
                    if not 0 < member.file_size <= MAX_EXPANDED or member.flag_bits & 1:
                        raise ValueError("请使用未加密、解压后不超过 2 GiB 的单场录像。")
                    if member.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
                        raise ValueError("请使用常规 ZIP 压缩或直接选择 .dem。")
                    total = 0
                    with archive.open(member) as src, demo.open("xb") as dest:
                        while block := src.read(1024**2):
                            total += len(block)
                            if total > MAX_EXPANDED:
                                raise ValueError("解压后的录像超过 2 GiB。")
                            digest.update(block)
                            dest.write(block)
                    if total != member.file_size:
                        raise ValueError("压缩包中的录像不完整。")
            except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
                raise ValueError("无法解压，请确认压缩包完整且未加密。") from exc
        with demo.open("rb") as data:
            if data.read(8) != b"PBDEMS2\0":
                raise ValueError("未识别到 CS2 录像，请检查文件。")
        return register(demo, digest.hexdigest(), title or "本地比赛")
