"""Reuse a digest only while the exact local file is pinned against writes.

This scope belongs to one isolated inference process. The original pinned
model manifests and their per-load comparisons are still enforced.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from time import perf_counter

from .storage import MODELS


def _read_only_handle(path):
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    import msvcrt

    # FILE_SHARE_READ only. A writable handle, removable path, or a sharing
    # conflict always falls back to hashing normally, never to an unsafe hit.
    open_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    open_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    open_file.restype = wintypes.HANDLE
    handle = open_file(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        return None
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))
        raise
    return os.fdopen(fd, "rb")


def signature(st):
    # On Windows stat() and fstat() can disagree on ctime for the same file.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class WeightDigests:
    def __init__(self, root=MODELS, enabled=True):
        self.root = root.resolve()
        self.enabled = enabled
        self.pins = {}
        self.misses = self.hits = self.bytes_read = self.bytes_reused = 0
        self.seconds = 0.0

    def close(self):
        for handle, _, _ in self.pins.values():
            handle.close()
        self.pins.clear()

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, bytes_read=self.bytes_read,
                    bytes_reused=self.bytes_reused, seconds=round(self.seconds, 4))

    def wrap(self, original):
        def checked(path):
            path = Path(path)
            if path.suffix not in (".safetensors", ".pt"):
                return original(path)
            name = path.resolve(strict=True)
            if not name.is_relative_to(self.root) or path.absolute() != name:
                return original(path)
            start = perf_counter()
            pin = None
            try:
                before = signature(name.stat())
                cached = self.pins.get(name)
                if cached:
                    file, stamp, digest = cached
                    if (before == stamp and not file.closed and
                            signature(os.fstat(file.fileno())) == stamp):
                        self.hits += 1
                        self.bytes_reused += stamp[2]
                        return digest
                    self.pins.pop(name)
                    file.close()
                if self.enabled:
                    try:
                        pin = _read_only_handle(name)
                    except OSError:
                        pin = None
                digest = original(name)
                self.misses += 1
                self.bytes_read += before[2]
                if pin:
                    if before != signature(os.fstat(pin.fileno())) or before != signature(name.stat()):
                        raise ValueError("校验期间模型已发生变化")
                    self.pins[name] = pin, before, digest
                    pin = None
                return digest
            finally:
                if pin is not None:
                    pin.close()
                self.seconds += perf_counter() - start
        return checked

    @contextlib.contextmanager
    def in_worker(self):
        # Only these two import bindings hash inference weights. Do not cache
        # arbitrary audio, reports, configuration, or the evaluation harness.
        from experiments import asr4_cascade_probe
        from src.multiasr import models
        bindings = [(m, m.sha256) for m in (asr4_cascade_probe, models)]
        try:
            for module, original in bindings:
                module.sha256 = self.wrap(original)
            yield self
        finally:
            for module, original in bindings:
                module.sha256 = original
            self.close()
