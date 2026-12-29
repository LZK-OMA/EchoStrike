"""Persistent local matches with independent preparation and serial GPU queues."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time

from .locks import try_lock
from .storage import (LIBRARY, LOCAL, NAMES, ROOT, clip_path, dump, read,
                      result_path, save, source_file, valid_id)

log = logging.getLogger("studio")


class Match:
    def __init__(self, folder, meta):
        self.folder = folder
        self.meta = meta
        self.key = meta["id"]
        self.map = None
        self.rounds = {}
        self.tracks = {}
        self.audio_info = {}
        self.stage = self.started = None
        self.running = []
        self.preparing = False
        self.prepared = False
        self.restore()

    def persist(self):
        save(self.folder / "source.json", self.meta)

    def restore(self):
        if not (self.folder / "match.json").is_file():
            return
        self.map = read(self.folder / "match.json")
        for rd in self.map["rounds"]:
            self.update_round(rd["round"])
        file = self.folder / "prepared.json"
        self.prepared = file.is_file() and all(r["clips"] is not None for r in self.rounds.values())
        if self.prepared:
            prepared = read(file)
            self.tracks = {int(k): v for k,v in prepared["tracks"].items()}
            self.audio_info = {k:v for k,v in prepared.get("timings",{}).items()
                               if k in ("tracks", "players")}

    def update_round(self, n, counts=None):
        result = result_path(self.folder, n)
        part = clip_path(self.folder, n)
        locations = alerts = 0
        if result.is_file() and part.is_file():
            rows = read(result)
            from .playback import round_counts
            locations, alerts = counts or round_counts(self.folder, n, rows)
            ready = True
        else:
            rows = read(part) if part.is_file() else None
            ready = False
        self.rounds[n] = dict(round=n, state="ready" if ready else "queued" if rows else "waiting",
                              clips=None if rows is None else len(rows),
                              calls=locations, alerts=alerts,
                              transcript_calls=sum(len(row.get("calls", [])) for row in rows or []))

    @property
    def complete(self):
        return self.prepared and all(r["state"] == "ready" for r in self.rounds.values())

    @property
    def phase(self):
        if self.meta.get("error"):
            return "failed"
        if self.complete:
            return "complete"
        if self.meta.get("paused"):
            return "paused"
        if self.running:
            return "recognizing"
        if self.preparing:
            return "extracting" if self.map else "parsing"
        return "queued"

    def snapshot(self):
        states = []
        for n,r in sorted(self.rounds.items()):
            s = dict(r)
            if n in self.running:
                s["state"] = "recognizing"
            elif self.meta.get("failed_round") == n:
                s["state"] = "failed"
            if n in self.tracks:
                s["track_status"] = self.tracks[n]
            states.append(s)
        rt = [r for r in states if r["state"] == "ready"]
        info = self.map or {}
        return dict(id=self.key, title=self.meta["title"], created=self.meta["created"],
                    origin=self.meta["origin"], map=info.get("map", "de_dust2"),
                    rounds=len(states), ready=len(rt),
                    clips=sum(r["clips"] or 0 for r in states),
                    recognized=sum(r["clips"] or 0 for r in rt),
                    calls=sum(r["calls"] for r in rt), alerts=sum(r["alerts"] for r in rt),
                    transcript_calls=sum(r["transcript_calls"] for r in rt), phase=self.phase,
                    duration_ms=max((r["end_ms"] for r in info.get("rounds", [])), default=0),
                    playable=bool(info), verified=bool(info.get("sync",{}).get("verified")),
                    clock={k: v for k,v in info.get("sync", {}).items()
                           if k in ("verified", "offset_ms", "errors_ms", "method")},
                    current=self.running.copy(), priority=self.meta.get("priority"),
                    stage=self.stage, started=self.started, audio_info=self.audio_info.copy(),
                    error=self.meta.get("error"), round_status=states)

    def next_round(self):
        if self.meta.get("paused") or self.meta.get("error") or self.running:
            return None
        priority = self.meta.get("priority")
        if priority in self.rounds:
            phase = self.rounds[priority]["state"]
            if phase == "queued":
                return priority
            if phase == "waiting" and not self.prepared:
                return None
        return next((n for n,r in self.rounds.items() if r["state"] == "queued"), None)

    def export(self):
        if not self.complete:
            return
        # A conventional full replay remains usable with the original offline player.
        if not (self.folder / "utterances.jsonl").exists():
            save(self.folder / "utterances.jsonl",
                 (row for n in sorted(self.rounds) for row in read(result_path(self.folder,n))),
                 jsonlines=True)
        if self.meta.get("paused") or self.meta.get("priority"):
            self.meta.update(paused=False, priority=None)
            self.persist()


class Library:
    def __init__(self, builtin=True):
        self.folder = LIBRARY / "matches"
        self.folder.mkdir(exist_ok=True, parents=True)
        self.lock = threading.Condition()
        self.matches = {}
        self.stopped = False
        self.prep = self.gpu = None
        self.threads = []
        self.preferred = None
        for path in sorted(self.folder.glob("*/source.json")):
            if not valid_id(path.parent.name):
                continue
            try:
                self._load(path.parent, read(path))
            except (KeyError, TypeError, ValueError, OSError):
                log.exception("Invalid saved match %s", path.parent.name)
        if builtin:
            for key, title in NAMES.items():
                folder = self.folder / key
                try:
                    if key in self.matches or (folder / "source.json").exists():
                        continue
                    data = read(LOCAL / "calibration" / f"{key}.json")
                    digest = data["demo_sha256"]
                    if not isinstance(digest, str) or not digest:
                        raise ValueError("缺少内置录像摘要")
                    if self._by_digest(digest) is not None:
                        continue
                    when = (LOCAL / "demos" / f"{key}.zip").stat().st_mtime
                    meta = dict(id=key, title=title, origin="builtin", created=when,
                                digest=digest, paused=False)
                    self._load(folder, meta, data)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    log.info("Skipping unavailable built-in match %s: %s", key, exc)

    def _load(self, folder, meta, calibration=None):
        if (folder.resolve() != folder.absolute() or not valid_id(meta["id"]) or
                not source_file(folder, meta).is_file()):
            raise ValueError("比赛录像不存在")
        match = Match(folder, meta)
        # Only the preparation worker needs the original archived captions.
        # A prepared match can resume from its own clips and saved results.
        if match.key in NAMES and not match.prepared:
            key = match.key
            if calibration is None:
                calibration = read(LOCAL / "calibration" / f"{key}.json")
            if calibration["demo_sha256"] != meta["digest"]:
                raise ValueError("内置录像与校时记录不匹配")
            files = [source_file(folder, meta)]
            views = (key, "m01-extra") if key == "m01" else (key,)
            for name in views:
                archive = LOCAL / "replay" / name
                files.extend((archive / "match.json", archive / "utterances.jsonl"))
            for path in files:
                with path.open("rb") as stream:
                    if not stream.read(1):
                        raise ValueError(f"内置比赛文件为空: {path.name}")
        if not (folder / "source.json").exists():
            match.persist()
        match.export()
        self.matches[match.key] = match

    def _by_digest(self, digest):
        return next((m for m in self.matches.values() if m.meta["digest"] == digest), None)

    def register(self, demo, digest, title):
        with self.lock:
            if self.stopped:
                raise ValueError("本地服务正在关闭，请重新启动后导入。")
            old = self._by_digest(digest)
            if old:
                return dict(item=old.snapshot(), duplicate=True)
            key = "u-" + digest[:20]
            folder = self.folder / key
            folder.mkdir()
            try:
                os.replace(demo, folder / "recording.dem")
                self._load(folder, dict(id=key, title=title, origin="upload", created=time.time(),
                                        digest=digest, paused=False))
            except Exception:
                # Only undo this request's unpublished, new directory.
                if (folder / "recording.dem").is_file() and not demo.exists():
                    os.replace(folder / "recording.dem", demo)
                (folder / "source.json").unlink(missing_ok=True)
                folder.rmdir()
                raise
            self.preferred = key
            self.lock.notify_all()
            return dict(item=self.matches[key].snapshot(), duplicate=False)

    def items(self):
        with self.lock:
            items = [m.snapshot() for m in self.matches.values()]
        return sorted(items, key=lambda s: (s["origin"] == "builtin",
                                             s["id"] if s["origin"] == "builtin" else -s["created"]))

    def item(self, key):
        with self.lock:
            return self.matches[key].snapshot()

    def playback(self, key):
        with self.lock:
            match = self.matches[key]
            if match.map is None:
                raise KeyError(key)
            return match.folder, match.map, match.tracks.copy()

    def action(self, key, cmd, params):
        with self.lock:
            if self.stopped:
                raise ValueError("本地服务正在关闭。")
            match = self.matches[key]
            meta = match.meta
            if cmd == "prioritize":
                n = params.get("round")
                if type(n) is not int or n not in match.rounds:
                    raise ValueError("请选择已有的回合。")
                if match.rounds[n]["state"] == "ready" or n in match.running:
                    return match.snapshot()
                meta["priority"] = n
                self.preferred = key
            elif cmd == "pause":
                if not match.complete:
                    meta["paused"] = True
            elif cmd in ("resume","retry"):
                if cmd == "retry" and meta.get("error"):
                    meta.pop("error",None)
                    meta.pop("failed_round",None)
                    match.restore()
                    match.export()
                meta["paused"] = False
                self.preferred = key
            else:
                raise KeyError(cmd)
            match.persist()
            self.lock.notify_all()
            return match.snapshot()

    def start(self):
        for name, handler in (("prepare",self._parse_loop), ("recognize",self._infer_loop)):
            t = threading.Thread(target=handler, daemon=True, name=name)
            t.start()
            self.threads.append(t)

    def stop_when_idle(self):
        with self.lock:
            if any(m.preparing or m.running or m.phase in ("queued", "parsing", "extracting", "recognizing")
                   for m in self.matches.values()):
                return False
            self.stopped = True
            self.lock.notify_all()
            return True

    @staticmethod
    def _stop(process):
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self):
        with self.lock:
            self.stopped = True
            self.lock.notify_all()
        self._stop(self.gpu)
        self._stop(self.prep)
        for t in self.threads:
            t.join(timeout=5)

    def _spawn(self, module, *args):
        with (LIBRARY / (module+".log")).open("ab") as log_file:
            return subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-u", "-m",
                                     "studio."+module, *args], cwd=ROOT, stderr=log_file,
                                    stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                                    encoding="utf-8", errors="replace",
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _ordered(self):
        return sorted(self.matches.values(), key=lambda m:(m.key != self.preferred,
                      m.meta["origin"]=="builtin", -m.meta["created"]))

    def _parse_loop(self):
        while True:
            with self.lock:
                while not self.stopped:
                    m = next((item for item in self._ordered() if not item.prepared and
                              not item.meta.get("error")), None)
                    if m is not None:
                        break
                    self.lock.wait()
                if self.stopped:
                    return
                m.preparing = True
            error = None
            try:
                self.prep = self._spawn("prepare", m.key)
                for line in self.prep.stdout:
                    event = json.loads(line)
                    with self.lock:
                        if event["event"] in ("map","clock"):
                            m.restore()
                        elif event["event"] == "tracks":
                            m.audio_info = event.get("audio_info", {})
                        elif event["event"] == "clips":
                            n = event["number"]
                            m.tracks[n] = event["tracks"]
                            m.update_round(n)
                        elif event["event"] == "unsupported":
                            error = "当前仅支持炙热沙城 II（de_dust2）录像。"
                        self.lock.notify_all()
                if self.prep.wait() != 0:
                    raise RuntimeError("Preparation failed")
                with self.lock:
                    m.restore()
                    if not m.prepared:
                        raise ValueError("Incomplete tracks")
                    m.export()
            except Exception:
                self._stop(self.prep)
                if not self.stopped:
                    log.exception("Could not prepare %s",m.key)
                    with self.lock:
                        m.meta["error"] = error or ("分轨未完成，已保留地图。请确认录像包含语音，检查分轨工具后重试。"
                                                    if m.map else "录像无法解析，请使用完整的沙二 CS2 正式比赛录像。")
                        m.persist()
            finally:
                with self.lock:
                    self.prep = None
                    m.preparing = False
                    self.lock.notify_all()

    def _infer_loop(self):
        # The model's original batches and ordering are preserved inside every
        # round. Round boundaries allow safe priority changes and checkpointing.
        while True:
            gpu_lock = None
            with self.lock:
                while not self.stopped:
                    choice = next(((item,n) for item in self._ordered() if (n:=item.next_round())), None)
                    if choice is not None:
                        # Keep competing workers from using the same GPU at once.
                        try:
                            gpu_lock = try_lock(LIBRARY.parent / ".studio-gpu.lock")
                        except OSError:
                            log.exception("Cannot lock GPU")
                            choice[0].meta["error"] = "无法登记显卡任务，请检查本地目录权限后重试。"
                            continue
                        if gpu_lock is None:
                            self.lock.wait(timeout=2)
                            continue
                        break
                    if not self.lock.wait(timeout=90) and self.gpu is not None:
                        self.gpu.stdin.close()
                        self.gpu = None
                if self.stopped:
                    return
                m,n = choice
                m.running = [n]
                m.stage = "loading" if self.gpu is None else "initial"
                m.started = time.time()
            try:
                if self.gpu is None or self.gpu.poll() is not None:
                    self.gpu = self._spawn("worker")
                self.gpu.stdin.write(dump(dict(id=m.key, rounds=[n], progress=True))+"\n")
                self.gpu.stdin.flush()
                while True:
                    response = json.loads(self.gpu.stdout.readline())
                    if "progress" not in response:
                        break
                    with self.lock:
                        m.stage = response["progress"]
                if "error" in response:
                    raise RuntimeError(response["error"])
                rows = response["rows"][str(n)]
                from .prepare import same_clips
                if not same_clips(rows, read(clip_path(m.folder,n))):
                    raise ValueError("Recognition identity mismatch")
                save(m.folder / "parts" / f"r{n:02d}.run.json",response["report"])
                save(result_path(m.folder,n),rows)
                from .playback import round_counts
                counts = round_counts(m.folder, n, rows)
                with self.lock:
                    m.update_round(n, counts)
                    if m.meta.get("priority") == n:
                        m.meta["priority"] = None
                        m.persist()
                    m.export()
                    if self.preferred == m.key and m.complete:
                        self.preferred = None
            except Exception:
                self._stop(self.gpu)
                self.gpu = None
                if not self.stopped:
                    log.exception("ASR failed on %s r%s",m.key,n)
                    with self.lock:
                        m.meta.update(error=f"第 {n} 回合识别未完成。请检查显卡、离线模型和 worker.log 后重试。",
                                      failed_round=n)
                        m.persist()
            finally:
                gpu_lock.close()
                with self.lock:
                    m.running = []
                    m.stage = m.started = None
                    self.lock.notify_all()
