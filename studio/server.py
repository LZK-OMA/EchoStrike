"""Loopback-only HTTP facade. No directory listings or raw recording endpoints."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
import json
import logging
import re
import socket
from pathlib import Path
from threading import BoundedSemaphore

from . import playback
from .ingest import accept
from .resources import missing_resources
from .storage import ROOT, dump, valid_id

log = logging.getLogger("studio")
STATIC = Path(__file__).parent / "static"
MIME = {".html":"text/html; charset=utf-8", ".css":"text/css; charset=utf-8",
        ".js":"text/javascript; charset=utf-8", ".png":"image/png", ".svg":"image/svg+xml"}
ASSETS = {"/"+n: ROOT/"frontend"/n for n in ("app.js","style.css","dust2-overview.png","dust2.svg")}
ASSETS.update({"/static/"+p.name:p for p in STATIC.iterdir()
               if p.is_file() and p.suffix in {".js",".css",".svg",".png"} and not p.is_symlink()})
ASSETS["/"] = STATIC/"index.html"
# Use our own schematic for the library banner on a source-only installation.
ASSETS["/library-map"] = (ASSETS["/dust2-overview.png"] if ASSETS["/dust2-overview.png"].is_file()
                          else ASSETS["/dust2.svg"])


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, port, library):
        self.library = library
        self.uploads = BoundedSemaphore(2)
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        log.exception("Request failed")


class Handler(BaseHTTPRequestHandler):
    server_version = "EchoStrike/1"
    timeout = 90

    def log_message(self, *args):
        pass  # URLs may contain a private filename.

    def respond(self, code, body, mime="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                         "base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
                if self.command == "POST" and code >= 400:
                    # On Windows closing with unread POST bytes may reset the socket
                    # before the browser gets the rejection. Send EOF first, then
                    # discard only a bounded amount of data already in flight.
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_WR)
                    self.connection.settimeout(0.15)
                    self.rfile.read1(65536)
            except OSError:
                pass

    def answer(self, obj, code=200):
        self.respond(code, dump(obj).encode())

    def fail(self, code, message):
        self.answer({"error":message},code)

    def do_HEAD(self):
        self.dispatch(False)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, post):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host not in (f"localhost:{port}", f"127.0.0.1:{port}"):
            return self.fail(403, "只允许本机访问。")
        if post and (self.headers.get("X-EchoStrike") != "1" or
                     self.headers.get("Origin", "http://"+host) != "http://"+host):
            return self.fail(403, "只接受本机页面的操作。")
        try:
            req = urlsplit(self.path)
            path = unquote(req.path, errors="strict")
            if post:
                self.post(path, parse_qs(req.query, max_num_fields=6))
            else:
                self.get(path)
        except (KeyError, FileNotFoundError):
            self.fail(404, "找不到比赛或文件。")
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (UnicodeError, json.JSONDecodeError):
            self.fail(400, "请求内容格式不正确。")
        except ValueError as e:
            if post and len(str(e)) < 100:
                return self.fail(400, str(e))
            log.exception("Invalid request or replay data")
            self.fail(400, "暂时无法读取这项数据。")
        except Exception:
            log.exception("Local operation failed")
            self.fail(500, "操作未完成，请检查本地空间和服务日志。")

    def post(self, path, query):
        db = self.server.library
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.fail(411, "请指定文件大小。")
        if not self.headers["Content-Length"].isdigit():
            return self.fail(400, "文件大小无效。")
        length = int(self.headers["Content-Length"])
        if path == "/api/stop":
            if length != 0:
                return self.fail(400, "退出服务无需附带数据。")
            # Do not interrupt uploads, splitting or a running batch.
            slots = 0
            try:
                for _ in range(2):
                    if not self.server.uploads.acquire(blocking=False):
                        return self.fail(409, "正在导入录像，请等导入完成后再退出。")
                    slots += 1
                if not db.stop_when_idle():
                    return self.fail(409, "仍在处理比赛。请先暂停识别，等分轨和当前批次完成后再退出。")
                self.answer({"stopped": True})
                self.server.shutdown()
            finally:
                for _ in range(slots):
                    self.server.uploads.release()
            return
        if getattr(db, "offline", False):
            return self.fail(403, "离线模式只允许查看回放。")
        if path == "/api/upload":
            missing = missing_resources()
            if missing:
                return self.answer({"error": "请先按 README 补齐识别资源。", "missing": missing}, 503)
            if not self.server.uploads.acquire(blocking=False):
                return self.fail(429, "正在接收其他录像，请稍后重试。")
            try:
                data = accept(self.rfile, length, query.get("name", [""])[0], db.register)
                return self.answer(data, 200 if data["duplicate"] else 201)
            finally:
                self.server.uploads.release()
        action = re.fullmatch(r"/api/library/([^/]+)/(pause|resume|prioritize|retry)",path)
        if not action or not valid_id(action[1]):
            return self.fail(404, "无此操作。")
        if length > 4096:
            return self.fail(413, "请求参数过大。")
        params = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(params,dict):
            raise ValueError("无效的操作参数。")
        self.answer(db.action(action[1],action[2],params))

    def get(self, path):
        db = self.server.library
        if getattr(db, "offline", False):
            if path == "/api/health":
                return self.answer({"service": "EchoStrikeOffline", "version": 1})
            if path == "/api/resources":
                return self.answer({"offline": True, "missing": []})
            if path == "/api/library":
                return self.answer({"offline": True, "items": db.items()})
        if path in ASSETS:
            asset = ASSETS[path]
            return self.respond(200, asset.read_bytes(), MIME[asset.suffix])
        if path == "/favicon.ico":
            return self.respond(204, b"")
        if path == "/api/health":
            return self.answer({"service":"EchoStrike","version":1})
        if path == "/api/resources":
            return self.answer({"missing": missing_resources()})
        if path == "/api/library":
            return self.answer({"items": db.items()})
        item = re.fullmatch("/api/library/([^/]+)",path)
        if item and valid_id(item[1]):
            return self.answer(db.item(item[1]))
        watch = re.fullmatch(r"/watch/([^/]+)(?:/(.*))?",path)
        if not watch or not valid_id(watch[1]):
            return self.fail(404, "没有此页面。")
        key, part = watch.groups()
        folder, match, tracks = db.playback(key)
        if not part:
            return self.respond(200,(STATIC/"player.html").read_bytes(),MIME[".html"])
        if part=="api/match":
            return self.answer(playback.metadata(match,tracks))
        if part.startswith("audio/"):
            target = playback.audio_file(folder,part[len("audio/"):])
            return self.respond(200,target.read_bytes(),"audio/wav")
        route = re.fullmatch(r"api/round/([1-9][0-9]{0,3})(?:/(verification|utterances))?",part)
        if not route:
            return self.fail(404,"没有此回放资源。")
        replay = playback.view(folder)
        n = int(route[1])
        if n not in replay.rounds:
            return self.fail(404,"回合不存在。")
        callback = {None:replay.frames,"verification":replay.verification,
                    "utterances":replay.utterances}[route[2]]
        return self.answer(callback(n))
