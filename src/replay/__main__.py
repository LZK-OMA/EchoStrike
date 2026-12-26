"""Launch the loopback-only Dust II viewer or export enriched states."""

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.map import ROOT
from . import Replay


ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/dust2.svg": ("dust2.svg", "image/svg+xml"),
}


def handler(replay):
    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            if path in ASSETS:
                file, mime = ASSETS[path]
                content = (ROOT / "frontend" / file).read_bytes()
            elif path.startswith("/audio/"):
                relative = unquote(path.removeprefix("/audio/"))
                target = (replay.folder / relative).resolve()
                try:
                    target.relative_to(replay.folder)
                except ValueError:
                    return self.send_error(404)
                if not target.is_file() or relative not in replay.audio_files:
                    return self.send_error(404)
                # Project clips are WAV. Windows MIME registry access may be restricted.
                mime = ("audio/wav" if target.suffix.lower() == ".wav"
                        else mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                content = target.read_bytes()
            else:
                mime = "application/json"
                if path == "/api/match":
                    m = replay.match
                    result = {
                        k: m[k] for k in ("match", "map", "rounds", "teams", "sample_ms", "sync")
                    }
                    result["regions"] = replay.regions.overlay()
                    result["location_names"] = {
                        key: item["name"] for key, item in replay.regions.definitions.items()
                    }
                elif path.startswith("/api/round/"):
                    key, slash, resource = path.removeprefix("/api/round/").partition("/")
                    number = next((n for n in replay.rounds if str(n) == key), None)
                    routes = {
                        "": replay.frames,
                        "/utterances": replay.utterances,
                        "/verification": replay.verification,
                    }
                    if number is None or slash + resource not in routes:
                        return self.send_error(404)
                    result = routes[slash + resource](number)
                else:
                    return self.send_error(404)
                content = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", mime if path.startswith("/audio/") else mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            try:
                self.wfile.write(content)
            except ConnectionError:
                pass

    return Viewer


def main():
    cli = argparse.ArgumentParser(description="沙二二维回放，读取 REP-1 输出目录")
    cli.add_argument("folder", type=Path)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--export-states", type=Path, help="生成带点位的状态文件后退出")
    args = cli.parse_args()
    try:
        replay = Replay(args.folder)
        if args.export_states:
            replay.write_locations(args.export_states)
            return
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(replay)) as server:
            print(
                f"在浏览器打开 http://127.0.0.1:{server.server_port}/ ，按 Ctrl+C 退出", flush=True
            )
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
