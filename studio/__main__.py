r"""Run locally with: data\local\python\python.exe -B -X utf8 -m studio"""
import argparse
import contextlib
import json
import logging
import logging.handlers
import os
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser


def _active(url):
    try:
        with build_opener(ProxyHandler({})).open(url + "api/health", timeout=1.5) as resp:
            return json.loads(resp.read(256)).get("service") == "EchoStrike"
    except (OSError, ValueError):
        return False


def _ensure_server(args, url):
    """Wait for the server, then let the desktop launcher open the browser."""
    from data.local import start
    from .storage import LIBRARY, ROOT
    start.validate_python()
    command = [sys.executable, "-B", "-X", "utf8", "-m", "studio", "--port", str(args.port)]
    if args.no_examples:
        command.append("--no-examples")
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if _active(url):
            return
        if child.poll() is not None:
            raise RuntimeError(f"服务提前退出，请检查端口 {args.port} 和日志文件。\n{LIBRARY / 'server.log'}")
        time.sleep(.25)
    raise RuntimeError(f"服务仍在准备。稍后可直接访问 {url}\n日志文件位于 {LIBRARY / 'server.log'}")


@contextlib.contextmanager
def _exclusive():
    """Keep a second port from starting another writer on the same collection."""
    from .locks import try_lock
    from .storage import LIBRARY
    handle = try_lock(LIBRARY / ".instance")
    if handle is None:
        raise RuntimeError("该比赛库已在使用，请打开已启动的页面。")
    with handle:
        yield


def main():
    cli = argparse.ArgumentParser(description="EchoStrike · 本地整场复盘")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--open", action="store_true", help="打开本机浏览器")
    mode.add_argument("--ensure", action="store_true", help="后台启动服务，等到可访问后返回，供网页启动器使用")
    cli.add_argument("--port", type=int, default=8866, help="本机端口，默认 8866")
    cli.add_argument("--no-examples", action="store_true", help="不自动添加已有示例")
    args = cli.parse_args()
    from .storage import LIBRARY
    if not 0 < args.port < 65536:
        cli.error("请指定有效的本机端口")
    url = f"http://127.0.0.1:{args.port}/"
    active = _active(url)
    if args.ensure or active:
        if not active:
            _ensure_server(args, url)
        print(url, flush=True)
        if args.open and not webbrowser.open(url):
            print("请在浏览器中手动打开上面的网址。", flush=True)
        return
    from data.local import start
    start.init()
    LIBRARY.mkdir(exist_ok=True, parents=True)
    file = logging.handlers.RotatingFileHandler(LIBRARY / "server.log",maxBytes=2**20,
                                                backupCount=2,encoding="utf-8")
    logging.basicConfig(level=logging.INFO,handlers=[file],
                        format="%(asctime)s %(levelname)s %(message)s")
    from .library import Library
    from .server import LocalServer
    with _exclusive():
        db = Library(builtin=not args.no_examples)
        with LocalServer(args.port, db) as http:
            db.start()
            try:
                print(url,flush=True)
                logging.info("EchoStrike listening at %s", url)
                if os.name == "nt":
                    import ctypes
                    logging.info("Administrator: %s", bool(ctypes.windll.shell32.IsUserAnAdmin()))
                if args.open and not webbrowser.open(url):
                    print("请在浏览器中手动打开上面的网址。", flush=True)
                http.serve_forever(poll_interval=.25)
            except KeyboardInterrupt:
                pass
            finally:
                db.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.exception("Could not start EchoStrike")
        if ("--open" in sys.argv or "--ensure" in sys.argv) and os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"无法启动比赛库。\n{exc}", "EchoStrike", 16)
        raise
