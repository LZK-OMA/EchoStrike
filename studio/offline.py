"""Serve prepared Studio replays locally, without uploads or recognition workers."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import webbrowser

from . import playback
from .library import Match
from .server import LocalServer
from .storage import NAMES, ROOT, clip_path, lines, read, result_path, save, valid_id


def build_sample(root):
    """Adapt the public fictional round to Studio's per-round layout."""
    from examples.replay.build_sample import build

    folder = root / "m01"
    build(folder, with_audio=True, match_id=folder.name)
    match = read(folder / "match.json")
    # Generated tones and trajectories share a clock. Never change a saved match's sync.
    match["sync"]["verified"] = True
    save(folder / "match.json", match)
    rows = lines(folder / "utterances.jsonl")
    for row in rows:
        row["id"] = "r01-" + row["id"]
        audio = f'audio/{row["id"]}.wav'
        (folder / row["audio"]).rename(folder / audio)
        row["audio"] = audio
    save(clip_path(folder, 1), rows)
    save(result_path(folder, 1), rows)
    save(folder / "prepared.json", {"tracks": {}})


class SavedMatch(Match):
    def __init__(self, folder, title, sample):
        if not (folder / "states.jsonl").stat().st_size:
            raise ValueError("Empty replay")
        summary = folder / "counts.json"
        self.counts = read(summary) if summary.is_file() else {}
        super().__init__(folder, dict(id=folder.name, title=title, created=0,
                                     origin="sample" if sample else "offline"))
        if not self.complete or not self.rounds or self.map["match"] != self.key:
            raise ValueError("Incomplete replay")
        playback.metadata(self.map, self.tracks)

    def update_round(self, n, counts=None):
        # Use the packaged summary when present. Never write caches into the archive.
        counts = self.counts.get(str(n))
        if counts is None:
            counts = playback.verified_counts(self.folder, n)
        if len(counts) != 2 or any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("Invalid round summary")
        super().update_round(n, tuple(counts))


class OfflineLibrary:
    offline = True

    def __init__(self, root, *, sample=False):
        self.matches = {}
        self.summary = {}
        self.skipped = 0
        if not root.is_dir():
            return
        for folder in sorted(root.iterdir()):
            key = folder.name
            if not valid_id(key) or not folder.is_dir():
                continue
            title = "模拟比赛 · 沙二" if sample else NAMES.get(key, f"本地回放 · {key[2:8]}")
            try:
                match = SavedMatch(folder, title, sample)
                self.summary[key] = match.snapshot()
                self.matches[key] = match
            except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
                self.skipped += 1
                print(f"Skipped incomplete replay: {key}", file=sys.stderr)

    def items(self):
        return list(self.summary.values())

    def item(self, key):
        return self.summary[key]

    def playback(self, key):
        match = self.matches[key]
        return match.folder, match.map, match.tracks

    def stop_when_idle(self):
        return True


class OfflineServer(LocalServer):
    # Two instances must not share a loopback port on Windows.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(library, launch):
    for port in range(8876, 8896):
        try:
            server = OfflineServer(port, library)
        except OSError:
            continue
        with server:
            url = f"http://127.0.0.1:{port}/"
            print(f"EchoStrike offline  |  {url}  |  Ctrl+C to stop", flush=True)
            if launch:
                try:
                    webbrowser.open(url)
                except (OSError, webbrowser.Error):
                    print("Open the address above in your browser.")
            try:
                server.serve_forever(poll_interval=0.2)
            except KeyboardInterrupt:
                pass
        return
    sys.exit("No available port in 8876-8895.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sample", action="store_true", help="Use only a temporary fictional match")
    cli.add_argument("--no-browser", action="store_true", help="Print the URL without opening it")
    cli.add_argument("--check", action="store_true", help="Check the library index and exit")
    args = cli.parse_args()
    with ExitStack() as stack:
        root = ROOT / "replays"
        if args.sample:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="echostrike-sample-")))
            build_sample(root)
        library = OfflineLibrary(root, sample=args.sample)
        if not library.items():
            sys.exit("No complete replays in replays/. Try: python -m studio.offline --sample")
        if args.check:
            for item in library.items():
                print(item["id"], item["rounds"], item["recognized"], item["calls"])
            if library.skipped:
                sys.exit("Some replay folders are incomplete.")
            return
        serve(library, not args.no_browser)


if __name__ == "__main__":
    main()
