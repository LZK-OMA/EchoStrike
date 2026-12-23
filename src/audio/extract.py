"""Select stable roster members and isolate the extractor's private files."""
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def select_round(match, team, number):
    if not isinstance(match.get("match"), str) or not match["match"]:
        raise ValueError("比赛缺少匿名 ID")
    teams = match["teams"]
    if not isinstance(teams, dict) or not all(isinstance(m, list) for m in teams.values()):
        raise ValueError("teams 须按队伍列出成员数组")
    if team not in teams or not teams[team]:
        raise ValueError("队伍不存在或名单为空")
    players = [p for members in teams.values() for p in members]
    if not all(isinstance(p, str) and re.fullmatch(r"[a-zA-Z][\w-]{0,31}", p, re.ASCII)
               for p in players) or len(set(players)) != len(players):
        raise ValueError("需要唯一的匿名成员编号，例如 p01")
    rounds = [r for r in match["rounds"] if r["round"] == number]
    if number < 1 or len(rounds) != 1:
        raise ValueError("未找到唯一的正式回合")
    start, end = rounds[0]["start_ms"], rounds[0]["end_ms"]
    offset = match["sync"]["offset_ms"]
    if not all(type(v) is int for v in (start, end, offset)) or not 0 <= start < end:
        raise ValueError("回合时间和偏移须为整数毫秒，结束时间须晚于起点")
    return sorted(teams[team]), start, end, offset


def _unpack(source, folder):
    if source.suffix.lower() == ".dem":
        if not source.is_file():
            raise ValueError("找不到 DEMO")
        return source.resolve()
    if source.suffix.lower() != ".zip":
        raise ValueError("只支持 .dem 或单录像 ZIP")
    with zipfile.ZipFile(source) as archive:
        demos = [f for f in archive.infolist() if f.filename.lower().endswith(".dem")]
        if len(demos) != 1:
            raise ValueError("ZIP 必须恰好包含一份 DEMO")
        target = folder / "match.dem"
        with archive.open(demos[0]) as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        return target


@contextmanager
def demo_tracks(source, extractor, roster, members):
    """Yield only requested aliases. Never expose real IDs in the run report."""
    if len(set(map(str, roster.values()))) != len(roster):
        raise ValueError("本地名单中的 SteamID64 存在重复")
    by_id = {}
    for member in members:
        steam_id = str(roster[member])
        if not re.fullmatch(r"[0-9]{17}", steam_id):
            raise ValueError("本地名单需要互不重复的 SteamID64")
        by_id[steam_id] = member
    exe = extractor.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="echostrike-") as tmp:
        folder = Path(tmp)
        demo = _unpack(source, folder)
        out = folder / "tracks"
        out.mkdir()
        # The native codecs are distributed beside the executable.
        result = subprocess.run(
            [str(exe), "-exit-on-first-error", "-mode", "split-full",
             "-steam-ids", ",".join(by_id), "-output", str(out), str(demo)],
            cwd=exe.parent, capture_output=True, timeout=900,
        )
        if result.returncode:
            raise RuntimeError(f"分轨失败（退出码 {result.returncode}），检查录像、编解码库和临时目录权限")
        tracks = {}
        for wav in out.rglob("*.wav"):
            # v3.1.7 uses <demo>_<nickname>_<id>.wav, older builds use <id>.wav.
            member = by_id.get(wav.stem.rsplit("_", 1)[-1])
            if member:
                if member in tracks:
                    raise ValueError("同一名成员有多个音轨，请检查输入")
                tracks[member] = wav
        if not tracks and any(out.rglob("*.wav")):
            raise ValueError("音轨文件名与本地名单不匹配")
        yield {member: tracks.get(member) for member in members}
