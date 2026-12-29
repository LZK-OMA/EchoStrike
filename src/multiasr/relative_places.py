"""给口语中的相对位置加地图提示。只读说话人，保留原话和独立的语音评分。"""
import re
from math import hypot, isfinite

from .clauses import _DIGIT
from .lexicon import compact


# 现用 1024px 无字雷达图的车身中心和斜边。物体轮廓只供标记，不能当作玩家活动边界。
_YELLOW = ((698, 726), (713, 721), (726, 765), (710, 770))
_CARS = {
    "yellow_car": ("A 门外黄车", (712, 746)),
    "blue_car": ("A 大蓝车", (945, 274)),
    "b_car": ("B 点白车", (202, 310)),
    "spawn_car": ("匪家蓝车", (130, 937)),
}
_NEARBY = {"包点": ("site_a", "site_b"), "箱子": ("blue_box", "x_box", "big_box")}
_SUBJECT = re.compile(
    r"^(?:哎|啊|在|就在|有|还有|敌人在|他在|对面在|最后一个在)?"
    r"(?:(?P<before>[一二两三四五1-5])个(?:人在|在)?)?"
    r"(?P<name>包点|箱子)(?:(?P=name)){0,5}"
    r"(?:这个地方|这里|旁边|后面?|右手|左手|有人|有脚步|打头的|敲头|桥头)?"
    r"(?:还有|有|剩)?(?:(?P<after>[一二两三四五1-5])个(?:人)?)?[啊呢呀]?$"
)


def _generic(text):
    # 不将扔烟、提问、下包指令或带限定词的具体箱子当作泛称。
    if not text or re.search(r"[?？]", text):
        return
    part = compact(text)
    # 可单独说，也可用“还有”明确并列，例如“油桶狙，还有一个箱子”。
    if "还有" in part and part.count("还有") == 1:
        head, tail = part.split("还有")
        if (any(name in tail for name in _NEARBY)
                and not re.search(r"我|你|咱|没|别|给|帮|可能|应该|感觉|如果|下把|谁|要不|能不能", head)):
            part = "还有" + re.sub(r"(?:这|那)?(?:两个|俩)都?在[啊呢]?$", "", tail)
    match = _SUBJECT.fullmatch(part)
    if match:
        nums = {int(s.translate(_DIGIT)) for s in (match["before"], match["after"]) if s}
        return match["name"], nums.pop() if len(nums) == 1 else None


def _position(verifier, row):
    """开口时已阵亡时，可用本回合最后一次存活位置。没有连续记录则放弃。"""
    onset, pid = row.get("onset_ms"), row.get("speaker")
    if (type(onset) is not int or not verifier.match.get("sync", {}).get("verified")
            or not 0 < verifier.sample_ms <= 250 or not verifier._speaker_team(pid)):
        return
    rd = next((r for r in verifier.match.get("rounds", []) if r["round"] == row.get("round")), None)
    if rd is None or not rd["start_ms"] <= onset < rd["end_ms"]:
        return
    last, was_dead = onset, False
    for frame in reversed(verifier.frames_by_round.get(rd["round"], [])):
        t = frame["time"]
        if t > onset:
            continue
        if t < rd["start_ms"] or not 0 <= last - t <= verifier.sample_ms:
            break
        caller = frame["players"].get(pid)
        if not caller or type(caller.get("alive")) is not bool:
            break
        if caller["alive"]:
            xyz = caller.get("xyz")
            if (isinstance(xyz, (tuple, list)) and len(xyz) == 3 and
                    all(type(x) in (float, int) and isfinite(x) for x in xyz)):
                return xyz, onset - t, "last_alive" if was_dead else "onset"
            break
        last, was_dead = t, True


def _car_xy(key):
    x, y = _CARS[key][1]
    return 4.4*x - 2476, 3239 - 4.4*y


def _distance(x, y, polygon):
    """到平面区域的最短距离，区域内为零。"""
    distance = float("inf")
    inside = False
    for (a, b), (c, d) in zip(polygon, polygon[1:] + polygon[:1]):
        if (b > y) != (d > y) and x < a + (c-a)*(y-b)/(d-b):
            inside = not inside
        dx, dy = c-a, d-b
        ratio = max(0, min(1, ((x-a)*dx+(y-b)*dy) / max(1, dx*dx+dy*dy)))
        distance = min(distance, hypot(x-a-ratio*dx, y-b-ratio*dy))
    return 0. if inside else distance


def _resolve(verifier, source, count, caller, project):
    result = dict(source=source, count=count, inferred=source != "黄车")
    if source == "黄车":
        key = "yellow_car"
        result["basis"] = "named"
    elif caller:
        (x, y, _), lag, basis = caller
        if source == "车位":
            nearest = sorted((hypot(_car_xy(k)[0]-x, _car_xy(k)[1]-y), k) for k in _CARS)
        else:
            nearest = sorted((_distance(x, y, verifier.regions.extra[k]["xy"]), k) for k in _NEARBY[source])
        if nearest[1][0] - nearest[0][0] < 1:
            return dict(result, basis="tie")
        key = nearest[0][1]
        result.update(basis=basis, lag_ms=lag)
    else:
        return dict(result, basis="unknown")
    if key in _CARS:
        name = _CARS[key][0]
        pos = project(*_car_xy(key))
        if key == "yellow_car":
            result["outline"] = [[x * 900 / 1024, y * 900 / 1024] for x, y in _YELLOW]
    else:
        name = verifier.regions.definitions[key]["name"]
        pos = verifier.regions.extra[key]["label"]
    return dict(result, location=key, name=name, pos=list(pos))


def bind_places(verifier, row, project):
    """地名补充只用于显示，与报点及其验证结果分开。不从上次复盘继承位置。"""
    names = {"car": "车位", "yellow_car": "黄车"}
    requested = [(names[c["location"]], c.get("count")) for c in row.get("calls", []) if c["location"] in names]
    relative = _generic(row.get("text") or "")
    if relative and (not row.get("calls") or "还有" in row["text"]):
        requested.append(relative)
    if not requested:
        if "place_hints" not in row:
            return row
        return {k: v for k, v in row.items() if k != "place_hints"}
    caller = _position(verifier, row) if any(k != "黄车" for k, _ in requested) else None
    return dict(row, place_hints=[_resolve(verifier, k, n, caller, project) for k, n in requested])
