"""解释需要画面上下文的报点。任何阵营或地点依据都不能补出人数。"""

# 听写时保留原话。地点解释在复盘时进行，独立于冻结评测地图。
UNMAPPED = {"car": "车位", "yellow_car": "黄车", "ac_unit": "空调"}


def _round_side(verifier, row):
    """没有可靠毫秒时钟时，只接受覆盖整回合且全程相同的说话人阵营。"""
    speaker = row.get("speaker")
    onset = row.get("onset_ms")
    if (type(onset) is not int or not verifier._speaker_team(speaker)
            or not 0 < verifier.sample_ms <= 250):
        return None
    rd = next((r for r in verifier.match.get("rounds", []) if r["round"] == row["round"]), None)
    if not rd or not rd.get("start_ms", onset+1) <= onset < rd.get("end_ms", onset):
        return None
    frames, valid = verifier._complete_window(verifier.frames_by_round.get(row["round"], []),
                                               rd["start_ms"], rd["end_ms"], verifier.sample_ms)
    if not valid or len(frames) < 2:
        return None
    sides = {frame["players"].get(speaker, {}).get("side") for frame in frames}
    if len(sides) == 1 and sides <= {"CT", "T"}:
        return sides.pop()


def bind_reports(verifier, row):
    """Defer side dependence until recognition is finished. Ignore opponents."""
    if "resolved_reports" in row:
        # 离线结果可能已解释过阵营。移除上次派生的项，保留语音明确说出的地点和人数。
        added = row["resolved_reports"]
        row = dict(row, calls=[c for c in row["calls"] if c["location"] not in added])
        for key in ("caller_side", "side_basis", "resolved_reports"):
            row.pop(key, None)
    verified = verifier.match.get("sync", {}).get("verified")
    side = verifier._speaker_side(row) if verified else _round_side(verifier, row)
    if side not in ("T", "CT"):
        return row
    calls = list(row["calls"])
    present = {c["location"] for c in calls}
    resolved = {}
    for item in row["side_reports"]:
        kind = item["kind"]
        if kind == "home":
            location = "ct_spawn" if side == "CT" else "t_spawn"
        elif kind in ("site", "flash") and side == "CT":
            location = item["location"]
        else:
            continue
        if location not in present:
            calls.append(dict(location=location, count=item["count"]))
            present.add(location)
            resolved[location] = kind
    return dict(row, calls=calls, caller_side=side, side_basis="onset" if verified else "round",
                resolved_reports=resolved)
