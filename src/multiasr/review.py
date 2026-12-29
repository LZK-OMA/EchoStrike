"""Opt-in Dust II geometry for live review. Keeps the evaluation map immutable."""
import argparse
import json
import re
import unicodedata
from functools import lru_cache
from math import ceil, hypot, isfinite
from http.server import ThreadingHTTPServer
from pathlib import Path

from src.map import ROOT, Regions
from src.replay import Replay
from src.replay.__main__ import ASSETS, handler
from src.replay.verification import CallVerifier
from .radio_cues import door_call
from .side_calls import UNMAPPED, bind_reports
from .relative_places import bind_places
from .smoke import sighting, nearest
from .team_phrases import _ALIAS as _L_ALIASES

OVERVIEW = ROOT / "frontend" / "dust2-overview.png"


def project(x, y):
    """World to the fixed 900-unit SVG layer over the full north-up overview."""
    scale = 900 / (1024 * 4.4)
    return (x + 2476) * scale, (3239 - y) * scale


def _taper(value, center, flat, fade):
    """One in the inner band, smooth falloff to zero beyond the landmark."""
    t = min(1., max(0., (abs(value - center) - flat) / fade))
    return 1 - t * t * (3 - 2 * t)


# Landmark, flat radius, fade length and offset in logical SVG units.
_EDGES = (
    (850, 285, 10, 5, 20, 26, 0, -6),    # Blue car, south edge
    (545, 231, 5, 5, 20, 22, 0, -8.5),   # CT spawn, south notch
    (374, 285, 2, 15, 14, 19, 2, 0),     # Mid doors, west wall
)


def display_point(u, v):
    """Bounded local alignment shared by all players and regions, without snapping."""
    for x, y, rx, ry, fx, fy, dx, dy in _EDGES:
        if abs(u-x) < rx+fx and abs(v-y) < ry+fy:
            weight = _taper(u, x, rx, fx) * _taper(v, y, ry, fy)
            return u + dx*weight, v + dy*weight
    return u, v


def _outline(vertices):
    # Sample long edges through the two curved portions of the projection.
    points = [project(*p) for p in vertices]
    result = []
    for (u, v), (x, y) in zip(points, points[1:] + points[:1]):
        near = any(min(u, x) < a+rx+fx and max(u, x) > a-rx-fx and
                   min(v, y) < b+ry+fy and max(v, y) > b-ry-fy
                   for a, b, rx, ry, fx, fy, _, _ in _EDGES)
        n = max(1, ceil(hypot(x-u, y-v) / 3)) if near else 1
        result.extend(display_point(u+(x-u)*i/n, v+(y-v)*i/n) for i in range(n))
    return result


class ReviewRegions(Regions):
    @classmethod
    def load(cls):
        base = Regions.load()
        data = json.loads((ROOT / "data/dictionaries/de_dust2/review-regions.json").read_text("utf8"))
        extra = data["regions"]
        if data["version"] != 4 or set(extra) != base.ids:
            raise ValueError("Review regions and dictionary disagree")
        for key, spec in data["review_only"].items():
            if key in base.ids:
                raise ValueError("Review-only region shadows a dictionary entry")
            base.definitions[key] = dict(id=key, name=spec["display"], aliases=[spec["display"]])
            extra[key] = spec
        for key, spec in extra.items():
            if "candidate" in spec or "inactive" in spec:
                continue
            low, high = spec["z"]
            if low >= high or len(spec["xy"]) < 3:
                raise ValueError(f"Invalid volume for {key}")
            base.definitions[key].update(polygon=spec["xy"], z_min=low, z_max=high)
            if "display" in spec:
                base.definitions[key]["name"] = spec["display"]
        for key, name in UNMAPPED.items():
            if key in base.definitions:
                raise ValueError("Unmapped landmark shadows a review region")
            base.definitions[key] = dict(id=key, name=name, aliases=[name], polygon=[])
        regions = cls(dict(map=data["map"], locations=list(base.definitions.values())))
        regions.extra = extra
        regions.parent = {key: spec["parent"] for key, spec in extra.items()
                          if "parent" in spec and "candidate" not in spec}
        return regions

    def locate(self, x, y, z):
        if None in (x, y, z):
            return None
        hits = set()
        for left, right, bottom, top, item in self.entries:
            if left <= x <= right and bottom <= y <= top:
                hit = self._hit(item, x, y, z)
                if hit is None:
                    return None
                if hit:
                    hits.add(item["id"])
        # Use the narrower name for a marker. Never choose by dictionary order.
        specific = hits.difference(self.parent.get(k) for k in hits)
        return next(iter(specific)) if len(specific) == 1 else None

    def overlay(self):
        result = []
        background = OVERVIEW.name if OVERVIEW.is_file() else "regions-only"
        for key, spec in self.extra.items():
            if "inactive" in spec:
                continue
            for variant in [spec, *spec.get("alternatives", [])]:
                name = self.definitions[key]["name"]
                item = dict(id=key, name=name, space="dust2-900", overview=background,
                            label=variant["label"],
                            points=_outline(variant["xy"]))
                if "candidate" in spec:
                    item.update(candidate=spec["candidate"], qualified_name=variant["prefix"][0]+name)
                result.append(item)
        return result

    def qualified(self, key, text):
        """Explicit qualifiers win. The team uses bare L for the Top Mid corner."""
        spec = self.extra.get(key, {})
        if "prefix" not in spec:
            return None
        compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
        if key == "l_corner":
            compact = _L_ALIASES.sub("L位", compact)
        elif key == "barrels":
            # 只有“油箱”这个别称默认指 B 包点。保留单说“油桶”时的歧义，
            # 也不覆盖明确说出的中路位置或同一句中的多个位置。
            if re.fullmatch(r"[呃嗯啊哦,、]*邮箱[。.!]*", compact):
                compact = "B包点油桶"
            else:
                compact = re.sub(r"^[呃嗯啊哦,、]*油箱", "B包点油桶", compact).replace("油箱", "油桶")
        aliases = {a.replace(" ", "").upper() for a in self.definitions[key]["aliases"]}
        pattern = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
        hits = list(re.finditer(pattern, compact))
        if not hits or (len(hits) > 1 and key != "l_corner"):
            return None
        variants = [spec, *spec.get("alternatives", [])]
        choices = [next((v for v in variants if compact[:hit.start()].endswith(tuple(v["prefix"]))), None)
                   for hit in hits]
        variant = choices[0]
        if any(v is not variant for v in choices):
            return None
        if variant is None and key == "l_corner" and not re.search(r"[AB]|平台|小道", compact):
            variant = next(v for v in variants if "中远" in v["prefix"])
        if variant is not None:
            low, high = variant["z"]
            return dict(id=key, polygon=variant["xy"], z_min=low, z_max=high,
                        name=variant["prefix"][0] + self.definitions[key]["name"])
        return None


class RegionCounter(CallVerifier):
    def __init__(self, match, regions, frames_by_round, scope=None):
        super().__init__(match, regions, frames_by_round)
        self.scope = scope

    @staticmethod
    def _complete_window(frames, start, end, sample_ms):
        window, complete = CallVerifier._complete_window(frames, start, end, sample_ms)
        if complete or sample_ms != 125 or len(window) < 2:
            return window, complete
        if window[0]["time"] - start > sample_ms or end - window[-1]["time"] > sample_ms:
            return window, False

        # 64 tick/s 时，8 tick 恰好是 125 ms。两个半毫秒分别向下和向上
        # 取整会得到 126 ms。只接受原始 tick 能证明的这一个舍入差。
        for left, right in zip(window, window[1:]):
            gap = right["time"] - left["time"]
            if gap <= sample_ms:
                continue
            a, b = left.get("tick"), right.get("tick")
            if (gap != 126 or type(a) is not int or type(b) is not int or b - a != 8
                    or a * 125 - left["time"] * 8 != 4
                    or b * 125 - right["time"] * 8 != -4):
                return window, False
        return window, True

    def _count(self, frame, enemy_ids, location):
        areas = self.scope if self.scope is not None else (location,)
        if not areas:
            return None
        count = 0
        for pid in enemy_ids:
            player = frame["players"].get(pid)
            if player is None:
                return None
            if not player["alive"]:
                continue
            # Marker names are specific. A broad call is checked against its own
            # footprint, even when a narrower label is displayed on the map.
            xyz = player.get("xyz")
            if not xyz or len(xyz) != 3 or not all(type(x) in (float, int) and isfinite(x) for x in xyz):
                return None
            hits = [self.regions._hit(self.regions.definitions[key], *xyz) for key in areas]
            if None in hits or (any(hits) and isinstance(self.regions, ReviewRegions) and player["location"] is None):
                return None
            count += int(any(hits))
        return count


class ReviewVerifier(RegionCounter):
    def _door(self, row):
        """Bare 门口 means Long Doors unless a live caller is near B Doors."""
        default = ("long_doors", "default")
        onset = row.get("onset_ms")
        if (type(onset) is not int or not self.match.get("sync", {}).get("verified")
                or self.sample_ms > 250 or not self._speaker_team(row.get("speaker"))):
            return default
        frame, _ = self._frame_at(self.frames_by_round.get(row["round"], []), onset)
        caller = frame and frame["players"].get(row.get("speaker"))
        xyz = caller and caller.get("xyz")
        if (not xyz or not caller.get("alive") or len(xyz) != 3 or
                not all(type(v) in (int, float) and isfinite(v) for v in xyz)):
            return default
        x, y, z = xyz
        spec = self.regions.extra["b_doors"]
        if not spec["z"][0] <= z < spec["z"][1]:
            return default
        if self.regions._hit(self.regions.definitions["b_doors"], x, y, z):
            return "b_doors", "nearby"
        # Distance to the calibrated footprint, in game units, before projection.
        points = spec["xy"]
        for (a, b), (c, d) in zip(points, points[1:] + points[:1]):
            dx, dy = c-a, d-b
            t = max(0, min(1, ((x-a)*dx+(y-b)*dy) / max(1, dx*dx+dy*dy)))
            if hypot(x-a-t*dx, y-b-t*dy) <= 240:
                return "b_doors", "nearby"
        return default

    def _speaker_side(self, row):
        # Choose once at speech onset, before reading enemy positions. A team
        # identifier alone does not determine side after halftime.
        onset = row.get("onset_ms")
        if type(onset) is int and self.match.get("sync", {}).get("verified"):
            frame, _ = self._frame_at(self.frames_by_round.get(row["round"], []), onset)
            if frame:
                return frame["players"].get(row.get("speaker"), {}).get("side")
        return None

    def _mid_call(self, row, call):
        side = self._speaker_side(row)
        areas = {"T": ("mid_doors",), "CT": ("mid", "top_mid", "dark_path")}.get(side, ())
        verifier = RegionCounter(self.match, self.regions, self.frames_by_round, scope=areas)
        result = verifier.verify_call(row, call)
        result["scope"] = list(areas)
        if areas:
            result["speaker_side"] = side
        elif result["reason"] == "missing_player_data":
            result["reason"] = "missing_speaker_side"
        return result

    def bind_home(self, row):
        # Bind relative information only after speech recognition is final.
        bound = bind_places(self, self._bind_context(row), project)
        return row if bound == row else bound

    def _bind_context(self, row):
        if row.get("side_reports"):
            return bind_reports(self, row)
        # 旧复盘结果可能已经绑定过一次。重新校时或换边后只重算依赖现场的项。
        derived = {"relative-door": "door_basis", "flash-side": "flash_side",
                   "home-report": "home_side"}.get(row.get("refinement"))
        if derived and derived in row:
            row = dict(row, calls=[])
            row.pop(derived)
        if "smoke_hint" in row:
            row = dict(row)
            row.pop("smoke_hint")
        if row.get("refinement") == "relative-door" and not row["calls"]:
            call = door_call(row["text"])
            if call and call["location"] is None:
                place, basis = self._door(row)
                return dict(row, door_basis=basis, calls=[dict(call, location=place)])
            return row
        smoke = sighting(row.get("text") or "")
        if smoke and not row["calls"]:
            if type(row.get("onset_ms")) is int and self.match.get("sync", {}).get("verified"):
                frame, _ = self._frame_at(self.frames_by_round.get(row["round"], []), row["onset_ms"])
                marker = nearest(frame, row.get("speaker")) if frame else None
                if marker:
                    smoke["pos"] = marker["pos"]
            return dict(row, smoke_hint=smoke)
        if row.get("refinement") == "flash-side" and not row["calls"]:
            side = self._speaker_side(row)
            place = {"A大爆闪": "long_a", "A小爆闪": "short_a"}.get(row["text"].rstrip("。"))
            if side in ("T","CT") and place:
                calls = [dict(location=place, count=None)] if side == "CT" else []
                return dict(row, flash_side=side, calls=calls)
            return row
        if row.get("refinement") != "home-report" or row["calls"]:
            return row
        side = self._speaker_side(row)
        key = {"T": "t_spawn", "CT": "ct_spawn"}.get(side)
        if not key:
            return row
        from .short_reports import home_count
        return dict(row, home_side=side, calls=[dict(location=key, count=home_count(row["text"]))])

    def _speaker_hint(self, row):
        """Suggest a barrel from the speaker alone, never a count or a verdict."""
        pid, onset = row.get("speaker"), row["onset_ms"]
        if not self._speaker_team(pid) or self.sample_ms > 250:
            return None
        text = re.sub(r"[\s，。！,.!、]", "", row.get("text") or "")
        if not re.fullmatch(r"(?:油桶位?){1,3}(?:有人|来了|有狙|[一二两三四五1-5]个)?", text):
            return None
        window, complete = self._complete_window(
            self.frames_by_round.get(row["round"], []), onset-750, onset, self.sample_ms)
        if not complete or len(window) < 3:
            return None
        spec = self.regions.extra["barrels"]
        hints = set()
        for frame in window:
            player = frame["players"].get(pid)
            xyz = player and player.get("xyz")
            if not xyz or not player["alive"] or len(xyz) != 3 or not all(
                    type(c) in (int, float) and isfinite(c) for c in xyz):
                return None
            x, y, z = xyz
            nearby = []
            for v in [spec, *spec["alternatives"]]:
                xs, ys = zip(*v["xy"])
                dx = max(min(xs)-x, 0, x-max(xs))
                dy = max(min(ys)-y, 0, y-max(ys))
                if v["z"][0] <= z < v["z"][1] and hypot(dx, dy) <= 220:
                    nearby.append(v["prefix"][0] + self.regions.definitions["barrels"]["name"])
            if len(nearby) != 1:
                return None
            hints.add(nearby[0])
        return next(iter(hints)) if len(hints) == 1 else None

    def verify_call(self, row, call):
        key = call.get("location")
        if row.get("refinement") == "domain-segments":
            # 同一句其他部分的方位或阵营词不能改变局部听到的地点。
            # 只用局部文本决定范围，核对时钟仍为原始开口时刻。
            for piece in row.get("segment_evidence", ()):
                if key in piece["locations"]:
                    row = dict(row, text=piece["text"])
                    break
            else:
                row = dict(row, refinement=row.get("previous_refinement"))
        if key == "ac_unit":
            # 听写沿用原词，地图按队内约定核对 A 小，避免每次复算都增加一条报点。
            check = super().verify_call(row, dict(call, location="short_a"))
            return dict(check, location=key, mapped_location="short_a", qualified_name="空调（A 小）")
        if key == "mid" and ("中路" in re.sub(r"\s+", "", row.get("text") or "")
                             or row.get("refinement") in ("mid-count", "mid-short", "mid-weapons")):
            return self._mid_call(row, call)
        qualified = self.regions.qualified(key, row.get("text") or "")
        if qualified:
            # Bind only this call. Concurrent requests and later unqualified
            # mentions must still see an unresolved landmark.
            single = Regions(dict(map="de_dust2", locations=[qualified]))
            verifier = RegionCounter(self.match, single, self.frames_by_round)
            result = verifier.verify_call(row, call)
            result["qualified_name"] = qualified["name"]
        else:
            result = super().verify_call(row, call)
        if row.get("door_basis"):
            # The location was inferred, even when the count was explicit.
            result["door_basis"] = row["door_basis"]
            for field in ("position_match", "minimum_match", "count_match"):
                result[field] = None
        bound = row.get("resolved_reports", {}).get(key)
        if (row.get("refinement") == "flash-side" and row.get("flash_side") == "CT") or bound == "flash":
            # The throw can originate outside the named lane. Show its counts for context only.
            result["flash_warning"] = True
            for field in ("position_match", "minimum_match", "count_match"):
                result[field] = None
        if key in self.regions.extra and "inactive" in self.regions.extra[key]:
            result["reason"] = "team_unused"
            return result
        if result["reason"] == "location_uncalibrated":
            result["detail"] = self.regions.extra.get(key, {}).get("candidate")
            if key in UNMAPPED:
                result.update(qualified_name=UNMAPPED[key], detail="无独立核对边界")
            if key == "barrels":
                hint = self._speaker_hint(row)
                if hint:
                    result["speaker_hint"] = hint
        # A shorthand site warning can refer to an approach. Do not turn a
        # polygon mismatch into an assertion about what a player meant.
        if key in ("site_a", "site_b") or bound == "site":
            compact = re.sub(r"[\s，。,.!?！？、]+", "", row.get("text") or "").upper()
            if (bound == "site" or row.get("refinement") in (
                    "remaining-sniper", "split-sites", "site-number", "enemy-down",
                    "repeat-split", "site-retreat", "sand-conflict")
                    or (compact and set(compact) == {key[-1].upper()})):
                result["broad_warning"] = True
                for field in ("position_match", "minimum_match", "count_match"):
                    result[field] = None
        return result


class ReviewReplay(Replay):
    def __init__(self, folder):
        super().__init__(folder)
        self.regions = ReviewRegions.load()

    @lru_cache(maxsize=2)
    def frames(self, number):
        # Keep the original replay cache and XYZ untouched. Only the live
        # viewer's API uses 900 logical units for markers, trails and outlines.
        def marker(player):
            raw = project(*player["xyz"][:2])
            pos = display_point(*raw)
            return dict(player, pos=pos, **({"linear_pos": raw} if pos != raw else {}))

        events = self.rounds[number].get("smokes", [])
        return [dict(frame, players={pid: marker(p) for pid, p in frame["players"].items()},
                     smokes=[marker(s) for s in events if s["start"] <= frame["tick"] < s["end"]])
                for frame in super().frames(number)]

    def verification(self, number):
        verifier = ReviewVerifier(self.match, self.regions, {number: self.frames(number)})
        rows = verifier.verify_round([verifier.bind_home(r) for r in self.utterances(number)])
        for row in rows:
            row["audio_available"] = (row.get("audio") or "").replace("\\", "/") in self.audio_files
        return rows


def serve(folder, port):
    if OVERVIEW.is_file():
        ASSETS["/" + OVERVIEW.name] = (OVERVIEW.name, "image/png")
    with ThreadingHTTPServer(("127.0.0.1", port), handler(ReviewReplay(folder))) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--port", type=int, default=8765)
    args = cli.parse_args()
    try:
        serve(args.folder, args.port)
    except KeyboardInterrupt:
        pass
