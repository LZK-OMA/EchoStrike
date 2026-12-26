"""Dust II world-space regions and the original 1100 脳 1100 tactical diagram."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def radar(x, y):
    return (x + 2400) / 4, (3200 - y) / 4


def contains(polygon, x, y):
    """Return None on an edge, True inside, False outside."""
    inside = False
    a, b = polygon[-1]
    for c, d in polygon:
        cross = (x - a) * (d - b) - (y - b) * (c - a)
        if abs(cross) < 1e-7 and min(a, c) <= x <= max(a, c) and min(b, d) <= y <= max(b, d):
            return None
        if (b > y) != (d > y) and x < a + (y - b) * (c - a) / (d - b):
            inside = not inside
        a, b = c, d
    return inside


class Regions:
    def __init__(self, data):
        if data["map"] != "de_dust2":
            raise ValueError("location dictionary map mismatch")
        self.definitions = {region["id"]: region for region in data["locations"]}
        self.ids = set(self.definitions)
        self.entries = []
        for region in self.definitions.values():
            if len(region["polygon"]) < 3:
                continue
            xs, ys = zip(*region["polygon"])
            self.entries.append((min(xs), max(xs), min(ys), max(ys), region))

    def is_calibrated(self, location):
        region = self.definitions.get(location)
        return bool(region and len(region.get("polygon", [])) >= 3)

    @classmethod
    def load(cls):
        path = ROOT / "data/dictionaries/de_dust2/locations.json"
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def locate(self, x, y, z):
        found = None
        if None in (x, y, z):
            return None
        for left, right, bottom, top, item in self.entries:
            if not (left <= x <= right and bottom <= y <= top):
                continue
            if item["z_min"] is not None and z < item["z_min"]:
                continue
            if item["z_max"] is not None and z >= item["z_max"]:
                continue
            hit = contains(item["polygon"], x, y)
            if hit is None or (hit and found is not None):
                return None
            if hit:
                found = item["id"]
        return found

    def overlay(self):
        return [
            dict(id=item["id"], name=item["name"], points=[radar(*p) for p in item["polygon"]])
            for *_, item in self.entries
        ]
