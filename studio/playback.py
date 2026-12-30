"""Dynamic captions on the existing immutable Dust II replay model."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import re

from src.multiasr.review import ReviewReplay, ReviewRegions
from .storage import audio_path, clip_path, dump, read, result_path, save
from .terms import resolve_terms


def _sort_key(row):
    onset = row.get("onset_ms")
    return (onset if type(onset) is int else row.get("start_ms", -1), row.get("id", ""))


def view(folder):
    # Automatic clock measurements can arrive while the map is already open.
    return _view(folder, (folder / "match.json").stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _view(folder, revision):
    return GrowingReplay(folder)


def round_counts(folder, number, rows):
    """Count the same resolved locations and alert rows the player displays."""
    if not rows:
        return 0, 0
    cache = folder / "parts" / f"r{number:02d}.counts.json"
    # Only this local derived index is reused. Map states never enter ASR.
    stamp = [2, sha256(dump(rows).encode()).hexdigest(),
             (folder / "match.json").stat().st_mtime_ns,
             (folder / "states.jsonl").stat().st_mtime_ns]
    if cache.is_file():
        try:
            result = read(cache)
            if result["source"] == stamp:
                return result["locations"], result["alerts"]
        except (ValueError, OSError, TypeError, KeyError):
            pass
    locations, alerts = verified_counts(folder, number)
    save(cache, dict(source=stamp, locations=locations, alerts=alerts))
    return locations, alerts


def verified_counts(folder, number):
    """Also used by read-only replay folders without a saved summary."""
    verified = view(folder).verification(number)
    locations = sum(len(r["verification"]) for r in verified)
    alerts = sum(bool(r["verification"] or r.get("movement") or r.get("smoke_hint")
                      or r.get("place_hints")) for r in verified)
    return locations, alerts


@lru_cache(maxsize=1)
def area_labels():
    regions = ReviewRegions.load()
    return {"regions": regions.overlay(),
            "location_names": {key: item["name"] for key, item in regions.definitions.items()}}


def metadata(match, tracks):
    result = {k: match[k] for k in ("match", "map", "teams", "sample_ms", "sync")}
    result["rounds"] = [dict(r, track_status=tracks.get(r["round"],{})) for r in match["rounds"]]
    result.update(area_labels())
    return result


class GrowingReplay(ReviewReplay):
    def utterances(self, number):
        result = result_path(self.folder, number)
        clips = clip_path(self.folder, number)
        if result.is_file():
            rows = read(result)
        elif clips.is_file():
            rows = [dict(r, text="", raw_text="", selected="", raw_status="pending",
                         calls=[], pending=True) for r in read(clips)]
        else:
            return []
        for row in rows:
            if row["match"] != self.match["match"] or row["round"] != number:
                raise ValueError("回放语音编号不一致")
            if audio_path(self.folder, row).is_file():
                self.audio_files.add(row["audio"])
        return resolve_terms(sorted(rows, key=_sort_key), self.match["teams"])


def audio_file(folder, key):
    if not re.fullmatch(r"audio/r\d+-[A-Za-z0-9_-]+\.wav", key):
        raise FileNotFoundError()
    match = re.match(r"audio/r(\d+)-", key)
    number = int(match[1])
    path = clip_path(folder, number)
    if path.is_file():
        for row in read(path):
            if row["audio"] == key:
                return audio_path(folder, row)
    raise FileNotFoundError()
