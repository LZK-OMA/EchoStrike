"""Associate separated counts with a unique neighbouring place, without moving audio."""
import re
from collections import Counter, defaultdict

from .short_voice import _compact, _locations

_NUM = dict(zip("一二两三四五12345俩仨", (1, 2, 2, 3, 4, 5, 1, 2, 3, 4, 5, 2, 3)))
_PEOPLE = re.compile(r"([一二两三四五1-5](?:个|名|人|个人)|[俩仨])\1{0,3}")
_MAX_GAP = 2000
_AUTO_GAP = 600


def _piece(row):
    if (row.get("onset_ms") is None or not 0 < row["end_ms"] - row["start_ms"] <= 1500
            or row.get("count_link") or row.get("hint_location")):
        return None
    text = _compact(row.get("text") or "")
    calls = row.get("calls", [])
    if not calls:
        match = _PEOPLE.fullmatch(text)
        if match:
            return "number", _NUM[text[0]]
        if text == "包点" or row.get("refinement") == "short-side-review":
            return "place", None
    if len(calls) == 1 and calls[0].get("count") is None:
        key = _locations().get(text)
        if key and key == calls[0]["location"] and key not in ("l_corner", "barrels"):
            return "place", key
    return None


def link_counts(rows):
    """Return rows in input order. Only the place carries a report, at its own onset."""
    streams = defaultdict(list)
    for i, r in enumerate(rows):
        key = tuple(r.get(k) for k in ("match", "round", "speaker", "source"))
        if all(key):
            streams[key].append(i)

    result = list(rows)
    for indices in streams.values():
        indices.sort(key=lambda i: rows[i]["start_ms"])
        parts = {i: _piece(rows[i]) for i in indices}
        possible = []
        degree = Counter()
        for a, b in zip(indices, indices[1:]):
            gap = rows[b]["start_ms"] - rows[a]["end_ms"]
            if not 0 <= gap <= _MAX_GAP or not parts[a] or not parts[b]:
                continue
            # A competing place or a revised count on the other side of a
            # potential pair also prevents an automatic association.
            degree.update([a, b])
            if parts[a][0] == parts[b][0]:
                continue
            loc, num = (a, b) if parts[a][0] == "place" else (b, a)
            possible.append((loc, num, gap))

        for loc, num, gap in possible:
            if degree[loc] != 1 or degree[num] != 1:
                continue
            key, count = parts[loc][1], parts[num][1]
            place, number = rows[loc], rows[num]
            # An uncertain ASR repair or a longer pause allows joint listening only.
            confident = all(not r.get("refinement") and
                            _compact(r.get("raw_text") or "") == _compact(r["text"])
                            for r in (place, number))
            status = "unlocated" if not key else "review"
            if key and confident and gap <= _AUTO_GAP:
                status = "linked"
                result[loc] = dict(place, before_calls=place["calls"],
                                   calls=[dict(place["calls"][0], count=count)])
            common = dict(status=status, gap_ms=gap, location=key, count=count)
            for i, other, role in ((loc, num, "place"), (num, loc, "number")):
                link = dict(common, role=role, peer_id=rows[other]["id"])
                result[i] = dict(result[i], count_link=link)
    return result
