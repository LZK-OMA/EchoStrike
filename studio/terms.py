"""Read short team vocabulary in the web replay. Never rewrite saved ASR rows."""
import re
from unicodedata import normalize

# A clipped 大 needs its own recent, explicit A 大 report. The homophone by
# itself, a request to buy a weapon, or addressing a teammate isn't evidence.
_TERM = r"[吹锤槌]子"
_CONTACT = re.compile(
    rf"[啊哎呃唉]*(?P<place>A?大)(?:对面|对方|有人)?(?:拿(?:了|着|的|的是)?(?:一把)?)?"
    rf"(?P<word>{_TERM})[啊呀哎]?(?P<fast>(?:他们?|对面|对方)?(?:来[的得]?)?(?:很|好|太|真)快[了啊呀]?)?"
)
_ADDRESS = re.compile(
    rf"(?P<cover>我(?:来|去)?(?:断后?|殿后|架着|看后路)[吧啊]?){{1,3}}"
    rf"{_TERM}你?(?:先|赶快|赶紧|快)?走[吧啊了]?"
)
_ENDED = re.compile(r"死了|掉了|没了|没人|不在|走了|杀了|退了|清了|别去")
_PAUSE = re.compile(r"[\s,，。.!！、~～]")


def _compact(text):
    return _PAUSE.sub("", normalize("NFKC", text or "")).upper()


def _anchor(previous, row):
    if not previous or not previous.get("id") or not previous.get("speaker"):
        return False
    if previous.get("dialogue") or previous.get("count_link") or previous.get("side_reports"):
        return False
    calls = previous.get("calls", [])
    if len(calls) != 1 or calls[0].get("location") != "long_a":
        return False
    if "A大" not in _compact(previous.get("text")):
        return False
    if not all(type(r.get(k)) is int for r in (previous, row)
               for k in ("start_ms", "end_ms", "onset_ms")):
        return False
    if not all(r["start_ms"] <= r["onset_ms"] < r["end_ms"] for r in (previous, row)):
        return False
    return 0 <= row["start_ms"] - previous["end_ms"] <= 5500


def resolve_terms(rows, teams):
    """Rows are in speaking order. Resolve each speaker separately, never copying counts."""
    members = {speaker for players in teams.values() for speaker in players}
    recent = {}
    result = []
    for row in rows:
        result.append(row)
        if row.get("pending"):
            continue
        key = tuple(row.get(k) for k in ("match", "round", "source", "speaker"))
        if not all(key) or row["speaker"] not in members:
            continue
        speed = row.get("refinement") == "context-speed"
        source = (row.get("before_text") or row.get("raw_text")) if speed else row.get("text")
        word = _compact(source)
        calls = row.get("calls") or []
        if row.get("enemy_down") or _ENDED.search(word):
            recent.pop(key, None)
            continue
        if not calls and not row.get("side_reports") and (order := _ADDRESS.fullmatch(word)):
            result[-1] = dict(row, before_text=source, text=order["cover"] + "，你先走。",
                              term_reading=re.sub(_TERM, "吹子", source),
                              refinement="team-cover-order", calls=[])
            continue
        contact = _CONTACT.fullmatch(word)
        previous = recent.get(key)
        # Keep any explicit count, alternative place or tactical interpretation.
        if (not contact or row.get("side_reports") or row.get("count_link")
                or row.get("refinement") not in (None, "context-speed")
                or (calls and calls != [{"location":"long_a","count":None}])):
            if calls or row.get("side_reports"):
                recent[key] = row
            continue
        clipped = contact["place"] == "大"
        if clipped and not _anchor(previous, row):
            continue
        if speed and (not previous or row.get("dialogue", {}).get("peer_id") != previous.get("id")):
            continue
        fast = bool(contact["fast"])
        # Retain the reading as provenance, without presenting a weapon name,
        # type or inferred headcount in the map or normal subtitle.
        out = dict(row, before_text=source, term_reading="A大吹子" + ("，来得很快。" if fast else "。"),
                   text="A大，对方来得很快。" if fast else "A大。",
                   calls=[dict(location="long_a", count=None)],
                   refinement="context-speed" if fast and clipped else "long-follow" if clipped else "long-contact")
        if clipped:
            out["dialogue"] = dict(peer_id=previous["id"], gap_ms=row["start_ms"] - previous["end_ms"])
        else:
            recent[key] = out
        result[-1] = out
    return result
