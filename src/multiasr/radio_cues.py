"""Complete short reports common in Dust II voice chat, before map interpretation."""
import re

from .short_voice import _change, _compact, _locations

_STEPS = re.compile(r"(.{1,5}?)(?:有(?:人)?走路|走路(?:声)?|有?脚步(?:声)?)")
_NUMBER = r"[一二两三四五1-5]"
_DOOR = re.compile(rf"([AB中]?)门口(?:还?有|还剩)?(人|{_NUMBER}个(?:人)?)")
_ENTRY = re.compile(r"(?:对面|有人|他们?)?(?:进|去)([AB中]?)门儿?里(?:面)?了[啊呀]?")
_DIGITS = str.maketrans("一二两三四五", "122345")
_CONTACT = re.compile(rf"(.{{2,3}}?)(出了|近点|近{_NUMBER}个)")
_CUT = re.compile(r"小道[一1]…*")


def key_for(name):
    if name == "中远":
        return "top_mid"
    if name in ("A小L位", "中远L位"):
        return "l_corner"
    return _locations().get(name)


def door_call(text):
    """An unqualified door cannot be placed until the replay has the speaker."""
    if entry := _ENTRY.fullmatch(_compact(text)):
        return dict(location=key_for(entry[1] + "门") if entry[1] else None, count=None)
    hit = _DOOR.fullmatch(_compact(text))
    if hit:
        place = key_for(hit[1]+"门") if hit[1] else None
        count = None if hit[2] == "人" else int(hit[2][0].translate(_DIGITS))
        return dict(location=place, count=count)


def direct_report(row, evidence):
    if row.get("refinement") or not 0 < row["duration_ms"] <= 3000:
        return row
    word = _compact(row["text"])
    pair = [_compact(evidence.get(k, "")) for k in ("q06-terms", "q17-team")]
    if _CUT.fullmatch(word):
        # An actual 一 must be audible. A clipped vowel, 一枪 and 一下 do
        # not justify a precise count. Preserve a confirmed location alone.
        if not all(_CUT.fullmatch(t) for t in pair):
            if row["calls"] == [dict(location="short_a", count=1)]:
                return _change(row, "number-review", row["text"], [dict(location="short_a", count=None)])
            return row
        calls = [dict(location="short_a", count=1)]
        if not row["calls"] or row["calls"] == [dict(location="short_a", count=None)]:
            return _change(row, "clipped-number", row["text"], calls)
        return row

    if not word or pair != [word, word]:
        return row
    steps = _STEPS.fullmatch(word)
    if steps and (key := key_for(steps[1])):
        if not row["calls"] or row["calls"] == [dict(location=key, count=None)]:
            return _change(row, "footsteps", row["text"], [dict(location=key, count=None)])
    if row["calls"]:
        return row
    door = door_call(word)
    if door:
        if door["location"]:
            return _change(row, "door-contact", row["text"], [door])
        return _change(row, "relative-door", row["text"], [])
    contact = _CONTACT.fullmatch(word)
    if contact and (key := key_for(contact[1])):
        number = int(contact[2][1].translate(_DIGITS)) if contact[2].endswith("个") else None
        return _change(row, "short-contact", row["text"], [dict(location=key, count=number)])
    return row
