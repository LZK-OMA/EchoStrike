"""Live Dust II shorthand. Input is exclusively transcript and acoustic evidence."""
import re

from .short_voice import _change, _compact, _locations

_HIT = re.compile(r"(?P<place>中路|中门|中远|暗道|A大|A小|小道|沙地|警家|B门|大坑|蓝车)?"
                  r"(?:我|大狙)?狙[一1]枪(?:的|了|残了)?(?:啊|呀)?(?P<people>[一两二三四五1-5]个)?")
_FLASH = re.compile(r"要(?:中[元原远])?[闪伞想](?:跟我说[啊呀]?|[吗么]\??)?")
_COUNT = str.maketrans("一两二三四五", "122345")
_SITE_COUNT = re.compile(r"(?:(?P<where>[AB])(?:就|只有|只剩)(?P<after>[1-5])个|"
                         r"(?P<before>[1-5])个(?P<site>[AB]))")
_XBOX = r"(?:[插叉查][枪箱]|X箱)"
_MID_BOX = re.compile(r"(?:中[远院原]){2,3}多(?:" + _XBOX + r"){1,3}")
_L_SNIPER = re.compile(r"(?:" + _XBOX + r")?(?:L位(?:狙|G)?){1,4}(?:狙|G)?")
_MISHEARD = re.compile(r"继续[讲行抢]|举一下|去一下|大狙狙枪|狙击枪的上个狙击枪的|"
                       r"中了没人[啊呀了]?|[^?]{0,6}我居着中路[^?]{0,12}|菊月菊")


def needs_relisten(row):
    if row["calls"] or row.get("refinement") or not 0 < row["duration_ms"] <= 3000:
        return False
    word = _compact(row["text"])
    return bool(_MISHEARD.fullmatch(word) or (_FLASH.fullmatch(word) and "闪" not in word))


def _damage(row):
    # A shot is a damage report, not another opponent or proof of HP.
    hit = _HIT.fullmatch(_compact(row["text"]))
    if not hit:
        return row
    place, people = hit.groups()
    if people and not place:
        return row
    key = "top_mid" if place == "中远" else _locations().get(place)
    if place and not key:
        return row
    count = None
    if people:
        count = int(people[0].translate(_COUNT))
    calls = [dict(location=key, count=count)] if key else []
    if row["calls"] and row["calls"] != calls:
        return row
    if not row.get("refinement"):
        row = _change(row, "sniper-hit", row["text"], calls)
    return dict(row, damage_hint=True)


def _site_count(token):
    word = token.translate(_COUNT)
    # Collapse repetitions of an entire identical call, never add the numbers.
    for repeats in (1, 2, 3):
        part = word[:len(word)//repeats]
        if word == part * repeats and (hit := _SITE_COUNT.fullmatch(part)):
            return (hit["where"] or hit["site"], int(hit["before"] or hit["after"]))
    return None


def _short_report(row, evidence):
    if row.get("refinement") or not 0 < row["duration_ms"] <= 3000:
        return row
    word = _compact(row["text"])
    pair = [_compact(evidence.get(k, "")) for k in ("q06-terms", "q17-team")]
    count = _site_count(word)
    if not row["calls"] and count and all(_site_count(s) == count for s in pair):
        site, people = count
        return _change(row, "site-number", row["text"],
                       [dict(location="site_" + site.lower(), count=people)])

    # Require a complete place sequence and independent literal landmark evidence.
    # A lone homophone such as 中院 or 插枪 never produces a call.
    box = dict(location="x_box", count=None)
    other = _compact(evidence.get("small-E", ""))
    if (row["calls"] in ([], [box]) and all(_MID_BOX.fullmatch(w) for w in (word, *pair, other))
            and "X箱" in other and any("箱" in s for s in pair)):
        text = re.sub("中[院原]", "中远", row["text"])
        text = re.sub("[插叉查][枪箱]", "X箱", text)
        return _change(row, "mid-box", text, [dict(location="top_mid", count=None), box])
    main = word.lstrip("哎诶啊")
    support = other.lstrip("哎诶啊")
    if (not row["calls"] and word in pair and _L_SNIPER.fullmatch(main)
            and main.count("L位狙") >= 2 and _L_SNIPER.fullmatch(support)
            and "L位" in support and support.endswith(("G", "狙"))):
        calls = [dict(location="l_corner", count=None)]
        text = row["text"]
        if re.match(_XBOX, main) and support.startswith("X箱"):
            calls.insert(0, box)
            text = re.sub("[插叉查][枪箱]", "X箱", text, count=1)
        return _change(row, "l-sniper", text, calls)
    return row


def resolve_radio(row, evidence):
    """Reject unrelated words and prompt echoes. Never infer damage from a question."""
    if not needs_relisten(row):
        return _damage(_short_report(row, evidence))
    word = _compact(row["text"])
    views = [{_compact(evidence.get(model+"-"+variant, "")) for variant in ("0", "1")} - {""}
             for model in ("q06", "q17")]
    def both(target):
        return all(target in choices for choices in views)

    if word in ("继续讲", "继续抢", "继续行", "举一下", "去一下", "大狙狙枪"):
        target = "大狙狙一枪" if word.startswith("大狙") else "狙一枪"
        if both(target) and all(target == _compact(evidence.get("q06-"+k, "")) for k in ("0", "1")):
            return _damage(_change(row, "sniper-hit", target+"。", []))
        if (word.startswith("继续") and "狙击枪" in views[1]
                and all(_compact(evidence.get("q06-"+k, "")) == target for k in ("0", "1"))):
            return _change(row, "sniper-review", row["text"], [])
    if word == "狙击枪的上个狙击枪的":
        if ("狙一枪的上个狙一枪的" in views[0] and
                any(re.fullmatch("狙一枪[的呢]上[过个]狙一枪[的呢]", s) for s in views[1])):
            return dict(_change(row, "sniper-hit", "狙一枪的，上个狙一枪的。", []), damage_hint=True)
    if _FLASH.fullmatch(word):
        target = re.sub("中[元原]", "中远", word).replace("伞", "闪").replace("想", "闪")
        if both(target) or (word == "要伞吗?" and target in views[1]
                            and any(s in ("要啥吗?", "要啥么?") for s in views[0])):
            fixed = re.sub("中[元原]", "中远", row["text"]).replace("伞", "闪").replace("想", "闪")
            return _change(row, "flash-request", fixed, [])
    if word.startswith("中了没人") and any(both("中路没人"+end) for end in ("", "了", "啊", "呀")):
        return _change(row, "mid-clear", row["text"].replace("中了", "中路", 1), [])
    if "我居着中路" in word and word.replace("我居着", "我狙着") in views[1] and any(
            "我狙" in s and "中路" in s for s in views[0]):
        return _change(row, "sniper-hold", row["text"].replace("我居着", "我狙着", 1), [])
    if word == "菊月菊" and both("狙一狙"):
        return _change(row, "sniper-action", "狙一狙。", [])
    return row


def link_cover_hints(rows):
    """A repeated reference to cover can suggest a listening cue, never a precise box."""
    previous = {}
    result = list(rows)
    for i in sorted(range(len(rows)), key=lambda i: rows[i].get("start_ms") or 0):
        row = rows[i]
        key = tuple(row.get(k) for k in ("match", "round", "source", "speaker"))
        prior = previous.get(key)
        previous[key] = row
        if (not all(key) or not prior or row.get("refinement") not in (None, "cover-sound-review") or row["calls"]
                or prior.get("refinement") or prior["calls"]
                or _compact(prior["text"]) not in ("箱子后面", "箱子后边")
                or row.get("start_ms") is None or prior.get("end_ms") is None
                or not 0 <= row["start_ms"] - prior["end_ms"] <= 2500):
            continue
        if (re.fullmatch(r"[AB]一?[项向]在后[面边]", _compact(row["text"]))
                and 0 < row["duration_ms"] <= 1500):
            if row.get("refinement") == "cover-sound-review":
                word = _compact(row["text"])
                result[i] = _change(row, "cover-echo", word[0] + "箱子后" + word[-1] + "。", [])
            else:
                result[i] = _change(row, "cover-review", row["text"], [])
    return result
