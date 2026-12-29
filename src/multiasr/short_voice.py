"""Conservative caption repairs for fresh audio, independent of map and roster."""
import re
import unicodedata
from functools import lru_cache


def _compact(text):
    return re.sub(r"[\s，,、。.!！]+", "", unicodedata.normalize("NFKC", text)).upper()


# Limit repairs to complete phrases. In particular a weapon on the ground,
# a purchase, a question or a request must not become a player sighting.
_CLEAR = r"[AB闭避币必哔逼]空了"
_LAST = re.compile(rf"(?P<clear>(?:{_CLEAR}){{0,3}})"
                   r"(?P<verb>剩|升|胜|生)(?P<quantity>下?一?个)"
                   r"(?P<site>[AB])的(?P<weapon>狙击手|狙|G)[啊呀]?")
_SHORT = re.compile(r"小[道刀到](来了|上了|进了|有人|来人了|有狙|狙|[一二两三四五1-5]个)")
_AMBIGUOUS = re.compile(r"第[一二12]个?")
_PIT_MOTION = re.compile(r"(?:下|进|跳下?)坑了[啊呀]?")
_GROUP = re.compile(r"([前选全])(.{2,4}?)[啊呀]?")
_ORDER = re.compile(r"(去(?:个[币壁B]|隔壁))\1(我压一[把吧])?")
_FLASH = re.compile(r"(我给个啥[?？]?)\1")
_CAUTION = re.compile(r"(?:小心|注意)(.+)|(.+?)(?:小心|注意)")
_EARLIER = re.compile(r"(.{2,4}?)(?:左手|右手|左边|右边)?刚才有(?:人)?[啊呀]?")
_RETREAT = re.compile(r"(哎|诶|A)(大|小)有人(?:你)?(?:直接|赶紧|先)?退[啊呀]?")
_PEEK = re.compile(r"[跳挑]看(?:一下|一眼|下)(?:吧|啊|呀)?")
_BOX = re.compile(r"插箱(?:子)?(?:有人|来了|[一二两三四五1-5]个)?")


@lru_cache(maxsize=1)
def _locations():
    from src.nlu import CallParser
    return {alias.upper(): key for alias, key in CallParser().aliases.items()
            if len(alias) >= 2 and key != "short_b"}


def _chain(row, candidates):
    """Repair one misheard initial in a list of locations, never a free sentence."""
    from experiments.asr4_short_parse import parse_short
    from experiments.asr4_team import unsafe

    def words(text):
        return _compact(text).lstrip("哎诶啊")

    text = row["text"]
    base = words(text)
    if not 6 <= len(base) <= 14 or unsafe(text) or any(c["count"] is not None for c in row["calls"]):
        return
    sources = {k: words(t) for k, t in candidates.items()
               if len(words(t)) == len(base) and not re.search("[?？]", t)}
    if not {"q06-terms", "q17-team"}.issubset(sources):
        return
    # Every restored token must actually occur at this position in a decode.
    # Multiple prompts from one checkpoint are not independent votes.
    def families(word, pos):
        return {k.split("-")[0] for k, t in sources.items() if t.startswith(word, pos)}

    if not base.startswith(("主门", "朱门", "出门")) or not families("中门", 0):
        return
    pos, seen = 2, ["mid_doors"]
    while pos < len(base):
        matches = [w for w in _locations() if base.startswith(w, pos)]
        if not matches:
            return
        name = max(matches, key=len)
        if len(families(name, pos)) < 2:
            return
        seen.append(_locations()[name])
        pos += len(name)
    if len(seen) < 3 or len(set(seen)) != len(seen):
        return
    fixed = text.replace(base[0], "中", 1)
    parsed = parse_short(fixed)
    if [c["location"] for c in parsed] == seen and all(c in parsed for c in row["calls"]):
        return _change(row, "location-chain", fixed, parsed)


def _sniper(text):
    match = _LAST.fullmatch(_compact(text))
    if not match:
        return None
    sites = [word[0] if word[0] in "AB" else "B" for word in re.findall(_CLEAR, match["clear"])]
    # Do not infer an enemy from a clearance or an ambiguous 'sheng' alone.
    if match["site"] in sites or (match["verb"] != "剩" and len(sites) < 2):
        return None
    return tuple(sites), match["site"]


def _change(row, kind, text, calls):
    return dict(row, refinement=kind, before_text=row["text"], before_calls=row["calls"],
                text=text, calls=calls)


def _group_place(token, pair):
    """Require the same intact place and either 全 or a disputed prefix."""
    hits = [_GROUP.fullmatch(t) for t in (token, *pair)]
    if not all(hits) or len({h[2] for h in hits}) != 1:
        return None
    place = hits[0][2]
    if (token not in pair or (pair[0][0] == pair[1][0] != "全")
            or place not in _locations()):
        return None
    return place


def _check_kind(row, candidates):
    if row["calls"] or not 0 < row["duration_ms"] <= 3000:
        return None
    raw = [candidates.get(k, "") for k in ("q06-terms", "q17-team")]
    if not all(raw):
        return None
    token = _compact(row["text"])
    pair = [_compact(t) for t in raw]
    # The recognizer can punctuate both repetitions as questions. This
    # branch can only correct a utility caption and never creates a call.
    if _FLASH.fullmatch(token) and pair == [token, token]:
        return "flash-offer"
    if any(re.search(r"[?？吗么嘛]", t) for t in raw):
        return None
    if row["duration_ms"] <= 1800 and _group_place(token, pair):
        return "group-location"
    if token in pair and "币" in "".join(pair) and all(_ORDER.fullmatch(t) for t in pair):
        return "site-order"
    first = _sniper(row["text"])
    if first is not None and all(_sniper(t) == first for t in raw):
        return "remaining-sniper"
    return None


def needs_check(row, candidates):
    return _check_kind(row, candidates) is not None


def needs_site_check(row, candidates):
    """Only an isolated homophone, never a comparative phrase or a floor."""
    return (not row["calls"] and 0 < row["duration_ms"] <= 1100
            and _compact(row["text"]) == "比"
            and all(_compact(candidates.get(k, "")) == "比" for k in ("q06-terms", "q17-team")))


def _before_retreat(row, candidates, pair):
    # A literal warning must precede the instruction. Require an independent
    # decode of the entire sentence, allowing only a missing pronoun.
    token = _compact(row["text"])
    match = _RETREAT.fullmatch(token)
    if not match or token not in pair:
        return
    target = "A" + token[1:]
    support = _compact(candidates.get("small-E", ""))
    if (target not in pair or not _RETREAT.fullmatch(support)
            or support.replace("你", "") != target.replace("你", "")):
        return
    fixed = re.sub(r"^[哎诶][，,\s]*", "A", row["text"], count=1)
    location = "long_a" if match[2] == "大" else "short_a"
    return _change(row, "report-before-order", fixed, [dict(location=location, count=None)])


def _landmark_suffix(row, candidates, token, words):
    """Keep the spoken suffix. Only supplement complete place lists with no counts."""
    if token not in words or row["duration_ms"] > 2000:
        return
    names = _locations()
    base = token[:-1]
    if token.endswith("门儿") and not row["calls"]:
        if names.get(base) in {"long_doors", "mid_doors", "b_doors"} and all(
                word in (base, token) for word in words):
            return _change(row, "landmark-suffix", row["text"], [dict(location=names[base], count=None)])
    if not token.endswith("上"):
        return
    # 上 after a site or a route can be a push command. Only use physical
    # objects, requiring both the original name and the full suffix in audio.
    for name, key in names.items():
        if key not in {"blue_box", "blue_car", "big_box", "x_box"} or not base.endswith(name):
            continue
        prefix = base[:-len(name)]
        if prefix and (prefix not in names or names[prefix] == key):
            continue
        previous = [dict(location=names[prefix], count=None)] if prefix else []
        if row["calls"] != previous:
            continue
        if any(w not in (token, base, base + name[-1]) for w in words):
            continue
        if words[0] != words[1] and _compact(candidates.get("small-E", "")) not in (token, name+"上"):
            continue
        return _change(row, "landmark-suffix", row["text"], previous + [dict(location=key, count=None)])


def _confirmed(row, candidates):
    sense = _compact(candidates["ctc-100"])
    kind = _check_kind(row, candidates)
    text = row["text"]
    if kind == "group-location":
        place = _GROUP.fullmatch(_compact(text))[2]
        if re.fullmatch("全" + re.escape(place) + "[啊呀]?", sense):
            fixed = re.sub("[前选]", "全", text, count=1)
            return _change(row, kind, fixed, [dict(location=_locations()[place], count=None)])
    if kind == "site-order" and re.fullmatch(r"(?:去个[壁币B]){2}(?:我压一[吧把])?", sense) and "B" in sense:
        fixed = re.sub("去(?:个[壁币]|隔壁)", "去个B", text)
        if fixed != text:
            return _change(row, kind, fixed, [])
    if kind == "flash-offer" and re.fullmatch(r"我给个闪我给[个他]闪", sense):
        return _change(row, kind, "我给个闪，我给个闪。", [])
    if kind == "remaining-sniper" and "剩" in sense and _sniper(sense) == _sniper(text):
        _, site = _sniper(text)
        # Use the letter only as an area hint. A weapon is not a head count.
        fixed = re.sub(r"[闭避币必哔逼](?=\s*空了)", "B", text)
        fixed = re.sub(r"[升胜生](?=\s*下?\s*一?\s*个)", "剩", fixed)
        return _change(row, kind, fixed, [dict(location="site_" + site.lower(), count=None)])


def refine(row, candidates):
    """Use one clip's decodes only, with no roster, frame or reference input."""
    text, calls = row["text"], row["calls"]
    if not text or not 0 < row["duration_ms"] <= 3000 or row.get("refinement"):
        return row
    if candidates.get("ctc-100"):
        confirmed = _confirmed(row, candidates)
        if confirmed:
            return confirmed
    pair = [candidates.get(key, "") for key in ("q06-terms", "q17-team")]
    if any(not t or re.search(r"[?？吗么嘛]", t) for t in pair):
        return row
    token = _compact(text)
    words = [_compact(t) for t in pair]
    if token.endswith(("门儿", "上")):
        repaired = _landmark_suffix(row, candidates, token, words)
        if repaired:
            return repaired
    if 6 <= len(token) <= 16 and calls:
        repaired = _chain(row, candidates)
        if repaired:
            return repaired
    if (row["duration_ms"] <= 1500 and _BOX.fullmatch(token)
            and all(_compact(t) == token for t in pair)):
        from experiments.asr4_short_parse import parse_short
        fixed = text.replace("插箱", "叉箱", 1)
        parsed = parse_short(fixed)
        if parsed and (not calls or parsed == calls):
            return _change(row, "box-homophone", fixed, parsed)
    if row["duration_ms"] <= 1800 and _SHORT.fullmatch(token) and not token.startswith("小道"):
        target = "小道" + token[2:]
        # A routed decode must actually supply the corrected wording.
        if (all(_SHORT.fullmatch(_compact(t)) and _compact(t)[2:] == token[2:] for t in pair)
                and any(_compact(t) == target for t in candidates.values())
                and all(c["location"] == "short_a" for c in calls)):
            from experiments.asr4_short_parse import parse_short
            fixed = re.sub("小[刀到]", "小道", text, count=1)
            parsed = parse_short(fixed)
            if parsed and (not calls or parsed == calls):
                return _change(row, "short-a-consensus", fixed, parsed)
    if calls:
        return row
    if "有人" in token:
        report = _before_retreat(row, candidates, words)
        if report:
            return report
    if row["duration_ms"] <= 1100 and token == "一小" and set(words) == {"一小", "A小"}:
        return _change(row, "short-a-letter", text.replace("一", "A", 1),
                       [dict(location="short_a", count=None)])
    if (needs_site_check(row, candidates)
            and all(_compact(candidates.get(k, "")) == "B" for k in ("small-plain", "medium-plain"))):
        return _change(row, "site-letter", text.replace("比", "B"), [dict(location="site_b", count=None)])
    if (token == "钱币钱币" and words == [token, token]
            and _compact(candidates.get("q06-slow", "")) in ("选B选B", "全B全B")):
        return _change(row, "site-review", text, [])
    earlier = _EARLIER.fullmatch(token)
    if earlier and words == [token, token]:
        key = _locations().get(earlier[1])
        if key and key not in ("barrels", "l_corner"):
            return dict(_change(row, "earlier", text, []), hint_location=key)
    # Movement alone doesn't identify who moved. Highlight the landmark in
    # review without sending an enemy claim to the count verifier.
    if (row["duration_ms"] <= 1600 and _PIT_MOTION.fullmatch(token)
            and all(_compact(t) == token for t in pair)):
        return dict(_change(row, "pit-motion", text, []), hint_location="pit")
    if (row["duration_ms"] <= 1800 and _PEEK.fullmatch(token) and token.startswith("挑")
            and {"挑"+token[1:], "跳"+token[1:]} == {_compact(t) for t in pair}):
        return _change(row, "jump-peek", text.replace("挑", "跳", 1), [])
    caution = _CAUTION.fullmatch(token)
    if caution and all(_compact(t) == token for t in pair):
        key = _locations().get(caution[1] or caution[2])
        if key and key not in ("barrels", "l_corner"):
            return dict(_change(row, "caution", text, []), hint_location=key)
    if row["duration_ms"] <= 1100 and _AMBIGUOUS.fullmatch(token):
        # 'di yi' and 'B yi' are easy to confuse. Preserve the ordinal unless
        # independent evidence establishes a location. Do not invent a count.
        return _change(row, "ordinal-review", text, [])
    if row["duration_ms"] <= 1100 and token == "小波" and all(_compact(t) == token for t in pair):
        return _change(row, "ramp-review", text, [])
    return row
