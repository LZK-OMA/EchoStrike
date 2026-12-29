"""Short speech repairs for the development player. No map or reference input."""
import re
from functools import lru_cache

from .dialogue_context import link_dialogue
from .short_voice import _change, _compact, _locations

_PRIMARY = ("q06-terms", "q17-team")
_PLACES = ("A大", "A小", "小道", "A门", "中门", "B门", "暗道", "中路", "警家")
_PLACE = "|".join(_PLACES)
_NUMBER = r"[一二两三四五1-5]"
_DIGITS = str.maketrans("一二两三四五俩", "1223452")
_HEAD = re.compile(rf"({_NUMBER}个|俩)?(敲头|桥头|翘头|跳头)(掉了|了)?(过.?)?")
_NEGATED = re.compile(rf"在({_PLACE})那边他?不在({_PLACE})里?")
_TAIL = re.compile(rf"(.{{0,5}}?)((?:{_PLACE}){_NUMBER}个)\2{{1,2}}")
_CLOSE = re.compile(r"(..)(..)(贴了|贴脸了|有人|来了)?")
_EXIT = re.compile(r"..(?:出[了人]|厨人?|除了)(?:我退了)?")
_FLASH = re.compile(r"..[爆报暴][闪山杀]")
_DOOR = re.compile(r"([中东同钟]门)(俩|两|两个|[1-5]个)")
_UNSAFE = re.compile(r"[?吗么嘛]|别去|我去|我要|咱|没有|没人|应该|可能|帮我|给我打")


@lru_cache(maxsize=512)
def _sounds(s):
    from src.correction.phonetics import syllables
    return syllables(s)


def _cost(s, target):
    from src.correction.phonetics import distance
    return distance(_sounds(s), _sounds(target))


def _unit(word):
    for n in (3, 2):
        part = word[:len(word)//n]
        if part and part*n == word:
            return part
    return word


def _pair(ev):
    return tuple(_compact(ev.get(k, "")) for k in _PRIMARY)


def _views(ev, model):
    return {_compact(t) for k, t in ev.items() if k.startswith(model + "-") and t}


def _eligible(row, ev):
    if (row.get("refinement") or row["calls"] or not 300 <= row["duration_ms"] <= 2800
            or not row["text"]):
        return False
    pair = _pair(ev)
    return all(pair) and not any(_UNSAFE.search(t) for t in (*pair, _compact(row["text"])))


def _close_target(s):
    hit = _CLOSE.fullmatch(_unit(s))
    if not hit or hit[1][0] not in "A哎诶一小中暗警B" or hit[2][-1] not in "点典":
        return None
    # Rank both the landmark and the tactical suffix, with a runner-up margin.
    ranks = sorted((_cost(hit[1]+hit[2], p+"近点"), p) for p in _PLACES)
    if ranks[0][0] <= .14 and ranks[1][0]-ranks[0][0] >= .10:
        return ranks[0][1] + "近点" + (hit[3] or "")


def needs_rapid(row, ev):
    if not _eligible(row, ev):
        return False
    a, b = _pair(ev)
    if any(_HEAD.fullmatch(w) or _FLASH.fullmatch(w) or _TAIL.fullmatch(w)
           or _close_target(w) or _EXIT.fullmatch(w) for w in (a,b)):
        return True
    if any(_DOOR.fullmatch(_compact(v)) for v in ev.values()):
        return True
    return ("双架" in a+b and "散了" in a+b or
            any(re.fullmatch("小.点", w) for w in (a,b)))


def _head(row, pair, views):
    hits = [_HEAD.fullmatch(w) for w in pair]
    if not all(hits) or hits[0][1] != hits[1][1]:
        return row
    number, _, end, _ = hits[0].groups()
    if hits[1][3] != end or not (number or end):
        return row
    target = (number or "") + "敲头" + (end or "")
    if not any(t.startswith(target) for group in views for t in group):
        return row
    # A count refers to people hit. It never enters the map verifier.
    fixed = re.sub("桥头|翘头|跳头", "敲头", row["text"])
    return _change(row, "head-down" if end=="掉了" else "head-hit", fixed, [])


def _place(row, kind, caption, name, count=None):
    return _change(row, kind, caption, [dict(location=_locations()[name], count=count)])


def _chain_candidate(row, ev):
    if (row.get("refinement") or row["calls"] or not 600 <= row["duration_ms"] <= 2600
            or not all(_pair(ev))):
        return False
    word = _compact(row["text"])
    unit = _unit(word)
    # A single 哪里/哪家 question must stand on its own unless a teammate
    # has already reported both places and the audio independently agrees.
    return ((unit != word and len(unit)==4 and ("家" in unit or "小道" in unit))
            or bool(re.fullmatch(r"(小道|小刀).家\1\??", word)))


def _chain(row, ev, extra):
    word = _compact(row["text"])
    unit = _unit(word)
    small, medium = [_compact(extra.get(m+"-chain", "")).replace("﹑","") for m in ("small","medium")]
    if (unit.endswith("一下") and unit[:2] in _PLACES and small == unit[:2]
            and medium == word.replace("一下","一小") and ev.get("small-E")==row["text"]
            and all(_unit(t).endswith("一下") and t.count("一下")==word.count("一下") for t in _pair(ev))):
        return _change(row, "pair-review", row["text"], [])
    if small != medium or not re.fullmatch(r"(?:小道)?警家小道", small):
        return row
    if unit != word and all(_unit(t)==unit for t in _pair(ev)) and _cost(unit, small) <= .24:
        return _change(row, "pair-review", row["text"], [])
    if (word.startswith("小道") and _compact(ev.get("small-E","")).replace("小刀","小道")==small
            and all(t.startswith("小道") for t in _pair(ev))):
        return _change(row, "pair-review", row["text"], [])
    return row


def link_radio(rows, teams):
    """Only confirm a disputed pair against an earlier independent, complete report."""
    side = {p: team for team, members in teams.items() for p in members}
    result = list(rows)
    prior = {}
    for i in sorted(range(len(rows)), key=lambda j: rows[j].get("onset_ms") or 0):
        row = rows[i]
        speaker = row.get("speaker")
        key = (row.get("match"), row.get("round"), row.get("source"), side.get(speaker))
        if not all(key) or row.get("onset_ms") is None:
            continue
        prev = prior.get((*key,speaker))
        prior[(*key,speaker)] = row
        if row.get("refinement") == "pair-review":
            unit = _unit(_compact(row["text"]))
            first = unit[:2] if unit.endswith("一下") else "警家"
            names = [first, "A小" if unit.endswith("一下") else "小道"]
            if unit.startswith("小道"):
                names.reverse()
            places = [_locations()[n] for n in names]
            if len(set(places)) != 2:
                continue
            # 多人可能同时报点。前一句要先开口，且在本段结束前已完整说完。
            # 两处地名还需本段独立复听支持，不能连续借用推测或继承人数。
            if any(p.get("speaker") in side and side[p["speaker"]]==key[-1]
                   and (p.get("match"),p.get("round"),p.get("source"))==key[:3]
                   and type(p.get("onset_ms")) is int and type(p.get("end_ms")) is int
                   and type(row.get("end_ms")) is int and p["onset_ms"] < p["end_ms"] <= row["end_ms"]
                   and 0 < row["onset_ms"]-p["onset_ms"] <= 2500
                   and not p.get("refinement") and {c["location"] for c in p["calls"]}==set(places)
                   for p in rows):
                if unit.startswith("小道"):
                    names.append("小道")
                text = "，".join(names*(len(_compact(row["text"]))//len(unit)))+"。"
                result[i] = _change(row, "pair-confirmed", text,
                                    [dict(location=k, count=None) for k in places])
        elif (prev and prev.get("refinement")=="head-hit" and not row.get("refinement") and not row["calls"]
              and 0 <= row["start_ms"]-prev["end_ms"] <= 1200
              and re.fullmatch(r"(?:枪都|超头|超都|桥头|敲头)掉了", _compact(row["text"]))):
            result[i] = _change(row, "head-down-review", row["text"], [])
    return link_dialogue(result, teams)


def resolve_rapid(row, ev, extra, ctc=""):
    if _chain_candidate(row, ev):
        return _chain(row, ev, extra)
    if row.get("refinement") == "long-repeat-review":
        # The earlier pass required an unprompted repeated Whisper decode.
        if re.fullmatch(r"[哇我](?:操|草|艹)?[一A]大(?:的|[一A]大)?", _compact(ctc)):
            return _place(row, "repeat-confirmed", "…A大，A大。", "A大")
        return row
    if not _eligible(row, ev):
        return row
    pair = _pair(ev)
    word = _compact(row["text"])
    if word not in pair:
        return row
    views = [_views({**ev, **extra}, m) for m in ("q06", "q17")]
    if all(t == "中远出了" for t in pair):
        return _change(row, "top-mid-exit", row["text"], [dict(location="top_mid", count=None)])
    if (pair[0] == pair[1] and re.fullmatch(r"(?:A大|A小|小道|A门|中门|B门)出了我退了", word)):
        return _place(row, "exit-phonetic", row["text"], word[:2])
    if (re.fullmatch(r"A口(?:摸过来|出来|出人|来人|有人)了?", word) and pair[0]==pair[1]):
        return _place(row, "door-alias", row["text"], "A门")
    if (re.fullmatch("小.点", word) and any("小道点点" in v for v in views)
            and all(any(t.endswith("点点") for t in v) for v in views)):
        return _change(row, "close-review", row["text"], [])
    if _HEAD.fullmatch(word):
        return _head(row, pair, views)
    if ("双架" in word and all("散了" in t for t in pair)
            and any(t.startswith("烟") and "散了" in t for v in views for t in v)):
        fixed = re.sub(r"也(?=(?:马上|快要|快)?散了)", "烟", row["text"])
        if fixed != row["text"]:
            return _change(row, "smoke-fade", fixed, [])

    # A complete positive clause followed by an explicit exclusion. Use one
    # intact caption, never turn the negated landmark into a second report.
    for t in sorted(views[0] | views[1]):
        hit = _NEGATED.fullmatch(t)
        if (hit and hit[1] != hit[2] and any(s.startswith("在"+hit[1]+"那边") for s in pair)
                and all(any("不在"+hit[2] in s and _cost(s,t) <= .08 for s in group) for group in views)):
            return _place(row, "place-exclusion", t.replace("那边", "那边，")+"。", hit[1])

    if row["duration_ms"] <= 1100:
        for name in ("A大", "A小", "A门"):
            if name in pair and all(len(t)==2 for t in pair) and all(name in v for v in views) and not any(
                    other in v for v in views for other in _PLACES if other != name):
                return _place(row, "short-vote", name+"。", name)

    close = _close_target(word)
    if close and all(_close_target(t) == close for t in pair):
        n = len(word)//len(_unit(word))
        if (n > 1 or word.endswith(("贴了","贴脸了","有人","来了"))) and any(
                t.startswith(close[:2]) and _close_target(t)==close for v in views for t in v):
            return _place(row, "close-contact", "，".join([close]*n)+"。", close[:2])

    # An uninterrupted count repeated with its own landmark, even when an
    # unrelated interjection at the start was transcribed differently.
    for t in pair:
        hit = _TAIL.fullmatch(t)
        if hit and not re.search("看|去|别|打|丢|我|你|让|不|没|要|守|架|烟|闪", hit[1]):
            part = hit[2]
            if all(any(s.endswith(part*2) for s in group) for group in views) and not any(
                    (other:=_TAIL.fullmatch(s)) and other[2]!=part for group in views for s in group):
                return _place(row, "count-echo", "…" + part + "，" + part + "。",
                              part[:-2], int(part[-2].translate(_DIGITS)))

    if all(_EXIT.fullmatch(t) for t in pair) and not any(t.startswith(("我","没","别")) for t in pair):
        for name in _PLACES:
            for suffix in ("出了","出人"):
                target = name + suffix
                # Both checkpoints must support the same exit. 出人 and 出了
                # are homophones of several common non-game words.
                if all(any(s==target or (suffix=="出了" and s==name+"除了") for s in v) for v in views):
                    if all(_cost(t, target) <= .34 for t in pair):
                        return _place(row, "exit-phonetic", target+"。", name)

    if all(_FLASH.fullmatch(t) for t in pair) and not any(
            t.startswith(("我","你","给","丢","打","要","来","别","扔")) for t in pair):
        for name in ("A大","A小"):
            target = name+"爆闪"
            if (any(t.endswith("爆闪") for v in views for t in v)
                    and any(t[1]==name[1] for t in pair)
                    and all(_cost(t,target)<=.38 for t in pair)
                    and not any(s.startswith(("A大","A小")) and not s.startswith(name)
                                for v in views for s in v)):
                # The team side at onset is only available in the replay.
                return _change(row, "flash-side", target+"。", [])

    door = _DOOR.fullmatch(_compact(ctc))
    if door and any(s.startswith("中门") for v in views for s in v):
        number = door[2][0].translate(_DIGITS)
        numbers = {h[2][0].translate(_DIGITS) for v in views for t in v if (h:=_DOOR.fullmatch(t))}
        if numbers == {number} and not any(t.startswith(("A门","B门")) for v in views for t in v):
            return _place(row, "door-count", "中门"+door[2]+"。", "中门", int(number))
    return row


def finish_rapid(rows, evidence, models, waves, requests, classifier=None):
    indices = [i for i,r in enumerate(rows) if needs_rapid(r,evidence[i])]
    requests["rapid-relisten"] = len(indices)
    replies = models.relisten(waves, indices, rapid=True) if indices else []
    extra = dict(zip(indices, replies, strict=True))
    chains = [i for i,r in enumerate(rows) if _chain_candidate(r,evidence[i])]
    requests["rapid-chain"] = len(chains)
    if chains:
        heard = models.plain_sites(waves, chains, rapid=True)
        for i,reply in zip(chains,heard,strict=True):
            extra.setdefault(i,{}).update(reply)
    result = []
    requests["rapid-ctc"] = 0
    for i,(row,ev) in enumerate(zip(rows,evidence,strict=True)):
        sound = ev.get("ctc-100","")
        if not sound and (row.get("refinement")=="long-repeat-review" or
                          i in extra and any(_DOOR.fullmatch(_compact(t)) for t in ev.values())):
            if classifier is None:
                classifier = models.cpu(False,True)[0][1]
            sound = classifier(waves[i])
            requests["rapid-ctc"] += 1
        result.append(resolve_rapid(row, ev, extra.get(i,{}), sound))
    return result
