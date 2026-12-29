"""区分敌人、枪线、物品和过点。只解析完整分句，不从相邻指令借人数。"""
import re
from collections import Counter

from .clauses import _DIGIT, _PEOPLE, _SPECIFIC, landmarks
from .lexicon import compact
from .radio_cues import door_call
from .short_voice import _change
from .team_terms import _movement
from .turn_terms import _CLAUSE, _PREFIX


_CROSS = re.compile(rf"(?:对面|他们?|敌人)?(?:B过了|过B了?)({_PEOPLE})?[啊呀了]?")
_ONLY = re.compile(rf"(?:就(?:还?剩|有)?|只(?:还?剩|有))({_PEOPLE})了?[啊呢呀]?")
_PUSH = re.compile(
    rf"(?:那边|的)?(?:有人|对面|他们?)?(?:已经|正在|要|往前|前|在)?"
    rf"(?:压|顶|冲|摸|贴|扑|挤|拉|来)(?:[过出进上下来][来去]?)?(?:了?({_PEOPLE})了?|了)[啊呀]?")
_SPEED = re.compile(r"(?:那边|对面|他们?)?(?:来[得的]|冲[得的]|速度)?(?:很|好|特别|非常)快[了啊呀]?")
_WATCH = re.compile(
    rf"(?:有)?(?:({_PEOPLE})(?:拿着?狙)?|(?:一?把)?(?:大狙|鸟狙|狙击手|狙|AWP))"
    r"在{0,2}(?:架|看|盯)(?:着|住了?|了)?(.{1,5}?)[啊呀呢]?")
_KIT = re.compile(r"(?:地上|上|那边)?(?:还?有|掉了|就剩?|只剩)?[一二两三四五1-5]?[个把]?"
                  r"(?:拆包器|拆弹器|拆弹钳|拆包钳|钳子)[啊呢呀]?")
_CONFIRMED = re.compile(r"(?:对[啊的呀]|没错|是的)(.{2,4}?)[啊呀哦]")
_ALIAS = re.compile(r"(?:[艾诶埃爱]尔位|E?L(?:位|WAY|WEI))")
_FROM = re.compile(rf"是?((.{{1,4}}?)的)\1{{1,5}}(?:(?:在?打我了?)|(?:还?有)?({_PEOPLE}))?[啊呀]?")
_PIT = re.compile(r"(?:下|进)大?坑了")
_IN_PIT = re.compile(rf"(?:对面|敌人)?有?({_PEOPLE})(?:下|进)大?坑了")
_PICKUP = re.compile(rf"有(?:人|(个(?:人)?|{_PEOPLE}))在?捡(?:枪|狙|包|钳子|拆包器)了?[啊呢呀]?")
_FRIEND = re.compile(rf"(?:我们?|你们?|咱们?|队友)有?{_PEOPLE}在(.{{1,5}})[啊呢呀]?")
_SITE = re.compile(rf"(?:还?有)?({_PEOPLE})了?[啊呢呀]?")
_HIDDEN = re.compile(r"(他|她|最后一个)(应该是?)?(?:躲|藏)(?:在|进了?)?(.{2,4}?)(?:里面?|后面?)?了?[啊呢呀]?")
_MENTION = re.compile(rf"(?:后面?|那边|旁边)?(?:也)?(?:还?有|还剩)?({_PEOPLE}|人|人在打我|脚步声?|狙)[啊呢呀]?")
_RETRACT = re.compile(r"[哦啊诶哎呃嗯]*(?:不对|不是|说错了|看错了|听错了)")
_WITNESS = re.compile(r"就?是(?:我|队友|我们)(?:刚才?|刚刚)?(?:看|听|报|发现|说)(?:到|见)?的[啊呀]?")
_OWNER = re.compile(r"^就?是(?:那个)?(?:我们?|你们?|咱们?|自己人|队友|钳子|枪|道具)")
_BLOCK = re.compile(r"^(?:不对|不是(?!(?:我们?|咱们?|队友|自己人)[啊呀]?$)|没[人有过]|说错了|吗|吧$)")
_RIFLE = r"(?:有(?:个|把|一把)?|一把)?(?:大狙|鸟狙|狙击手|狙|AWP)[啊呢呀]?"
_B_SNIPER = re.compile(r"(?:对面|敌人)?B([一二12]|包点?|点)?" + _RIFLE)
_REINFORCE = re.compile(rf"(?:[AB][一二12]?)?再(?:去|来|补|派|选|取|修|狙|上)?{_PEOPLE}[吧啊呀]?")


def _count(token):
    return int(token[0].translate(_DIGIT)) if token else None


def _places(text):
    # 整段单喊“邮箱”时可按同音地名理解，不替换日常对话中的邮箱地址。
    text = compact(text)
    if re.fullmatch("[呃啊嗯哦]*(?:油箱|邮箱)", text):
        return "油桶"
    return _ALIAS.sub("L位", text).replace("油箱", "油桶")


def _change_calls(row, kind, calls):
    result = _change(row, kind, row["text"], calls)
    if row.get("refinement"):
        result["previous_refinement"] = row["refinement"]
    return result


def _b_sniper(row, text):
    """“B 一狙”在 B1，“B 狙”在 B 包点。“再去一个”是请求支援。"""
    if re.search(r"[?？]", text):
        return
    parts = [compact(s) for s in _CLAUSE.findall(text) if s.strip()]
    if not parts:
        return
    # 连读时只拆紧跟狙击手的完整调人指令。
    head, rest = parts[0], parts[1:]
    if "再" in head and (split := re.match(r"(.+?狙)(.+)$", head)):
        head, rest = split[1], [split[2], *rest]
    m = _B_SNIPER.fullmatch(head)
    if not m or any(not _REINFORCE.fullmatch(t) for t in rest):
        return
    key = {"一": "b1", "1": "b1", "二": "b2", "2": "b2"}.get(m[1], "site_b")
    if any(c["location"] not in ("b1", "b2", "site_b") for c in row["calls"]):
        return
    calls = [dict(location=key, count=None)]
    out = _change_calls(row, "sniper-position", calls)
    if row.get("refinement") == "decoder-agreement":
        out = dict(row, calls=calls)
    return dict(out, sniper_location=key)


def _crossing(row, spans, calls):
    """单独保留过点人数。另一分句若明确报告了定点敌情，仍要显示。"""
    moves = [m for s in spans if (m := _CROSS.fullmatch(s))]
    if not moves:
        return row
    names, pattern = landmarks()
    other = [s for s in spans if not _CROSS.fullmatch(s)]
    spoken = {names[h[0]] for s in other for h in pattern.finditer(s)}
    if "site_b" not in spoken:
        calls.pop("site_b", None)
    values = {_count(m[1]) for m in moves if m[1]}
    result = _movement(row, row["text"])
    if len(values) == 1:
        result["movement"]["count"] = values.pop()
    result["calls"] = [dict(location=k, count=n) for k, n in calls.items()]
    return result


def _clarifies_owner(words, i):
    """“哦不对，是队友”撤回上一处。“是我看到的”只说明信息来源。"""
    if i+1 >= len(words):
        return False
    reply = words[i+1]
    if _RETRACT.fullmatch(reply) and i+2 < len(words):
        reply = words[i+2]
    if correction := _RETRACT.match(reply):
        reply = reply[correction.end():]
    return bool(_OWNER.match(reply) and not _WITNESS.fullmatch(reply))


def resolve_phrase(row):
    """有明确指代关系的枪线目标、道具数量、过点方向都不表示该位置有敌人。"""
    text = row.get("text")
    if (not text or len(text) > 256 or row.get("movement") or row.get("side_reports")
            or row.get("count_link") or row.get("dialogue")
            or row.get("damage_hint") or row.get("enemy_down") or row.get("sound_warning")
            or row.get("sniper_location")):
        return row
    raw = row.get("raw_text") or text
    if raw != text and any(w in raw and w not in text for w in ("我", "咱", "队友", "没", "别", "不", "?", "？")):
        return row
    if row.get("refinement") in (None, "clause-report", "domain-report", "decoder-agreement", "remaining-sniper"):
        if sniper := _b_sniper(row, text):
            return sniper
    if (row.get("floor_candidate") or row.get("refinement") not in
            (None, "turn-report", "domain-report", "clause-report",
             "tentative", "barrel-review", "site-review", "split-sites")):
        return row
    names, pattern = landmarks()
    calls = {c["location"]: c["count"] for c in row["calls"]}
    if len(calls) != len(row["calls"]):
        return row
    if not re.search("[?？]", text):
        token = _places(text)
        if not calls and (door := door_call(text)) and "里" in token:
            if door["location"]:
                return _change_calls(row, "door-contact", [door])
            return _change_calls(row, "relative-door", [])
        if (answer := _CONFIRMED.fullmatch(token)) and set(calls) == {names.get(answer[1])}:
            return _change_calls(row, "place-reply", [])
        if (repeat := _FROM.fullmatch(token)) and (key := names.get(repeat[2])) and not calls:
            return _change_calls(row, "turn-report", [dict(location=key, count=_count(repeat[3]))])
        if not calls and (entry := _IN_PIT.fullmatch(token)):
            return _change_calls(row, "pit-entry", [dict(location="pit", count=_count(entry[1]))])
        if token and _PIT.sub("", token) == "" and not calls:
            return _change_calls(row, "pit-entry", [dict(location="pit", count=None)])
        if not calls and re.fullmatch(r"(?:L位){2,6}(?:确定|真的|确认)?", token):
            return _change_calls(row, "place-alias", [dict(location="l_corner", count=None)])
        if token == "油桶" and not calls and "箱" in text:
            return _change_calls(row, "place-alias", [dict(location="barrels", count=None)])

    # “狙在，在架……”的停顿在谓语中，不能误当作报第二处。
    joined = re.sub(r"(狙在)\s*[,，、]\s*(?=在?[架看盯])", r"\1", text)
    spans = [s.strip() for s in _CLAUSE.findall(joined) if s.strip()]
    words = [_places(s) for s in spans]
    times = Counter(names[h[0]] for w in words for h in pattern.finditer(w))
    additions, removed = {}, set()
    reason = "turn-report"
    active = []
    snipers = set()
    for i, word in enumerate(words):
        if _clarifies_owner(words, i):
            if start := pattern.match(word):
                key = names[start[0]]
                if times[key] == 1:
                    removed.add(key)
                    reason = "own-turn"
            continue
        if (friend := _FRIEND.fullmatch(word)) and names.get(friend[1]) in calls:
            place = names[friend[1]]
            if times[place] == 1:
                removed.add(place)
                reason = "own-turn"
            continue
        if spans[i].endswith(("?", "？")) and word.endswith("吗"):
            # 问的是架枪者是否存在时，疑问范围也包含前面的狙击手。
            if (start := pattern.match(word)) and _WATCH.fullmatch(word[start.end():-1]):
                place = names[start[0]]
                if times[place] == 1:
                    reason = "place-question"
                    removed.add(place)
            continue
        if (spans[i].endswith(("?", "？")) or i and _PREFIX.fullmatch(words[i-1])
                or i+1 < len(words) and _BLOCK.match(words[i+1])):
            continue
        active.append(word)
        if (hidden := _HIDDEN.fullmatch(word)) and (place := names.get(hidden[3])):
            additions[place] = 1
            reason = "likely-position" if hidden[2] else "turn-report"
            continue
        phrase = re.sub(r"^(?:对面|敌人|他们?)(?:从|在)?", "", word)
        hit = pattern.match(phrase)
        if not hit:
            continue
        key = names[hit[0]]
        if key in ("home", "short_b"):
            continue
        tail = phrase[hit.end():]
        if (tail == "的" and i and words[i-1] == word and not spans[i-1].endswith(("?", "？"))
                and (i+1 == len(words) or word != words[i+1])):
            additions[key] = None
            continue
        if re.fullmatch(_RIFLE, tail):
            snipers.add(key)
        if _KIT.fullmatch(tail):
            if times[key] == 1:
                removed.add(key)
            continue
        if (watch := _WATCH.fullmatch(tail)) and (target := names.get(watch[2])):
            if target != key and times[target] == 1:
                removed.add(target)
            if "狙" in tail or "AWP" in tail:
                snipers.add(key)
            additions[key] = _count(watch[1])
            reason = "line-of-sight"
        elif only := _ONLY.fullmatch(tail):
            additions[key] = _count(only[1])
        elif hit[0] in ("A点", "B点", "A包点", "B包点") and (site := _SITE.fullmatch(tail)):
            additions[key] = _count(site[1])
        elif pickup := _PICKUP.fullmatch(tail):
            additions[key] = 1 if (pickup[1] or "").startswith("个") else _count(pickup[1])
        elif len(hit[0]) > 1 and (push := _PUSH.fullmatch(tail)):
            # 地名后直说“压了”通常指对手前压。已说“我压了”等己方主语不匹配。
            if phrase != word or push[1] or not re.fullmatch(r"[冲摸贴扑挤拉来]了[啊呀]?", tail):
                additions[key] = _count(push[1])
        elif len(hit[0]) > 1 and _SPEED.fullmatch(tail):
            additions[key] = None
        elif word != compact(spans[i]) and (extra := _MENTION.fullmatch(tail)):
            additions[key] = _count(extra[1]) if re.fullmatch(_PEOPLE, extra[1]) else None
            reason = "place-alias"
    for key in removed:
        calls.pop(key, None)
    for key, count in additions.items():
        if calls.get(key) is not None:
            continue
        if key not in calls and any(key in _SPECIFIC.get(k, ()) or k in _SPECIFIC.get(key, ()) for k in calls):
            continue
        calls[key] = count
    # 连报中只为已识别的一处狙击手加提示，不把枪线、武器数量或相邻指令转成新报点。
    snipers.intersection_update(calls)
    if len(snipers) == 1:
        row = dict(row, sniper_location=snipers.pop())
    result = _crossing(row, active, calls)
    if result is not row:
        return result
    updated = [dict(location=k, count=n) for k, n in calls.items()]
    if updated == row["calls"]:
        return row
    if not updated and reason == "turn-report":
        reason = "equipment-talk"
    return _change_calls(row, reason, updated)
