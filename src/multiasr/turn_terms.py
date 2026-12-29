"""在多模型解码后解释沙二短句。只读当句转写和既有语义，不看地图或玩家身份。"""
import re
from collections import Counter

from .clauses import _DIGIT, _PEOPLE, _SPECIFIC, landmarks
from .lexicon import compact
from .short_voice import _change
from .team_terms import _movement


# 只接受说完的动作或明确数量。“干拉”“反清”单独出现时也可能是指令。
_ACT = r"(?:干拉|拉|冲|摸|钻|压|前顶|顶|挤|跳|探|扑|绕|跑)"
_MOTION = re.compile(
    rf"(?:已经|直接|一起|偷偷|静步)?{_ACT}(?:出|过|进|上|下)(?:来|去)"
    rf"(?:了?({_PEOPLE})了?|了)[啊呀啦]?$")
_WOUND = r"(?:大残|半血|残血|一滴(?:血)?|丝血|红血)"
_STATE = re.compile(
    rf"(?:那个(?:人)?|他)?{_WOUND}(?:的|了)?[啊呀]?|被(?:前顶|反清)了|"
    r"(?:有人|对面|他们?)在?(?:往前顶|干拉|前顶)(?:了|出来了)?|爆头线有狙")
_PERSON = re.compile(rf"(?:还)?有个(?:人(?:在(?:蹲|架|偷|摸))?|{_WOUND}的?|拿(?:大狙|鸟狙|狙|AWP)的)")
_SELF = re.compile(r"(?:在架|架狙|干拉|前顶|摸过来|大残|半血|残血|一滴|静步)的?是(?:我|我们|队友|自己人)")
_ENEMIES = re.compile(r"^(?:敌人|对面|他们?)(?:从|在)?")
_PREFIX = re.compile(r"(?:你们?|我们?|咱们?|队友|自己人|先别|别|谁|帮我|去|小心|让他|给我|要不|如果|准备)$")
_OWNER = re.compile(r"(?:是|的是)(?:我|我们|队友|自己人)[呢啊呀]?$")
_BREAK = re.compile(r"[,，。.!！、；;…]+")
_CLAUSE = re.compile(r"[^,，。.!！、；;…?？]+[?？]?")
_REPLY = re.compile(r"[嗯呃哦啊哎诶]*(?:[你我他她]们?|自己|这个|那个|是的|对的?|好[的吧]?|可以)[啊呀呢嘛吧哦]?")


def _weak_reply(row, raw):
    """很短的应答或代词不能仅凭弱近音变成一个地名。明确报数和重复提醒另有证据。"""
    if (row.get("refinement") != "domain-report" or row.get("before_calls")
            or len(row["calls"]) != 1 or row["calls"][0]["count"] is not None
            or row.get("damage_hint") or row.get("sound_warning") or row.get("segment_evidence")
            or not _REPLY.fullmatch(compact(raw)) or compact(row.get("before_text", "")) != compact(raw)):
        return False
    # 与只报地名时使用的声学判据一致。保留说话人本来的读法，候选仍能复查。
    return (row.get("domain", {}).get("lexical", 1.) < .5
            and landmarks()[0].get(compact(row["text"])) == row["calls"][0]["location"])


def _contact(tail):
    if match := _MOTION.fullmatch(tail):
        return True, int(match[1][0].translate(_DIGIT)) if match[1] else None
    if _PERSON.fullmatch(tail):
        return True, 1
    return bool(_STATE.fullmatch(tail)), None


def _actions(row):
    """按完整分句补动作，不从武器、道具、血量或同一句其他地点搬人数。"""
    if (row.get("refinement") not in (None, "clause-report", "domain-report")
            or row.get("sound_warning") or row.get("damage_hint") or row.get("hint_location")):
        return row
    names, pattern = landmarks()
    spans = [s for s in _CLAUSE.findall(row["text"]) if s.strip()]
    words = [compact(s) for s in spans]
    raw = compact(row.get("raw_text") or "")
    calls = {c["location"]: c["count"] for c in row["calls"]}
    if len(calls) != len(row["calls"]):
        return row
    # 对同一地点的复述或改口仍交给前一阶段处理。
    times = Counter(names[a[0]] for s in words for a in pattern.finditer(s))
    for i, word in enumerate(words):
        if spans[i].endswith(("?", "？")):
            continue
        if (i and not spans[i-1].endswith(("?", "？"))
                and _PREFIX.search(words[i-1]) and not _OWNER.search(words[i-1])):
            continue
        following = words[i+1] if i+1 < len(words) else ""
        if re.match(r"^(?:不对|吗|没有|不是)", following):
            continue
        if following.startswith("我在") and not pattern.search(following):
            continue
        phrase = _ENEMIES.sub("", word)
        hit = pattern.match(phrase)
        if not hit or len(hit[0]) == 1:
            continue
        key, tail = names[hit[0]], phrase[hit.end():]
        if times[key] != 1 or key in ("home", "short_b"):
            continue
        if _SELF.fullmatch(tail) or _OWNER.fullmatch(following):
            if calls.get(key) is None:
                calls.pop(key, None)
            continue
        present, n = _contact(_ENEMIES.sub("", tail))
        if not present or calls.get(key) is not None:
            continue
        if n and word not in raw:
            continue
        if key not in calls and any(key in _SPECIFIC.get(p, ()) or p in _SPECIFIC.get(key, ()) for p in calls):
            continue
        calls[key] = n
    updated = [dict(location=k, count=n) for k, n in calls.items()]
    if updated == row["calls"]:
        return row
    result = _change(row, "turn-report" if updated else "own-turn", row["text"], updated)
    if row.get("refinement"):
        result["previous_refinement"] = row["refinement"]
    return result


def resolve_turn(row):
    """按完整话轮解释省略的主语和方向，保留原声转写及已明确的人数。"""
    text = row["text"]
    if (not text or row.get("movement") or row.get("side_reports")
            or row.get("count_link") or row.get("enemy_down") or row.get("dialogue")
            or row.get("floor_candidate")):
        return row
    # 纠错如果吞掉了原句中的己方主语、否定或问号，不再从删短的文本补敌情。
    raw = row.get("raw_text") or ""
    if _weak_reply(row, raw):
        return dict(_change(row, "domain-review", raw, []), previous_refinement="domain-report")
    if (raw != text and (("?" in raw or "？" in raw) and not re.search(r"[?？]", text)
                         or any(w in raw and w not in text for w in ("我", "队友", "我们", "没", "别", "不")))):
        return row
    action = _actions(row)
    if (action is not row or "?" in text or "？" in text
            or any(c["count"] is not None for c in row["calls"])):
        return action
    token = compact(text)
    kind = row.get("refinement")
    if (not row["calls"] and kind in (None, "pit-motion")
            and re.fullmatch(r"(?:下|进)大?坑了[啊呀]?", token)):
        out = _change(row, "pit-entry", text, [dict(location="pit", count=None)])
        out.pop("hint_location", None)
        return out
    # 过 B 和 B 过了表达相同的穿越方向，不等于 B 点已经有人。
    if (re.fullmatch(r"B过了(?:B?过了){0,2}[啊呀]?", token)
            and all(c["location"] == "site_b" for c in row["calls"])):
        return _movement(row, text)
    # 游戏内简短过点提醒容易将字母 B 听作“你”。仅解释独立短句，
    # 不替换问句、带下文的指令或已有其他位置的报点，保留原始读法。
    if (not row["calls"] and kind is None and 0 < row.get("duration_ms", 0) <= 2400
            and re.fullmatch(r"你过了(?:[你B]?过了){0,2}", token)
            and compact(raw) == token):
        out = _movement(row, text.replace("你", "B"), uncertain=True)
        out["movement"]["inferred"] = True
        return out

    # 已经认出一处狙击手。停顿后的第二个独立地名可以是另一处提醒。
    # 没有停顿、存在修饰成分或从大范围缩小到具体点时不补第二处。
    if ("狙" not in text or kind == "sniper-pair"
            or (not row["calls"] and (kind or compact(raw) != token))
            or (kind and kind.endswith("-review"))):
        return row
    parts = [compact(s) for s in _BREAK.split(text) if s.strip()]
    if len(parts) != 2 or not (head := re.fullmatch(r"(.+?)有?(?:大狙|鸟狙|狙击手|狙)", parts[0])):
        return row
    names = landmarks()[0]
    first, second = names.get(head[1]), names.get(parts[1])
    if (not first or not second or first == second or len(parts[1]) < 2
            or {first, second} & {"home", "short_b", "site_a", "site_b"}
            or second in _SPECIFIC.get(first, ()) or first in _SPECIFIC.get(second, ())
            or [c["location"] for c in row["calls"]] not in ([], [first], [first, second])):
        return row
    out = _change(row, "sniper-pair", text, [dict(location=k, count=None) for k in (first, second)])
    return dict(out, sniper_location=first)
