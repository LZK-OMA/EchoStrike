"""极短语音的保守补听。发音评分与整句角色来自同一声学编码器，不按独立票计数。"""
import re
from collections import defaultdict
from difflib import SequenceMatcher

from .clauses import _DIGIT, _PEOPLE, landmarks
from .domain_words import FLOORS, NAMES, SITES
from .lexicon import compact, cost, sounds
from .short_voice import _change
from .team_terms import _movement


_COUNT = re.compile(rf"({_PEOPLE})")
_PASS = re.compile(rf"(?:B过了|过B了?)({_PEOPLE})")
_MATCH_ACT = re.compile(r"[压顶冲摸贴扑挤拉]了")
_PLAIN = re.compile(r"[我你他她咱谁是别让能给去没不吗呢啊吧了的这那有看拿扔丢帮抢打买先走好对]")
_SINGLE = re.compile(r"([你比必毕币逼B])就(?:剩|有)?([一两二三四五1-5])(?:个人?|人)?")
_HIDE = re.compile(r"(他|那|这)应该是?[多躲]在?(.{2,4}?)了?")


def _number(word):
    return int(word[0].translate(_DIGIT))


def _match(word, name, *, exact=False):
    """两个音节至少一个同音，或两处都只差声母或韵母。"""
    phones = sounds(word)
    if len(name) != len(phones) or len(phones) != 2:
        return False
    diff = [cost(phone, ch) for phone, ch in zip(phones, name, strict=True)]
    if exact:
        return max(diff) == 0
    return min(diff) == 0 or max(diff) <= .5


def _repeated(token, names, readings):
    """连报中的人数必须两次听到。复听还须在同一个短语中找齐地点和人数。"""
    numbers = _COUNT.findall(token)
    if not 2 <= len(numbers) <= 4 or len(set(numbers)) != 1:
        return
    pieces = _COUNT.split(token)[::2]
    if pieces[-1] or any(not 1 <= len(p) <= 3 or _PLAIN.search(p) for p in pieces[:-1]):
        return
    for name in names:
        if len(name) != 2:
            continue
        votes = sum(any(m.start() >= 2 and m[1] == numbers[0] and
                        _match(t[m.start()-2:m.start()], name, exact=True)
                        for m in _COUNT.finditer(t)) for t in readings)
        if votes >= 2:
            return name + numbers[0], _number(numbers[0])


def _decode(token, question, key, peak, role, readings):
    names = [w for w, k in landmarks()[0].items() if k == key and len(w) == 2]
    if key not in SITES | FLOORS and peak >= .9 and (hide := _HIDE.fullmatch(token)):
        # “躲”和“多”可能同音。只有变速复听一致支持“躲”才覆盖自动问号。
        if hide[2] in names and sum("躲" + hide[2] in r for r in readings) >= 3:
            return token.replace("多", "躲", 1), 1
    if question:
        return
    if key == "site_b" and peak >= .85 and role >= .65 and (one := _SINGLE.fullmatch(token)):
        if one[1] != "你" or sum(r.startswith(("毕", "比", "必", "币", "B")) for r in readings) >= 2:
            return "B" + token[1:], _number(one[2])
    if key in SITES | FLOORS:
        return
    if peak >= .55 and role >= .5 and (pair := _repeated(token, names, readings)):
        return pair
    if (peak < .7 or role < .3 or len(token) not in (2, 3) or _PLAIN.search(token)
            or any(ch.isdigit() for ch in token) or landmarks()[1].search(token)):
        return
    # 三音节只允许一个很短的起声，保留末尾两个音节作比较。
    if len(token) == 3 and (peak < .9 or role < .5 or token[0] not in "呃嗯哎诶可"):
        return
    for name in names:
        if _match(token[-2:], name):
            return name, None


def _crossing(row, token, measurement, ctc):
    # “过”字本身与字母近音都要保留。变速下再次听到同一个数量，
    # 并由第二种编码器支持该数量，才说明过点人数，不能据此标占点。
    if (not re.fullmatch(r"[比毕必币逼B]过[了的这那一两二三四五1-5]{1,2}个", token)
            or measurement.peaks.get("site_b", 0.) < .6):
        return
    def readings(group):
        return {m[1]: compact(v.text) for v in group if v.family in ("q06", "q17")
                and v.confidence >= .4 and (m := _PASS.fullmatch(compact(v.text)))}

    normal = readings(measurement.readings)
    fast = readings(measurement.faster)
    both = normal.keys() & fast.keys()
    if len(both) != 1:
        return
    number = next(iter(both))
    if any(number in t and "过" in t for t in ctc):
        result = _movement(row, normal[number], uncertain=True)
        result["movement"].update(count=_number(number), inferred=True)
        return result


def _agreement(row, token, measurement):
    """多个同源解码器仍只算一个模型家族。复听要同时保留原句的动作或指令。"""
    if not re.fullmatch(r".{2}(?:压|顶|冲|摸|贴|扑|挤|拉)了", token) and not (
            re.match(r"^[AB].{0,3}[G狙]", token) and "再" in token):
        return
    if _PLAIN.search(token[:2]):
        return
    names, pattern = landmarks()
    votes = defaultdict(list)
    for r in measurement.readings:
        if r.family not in ("q06", "q17") or r.confidence < .55:
            continue
        s = compact(r.text)
        start = pattern.match(s)
        if not start or len(start[0]) < 2:
            continue
        name, suffix = start[0], s[start.end():]
        key = names[name]
        if key in SITES or key not in NAMES:
            continue
        if len(token) == 4 and suffix == token[2:] and _MATCH_ACT.fullmatch(suffix):
            # 原文已有可识别的地名时，交给完整话轮规则，不能覆盖原有地点。
            if (name == token[:2] or pattern.search(token[:2]) or not _match(token[:2], name)
                    or measurement.peaks.get(key, 0.) < .3):
                continue
        elif (re.match(r"^狙(?:[AB][一二12]?)?再", suffix) and token.startswith(name[0])
              and re.match(r"^[AB].{0,3}[G狙]", token) and "再" in token):
            if measurement.peaks.get(key, 0.) < .65 or measurement.roles.get(key, 0.) < .55:
                continue
        else:
            continue
        votes[key].append((r.family, s))
    if len(votes) != 1:
        return
    key, hits = next(iter(votes.items()))
    if {family for family, _ in hits} != {"q06", "q17"} or len(hits) < 3:
        return
    # 只选实际解码结果，保留其余分句，不能把调队友的人数移到狙击手身上。
    caption = max((s for _, s in hits), key=lambda s: SequenceMatcher(None, token, s).ratio())
    return _change(row, "decoder-agreement", caption, [dict(location=key, count=None)])


def hear_phrase(row, measurement):
    """只补没有结论的原始语音，不推翻明确报点、已有纠错或道具提示。"""
    peaks, roles = measurement.ctc_peaks, measurement.ctc_roles
    if (not peaks or not roles or row["calls"] or row.get("refinement")
            or not 0 < row.get("duration_ms", 0) <= 1800 or row.get("side_reports")
            or row.get("movement") or row.get("sound_warning") or row.get("damage_hint")
            or row.get("enemy_down") or row.get("prefix_candidates") or row.get("fused_candidate")
            or not row["text"] or row.get("raw_text") != row["text"]):
        return row
    token = compact(row["text"])
    question = re.search("[？?]", row["text"])
    variants = [compact(r.text) for r in measurement.readings if r.family == "ctc"]
    if not question:
        correction = _crossing(row, token, measurement, variants) or _agreement(row, token, measurement)
        if correction:
            return correction
    key, *others = sorted(peaks, key=peaks.get, reverse=True)
    peak, role = peaks[key], roles.get(key, 0.)
    second = peaks[others[0]] if others else 0.
    if key not in NAMES or not (peak >= .55 and peak - second >= .3 and 0 <= role <= 1):
        return row
    decoded = _decode(token, question, key, peak, role, variants)
    if not decoded:
        return row
    caption, count = decoded
    out = _change(row, "phonetic-place", caption, [dict(location=key, count=count)])
    return dict(out, phonetic_support=dict(lexical=round(peak, 3), role=round(role, 3)))
