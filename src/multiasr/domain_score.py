"""整句声学候选排序。调用方只传本段录音的读法和声学分数。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

from .clauses import mentions, sound_places
from .domain_words import FLOORS, NAMES, SITES, Sentence, parse
from .lexicon import compact, cost, sounds, unit
from .phonetic_evidence import _near
from .short_voice import _change

# 每个模型家族总权重固定。相同模型多跑几次不能冒充不同模型达成一致。
_WEIGHT = {"q06": 1., "q17": 1., "ctc": .4, "original": .75}
_CLEAR = re.compile(r"快烟|反闪|丢烟|给烟|封烟|丢火|给闪|帮我扔|过点烟|给我丢|拿个烟|扔个闪")
_FLOOR = re.compile(rf"^B([一二])(?:是|室|十|失|还是)?((?:一?把)?(?:狙|大狙|鸟狙|步枪|AK|M四|M4))$")
_SITE = re.compile(r"^B(?:是|还是|有)((?:一?把)?(?:狙|大狙|鸟狙|步枪|AK|M四|M4))$")
_NUM = re.compile(r"^(?:[一二两三四五1-5]个|俩|仨)$")
_ORDINARY = re.compile(
    r"^[嗯呃哎哦啊]*(?:我[们要来在去]?|你们?|自己|去|搜|守|架|点|抢|站|压|帮|打掉|别去|给个|等我|没抢|没枪|不去|"
    r"不打|扔|捡|买|要不|想要|试试|下把|先去|可以|注意看|小心|没钱|没了|没事|拿枪|准备)")
_SHORT = re.compile(r"^(出|过|还有|一个|两个|俩|在|他在|对面|有)?(.{2})"
                    r"((?:[一二两三四五1-5]个|有一个|上一个|近点|打头的|上了|进了|出来了|到了|出了|有人|有狙|"
                    r"一把狙|走路|贴了|有脚步|一滴|狙|了|啊|的|狙一枪|把狙|还是狙|一个人|右手|左手|后|来人|来了|近点贴了)?)$")
_ALIASES = {"short_a": ("A小", "小道"), "b_tunnels": ("B通", "B洞"), "x_box": ("X箱", "叉箱"),
            "mid": ("中路", "匪口"), "long_doors": ("A门", "A口"), "a_ramp": ("A斜", "斜坡")}
_DIRECTIVE = re.compile(r"^(?:我|你|别|不|去|给|站|架|看|转|上|下|来|冲|打|跟|帮|守|等|抢|顶|搜|点|补|扔|小心|注意[AB])")


@dataclass(frozen=True)
class Reading:
    family: str
    text: str
    confidence: float = 1.


@dataclass(frozen=True)
class Option:
    sentence: Sentence
    score: float
    peak: float
    role: float
    support: float
    sources: int
    direct: int
    risk: float


@lru_cache(maxsize=2048)
def _similar(phone, ch):
    if ch == "A" and phone in ("ai", "ei", "yi", "a"):
        return 1.
    if ch == "X" and phone in ("cha", "ca", "xia", "x", "ta", "tai"):
        return 1. if phone in ("cha", "x") else .62
    if ch == "L" and phone in ("ai", "ei", "er", "el", "liang"):
        return .87
    return max(0., 1. - cost(phone, ch), _near(phone, ch))


def _repairs(sentence, peaks):
    """只改动一处地名，不补造数量、武器、动词。要求声学和读音都支持。"""
    text, repeats = unit(sentence.text)
    if (not peaks or sentence.calls or len(text) > 9
            or sentence.caution and not re.fullmatch(r"来[大小]把狙", text)
            or re.search(r"^(?:不要|别|好的|跳包|没事|加油|知道|站住|怎么|我|你|他打|准备|能上)", text)):
        return
    match = _SHORT.fullmatch(text)
    if not match or re.search(r"[要叫帮站去给让我你没捡抢扔别死掉]", match[2]) or _NUM.fullmatch(match[2]):
        return
    phones = sounds(match[2])
    if len(phones) != 2:
        return
    best = max(peaks, key=peaks.get)
    if peaks[best] < .28 or best in SITES | FLOORS:
        return
    for label in _ALIASES.get(best, [NAMES[best]]):
        if len(label) != 2:
            continue
        sims = [_similar(ph, ch) for ph, ch in zip(phones, label)]
        avg = sum(sims) / 2
        if avg < .52 or min(sims) < .08 and not (max(sims) > .84 and peaks[best] >= .68):
            continue
        left, right = match[1] or "", match[3]
        if not left and not right and repeats == 1 and avg < .65 and not (min(sims) >= .45 and peaks[best] >= .45):
            continue
        proposal = parse((left + label + right)*repeats)
        if len(proposal.calls) == 1 and proposal.calls[0][0] == best:
            yield proposal, avg


def _groups(readings):
    groups = defaultdict(list)
    for r in readings:
        if r.text and len(r.text) <= 128 and .2 <= r.confidence <= 1.:
            groups[r.family].append(r)
    return groups


def rank(readings, peaks, roles):
    groups = _groups(readings)
    total = sum(_WEIGHT[k] for k in groups)
    if not total:
        return []
    options = defaultdict(list)
    danger = 0.
    for family, group in groups.items():
        weight = _WEIGHT[family] / len(group) / total
        for r in group:
            s = parse(r.text)
            danger += weight * s.caution
            if s.calls:
                options[s.calls].append((s, family, weight, r.confidence, 1.))
            elif repairs := list(_repairs(s, peaks)):
                alt, sim = max(repairs, key=lambda a: a[1])
                options[alt.calls].append((alt, family, weight, r.confidence, .67*sim))
    ranked = []
    for calls, variants in options.items():
        direct = {f for _, f, _, _, sim in variants if sim == 1. and f in ("q06", "q17")}
        sources = {f for _, f, _, _, _ in variants if f in ("q06", "q17")}
        mass = sum(w*(.43+.57*p)*sim for s, f, w, p, sim in variants)
        peak = min(peaks.get(k, 0.) for k, n in calls)
        role = min(roles.get(k, 0.) for k, n in calls)
        sentence = max(variants, key=lambda v: (v[4] == 1., not v[0].caution, _WEIGHT[v[1]]*v[3]*v[4]))[0]
        score = 1.6*mass + 1.2*peak + .35*role + .18*(len(direct)+len(sources)) - .9*danger
        if sentence.kind not in ("place", "list"):
            score += .12
        ranked.append(Option(sentence, score, peak, role, mass, len(sources), len(direct), danger))
    return sorted(ranked, key=lambda q: -q.score)


def _accepted(best, readings):
    s = best.sentence
    if best.direct < 2 and (len(unit(s.text)[0]) > 9 or s.kind == "list"):
        return False
    if s.kind in ("place", "repeat") and any(
            _ORDINARY.match(unit(r.text)[0]) for r in readings if r.family == "original"):
        return False
    if s.kind == "place" and any(
            re.fullmatch(r"[嗯啊哦]+(?:行|对|对的|好的|可以|是的)", compact(r.text))
            for r in readings if r.family == "original"):
        return False
    if s.kind == "repeat" and any(
            unit(r.text)[1] > 1 and _DIRECTIVE.match(unit(r.text)[0]) for r in readings if r.family != "ctc"):
        return False
    if s.kind in ("repeat", "motion") and not best.direct:
        # 地点和动词都听不清时，不从纯近音同时推断两者。
        return False
    if s.kind == "correction" and not any(re.search(r"没有[，,。!！、]", v.text) for v in readings):
        return False
    if s.kind == "mixed":
        return best.direct == 2 and best.peak >= .3 and best.support >= .22 and best.risk < .35
    if s.kind == "warning":
        # 不带楼层的另一种读法同样要先说地点、后说小心。反向的指令不能确认该候选。
        order = re.compile(r"^(?:[烟火](?:雾|被)?(?:顶|冲|钻|穿|踩|压)了)+.{1,4}(?:小心|注意|当心)$")
        if order.fullmatch(compact(s.text)):
            return (best.direct == 2 and best.peak >= .4 and best.support >= .16 and
                    _support(readings, order.fullmatch, .7))
    if (s.kind == "place" and best.direct == 2 and best.peak >= .5 and best.support >= .37 and
            best.risk <= .52 and not any(
                re.search(r"给|扔|捡|买|别|快烟|不在|小心|注意|你|我|没人|有没|下包|死|掉|上不了|吗|先|拿",
                          compact(r.text)) for r in readings)):
        return True
    if not best.direct:
        if (s.kind == "count" and best.sources == 2 and best.peak >= .28 and best.role >= .25
                and best.support >= .28 and best.risk < .1 and len(s.calls) == 1):
            # 地点可以有近音，独立量词必须在两种模型中都能直接听到。
            count = re.search(r"[一二两三四五1-5]个$", compact(s.text))
            if count and _support(readings, lambda t: len(t) == 4 and t.endswith(count[0]), .75):
                return True
        return (best.sources == 2 and best.score >= 1.3 and best.peak >= .4 and
                best.risk < .2 and (best.role >= .15 or s.kind == "weapon"))
    if best.sources < 2 and (best.peak < .78 or best.role < .18 or best.support < .12):
        return False
    if best.risk > .32 or best.peak < .12:
        return False
    if s.kind in ("place", "repeat"):
        return (best.score >= 1.72 and best.direct == 2 and best.peak >= .36 and
                best.support >= .23 and best.risk < .18)
    if s.kind in ("weapon", "list"):
        return best.score >= 1.7 and best.direct == 2 and best.peak >= .32
    return best.score >= 1.50 and (best.direct == 2 or best.peak >= .7)


def _support(readings, condition, threshold=.45):
    groups = _groups(readings)
    return all(key in groups and sum(bool(condition(unit(x.text)[0])) for x in groups[key]) >=
               len(groups[key])*threshold for key in ("q06", "q17"))


def _repeated_exit(row, readings, peaks, roles, repeats=None):
    """快读“出某处了”时，动词和地名连音。只恢复重复的地点，动作和人数不作补全。"""
    if not peaks or row.get("refinement") or row.get("count_link"):
        return
    loc = max(peaks, key=peaks.get)
    if (loc not in NAMES or loc in FLOORS | SITES or peaks[loc] < .65 or roles.get(loc, 0.) < .22 or
            any(v > peaks[loc]/2 for k, v in peaks.items() if k != loc)):
        return
    label = NAMES[loc]
    if len(label) != 2:
        return
    heard, adapted = set(), set()
    rhythm = defaultdict(set)
    for r in readings:
        if r.family == "ctc" or r.confidence < .2:
            continue
        token, n = unit(r.text)
        if (_DIRECTIVE.match(token) or _ORDINARY.match(token) or
                re.search(r"[?？吗吧呢闪烟枪狙雷火跑买钱掉死]", r.text)):
            return
        if not 2 <= n <= 5 or not re.fullmatch(r".{3}了?", token):
            continue
        phones = sounds(token[:3])
        if len(phones) != 3:
            continue
        if r.family in ("q06", "q17") and r.confidence >= .45:
            rhythm[r.family].add(n)
        action, first, last = [_similar(p, ch) for p, ch in zip(phones, "出"+label)]
        if min(first, last) < .45 or first+last < 1.45:
            continue
        if r.family == "original" and action >= .5:
            heard.add(n)
        if r.family in ("q06", "q17") and (first+last >= 1.8 or label[0] == token[1]):
            adapted.add(n)
    # 两个编码器都在两个分离的时段检测到同一地名时，可以容忍复听的个别音节错误。
    # 原句仍须听到接近“出+地名”的读音，两条复听也必须读出相同次数的三音节片段。
    corroborated = (repeats or {}).get(loc, 0.) >= .45 and peaks[loc] >= .75
    overlap = heard & (adapted | (rhythm["q06"] & rhythm["q17"] if corroborated else set()))
    if len(overlap) == 1:
        n = overlap.pop()
        out = _update(row, "domain-repeat", "，".join([label]*n)+"。", ((loc, 0),))
        if corroborated:
            out["repeat_evidence"] = dict(occurrences=n, second_peak=round(repeats[loc], 3))
        return out


def _floor_warning(best, readings, peaks):
    """楼层的尾音可能与字母连读。只处理先说烟火被突破、再提醒地点的同一完整句子。"""
    sentence = best.sentence
    if (sentence.kind != "warning" or len(sentence.calls) != 1 or best.peak < .60 or
            not best.direct or best.role < .18 or best.support < .20):
        return False
    key, count = sentence.calls[0]
    if key not in FLOORS or count or any(v > best.peak / 3 for k, v in peaks.items() if k != key):
        return False
    exact = compact(sentence.text)
    name = NAMES[key]
    if not re.fullmatch(rf"(?:[烟火](?:雾|被)?(?:顶|冲|钻|穿|踩|压)了)+{name}(?:小心|注意|当心)", exact):
        return False
    reduced = exact.replace(name, "B")
    groups = _groups(readings)
    # 一支明确读出楼层，另一支只允许省掉楼层尾音。顺序、否定、提醒词或层数有分歧就保留原句。
    if not all(groups[k] for k in ("q06", "q17")):
        return False
    for k in ("q06", "q17"):
        if not all(compact(v.text) in (exact, reduced) for v in groups[k]):
            return False
    return (any(all(compact(v.text) == exact for v in groups[k]) for k in ("q06", "q17"))
            and any(compact(v.text) in (exact, reduced) for v in groups["original"])
            and not any(re.search(r"小心B|注意B|当心B|不是|不要|别去|[?？]", v.text)
                        or re.search(r"B[一二12]", compact(v.text)) and name not in compact(v.text)
                        for v in groups["original"]))


def _quantity_anchor(row, readings, peaks, roles):
    """短句的地名较弱时，先核实各条原始读法是否独立给出了相同的完整量词。"""
    if not peaks or row.get("refinement") or not 350 <= row.get("duration_ms", 0) <= 1600:
        return
    key = max(peaks, key=peaks.get)
    if (key not in NAMES or key in SITES | FLOORS or peaks[key] < .12 or roles.get(key, 0.) < .05
            or any(v * 8 >= peaks[key] for k, v in peaks.items() if k != key)):
        return
    groups = _groups(readings)
    required = ("original", "ctc", "q06", "q17")
    if not all(groups[k] for k in required):
        return
    words, endings = defaultdict(list), set()
    for family in required:
        for item in groups[family]:
            token = compact(item.text)
            if (not re.fullmatch(r"..[一二两三四五1-5]个", token) or parse(item.text).calls
                    or _ORDINARY.match(token) or re.search(r"吗|[?？]|捡|给|丢|扔|拿|买|叫|没|死|掉|自己", item.text)):
                return
            words[family].append(token[:2])
            endings.add(token[2:])
    if len(endings) != 1:
        return
    # 不能只凭“一个”补报。每支都要有两音节近音，且复听至少直接写出地名中的一个字。
    for label in _ALIASES.get(key, (NAMES[key],)):
        if len(label) != 2 or not any(s[0] == label[0] or s[1] == label[1]
                                     for k in ("q06", "q17") for s in words[k]):
            continue
        def near(word):
            phones = sounds(word)
            if len(phones) != 2:
                return False
            first, last = (_similar(ph, ch) for ph, ch in zip(phones, label))
            return min(first, last) >= .4 and first + last >= 1.15

        if all(any(near(s) for s in words[k]) for k in required):
            sentence = parse(label + next(iter(endings)))
            if sentence.kind == "count" and len(sentence.calls) == 1 and sentence.calls[0][0] == key:
                return _update(row, "domain-quantity", sentence.text, sentence.calls)


def _update(row, kind, text, calls, option=None):
    result = _change(row, kind, text, [dict(location=k, count=n or None) for k, n in calls])
    if row.get("refinement"):
        result["previous_refinement"] = row["refinement"]
    for key in ("prefix_candidates", "fused_candidate", "hint_location", "floor_candidate", "acoustic", "comparison"):
        result.pop(key, None)
    if option:
        result["domain"] = dict(score=round(option.score, 3), lexical=round(option.peak, 3),
                                support=round(option.support, 3), families=option.direct)
    if result["calls"] and re.search("脚步|走路", text):
        if places := sound_places(mentions(text), {c["location"] for c in result["calls"]}):
            result.update(sound_warning=True, sound_locations=places)
    if calls and "狙一枪" in text:
        result["damage_hint"] = True
    return result


def _recheck(row, readings, peaks):
    previous = row["calls"]
    if len(previous) != 1:
        return
    key = previous[0]["location"]
    if row.get("refinement") == "phonetic-report":
        # 目标词和道具名可同时存在，不能把“B门快烟”误当作有人。
        if _support(readings, _CLEAR.search):
            # 两种模型的整句一致且明确含有原地点时才换字幕，不拼接地点与道具。
            votes = Counter()
            for family in ("q06", "q17"):
                votes.update({compact(r.text) for r in readings if r.family == family
                              and r.confidence >= .2 and _CLEAR.search(compact(r.text))
                              and NAMES.get(key, "\0") in compact(r.text) and not parse(r.text).calls})
            agreed = [t for t, count in votes.items() if count == 2]
            text = agreed[0] if len(agreed) == 1 else row.get("raw_text") or row["text"]
            return _update(row, "domain-utility", text, ())
        if (key in SITES and row.get("comparison", {}).get("models") == 0 and
                peaks.get(key, 0.) < .4 and _support(readings, lambda t: not re.search(r"[AB]", t), .8) and
                not any(re.search(r"[AB]", compact(r.text)) for r in readings if r.family == "original")):
            return _update(row, "domain-review", row.get("raw_text") or row["text"], ())
    if previous[0].get("count") is not None:
        return
    # 地名由前级确定。只在当前录音反复出现独立的“有一”时补人数，单独 B一 不报数。
    token, repeats = unit(row["text"])
    if key in FLOORS and repeats >= 2 and token == NAMES[key] and peaks.get(key, 0.) >= .25:
        counted = re.compile(rf"B{token[1]}?有一个?")
        if (_support(readings, counted.fullmatch, .3) and
                any(unit(r.text)[1] >= 2 and counted.fullmatch(unit(r.text)[0]) for r in readings) and
                not any(re.search(r"有[两二三四五俩仨2-5]|有一[枪滴把颗]", compact(r.text)) for r in readings)):
            return _update(row, "domain-count", "，".join([NAMES[key]+"有一个"]*repeats)+"。", ((key, 1),))


def _floor_candidate(row, readings, peaks):
    if not (site := _SITE.fullmatch(unit(row["text"])[0])):
        return
    heard = set()
    for r in readings:
        if r.family in ("q06", "q17") and (m := _FLOOR.fullmatch(unit(r.text)[0])) and m[2] == site[1]:
            key = "b1" if m[1] == "一" else "b2"
            if peaks.get(key, 0.) >= .15:
                heard.add(key)
    if len(heard) == 1:
        key = heard.pop()
        return dict(row, weapon_candidate=dict(location=key, text=NAMES[key]+"是"+site[1]+"。"))


def _extend(row, readings, peaks, roles):
    """初选只取了半句时，允许两种模型一致的完整连报补全另一处。"""
    if (row.get("duration_ms", 0) < 1000 or row.get("movement") or row.get("count_link") or
            row.get("refinement") not in (None, "clause-report", "split-sites", "short-contact")):
        return
    prior = {c["location"]: c["count"] or 0 for c in row["calls"]}
    if len(prior) != 1 or set(prior) & SITES:
        return
    ranked = rank(readings, peaks, roles)
    if not ranked:
        return
    best = ranked[0]
    if (best.sentence.kind != "list" or best.direct != 2 or best.peak < .32 or
            best.support < .23 or best.risk > .24 or not _accepted(best, readings)):
        return
    if len(ranked) > 1 and best.score - ranked[1].score < .24:
        return
    # 先前确认的人数必须逐项相符。不得把“两个中门”与“A 小一个”从不同候选拼成一句。
    if not prior.items() <= set(best.sentence.calls):
        return
    return _update(row, "domain-report", best.sentence.text, best.sentence.calls, best)


def refine_speed(row, normal, faster, peaks, roles):
    """加速仅用来核对原速候选。不得仅凭变速音频新造地名或移植人数。"""
    if (row["calls"] or not 300 <= row.get("duration_ms", 0) <= 1600 or
            row.get("refinement") in ("number-review", "cutoff-review", "sand-conflict", "site-review",
                                      "bomb-sound", "pit-motion", "dark-motion")):
        return row
    changed = [v for v in faster if v.family in ("q06", "q17")]
    quick = [v for v in normal if v.family in ("original", "ctc")] + changed
    combined = [*normal, *changed]
    votes = rank(quick, peaks, roles)
    ranked = rank(combined, peaks, roles)
    if not votes or not ranked:
        return row
    best = ranked[0]
    s = best.sentence
    if (len(s.calls) != 1 or s.kind not in ("repeat", "motion", "count", "weapon")
            or best.direct != 2 or votes[0].direct != 2 or votes[0].sentence.calls != s.calls
            or best.peak < .4 or best.role < .25 or best.support < .26 or best.risk >= .15
            or len(ranked) > 1 and best.score - ranked[1].score < .24
            or not _accepted(best, combined) or not _accepted(votes[0], quick)):
        return row
    # 原速至少有一路直接读出了整组地点与人数。楼层和包点不互相借用量词。
    anchors = [v for v in normal if v.family in ("q06", "q17") and v.confidence >= .2
               and parse(v.text).calls == s.calls]
    if not anchors or any(_ORDINARY.match(compact(v.text)) for v in normal if v.family == "original"):
        return row
    key, count = s.calls[0]
    if count:
        if not any(re.search("个|人|名|俩|仨", compact(v.text)) for v in anchors):
            return row
        if any(o.direct and o.support > .1 and k == key and n != count
               for o in ranked[1:] for k, n in o.sentence.calls):
            return row
    return _update(row, "domain-speed", s.text, s.calls, best)


def refine_domain(row, readings, peaks, roles, repeats=None):
    """优先保留已有报点。复听程序不接收参考答案、位置、回合或说话人标签。"""
    if any(row.get(k) for k in ("side_reports", "enemy_down", "damage_hint", "prefix_candidates", "fused_candidate")):
        return row
    if row["calls"]:
        return _recheck(row, readings, peaks) or _extend(row, readings, peaks, roles) or row
    if row.get("movement") or row.get("sound_warning"):
        return row
    if row.get("refinement") in ("relative-door", "flash-side", "footsteps", "bomb-sound", "enemy-down"):
        return row
    if specific := _floor_candidate(row, readings, peaks):
        return specific
    scores = rank(readings, peaks, roles)
    if not scores or not (_accepted(scores[0], readings) or _floor_warning(scores[0], readings, peaks)):
        return (_repeated_exit(row, readings, peaks, roles, repeats) or
                _quantity_anchor(row, readings, peaks, roles) or row)
    best = scores[0]
    if len(scores) > 1 and scores[1].score > best.score - .24:
        return row
    return _update(row, "domain-report", best.sentence.text, best.sentence.calls, best)
