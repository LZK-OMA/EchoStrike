"""长句中按停顿复听，声音与原字幕分开保留，不另造一行语音或修改说话时间。"""
from collections import Counter
import re

import numpy as np

from .clauses import _SPECIFIC, mentions, sound_places
from .domain_score import _accepted, _update, rank
from .domain_words import SITES, TACTICAL, normalize, parse
from .lexicon import compact

# 有停顿不等于一句话说完了。例如“帮我看一下，A 大”和“中路一个，烟”。
_PENDING = re.compile(
    r"(?:守|注意|看|补|架|扔|封|盯|转|小心|搜|清|站|压|去|抢|控|占|给|蹲|冲|扔烟|帮我|帮下|打|顶|出|卡|别)"
    r"(?:住|一下|着|下|一眼|一个|个|一颗|好|一手|一下子)?$"
    r"|(?:可能|好像|没有|来|你们?|我们?|自己|帮|看的是|在|到|注意点|给我|或者|别管|准备|等下|等|人吗|往|还是|"
    r"不是|别去|我给个|是不是|不确定|要不要|是我|后面是|不知道|别打|等我|打算)$")
_WITHDRAW = re.compile(
    r"^(?:都|他|那边|那里|好像|可能|这边|暂时|应该|这个|里面|已经)?"
    r"(?:没有|没[人听看见去有出上了脚动]|空了|掉了|死了|不在|不是|上不了|有没|几个|能上|还有吗|"
    r"是我|是你|是队友|清了|清空|是自己|吗|呢|我在|死人|是咱们|给一下|没准|来个|有个[烟闪火雷])")
_NOUN = re.compile(r"^(?:(?:一|两|二|三)?[个颗把])?(?:高|快|反|过点)?(?:烟|闪|雷|道具|火|枪|身位|位置|包|武器|双架|炸雷)")
_COMMAND = re.compile(r"^(?:我|你|队友|咱|给|帮|守|看|抢|别|转|要|谁|来|扔|丢|打|换|站|能|小心|下包|补|快|注意|开局|先|去|回防|架|提|清|叫|往|直接)")
_CONFLICT = {"disputed", "withdrawn", "uncertain", "order", "question", "flash", "site"}
_PROTECTED = ("side_reports", "enemy_down", "movement", "damage_hint", "count_link", "prefix_candidates",
              "fused_candidate", "weapon_candidate", "dialogue", "sound_warning")


def boundaries(wave):
    """只处理 1 至 9 秒、16 kHz 的单声道语音。返回相对本段开头的毫秒区间。"""
    if not 16000 <= len(wave) <= 144000:
        return []
    frames = wave[:len(wave)//160*160].astype(float).reshape(-1, 160)
    db = 10*np.log10(np.maximum(np.square(frames).mean(1), 1e-11))
    loud = float(np.percentile(db, 91))
    if loud < -59:
        return []
    quiet = db < max(loud-27, -68)
    quiet[1:-1] |= quiet[:-2] & quiet[2:]
    active = db > max(loud-19, -64)
    intervals = np.where(np.diff(np.r_[0, quiet.astype(int), 0]))[0].reshape(-1, 2)
    choices = []
    for a, b in intervals:
        if b-a < 7 or a < 21 or len(db)-b < 21:
            continue
        if min(active[max(0, a-45):a].sum(), active[b:b+45].sum()) >= 9:
            choices.append((b-a, (a+b)//2))
    cuts = [0, len(db)]
    for _, mid in sorted(choices, reverse=True):
        left = max(c for c in cuts if c < mid)
        right = min(c for c in cuts if c > mid)
        # 两侧都要有足够的有效语音。最多四段，控制超长停顿和噪声带来的复听成本。
        if min(mid-left, right-mid) < 31 or min(active[left:mid].sum(), active[mid:right].sum()) < 14:
            continue
        cuts.append(mid)
        if len(cuts) == 5:
            break
    if len(cuts) == 2:
        return []
    cuts.sort()
    return [(int(a)*10, int(b)*10 if b < len(db) else len(wave)//16) for a, b in zip(cuts, cuts[1:])]


def eligible(row):
    """保护已确定方向、指代、伤害、关联和阵营条件的片段。"""
    return (not any(row.get(k) for k in _PROTECTED)
            and row.get("refinement") not in ("relative-door", "footsteps", "enemy-down", "flash-side",
                                               "domain-utility", "tentative", "domain-review", "head-down",
                                               "sniper-action", "sniper-hold")
            and not any(c["location"] in SITES for c in row["calls"]))


def _main(readings):
    # 同一模型产生的多条备选只共享一票。
    counts = Counter(v.family for v in readings if v.family in ("q06", "q17"))
    voices = Counter()
    for v in readings:
        if v.family in counts and v.confidence >= .2:
            voices[compact(v.text)] += v.confidence / counts[v.family]
    return max(voices, key=voices.get, default="")


def _option(obs, whole, context):
    values = rank(obs.readings, obs.peaks, obs.roles)
    if not values:
        return
    best = values[0]
    s = best.sentence
    if (not best.direct or best.peak < .32 or best.risk >= .2 or best.support < .24
            or len(values) > 1 and best.score-values[1].score < .24 or set(dict(s.calls)) & SITES):
        return
    if best.direct == 2 and s.kind in ("motion", "repeat", "count", "weapon", "place", "mixed", "list"):
        return best if _accepted(best, obs.readings) else None
    # 连读时，有时一种模型仅在局部认清，另一种只在整句认清。
    # 两者都必须直接给出同一处地点。已报人数也要在两路中各自有依据。
    if (len(s.calls) != 1 or s.kind not in ("repeat", "count", "motion", "weapon", "warning")
            or best.peak < .4 or best.role < .3 or best.support < .28):
        return
    key, count = s.calls[0]
    if whole.peaks.get(key, 0.) < .6:
        return
    local = {v.family for v in obs.readings if v.family in ("q06", "q17")
             and v.confidence >= .35 and parse(v.text).calls == s.calls}
    other = {family for family, p in context if p.place == key and family in ("q06", "q17")
             and p.kind in ("contact", "bare", "weapon") and (not count or count == p.count)}
    if local and any(family not in local for family in other):
        return best


def _separate_turn(key, before, following):
    """邻句本身已说完整且另有主语或目标，不能只凭停顿推断新报点。"""
    if bool(before) == bool(following):
        return False
    adjacent = before or following
    if re.fullmatch(r"(?:我(?:先)?(?:退了|走了|没钱了|换弹了|没子弹了)|(?:先)?(?:安静|闭麦|别说话))", adjacent):
        return True
    if following and re.match(r"^(?:先)?(?:别说话|安静|闭麦)(?:让|听|等|别)", following):
        return True
    if not (re.fullmatch(r"我.{2,}(?:吧|了)", before)
            or re.match(r"^那?(?:当心|注意|小心)", following)):
        return False
    if re.search(r"狙|枪|捡|死|掉|给我|谁|吗|还是|可能|是不是|要不要|有没|不去", adjacent):
        return False
    parts = mentions(normalize(adjacent))
    if len(parts) != 1:
        return False
    other = parts[0]
    return ((other.kind == "order" or other.kind == "question" and adjacent.endswith("吧"))
            and other.place != key and other.place not in _SPECIFIC.get(key, ())
            and key not in _SPECIFIC.get(other.place, ()))


def _supported(sentence, before, following, context, allow_bare, independent=False):
    plain = sentence.kind == "place"
    if _PENDING.search(before) and not re.search(r"脚步(?:声)?是我(?:们)?$", before):
        if (not TACTICAL.search(sentence.text) or re.search(r"(?:在|去|看|小心|别|注意|守|站|盯|我|给)$", before)):
            return False
    if _WITHDRAW.match(following):
        return False
    if _NOUN.match(following) and sentence.kind in ("count", "place", "weapon", "repeat"):
        return False
    if plain and not independent and (not allow_bare or _COMMAND.match(before) or _COMMAND.match(following)):
        return False
    if sentence.kind == "weapon" and re.search(r"枪|捡|拿|扔|给|丢|换|买|有钱|保枪|发把", before+following):
        return False
    places = set(dict(sentence.calls))
    # 任一完整转写明确把这一处归为否定、指令或疑问时，局部地名不能单独推翻它。
    seen = set()
    for part in context:
        if part.place in places and part.kind in _CONFLICT:
            return False
        if part.kind in ("contact", "bare", "weapon"):
            seen.add(part.place)
    return not plain or independent or places <= seen


def _overlapping(keys, added):
    # 大范围紧跟具体地名一般是同一批人。独立说出两处人数才可以据此追加。
    return any(k in _SPECIFIC.get(a, ()) for a in keys if not keys[a] for k in added)


def extend_segments(row, original, whole, spans):
    """局部证据可以补独立的报点，不能改写原有数量。任一冲突都保留原判断。"""
    if len(spans) < 2 or not eligible(row):
        return row
    previous = 0
    for start, end, _ in spans:
        if start < previous or end <= start or end > row.get("duration_ms", end) + 1:
            return row
        previous = end
    texts = {("initial", row["text"]), ("q06", original.get("q06-terms", "")),
             ("q17", original.get("q17-team", ""))}
    texts.update((r.family, r.text) for r in whole.readings if r.family != "ctc" and r.confidence >= .35)
    scoped = [(family, m) for family, t in sorted(texts) if t for m in mentions(normalize(t))]
    context = [m for _, m in scoped]
    cues = ["", *(_main(obs.readings) for _, _, obs in spans), ""]
    options = [_option(obs, whole, scoped) for _, _, obs in spans]
    known = {c["location"]: c["count"] or 0 for c in row["calls"]}
    if len(known) != len(row["calls"]):
        return row
    distinct = {k for o in options if o for k, _ in o.sentence.calls}
    evidence = []
    for j, ((start, end, _), best) in enumerate(zip(spans, options, strict=True)):
        if not best:
            continue
        bare = bool(known) or (len(distinct) >= 2 and all(options))
        independent = False
        if best.sentence.kind == "place":
            key, _ = best.sentence.calls[0]
            # 孤立的“地名 + 狙”可能描述架枪方向，不能单独证明相邻处另有一人。
            after_weapon = j and options[j-1] and options[j-1].sentence.kind == "weapon"
            if after_weapon and not row["calls"]:
                continue
            if (not after_weapon and best.peak >= .5 and best.role >= .3 and best.support >= .42
                    and whole.peaks.get(key, 0.) >= .6
                    and len({f for f, p in scoped if p.place == key and f != "initial"}) == 2):
                bare |= len(distinct) >= 2
                independent = (not any(p.count for p in context if p.place == key)
                               and _separate_turn(key, cues[j], cues[j+2]))
        if not _supported(best.sentence, cues[j], cues[j+2], context, bare, independent):
            continue
        fresh = dict(best.sentence.calls)
        if any(k in known and n and known[k] != n for k, n in fresh.items()):
            return row
        if _overlapping(known, fresh) or _overlapping(fresh, known):
            continue
        new = [k for k in fresh if k not in known]
        if not new:
            continue
        known.update({k: fresh[k] for k in new})
        evidence.append(dict(start_ms=start, end_ms=end, text=best.sentence.text, locations=new,
                             lexical=round(best.peak, 3), support=round(best.support, 3)))
    if not evidence or len(known) > 3 or sum(n or 1 for n in known.values()) > 5:
        return row
    out = _update(row, "domain-segments", row["text"], known.items())
    if "before_text" in row:
        out["before_text"] = row["before_text"]
        out["before_calls"] = row["before_calls"]
    out["segment_evidence"] = evidence
    warnings = set(out.get("sound_locations", ()))
    for item in evidence:
        warnings.update(sound_places(mentions(item["text"]), item["locations"]))
    if warnings:
        out.update(sound_warning=True, sound_locations=sorted(warnings))
    return out
