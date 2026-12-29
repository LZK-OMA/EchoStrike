"""Resolve a weak place prefix against a completed teammate report.

The current recording must already contain the candidate. Peers can only
confirm a place, not contribute a count, action, or the rest of a sentence.
"""
import re
from collections import defaultdict

from .clauses import _DIGIT, landmarks
from .lexicon import compact, sounds
from .short_voice import _change
from .voice_frames import align

# Short, unambiguous anchors. A single site letter, direction or number
# by itself cannot disambiguate a clipped leading syllable.
_PLACES = ("A大", "A小", "小道", "A门", "B门", "中门", "中路", "中远", "暗道", "警家",
           "匪家", "沙地", "蓝箱", "蓝车", "大坑", "斜坡", "X箱", "B通", "油桶", "大箱")
_HIT = re.compile(r"^(.{0,4}?)(一滴|残血|狙一枪(?:了|的))")
_FOLLOW = re.compile(r"^.{2,5}?([小大])([一两二三四五1-5])个(?:人|两?[句狙]|了|啊|的)*$")
_CANCEL = re.compile(r"^(?:你|我|别|帮|让|叫|先|去|打|买|来|听说|可能|感觉|他问|要不|如果|没|不|再来)|[吗么嘛]$")
_STILL = re.compile(r"^(?:对面|敌人|他|人)?还在[吗么嘛]$")
_REPLY = re.compile(r"^(?:嗯|他|人)?还在(?:啊|呢)?$")
_FAST_LONG = re.compile(r"^[啊哎呃唉]*大[锤吹槌]子[啊呀哎]?(?:他们?|对面)?(?:来[的得]?)?(?:很|好|太|真)快[了啊呀]?$")
_SPEED = re.compile(r"^(?:他们?|对面)(?:来|冲|推|出|摸|上)[得的](?:很|好|太|真)快[了啊呀]?$")
_CAR = re.compile(r"^(?:各位|可谓|车为)(打头的|一滴|残了|右手|左手|蹲着|有狙|有脚步)$")


def needs_prefix(row):
    if row["calls"] or row.get("refinement") or not 520 <= row["duration_ms"] <= 4500:
        return False
    token = compact(row["text"])
    return bool((_HIT.match(token) or _FOLLOW.fullmatch(token)) and not _CANCEL.search(token))


def _mass(views, label, tail):
    # Restrict alignment to the beginning of a sentence. Each phone needs
    # a distinct CTC frame. An isolated later place cannot cover this prefix.
    target = label.replace("X", "插") + tail
    for v in views:
        yield align(v["frames"][:4*len(target)+2], target)


def _contact(row, pair, views):
    text = row["text"]
    word = compact(text)
    names = landmarks()[0]
    if hit := _HIT.match(word):
        head, action = hit.groups()
        if action.startswith("狙"):
            # One speaker can pronounce the final 枪 as 下. Require a
            # completed action in the selected text, not an instruction.
            if not all(re.match(r"^.{1,4}?狙一[枪下]", w) for w in pair):
                return
            tail = "狙一枪"
        else:
            if not all(action in w[:6] for w in pair):
                return
            tail = action
        if not any(len(w.split(tail, 1)[0]) >= 2 for w in pair if tail in w):
            return
        span = re.search(r"一滴|残血|狙一枪", text)
        if not span or "?" in text[:span.end()] or "？" in text[:span.end()]:
            return
        for label in _PLACES:
            # Require two separate syllables before the damage word and
            # an intact reading of the action on this same time axis.
            paths = list(_mass(views, label, tail))
            if tail == "狙一枪":
                if not head or not any(sounds(label)[-1] in sounds(t)[:3] for t in pair):
                    continue
                good = any(a >= .065 and b >= .2 and c >= .45 and d >= .5 and e >= .10
                           for a,b,c,d,e in paths)
            else:
                good = sum(min(p[:2]) >= .06 and min(p[2:]) >= .55 for p in paths) >= 2
            if good:
                yield dict(location=names[label], text=label+text[span.start():],
                           calls=[dict(location=names[label], count=None)], damage=tail == "狙一枪")
    elif last := _FOLLOW.fullmatch(word):
        # Require the same second landmark and classifier in both raw
        # readings, plus a separate letter vowel and a second place in audio.
        matches = [_FOLLOW.fullmatch(t) for t in pair]
        if not all(m and m.groups() == last.groups() for m in matches):
            return
        suffix, qty = last.groups()
        second = "A"+suffix
        number = int(qty.translate(_DIGIT))
        tail = second + (qty if qty == "两" else "一二三四五"[number-1]) + "个"
        for label in _PLACES:
            if names[label] == names[second] or not all(sounds(t)[0] == sounds(label.replace("X", "插"))[0]
                                                        for t in pair):
                continue
            hits = sum(min(p[:2]) >= .06 and p[2] >= .3 and p[3] >= .06 and min(p[4:]) >= .55
                       for p in _mass(views, label, tail))
            if hits >= 2 and (end := re.search(suffix+qty+"个", text)):
                yield dict(location=names[label], text=label+"，A"+text[end.start():],
                           calls=[dict(location=names[label], count=None),
                                  dict(location=names[second], count=number)], damage=False)


def prefix_candidate(row, evidence, views):
    pair = [compact(evidence.get(key, "")) for key in ("q06-terms", "q17-team")]
    if not all(pair) or any(_CANCEL.search(t) for t in pair):
        return row
    if any(re.search("[?？]", s) for s in [row["text"], *(evidence.get(k, "") for k in ("q06-terms", "q17-team"))]):
        # A question after a complete independent clause is allowed.
        if not all(re.match(r"[^?？,，。!！]+(?:一滴|残血)[啊呀]?[,，。!！]", t)
                   for t in (row["text"], evidence.get("q06-terms", ""), evidence.get("q17-team", ""))):
            return row
    matches = list(_contact(row, pair, views))
    return dict(row, prefix_candidates=matches) if 0 < len(matches) <= 3 else row


def _motion(item, earlier):
    # A location following a movement verb is unresolved in isolation.
    # A question followed by this speaker's answer supplies a referent.
    if (item.get("refinement") not in ("dark-motion", "pit-motion") or item["calls"]
            or not item.get("hint_location") or _CANCEL.search(compact(item["text"]))):
        return
    mine = next((r for r in reversed(earlier) if r["speaker"] == item["speaker"]), None)
    if not mine or not _REPLY.fullmatch(compact(mine["text"])):
        return
    question = next((r for r in reversed(earlier) if r["speaker"] != item["speaker"]
                     and 0 <= mine["start_ms"]-r["end_ms"] <= 2000 and _STILL.fullmatch(compact(r["text"]))), None)
    if not question or not question.get("id") or not mine.get("id"):
        return
    if any(r["calls"] or re.search("掉了|死了|杀了|没了|不在了", r["text"])
           for r in earlier if r["onset_ms"] > mine["onset_ms"]):
        return
    return question, mine


def _follow_up(row, earlier):
    """追报需在本句内有独立线索。不给追报继承上句人数或虚构坐标。"""
    if (row["calls"] or row.get("refinement") or row.get("side_reports")
            or re.search("[?？]", row.get("text") or "")):
        return
    word = compact(row["text"])
    car, fast_long = _CAR.fullmatch(word), _FAST_LONG.fullmatch(word)
    if not (car or fast_long or _SPEED.fullmatch(word)):
        return
    # 追报速度只承接本人最近一句明确报点。同队其他人的另一路对话不能替换该先行词。
    context = earlier if car else [p for p in earlier if p["speaker"] == row["speaker"]]
    peer = next((p for p in reversed(context) if p["calls"] or p.get("side_reports")), None)
    if (not peer or not peer.get("id") or len(peer["calls"]) != 1 or peer.get("side_reports")
            or peer.get("dialogue") or peer.get("count_link") or peer.get("enemy_down")):
        return
    location = peer["calls"][0]["location"]
    gap = row["start_ms"] - peer["end_ms"]
    prior_text = compact(peer["text"])
    if any(re.search(r"死了|掉了|没了|没人|不在|走了|杀了", p["text"])
           for p in context if p["onset_ms"] > peer["onset_ms"]):
        return
    if car:
        if location != "car" or "车位" not in prior_text or gap > 6000:
            return
        kind, text = "context-place", "车位" + car[1] + "。"
    else:
        if (peer["speaker"] != row["speaker"] or gap > 5500 or fast_long and location != "long_a"):
            return
        names, pattern = landmarks()
        labels = [m[0] for m in pattern.finditer(prior_text) if names[m[0]] == location]
        if not labels or len(labels[0]) < 2:
            return
        kind, text = "context-speed", labels[0] + "，对方来得很快。"
    result = _change(row, kind, text, [dict(location=location, count=None)])
    if car and "脚步" in word:
        result["sound_warning"] = True
    return dict(result, dialogue=dict(peer_id=peer["id"], gap_ms=gap))


def link_dialogue(rows, teams):
    """Only use the same source, match, round and actual team. Never chain corrections."""
    sides = {p: k for k, players in teams.items() for p in players}
    result = [dict(row) for row in rows]
    prior = defaultdict(list)
    for i in sorted(range(len(rows)), key=lambda j: rows[j].get("onset_ms") or 0):
        row, out = rows[i], result[i]
        candidates = out.pop("prefix_candidates", None)
        fused = out.pop("fused_candidate", None)
        weapon = out.pop("weapon_candidate", None)
        key = (row.get("match"), row.get("round"), row.get("source"), sides.get(row.get("speaker")))
        if (not all(key) or not all(type(row.get(k)) is int for k in ("start_ms", "end_ms", "onset_ms"))
                or not row["start_ms"] <= row["onset_ms"] < row["end_ms"]):
            continue
        start = row["start_ms"]
        history = prior[key]
        history[:] = [p for p in history if start-p["end_ms"] <= 6500]
        earlier = [p for p in history if p["end_ms"] <= start]
        history.append(row)
        if update := _follow_up(out, earlier):
            result[i] = update
        elif weapon and not row["calls"] and not row.get("side_reports"):
            # 本句有独立楼层读法，但与 B 点的读法冲突。只让本人、同回合的上句消歧。
            peer = next((p for p in reversed(earlier) if p["speaker"] == row["speaker"]), None)
            key = weapon["location"]
            if (peer and peer.get("id") and start - peer["end_ms"] <= 4000 and
                    not (peer.get("dialogue") or peer.get("enemy_down") or peer.get("side_reports")) and
                    [c["location"] for c in peer["calls"]] == [key] and key in ("b1", "b2") and
                    ("B一" if key == "b1" else "B二") in compact(peer["text"]).replace("B1", "B一").replace("B2", "B二")):
                out = _change(out, "context-weapon", weapon["text"], [dict(location=key, count=None)])
                result[i] = dict(out, dialogue=dict(peer_id=peer["id"], gap_ms=start-peer["end_ms"]))
        elif fused and not row["calls"]:
            # A contracted site and verb can be confused with a common verb.
            # Require the last completed statement by this same player to
            # contain a single matching place. Keep the side check pending.
            peer = next((p for p in reversed(earlier) if p["speaker"] == row["speaker"]), None)
            if (not peer or not peer.get("id") or start-peer["end_ms"] > 6000
                    or peer.get("refinement") not in (None, "clause-report", "team-context")):
                continue
            reports = peer["calls"] + peer.get("side_reports", [])
            names, pattern = landmarks()
            explicit = {names[m[0]] for m in pattern.finditer(compact(peer["text"]))}
            if explicit != {fused["location"]} or {c["location"] for c in reports} != explicit:
                continue
            out = _change(out, "team-context", fused["text"], [])
            out["side_reports"] = [dict(kind="site", location=fused["location"], count=None)]
            result[i] = dict(out, dialogue=dict(peer_id=peer["id"], gap_ms=start-peer["end_ms"]))
        elif candidates and not row["calls"]:
            recent = {c["location"]: p for p in earlier if p["speaker"] != row["speaker"]
                      and p.get("id") and start-p["end_ms"] <= 2500 for c in p["calls"]}
            supported = [c for c in candidates if c["location"] in recent]
            if len(supported) == 1:
                candidate = supported[0]
                peer = recent[candidate["location"]]
                out = _change(out, "context-prefix", candidate["text"], candidate["calls"])
                if candidate["damage"]:
                    out["damage_hint"] = True
                result[i] = dict(out, dialogue=dict(peer_id=peer["id"], gap_ms=start-peer["end_ms"]))
        elif exchange := _motion(row, earlier):
            question, peer = exchange
            out["calls"] = [dict(location=out.pop("hint_location"), count=None)]
            out.update(refinement="context-motion", dialogue=dict(
                peer_id=peer["id"], gap_ms=start-peer["end_ms"], question_id=question["id"]))
    return result
