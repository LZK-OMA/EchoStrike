"""Short tactical vocabulary for the live decoder. No positional inputs."""
import re
from .short_voice import _compact, _change

_BOOST = re.compile(r"(双架|双驾|双价|孙教|放假|庄家|王家)\1?")
_SMOKE = re.compile(r"(烟里|烟理|耶力|严厉|眼里)\1{1,2}")
_OIL = re.compile(r"(油桶|有种|姚总|油筒)\1")
_MID = re.compile(r"中路(?:狙一枪|狙击枪|继续抢)([两三四五]个)")
_SPLIT = re.compile(r"(B一个(?:以下|一个小|一小|A小)一个)\1")
_EDGE = re.compile(r"(?:哎)?烟[边别]烟[边别](?:别了){1,4}烟[边别]烟(?:漂亮)?")


def _word(text):
    return _compact(text).replace(";", "")


def _kind(row, evidence):
    if row.get("refinement") or not 0 < row["duration_ms"] <= 3800:
        return
    token = _word(row["text"])
    pair = [_word(evidence.get(k, "")) for k in ("q06-terms", "q17-team")]
    if not token or token not in pair or not all(pair):
        return
    if row["calls"] == [dict(location="site_b", count=1)] and all(_SPLIT.fullmatch(t) for t in pair):
        return "split"
    if row["calls"]:
        return
    if all(_EDGE.fullmatch(t) for t in pair) and "烟别" in token:
        return "edge"
    if row["duration_ms"] > 2400:
        return
    if all(_SMOKE.fullmatch(t) for t in pair) and len(pair[0]) == len(pair[1]) and "烟里" not in token:
        return "inside"
    if all(_BOOST.fullmatch(t) for t in pair) and len(pair[0]) == len(pair[1]):
        return "boost"
    if all(_OIL.fullmatch(t) for t in pair):
        return "oil"
    if all(_MID.fullmatch(t) for t in pair) and pair[0][-2:] == pair[1][-2:]:
        return "mid"
    if set(pair) == {"沙地出", "沙地出了"}:
        return "sand"


def needs_accent(row, evidence):
    return bool(_kind(row, evidence))


def resolve_accent(row, evidence):
    kind = _kind(row, evidence)
    if not kind:
        return row
    token = _word(row["text"])
    pair = [_word(evidence[k]) for k in ("q06-terms", "q17-team")]
    views = [{_word(evidence.get(m + "-" + k, "")) for k in ("game", "radio")}
             for m in ("small", "medium")]
    plain = [_word(evidence.get(m + "-plain", "")) for m in ("small", "medium")]
    if kind == "inside":
        target = "烟里" * (len(token)//2)
        if target in pair and all(target in v for v in views):
            return _change(row, "smoke-inside", "，".join(["烟里"]*(len(token)//2))+"。", [])
    if kind == "edge":
        target = token.replace("烟别", "烟边")
        if target in pair and target in plain:
            return _change(row, "smoke-edge", row["text"].replace("烟别", "烟边"), [])
    if kind == "oil" and all("油桶油桶" in v for v in views):
        # Prompted decodes alone cannot establish a location or enemy report.
        return _change(row, "barrel-review", "油桶，油桶。", [])
    if kind == "boost":
        target = "双架" * (len(token)//2)
        if target in pair and target in plain:
            return _change(row, "boost", "，".join(["双架"]*(len(token)//2))+"。", [])
        if (len(token) == 4 and target in views[1]) or all(target in v for v in views):
            return _change(row, "boost-review", row["text"], [])
    if kind == "mid":
        qty = token[-2:]
        target = "中路狙一枪" + qty
        if ("中路狙击枪"+qty in pair and target in views[1]
                and all(any(t.startswith("中路") and t.endswith(qty) for t in v) for v in views)):
            return _change(row, "mid-burst", "中路狙一枪，"+qty+"。",
                           [dict(location="mid", count="两三四五".index(qty[0])+2)])
    if kind == "sand" and "沙地出了" in views[1]:
        return dict(_change(row, "sand-motion", "沙地出了。", []), hint_location="sand")
    if kind == "split":
        phrase = "B一个一小一个"
        if (all(_word(evidence.get(k, "")) == phrase*2 for k in ("q06-slow", "q17-terms"))
                and plain[1] in (phrase, "逼"+phrase[1:]) and "B一个A小一个" in views[1]):
            return _change(row, "repeat-split", "B一个，A小一个。B一个，A小一个。",
                           row["calls"]+[dict(location="short_a", count=1)])
    return row


def link_boosts(rows, teams):
    """Confirm a repeated alert only with an overlapping teammate and an echo."""
    team = {pid: name for name, members in teams.items() for pid in members}
    result = list(rows)
    def group(r):
        return r["match"], r["round"], r.get("source"), team.get(r["speaker"])

    for first in rows:
        if (first.get("refinement") != "boost-review" or len(_word(first["text"])) != 4
                or first["speaker"] not in team or first.get("onset_ms") is None):
            continue
        nearby = [r for r in rows if group(r) == group(first) and r.get("onset_ms") is not None
                  and r["speaker"] != first["speaker"] and not r["calls"]]
        for other in nearby:
            if (_word(other["text"]) not in ("放假", "庄家", "双架")
                    or abs(other["onset_ms"]-first["onset_ms"]) > 500 or other.get("refinement") not in
                    (None, "boost-review", "boost")):
                continue
            echo = next((r for r in nearby if r["speaker"] == other["speaker"]
                         and r.get("refinement") in ("boost-review", "boost")
                         and len(_word(r["text"])) == 2
                         and 500 <= r["onset_ms"]-other["onset_ms"] <= 3000), None)
            if echo:
                for r in (first, other, echo):
                    text = "双架，双架。" if r is first else "双架。"
                    result[rows.index(r)] = _change(r, "boost-linked", text, [])
    return result
