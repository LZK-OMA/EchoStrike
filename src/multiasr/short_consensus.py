"""Second pass for a small set of ambiguous live captions, using only that clip."""
import re

from .short_voice import _change, _compact

_FLOOR = re.compile(r"第([一二12])(个|能压)?")
_SIDE = re.compile(r"一([大小])(有人|来了|出了|还有)?")
_SHORT = re.compile(r"一小在[清青]|(?:我){1,2}把一[脚小]淹了")
_CUT_SHORT = re.compile(r"一[条下](?:哎|呀|啊){1,3}")
_NUMBER = r"[一二两三四五1-5]个"
_DOUBLE = re.compile(rf"({_NUMBER})A([大小])\1A([大小])")
_SPLIT = re.compile(rf"({_NUMBER})A([大小])的?(?:[一二两俩三仨四五1-5]人(?:抢|冲|压)的){{0,2}}({_NUMBER})B")
_MAYBE = re.compile(r"(?:北|A)大((?:应该|可能|好像)还有[一两二三四五1-5]个的?)")
_DIGITS = str.maketrans("一二两三四五", "122345")
_WHISPERS = ("small", "medium")


def _pair(candidates):
    return [_compact(candidates.get(k, "")) for k in ("q06-terms", "q17-team")]


def needs_contrast(row, candidates):
    if row["calls"] or not 0 < row["duration_ms"] <= 2100:
        return False
    token = _compact(row["text"])
    return bool(_FLOOR.fullmatch(token) or _SHORT.fullmatch(token)
                or _CUT_SHORT.fullmatch(token)) and token in _pair(candidates)


def _views(candidates, model):
    return {_compact(candidates.get(model + "-" + key, "")).replace("壓", "压")
            for key in ("plain", "terms", "digits")} - {""}


def _floor(row, match, candidates):
    """A number after 第 is not itself evidence of a floor or a player count."""
    digit = match[1].translate(_DIGITS)
    for other in _pair(candidates):
        rival = _FLOOR.fullmatch(other)
        if rival and (rival[1].translate(_DIGITS) != digit or rival[2] != match[2]):
            return row
    options = [{s.translate(_DIGITS) for s in _views(candidates, m)} for m in _WHISPERS]
    word = "B" + digit
    opposite = "B2" if digit == "1" else "B1"
    if any(opposite in s for views in options for s in views):
        return row
    if not match[2] and all(word in views for views in options) and any(
            _compact(candidates.get(m + "-plain", "")).translate(_DIGITS) == word for m in _WHISPERS):
        return _change(row, "floor-confirmed", word, [dict(location=word.lower(), count=None)])
    # Hinted output alone, a bare B or a classifier can only prompt listening.
    if all(any(re.fullmatch(r"B" + digit + r"?(?:个|能压)?", s) for s in views) for views in options):
        kind = "floor-action-review" if match[2] == "能压" else "floor-review"
        return dict(_change(row, kind, row["text"], []), floor_candidate=word)
    return row


def _multi(row, token, pair, candidates):
    calls = row["calls"]
    # Two equal counts with different sites can be a clipped repetition.
    # Require a truncated second location AND a third model repeating the first.
    double = _DOUBLE.fullmatch(token)
    if double and len(calls) == 2 and double[2] != double[3] and token in pair:
        qty, side = double[1], double[2]
        first = qty + "A" + side
        other = pair[1] if token == pair[0] else pair[0]
        if (other.startswith((first, qty + "一" + side))
                and other[len(first):] in (qty + "一", qty + "A", qty)
                and _compact(candidates.get("small-E", "")) == first * 2
                and calls[0]["location"] == ("long_a" if side == "大" else "short_a")):
            return _change(row, "cutoff-review", first + "，" + qty + "…", calls[:1])
    # Keep a separate B-area count only if the two Qwen decodes and a
    # third model agree on both ends. Never parse the middle as a count.
    split = _SPLIT.fullmatch(token)
    if not split or len(calls) != 1 or not all(_SPLIT.fullmatch(t) for t in pair):
        return row
    first, side, last = split.groups()
    key = "long_a" if side == "大" else "short_a"
    prefix, suffix = first + "A" + side, last + "B"
    if calls != [dict(location=key, count=int(first[0].translate(_DIGITS)))]:
        return row
    for word in [*pair, _compact(candidates.get("small-E", ""))]:
        norm = word.translate(_DIGITS)
        if not norm.startswith(prefix.translate(_DIGITS)) or not norm.endswith(suffix.translate(_DIGITS)):
            return row
    fixed = re.sub(r"([大小])[，,]的", r"\1的，", row["text"])
    return _change(row, "split-sites", fixed,
                   calls + [dict(location="site_b", count=int(last[0].translate(_DIGITS)))])


def reconcile(row, candidates):
    """Run before ordinary short-clip repairs. Preserve the original raw transcript."""
    if not row["text"] or row.get("refinement") or not 0 < row["duration_ms"] <= 4500:
        return row
    token, pair = _compact(row["text"]), _pair(candidates)
    if token not in pair or any(not t or re.search("[?？吗么嘛]", t) for t in pair):
        return row
    if row["calls"]:
        return _multi(row, token, pair, candidates)
    side = _SIDE.fullmatch(token)
    if side and row["duration_ms"] <= 1500 and "A" + token[1:] in pair:
        key = "long_a" if side[1] == "大" else "short_a"
        kind = "long-a-letter" if side[1] == "大" else "short-a-letter"
        fixed = row["text"].replace("一", "A", 1)
        return _change(row, kind, fixed, [dict(location=key, count=None)])
    # Tentative reports and utility calls can be transcribed but must not be scored.
    maybe = _MAYBE.match(token)
    if maybe and token.startswith("北大"):
        target = "A大" + maybe[1]
        if (any(t.startswith(target) for t in pair)
                and _compact(candidates.get("small-E", "")).startswith(target)):
            fixed = row["text"].replace("北大", "A大", 1)
            # An explicit short-side call in a tactical instruction is still
            # distinct from the preceding, uncertain Long A estimate.
            routed = _compact(candidates.get("q17-terms", ""))
            if "去把一小顶" in routed and any("去把小顶" in t for t in pair):
                fixed = fixed.replace("去把一桥顶", "去把A小顶")
            return _change(row, "tentative", fixed, [])
    if not needs_contrast(row, candidates):
        return row
    floor = _FLOOR.fullmatch(token)
    if floor:
        return _floor(row, floor, candidates)
    views = [_views(candidates, m) for m in _WHISPERS]
    if token.startswith("一小在") and all(re.fullmatch("一小在[清青]", t) for t in pair):
        if "一小在清" in pair and all(any(s.startswith("A小在") for s in v) for v in views):
            return _change(row, "short-action", "A小在清。", [])
    if _SHORT.fullmatch(token) and "把" in token and all(
            any(s.startswith("我把A小") for s in v) for v in views):
        if all(re.fullmatch(r"(?:哎呦)?我{1,2}把一[脚小]淹了", t) for t in pair):
            return _change(row, "short-action", "我把A小烟了。", [])
    if _CUT_SHORT.fullmatch(token) and all(any(s in ("A小", "A小A") for s in v) for v in views):
        return _change(row, "short-side-review", row["text"], [])
    return row
