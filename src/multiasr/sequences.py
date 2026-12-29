"""利用整句中重复出现的语法结构校验地名和人数。"""
import re
from functools import lru_cache

from .clauses import _SPECIFIC, _DIGIT, _collect, landmarks, mentions
from .lexicon import compact, sounds, unit
from .phonetic_evidence import _loss
from .short_voice import _change

_COUNT = re.compile(r"([一两二三四五1-5])(?:个(?:人)?|名|人)")
_BLOCK = re.compile(r"要不|咱|你|我们|我(?:去|来|要|先|在)|小心|注意|给|搜|买|捡|没|哪|吗|吧|[?？]|可能|别|烟|道具|一枪")
_SHORT = re.compile(r"([两二三四五俩仨2-5])个?(.)(?:了|啊)?")
_MID = {"中": "mid", "小": "short_a"}
_DIRECT = re.compile(r"^(?:就)?在(.{2,3}?)那边")
_RETREAT = re.compile(r"(?P<site>[A哎诶]{2,5}|[B哔逼比]{2,5})"
                      r"(?:你们?|都)?(?:赶紧|快|先|直接)?(?:往后?|向后)?(?:撤退?|退|拉回去|后撤|后拉|拉)(?:啊|呀)?")


@lru_cache(maxsize=1)
def _spoken():
    variants = {}
    for name, key in landmarks()[0].items():
        if not 2 <= len(name) <= 4 or key == "home":
            continue
        variants.setdefault(sounds(name), {})[key] = name
    return variants


def _labels(sentence):
    """Find complete ‘place + count’ lists within a single model's reading."""
    word = compact(sentence)
    counts = list(_COUNT.finditer(word))
    if not 2 <= len(counts) <= 5 or counts[-1].end() != len(word):
        return ()
    parts, start = [], 0
    for count in counts:
        term = word[start:count.start()].lstrip("啊呃嗯哦")
        options = _spoken().get(sounds(term), {})
        if len(options) != 1:
            return ()
        key, name = next(iter(options.items()))
        parts.append((name, key, int(count[1].translate(_DIGIT)), term))
        start = count.end()
    return parts


def _counted(row, texts):
    # Verify order and all quantities in a different decoding. The two
    # decodings need not agree on a homophonic spelling of a place name.
    for family, candidate in texts:
        if _BLOCK.search(candidate) or not (labels := _labels(candidate)):
            continue
        if len({x[1] for x in labels}) != len(labels):
            continue
        counts = [n for _, _, n, _ in labels]
        places = [key for _, key, _, _ in labels]
        for second, other in texts:
            if second == family or _BLOCK.search(other):
                continue
            original = compact(other)
            if [int(h[1].translate(_DIGIT)) for h in _COUNT.finditer(original)] != counts:
                continue
            if not any(p.place in places for p in mentions(other)):
                continue
            if abs(len(original)-len(compact(candidate))) > 1:
                continue
            if _loss(original, compact(candidate)) > .26:
                continue
            calls = [dict(location=k, count=n) for k, n in zip(places, counts, strict=True)]
            caption = "，".join(name+str(n)+"个" for name, _, n, _ in labels)+"。"
            return _change(row, "clause-report", caption, calls)


def _short_name(row, texts):
    """A compact number plus 中 or 小 needs a literal and a second reading."""
    token = unit(row["text"])[0]
    hit = _SHORT.fullmatch(token)
    if not hit:
        return
    count = int(hit[1].translate(_DIGIT))
    for name, key in _MID.items():
        if sounds(hit[2]) != sounds(name):
            continue
        support, literal = set(), False
        for family, other in texts:
            alt = _SHORT.fullmatch(unit(other)[0])
            if (alt and not _BLOCK.search(other) and sounds(alt[2]) == sounds(name)
                    and int(alt[1].translate(_DIGIT)) == count):
                support.add(family)
                literal |= alt[2] == name
        if literal and len(support) >= 2:
            return _change(row, "clause-report", row["text"].replace(hit[2], name),
                           [dict(location=key, count=count)])


def _specific(row, texts):
    word = compact(row["text"])
    for family, other in texts:
        if _BLOCK.search(other):
            continue
        parts = mentions(other)
        if len(parts) != 2 or parts[1].place not in _SPECIFIC.get(parts[0].place, ()):
            continue
        found, _, removed = _collect(parts)
        if len(found) != 1 or not removed or len(word) != len(compact(other)):
            continue
        if _loss(word, compact(other)) > .12:
            continue
        first = parts[0].place
        if not any(p.place == first for p in mentions(word)):
            continue
        if not any(k != family and _loss(compact(t), compact(other)) <= .12 for k, t in texts):
            continue
        key, n = next(iter(found.items()))
        if not n and all(c["location"] == first and c["count"] is None for c in row["calls"]):
            return _change(row, "clause-report", other, [dict(location=key, count=None)])


def _located(row, texts):
    """Allow a locative assertion before a negation, never the denied place."""
    match = _DIRECT.match(compact(row["text"]))
    if not match or not (key := landmarks()[0].get(match[1])) or key == "home":
        return
    if any("不在" in text and (alt := _DIRECT.match(compact(text))) and
           _loss(alt[1], match[1]) <= .25 for _, text in texts):
        return _change(row, "clause-report", row["text"], [dict(location=key, count=None)])


def _retreat(row, evidence):
    """An urgent repeated letter can precede a separate retreat order."""
    readings = [evidence.get(key, "") for key in ("q06-terms", "q17-team")]
    if any(re.search(r"[?？]", t) for t in [row["text"], *readings]):
        return
    hits = [_RETREAT.fullmatch(compact(text)) for text in readings]
    if not all(hits):
        return
    names = {"A" if hit["site"][0] in "A哎诶" else "B" for hit in hits}
    if len(names) != 1:
        return
    site = names.pop()
    for hit, text in zip(hits, readings, strict=True):
        if set(hit["site"]) == {site} and _loss(compact(row["text"]), compact(text)) <= .20:
            return _change(row, "site-retreat", text, [dict(location="site_"+site.lower(), count=None)])


def resolve_sequence(row, evidence):
    text = row.get("text") or ""
    if not 2 <= len(text) <= 96 or row.get("refinement"):
        return row
    if not row["calls"] and (result := _retreat(row, evidence)):
        return result
    if _BLOCK.search(text):
        return row
    readings = [(k.split("-")[0], t) for k, t in evidence.items() if t and len(t) <= 96]
    if len(row["calls"]) <= 1 and (result := _specific(row, readings)):
        return result
    if row["calls"]:
        return row
    return _counted(row, readings) or _short_name(row, readings) or _located(row, readings) or row
