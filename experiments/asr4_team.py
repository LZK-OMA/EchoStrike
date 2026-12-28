"""Supplementary Dust II team rules, applied to one unmodified caption at a time."""
import re
from functools import lru_cache

from experiments.asr4_candidates import parse_candidate
from src.correction.phonetics import syllables
from src.nlu.parser import CallParser, _CLAUSE, _JOINER, _QUESTION, _normalize


_MAP = CallParser()
_FILLER = re.compile(r"^(?:哎呀|诶呀|卧槽|我[操草艹]|他妈的|他娘的|草了?|操了?|[唉哎诶欸呃额啊哦嗯喂呀])+")
_PARTICLE = re.compile(r"[啊呀哦哎啦诶]*$")
# Bare fragments need stricter context checks than complete, explicit reports.
_GUARD = re.compile(
    r"\?|我|咱|你|自己|队友|友军|没|不|别|否|帮|给|买|捡|扔|丢|补烟|烟雾|闪光|要烟"
    r"|可能|好像|应该|或许|大概|感觉|似乎|也许|估计|疑似|听说|好象|或者|还是|到底"
    r"|怎么|哪|谁|几个|有无|能上|能去|可不可以|是不是|[吗么吧嘛]$"
    r"|集合|转点|清了|清空|空的|安全了|^空$"
)
_COMMAND = re.compile(r"^(?:去|抢|看|守|封|架|走|推|控|打|转|防|盯|保)")
_UTILITY = re.compile(r"(?:有|来|补|封|要|快|扔|丢|给|扔了|掉了)[一两二1-2]?[颗个发]?[烟闪火雷]"
                      r"|[一二两三四五1-5][颗个发]?[烟闪火雷]")
# Standalone short forms are deliberately absent from the global dictionary.
_SHORT = {"b": "b包点", "中": "中路", "斜": "a斜坡", "台": "a平台"}
_SHORT_LIST = re.compile(r"(?:台上?)+|b+|中+|(?:斜坡)+")
_FLOOR = re.compile(r"(b[一二12])层")
_SITE = re.compile(r"(" + _MAP.locations.pattern + r")包点")
_SNIPER = re.compile(r"(?:是|有)?(?:[一二两三四五1-5]?把|个)(?:狙(?:击手)?|g|ju)(?:刚刚|一滴)?")
_END = re.compile(r"(?:去|去守|看|帮|给|抢|架|守|封|扔|丢|打|注意|小心|要|能|走|推|在|往|封烟|闪光|烟|闪|火)$")
_CONTINUATION = re.compile(r"^(?:小心|注意|来个|快烟|烟|闪|火|雷|能进|上不了|接我|快点)")
_GEAR = re.compile(r"ak|m4|awp|捡|买|枪|掉了|发把")
_HARD_BREAK = re.compile(r"[。.!;\r\n]+|(?<=\?)")
_PREFIX = re.compile(r"我去|我们|咱们|你去|别去|可能|好像|应该|估计|不一定|大概|也许|是不是|有没有|没|不是")
_SUFFIX = re.compile(r"(?:吗|么|嘛|吧|没有|没人|没见|不确定|给我|帮我|给我一把)[啊呀]?")
_STUTTER = re.compile(r"([ab])(?=\1)")
_QUANTIFIED = re.compile(r"(?P<verb>[\u3400-\u9fff]{2})(?P<people>[一二两三四五1-5](?:个|名|人|个人))")
_MOTION = ("上来", "上去", "过去", "回来", "去了", "还顶", "又顶", "还回", "又回", "还上", "又上")


def _parts(text):
    return _CLAUSE.findall(_normalize(text))


def unsafe(text, *, commands=True):
    """Protect fragments even when the recognizer inserted a comma."""
    return any("?" in end or _QUESTION.search(part) or _GUARD.search(_FILLER.sub("", part))
               or (commands and _COMMAND.search(_FILLER.sub("", part))) for part, end in _parts(text))


def _site(match):
    name = match[1]
    if _MAP.aliases[name] in ("short_a", "long_a", "a_platform", "a_ramp", "long_doors"):
        return name + "a包点"
    if _MAP.aliases[name] in ("short_b", "b_tunnels", "b_doors", "b1", "b2"):
        return name + "b包点"
    return match[0]


def _expand(part):
    """Expand only in report syntax. Never promote an embedded letter to a floor."""
    part = _PARTICLE.sub("", _FILLER.sub("", part))
    part = _normalize(_FLOOR.sub(r"\1 ", part))
    if _SHORT_LIST.fullmatch(part):
        return _SHORT[part[0]]
    part = re.sub(r"b(?=进了|有人|有狙|狙|[一二两三四五]把狙|[一二两三四五]个)", "b包点", part)
    # A side-specific approach disambiguates an immediately following site.
    part = _SITE.sub(_site, part)
    return re.sub(r"([一二两俩三仨四五1-5][个名人])中(?=$|[ab]|小道)", r"\1中路", part)


def mentions(text):
    """Ordered lexical evidence, including repeats and non-enemy mentions."""
    for part, _ in _parts(text):
        for match in _MAP.locations.finditer(_expand(part)):
            yield _MAP.aliases[match[0]]


def visible_locations(text):
    """Diagnostic coverage before deciding whether a mention is an alarm."""
    return set(mentions(text))


@lru_cache(maxsize=2048)
def _explicit(text):
    return tuple((c["location"], c["count"]) for c in parse_candidate(text))


def _chain(part):
    """Accept a complete sequence of names with optional local report suffixes."""
    part = _expand(part)
    places = list(_MAP.locations.finditer(part))
    if not places:
        return []
    lead = part[:places[0].start()]
    preposed = lead not in ("", "就是", "是")
    if preposed:
        # A preposed number cannot migrate to the next location.
        first = _explicit(part[:places[0].end()])
        if not first or first[0][0] != _MAP.aliases[places[0][0]]:
            return []
    result = []
    for i, place in enumerate(places):
        loc = _MAP.aliases[place[0]]
        stop = places[i + 1].start() if i + 1 < len(places) else len(part)
        suffix = part[place.end():stop].strip()
        if i + 1 < len(places):
            suffix = _JOINER.sub("", suffix)
        suffix = _PARTICLE.sub("", suffix)
        if not i and preposed:
            if suffix:
                return []
            result.extend(first)
        elif suffix in ("", "的", "箱子上", "箱子后", "后面", "后", "上面") or _SNIPER.fullmatch(suffix):
            result.append((loc, None))
        else:
            # In a complete smoke-push warning, 莫 and 摸 share a reading.
            suffix = re.sub(r"^莫烟出", "摸烟出", suffix)
            evidence = _explicit(place[0] + " " + suffix)
            if not evidence or evidence[0][0] != loc:
                return []
            result.extend(evidence)
    return result


def _motion_key(word):
    """Allow tone errors and nasal-final confusions within a repeated movement verb."""
    first, last = (s.rstrip("12345") for s in syllables(word))
    return first, re.sub(r"(?:ian|iang|in|ing)$", "in", last)


_MOVES = {_motion_key(word): word for word in _MOTION}


def _repeated(part):
    """Only repair a verb between an intact name and an explicit people count."""
    place = _MAP.locations.match(part)
    if not place:
        return []
    tail = _QUANTIFIED.fullmatch(part[place.end():])
    if not tail:
        return []
    verb = _MOVES.get(_motion_key(tail["verb"]))
    if not verb:
        return []
    return _explicit(place[0] + verb + tail["people"])


def _supplement(sentence, repeated_repairs):
    if unsafe(sentence) or _GEAR.search(sentence) or _UTILITY.search(sentence):
        return
    parts = _parts(sentence)
    for i, (part, _) in enumerate(parts):
        if i and _END.search(parts[i - 1][0]):
            continue
        if i + 1 < len(parts) and _CONTINUATION.match(parts[i + 1][0]):
            continue
        chain = _chain(part)
        if not chain and repeated_repairs:
            # A stutter must precede an actual name in two identical blocks.
            # Never infer a floor from a repeated letter by itself.
            half = len(part) // 2
            if half and part[:half] == part[half:]:
                block = part[:half]
                chain = _chain(_STUTTER.sub("", block)) or _repeated(block)
            elif ((i > 0 and parts[i - 1][0] == part)
                  or (i + 1 < len(parts) and parts[i + 1][0] == part)):
                chain = _repeated(part)
        yield from chain
        # A recognizer may insert a pause between a single place and an
        # explicit people count. Require a complete, adjacent quantity.
        if len(chain) == 1 and chain[0][1] is None and i + 1 < len(parts):
            quantity = parts[i + 1][0]
            if re.fullmatch(r"(?:[俩仨]|[一二两三四五1-5](?:个|名|人|个人))[呀啊]*", quantity):
                evidence = _explicit(_expand(part) + " " + quantity)
                if evidence and evidence[0][0] == chain[0][0]:
                    yield from evidence


def parse_team(text: str, *, repeated_repairs=True) -> list[dict]:
    """Preserve explicit evidence and add clear, unqualified location calls.

    Repeated mentions keep the first position. One explicit count beats an
    unknown count. Conflicting numbers stay unknown, never summed.
    """
    counts, pairs, retained = {}, [], []
    for sentence in _HARD_BREAK.split(_normalize(text)):
        pairs.extend(_supplement(sentence, repeated_repairs))
        # Suppress only the explicit clause governed by a detached qualifier.
        # A subsequent self-contained report can still stand on its own.
        parts = _parts(sentence)
        for i, (part, end) in enumerate(parts):
            if i and _PREFIX.fullmatch(parts[i - 1][0]):
                continue
            if i + 1 < len(parts) and _SUFFIX.fullmatch(parts[i + 1][0]):
                continue
            retained.append(part + end)
    # The frozen parser also handles phonetic repairs that require neighbours.
    for loc, number in [*pairs, *_explicit("。".join(retained))]:
        values = counts.setdefault(loc, set())
        if number is not None:
            values.add(number)
    order = {}
    for part, _ in _parts(text):
        # A homophone repaired by the original parser may have no literal alias.
        for loc in [*mentions(part), *(loc for loc, _ in _explicit(part))]:
            if loc in counts:
                order[loc] = counts[loc]
    order.update(counts)
    return [{"location": loc, "count": next(iter(values)) if len(values) == 1 else None}
            for loc, values in order.items()]
