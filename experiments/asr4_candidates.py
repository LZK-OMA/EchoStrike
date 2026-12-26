"""Optional Dust II reporting rules for development comparisons.

Apply these after the ordinary caption corrector. All repairs are local to the
parser. They never replace the displayed or CER-scored transcript.
"""
import re
from functools import lru_cache

from src.correction import Corrector
from src.nlu.parser import _CLAUSE, _QUESTION, _normalize


_ENGINE = Corrector()
_BASE = _ENGINE.parser
_UNSAFE = re.compile(
    r"我|咱|你|自己|友军|队友|没人|没|不会|不是|不要|别|能不能|可不可以|可能|好像|应该"
    r"|帮|给|捡|买|丢枪|掉枪|杀敌|殺敌|杀死|能上|能进|能出|能去"
)
_LEAD = re.compile(r"^(?:哎呀|哎|诶|啊|哦|嗯|小心|注意|快看|看见|看到|卧槽)+")
_NAME = r"[a-z12\u3400-\u9fff]{2,4}?"
_NUMBER = r"[一二两俩三仨四五1-5](?:个|名|人)"
_PREPOSED = re.compile(rf"(?P<count>{_NUMBER})(?P<place>{_NAME}|中)")
_MID = re.compile(rf"中(?=(?:还|有|来|来了)?{_NUMBER}[啊呀了]*$)")
_ONE = re.compile(rf"(?:还)?有个(?P<place>{_NAME})的?")
# "有" alone can refer to gear or utility. Require an explicit description.
_PERSON = re.compile(r"(?:还)?(?:有|顶|上来|进来|出来)个(?:人|敌人|对面)?")
_DESCRIBED = re.compile(r"(?:还)?有个(?:架枪|架狙|蹲着|站着|打头|丢包|下包|拆包)的")
_MOTION = r"(?:还)?(?:上来|冲上来|冲进来|冲出来|压上来|摸烟出|顶|进来|过来|来|上|进)了[呀啊啦]*"
_WARNING = re.compile(r"(?:人?多|好多人|人很多|打头的|在架枪|在架狙|有狙击手|残了)[啊呀了]*")
_SNIPER = re.compile(
    rf"(?P<place>{_NAME})(?P<weapon>有?一把|是|有|那把)?(?P<word>狙|ju|g|局|鞠|菊|具|区|机|鸡)"
    r"(?:刚刚|一滴)?[呀啊]?(?P<tail>.*)"
)
_ARRIVAL = re.compile(rf"(?P<place>{_NAME}){_MOTION}(?P=place)?")
_INITIAL = re.compile(r"(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcswy])?")


@lru_cache(maxsize=512)
def _location(name, numbered=False):
    """Keep actual names and require a unique sound match for new spellings."""
    if name in _BASE.aliases:
        return name
    if numbered and name == "中":
        return "中路"
    if _BASE.has_location(name) or name.startswith(("我", "你", "去", "在", "有", "看", "守", "抢")):
        return None
    rank = _ENGINE._rank(name)
    best = rank["best"]
    if best["distance"] <= 0.08 and rank["margin"] >= 0.10:
        return best["name"]
    # A preceding explicit count licenses a different final vowel only when
    # the first syllables and the last consonant agree. Avoid e.g. 中文 → 中门.
    if numbered and best["distance"] <= 0.25 and rank["margin"] >= 0.20:
        source, target = (re.sub("[1-5]", "", s).split() for s in (rank["syllables"], best["reading"]))
        if (source[:-1] == target[:-1] and
                _INITIAL.match(source[-1])[0] == _INITIAL.match(target[-1])[0]):
            return best["name"]
    return None


def _repair(part, reinforced):
    if len(part) > 28 or _UNSAFE.search(part) or _QUESTION.search(part):
        return part
    text = _LEAD.sub("", part)
    half = len(text) // 2
    if half >= 3 and text[:half] == text[half:]:
        text, reinforced = text[:half], True

    before = _PREPOSED.fullmatch(text)
    if before:
        place = _location(before["place"], numbered=True)
        if place:
            return before["count"] + place
    text = _MID.sub("中路", text)
    one = _ONE.fullmatch(text)
    if one and one["place"] in _BASE.aliases:
        return one["place"] + "一个"
    arrival = _ARRIVAL.fullmatch(text)
    if arrival:
        place = _location(arrival["place"])
        if place:
            return place + "来了"
    sniper = _SNIPER.fullmatch(text)
    if sniper:
        # Very short fragments such as 小道具 are ambiguous. Require repeated
        # warnings or a weapon classifier for the less reliable spellings.
        if sniper["word"] in ("区", "机", "鸡", "具") and not (sniper["weapon"] or reinforced):
            return part
        place = _location(sniper["place"])
        if place and (not sniper["tail"] or _BASE.locations.match(sniper["tail"])):
            return place + "狙" + sniper["tail"]

    # Keep suffix replacements local to already recognized, adjacent names.
    # This also handles mixed reports such as a count followed by a warning.
    places = list(_BASE.locations.finditer(text))
    for i in reversed(range(len(places))):
        pos = places[i].end()
        end = places[i + 1].start() if i + 1 < len(places) else len(text)
        phrase = text[pos:end]
        if (_WARNING.fullmatch(phrase) or _DESCRIBED.fullmatch(phrase)
                or re.fullmatch(_MOTION, phrase)):
            text = text[:pos] + "有人" + text[end:]
        elif _PERSON.fullmatch(phrase):
            text = text[:pos] + "一个" + text[end:]
    return text


def _supports(part, other, end):
    if "?" in end or _QUESTION.search(other) or _UNSAFE.search(other):
        return False
    if other == part or (other in _BASE.aliases and part.startswith(other)):
        return True
    warning = _SNIPER.fullmatch(other)
    return bool(warning and not warning["tail"] and warning["place"] in _BASE.aliases)


def parse_candidate(text: str) -> list[dict]:
    """Return location/count pairs using only one recognized caption."""
    parts = _CLAUSE.findall(_normalize(text))
    rebuilt = []
    for i, (part, ending) in enumerate(parts):
        if "?" not in ending:
            neighbors = parts[max(0, i - 1):i] + parts[i + 1:i + 2]
            reinforced = any(_supports(part, other, end) for other, end in neighbors)
            repaired = _repair(part, reinforced)
            if repaired != part:
                # Preserve a baseline count when a later clause admits a repair.
                prior, candidate = _BASE.parse(part), _BASE.parse(repaired)
                if len(candidate) > len(prior) and all(c in candidate for c in prior):
                    part = repaired
        rebuilt.append(part + ending)
    return _BASE.parse(",".join(rebuilt))
