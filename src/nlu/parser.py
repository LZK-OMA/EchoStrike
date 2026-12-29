"""Conservative, clause-local rules. No audio, match state or references."""
import json
import re
import unicodedata
from functools import cache
from pathlib import Path


DICTIONARY = Path(__file__).resolve().parents[2] / "data/dictionaries/de_dust2/locations.json"

# Only fold variants used in the lexicon and the rules. Never rewrite the caption.
_VARIANTS = str.maketrans("兩個還門藍車點區來嗎敵邊裡幾對進見後園臺擊剛殘頂過", "两个还门蓝车点区来吗敌边里几对进见后园台击刚残顶过")
_NUMBERS = {ch: n for n, ch in enumerate("一二三四五六七八九十", 1)}
_NUMBERS.update({"两": 2, "俩": 2, "仨": 3})
_NUMBER = r"(?P<count>[一二两俩三仨四五六七八九十1-9])"
_PEOPLE = r"(?:个|名)?(?:敌人|对面|人)?"
_VAGUE = r"(?:好几|好多|很多|一堆|一群|一两|两三|三四|四五)(?:个|名)?(?:敌人|人)?"
_QUANTITY = rf"(?:{_NUMBER}{_PEOPLE}|{_VAGUE})"
_KILL_COUNT = re.compile(rf"[杀殺]敌{_QUANTITY}了?")
_VERB = r"(?:有|来了?|进了|出了|站了|站着|躲了|剩下?|看到|看见)"
_REPORT = re.compile(
    r"(?:这边|那边|里面|里|这里|那里)?(?:还|又|也)?"
    rf"(?:{_VERB}?(?:{_QUANTITY}|敌人|对面)|{_VERB}人)"
    r"(?:在架枪|在架|在蹲|都残了|残血)?[了啊呀呢啦哦哎]*"
)
# Short sniper warnings require a location. A weapon classifier (一把)
# must never turn into an exact count of people.
_SNIPER = re.compile(r"(?:有|是)?(?:[一1那]把)?(?:狙(?:击手)?|g)(?:刚刚|一滴)?[啊呀]?")
# Match only complete clauses after a known location. HP, gun counts and
# minimum quantities never imply an exact number of opponents.
_PRESENCE = re.compile(r"(?:至少[一1](?:个|人|名)?(?:人)?|[一1]滴(?:血)?|残血|很多|好多人)[了啊呀]*")
_ARRIVAL = re.compile(r"(?:来了|上了|进了)[啊呀啦]*")
# The short form B means site B only in this complete arrival warning.
# Do not add B as a global alias, which would also match B1, B2 and chat.
_B_ENTRY = re.compile(r"b进了[啊呀啦]*")
_MOVING = re.compile(rf"(?:还|又)?(?:上来|上去|过去|回来|回|顶|去了|摸过来|过来|上)了?{_QUANTITY}(?:包匪)?")
_CARRIER = re.compile(rf"{_NUMBER}(?:个|名)?包匪")
_BEFORE = re.compile(
    rf"(?:还有|有|看到|看见)?(?:{_QUANTITY}(?:在|到|去了|进了)?|(?:人|敌人|对面)(?:在|到|去了|进了))"
)
_LEAD = re.compile(r"(?:注意|小心|还有|然后|另外|在|看见|看到|我看见|我看到|哎|啊)*")
_JOINER = re.compile(r"(?:和|还有|然后|另外|以及)$")
_CLAUSE = re.compile(r"([^,。.!?;、:\r\n]+)([?!]*)")
_QUESTION = re.compile(r"吗|么|有没|是不是|多少|在哪|[嘛吧]$")


def _normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_VARIANTS)
    # Keep the boundary in "B1 2个" so it cannot turn into "B12个".
    folded = re.sub(r"[^\S\r\n]+", " ", folded)
    return re.sub(r"(?<![0-9]) | (?![0-9])", "", folded)


def _count(match):
    value = match["count"]
    if value is None:
        return None
    return int(value) if value.isascii() else _NUMBERS[value]


def _after_location(phrase):
    """Only accept a whole report, not the number in e.g. 一个烟."""
    phrase = phrase.strip()
    half = len(phrase) // 2
    if half >= 2 and phrase[:half] == phrase[half:]:
        phrase = phrase[:half]
    return _REPORT.fullmatch(phrase)


def report_spans(clause):
    """Locate possible names in a complete report before phonetic matching.

    Accept only simple name + report sequences or a preposed report. Preserve
    offsets in the original clause and reject unmatched tails such as 一个烟.
    """
    text = _normalize(clause)
    indices = [i for i, ch in enumerate(clause) if not ch.isspace()]
    # A kill tally such as 杀敌两名 sounds like 沙地两名 but has no location.
    if (len(text) != len(indices) or _QUESTION.search(text) or _KILL_COUNT.fullmatch(text)
            or re.search(r"我去|我们|你去|你们|队友|自己|别去|没有|没人|不要", text)):
        return []
    before = _BEFORE.match(text)
    if before and before.group().endswith(("在", "到", "去了", "进了", "个", "名")):
        if 2 <= len(text) - before.end() <= 4:
            return [(indices[before.end()], indices[-1] + 1)]
        return []
    pos = _LEAD.match(text).end()
    spans = []
    while pos < len(text):
        for end in range(pos + 2, min(pos + 4, len(text) - 1) + 1):
            report = (_SNIPER.match(text, end) or _REPORT.match(text, end)
                      or _MOVING.match(text, end))
            if report:
                spans.append((indices[pos], indices[end - 1] + 1))
                pos = report.end()
                break
        else:
            return []
    return spans


class CallParser:
    """Compile the map aliases once for all utterances in a batch."""

    def __init__(self, dictionary=DICTIONARY):
        self.dictionary = Path(dictionary)
        data = json.loads(self.dictionary.read_text(encoding="utf-8-sig"))
        self.map = data["map"]
        self.version = data["version"]
        self.aliases = {}
        for entry in data["locations"]:
            for label in [entry["name"], *entry["aliases"]]:
                key = _normalize(label)
                if not key or self.aliases.setdefault(key, entry["id"]) != entry["id"]:
                    raise ValueError(f"Empty or ambiguous location alias: {label!r}")
        if not self.aliases:
            raise ValueError("Empty location dictionary")
        # Consume A大门 / 中路门 / B1 before looking for a number.
        names = sorted(self.aliases, key=len, reverse=True)
        self.locations = re.compile("|".join(
            re.escape(name) + (r"(?![0-9])" if name[-1].isdigit() else "")
            for name in names
        ))

    def _clause(self, clause):
        """Yield None for non-reports so only immediate repetitions collapse."""
        if _B_ENTRY.fullmatch(clause) and "b包点" in self.aliases:
            yield {"location": self.aliases["b包点"], "count": None}
            return
        places = list(self.locations.finditer(clause))
        if not places or _QUESTION.search(clause):
            yield None
            return
        lead = clause[:places[0].start()]
        if len(places) > 1 and places[-1].end() == len(clause):
            # In a complete list of preposed reports every location must have
            # its own lead. Do not consume an ordinary postposed count.
            leads = [_BEFORE.fullmatch(clause[places[i-1].end() if i else 0:p.start()])
                     for i, p in enumerate(places)]
            if all(leads):
                for place, before in zip(places, leads):
                    yield {"location": self.aliases[place.group()], "count": _count(before)}
                return
        for i, place in enumerate(places):
            # Each gap belongs to the place on its left. Never borrow a
            # preceding count for the next place in an unpunctuated list.
            more = i + 1 < len(places)
            end = places[i + 1].start() if more else len(clause)
            phrase = clause[place.end():end]
            if more:
                phrase = _JOINER.sub("", phrase)
            if i == 0 and lead and phrase in ("", "了"):
                evidence = _BEFORE.fullmatch(lead)
                if not evidence:
                    yield None
                    return
            elif i == 0 and not _LEAD.fullmatch(lead) and not (
                lead == "我在" and phrase.startswith(("看到", "看见"))
            ):
                yield None
                return
            else:
                evidence = (_after_location(phrase) or _MOVING.fullmatch(phrase)
                            or _CARRIER.fullmatch(phrase))
            if evidence or any(rule.fullmatch(phrase.strip()) for rule in (_SNIPER, _PRESENCE, _ARRIVAL)):
                yield {"location": self.aliases[place.group()],
                       "count": _count(evidence) if evidence else None}
            else:
                yield None
                # An unrecognised gap could be a directive for the next place.
                if phrase not in ("", "没人", "没有人", "没敌人"):
                    return

    def parse(self, text):
        calls = []
        previous = None
        for clause, ending in _CLAUSE.findall(_normalize(text)):
            if "?" in ending:
                previous = None
                continue
            for call in self._clause(clause):
                if call is not None and call != previous:
                    calls.append(call)
                previous = call
        return calls

    def has_location(self, text):
        text = _normalize(text)
        return bool(self.locations.search(text)) or (
            "b包点" in self.aliases and any(_B_ENTRY.fullmatch(part) for part, _ in _CLAUSE.findall(text))
        )


@cache
def _default_parser():
    return CallParser()


def parse_calls(text):
    """Return ordered {location, count} pairs for one caption, without history."""
    return _default_parser().parse(text)
