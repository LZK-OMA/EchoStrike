"""Conservative second pass for complete captions, independent of annotations."""
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from experiments.asr4_challenger import echo
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import mentions, parse_team, unsafe
from experiments.compare_models import normalize
from src.correction.phonetics import distance, syllables


_FLOORS = {"b1", "b2"}
_GEAR = re.compile(r"烟|闪|火|雷|捡|买|ak|awp|m4|发把")
_FLOOR_WORD = re.compile(r"b[一二12]层")
_LETTER = re.compile(r"b+")
_LOOP = re.compile(r"(b[一二12])\1{3,}")
_CLASSIFIER = re.compile(r"b[一二12][个名把颗发]")
_TERMS = frozenset("ab甲包烟闪火雷枪狙")
_PREDICATE = re.compile(r"(.{1,4}有)\1")
_REPEATED_FLOOR = re.compile(r"(b[12一二]有)\1")
_NUMBERED = re.compile(r"(b[一二12])\1{1,2}")
_HAN = re.compile(r"[\u3400-\u9fff]")


@dataclass(frozen=True)
class Caption:
    token: str
    names: tuple
    calls: frozenset
    guarded: bool
    phones: tuple

    @property
    def floors(self):
        return _FLOORS.intersection(self.names)


@lru_cache(maxsize=4096)
def _caption(text):
    folded = normalize(text)
    return Caption(folded, tuple(mentions(text)),
                   frozenset((c["location"], c["count"]) for c in parse_team(text)),
                   unsafe(text) or bool(_GEAR.search(folded)), syllables(folded))


def _layer_match(before, after):
    """Match repeated explicit layer words to the same number of literal floor names."""
    return bool(_NUMBERED.fullmatch(after) and before == "b层" * (len(after) // 2))


def _floor_rank(old, candidate, votes, cost, limit):
    """Require literal floor evidence in the proposed caption, never in a lookup table."""
    if not candidate.floors or old.floors or not old.token:
        return None
    if old.token == "b" or _LOOP.search(candidate.token) or _CLASSIFIER.search(candidate.token):
        return None
    if old.guarded != candidate.guarded or (old.guarded and (candidate.calls or old.calls)):
        return None
    # A repeated letter can be superseded by a caption with an explicit floor.
    # Preserve every other report, including unknown counts. An isolated B stays B.
    if _LETTER.fullmatch(old.token) and (not candidate.calls or len(candidate.floors) != 1):
        return None
    if not _LETTER.fullmatch(old.token) and not old.calls <= candidate.calls:
        return None
    if {loc for loc, _ in candidate.calls - old.calls} - _FLOORS:
        return None
    repeated = (not old.names and not old.guarded and not candidate.guarded
                and _PREDICATE.fullmatch(old.token) and _REPEATED_FLOOR.fullmatch(candidate.token))
    layers = votes >= 2 and _layer_match(old.token, candidate.token)
    if (cost > limit and not (votes >= 2 and _FLOOR_WORD.fullmatch(candidate.token) and cost <= 0.90)
            and not ((repeated or layers) and cost <= 0.50)):
        return None
    return (4, len(candidate.calls), votes, -cost, bool(re.search("b[12]", candidate.token)))


def _short_rank(old, candidate, votes, cost, agreement_limit, spelling):
    """Only replace weak short text. Leave tactical cues and explicit reports intact."""
    if not old.token or old.calls or old.floors or candidate.floors:
        return None
    # A long foreign-language decode can dominate CER on a very short clip.
    # Fall back only to an agreed Mandarin non-report.
    if (spelling and not candidate.calls and not candidate.names and votes >= 3 and len(old.token) >= 6
            and not _HAN.search(old.token) and _HAN.search(candidate.token) and not old.names):
        return (1, votes, -cost)
    if (spelling and not old.names and not candidate.names and not candidate.calls
            and len(old.token) == len(candidate.token) >= 2 and cost <= 0.15):
        changes = [(a, b) for a, b in zip(old.token, candidate.token) if a != b]
        if (len(changes) == 1 and changes[0][0] not in _TERMS and changes[0][1] in _TERMS
                and _HAN.search(candidate.token) and old.guarded == candidate.guarded):
            return (1, votes, -cost)
    if old.guarded or candidate.guarded or old.names:
        return None
    if candidate.calls:
        # Require a real alias, not an isolated letter or a floor-free B.
        if not candidate.names or _LETTER.fullmatch(candidate.token):
            return None
        repeated = max(Counter(candidate.names).values()) >= 2
        if (repeated and cost <= 0.50) or (votes >= 2 and cost <= agreement_limit):
            return (3, votes, -cost)
    elif candidate.names and votes >= 2 and cost <= 0.35:
        return (2, votes, -cost)
    return None


def recurring(primary, text):
    """Restrict high-echo prompts to aligned repeats with a predicate or layer word."""
    before, after = normalize(primary), normalize(text)
    return bool((_layer_match(before, after)
                 or (_PREDICATE.fullmatch(before) and _REPEATED_FLOOR.fullmatch(after)))
                and not unsafe(primary) and not unsafe(text))


def choose_index(primary, alternatives, duration_ms, *, floors=True, short=True, limit=0.35,
                 agreement_limit=0.80, spelling=True):
    """Inputs are corrected whole strings. Return -1 to retain the primary."""
    if duration_ms <= 0 or not 0 <= limit <= 1 or not 0 <= agreement_limit <= 1:
        raise ValueError("Invalid duration or distance limit")
    old = _caption(primary)
    if not old.token:
        return -1
    alternatives = tuple(alternatives)
    choices = [(i, _caption(text)) for i, text in enumerate(alternatives)
               if text.strip() and "\ufffd" not in text and not echo(text, duration_ms)]
    support = Counter(c.token for _, c in choices)
    layer_choices = {c.token for _, c in choices if _layer_match(old.token, c.token)}
    eligible = []
    for i, c in choices:
        if not c.token or c.token == old.token:
            continue
        cost = distance(old.phones, c.phones)
        votes = support[c.token]
        rank = _floor_rank(old, c, votes, cost, limit) if floors else None
        if rank is not None and c.token in layer_choices and len(layer_choices) > 1:
            continue
        if rank is not None and old.guarded:
            # Never trade an instruction or question for a newly actionable
            # clause. Preserve an explicit negation before a second observation.
            if parse_short(alternatives[i]) and (
                    not re.search("没见|没看到|没人", old.token) or re.search("[?？]|我|你|别|不|吗", primary)):
                continue
        if rank is None and short and duration_ms < 1000:
            same_question = bool(re.search("[?？]", primary)) == bool(re.search("[?？]", alternatives[i]))
            rank = _short_rank(old, c, votes, cost, agreement_limit, spelling and same_question)
        if rank is not None:
            eligible.append((rank, -i))
    return -max(eligible)[1] if eligible else -1
