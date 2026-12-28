"""An independent parsing ablation on the same selected captions."""
import re

from experiments.asr4_team import parse_team, unsafe
from src.nlu.parser import _normalize


# A complete, qualified place name. Do not promote a floorless site or a
# classifier such as B一个. A dropped packet or weapon never specifies a count.
_PLACE = re.compile(r"(b[一二12])区|(小道|平台|斜坡)上")
_PLAYER = re.compile(r"(?:(?P<first>b[一二12])(?:没见|没看到|没人)[,、]?)?"
                     r"(?P<place>b[一二12])有个(?:带包|背包|拿包|丢包|下包|架枪|拿狙)的[啊呀]?")
_END = re.compile(r"[!。.]+$")
_REPEATED = re.compile(r"(b[12一二])有[,、]?\1有[,、]?")


def parse_short(text):
    original = parse_team(text)
    if original:
        return original
    clause = _END.sub("", _normalize(text))
    place = _PLACE.fullmatch(clause)
    if place and not unsafe(text):
        return parse_team(place[1] or place[2])
    repeated = _REPEATED.fullmatch(clause)
    if repeated and not unsafe(text):
        return parse_team(repeated[1])
    # A new, explicit player description can supersede a negative observation
    # only if it names the same floor again. Reject questions and extra tails.
    player = _PLAYER.fullmatch(clause)
    if player and (not player["first"] or parse_team(player["first"]) == parse_team(player["place"])):
        return parse_team(player["place"])
    return []
