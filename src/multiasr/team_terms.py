"""Dust II live vocabulary. Only the current clip's decodes enter these rules."""
import re
from functools import lru_cache

from .short_voice import _change, _compact, _locations

# CT alone in an ordinary sentence can denote a team. Only these complete
# locative alarms use the team's shorthand for CT Spawn.
_CT = re.compile(r"(?:哎呀|哎|诶|啊)?(?:(?:CT){2,4}|(?:CT杀的我){1,3}|CT有人)")
_CROSS = re.compile(r"(?P<phrase>过B(?:了|(?:[一1]滴血?|狙腿)的?)?)(?P=phrase)?")
_HP = re.compile(r"(?:过B|[过锅戈隔国货高快][B壁币逼])(?:一|1)[滴低地D]的?")
_LEG = re.compile(r"(?:过B|[过锅][逼壁币B])(?:狙腿|鸡腿)")
_SAND = re.compile(r"([沙砂][里理力利黎迪地])有狙(?:击手)?[啊呀]?")
_SNIPER = re.compile(r"[沙砂少][^没无不别买捡丢掉我你?？]{1,2}(?:狙|狙击手|G)[啊呀]?")
# A question can end before a separate declarative clause. Do not strip
# embedded qualifiers, self instructions or question marks from the report.
_EXIT = re.compile(r"(?:要[吗么]\?(?:我出?)?)?他们[A一]([大小])出了[啊呀]?")
_PROMPTS = ("plain", "team", "places")


def _words(candidates):
    return [_compact(candidates.get(k, "")).replace("過", "过").replace("殺", "杀")
            for k in ("q06-terms", "q17-team")]


@lru_cache(maxsize=1)
def _ranker():
    from src.correction import Corrector
    return Corrector()


def _route_kind(token, pair):
    if all(_CROSS.fullmatch(t) for t in pair) and pair[0] == pair[1]:
        return "cross"
    if _HP.fullmatch(token) and all(_HP.fullmatch(t) for t in pair) and any("滴" in t for t in pair):
        return "hp"
    if _LEG.fullmatch(token) and all(_LEG.fullmatch(t) for t in pair):
        return "leg"
    return None


def _kind(row, candidates):
    if row["calls"] or not row["text"] or row.get("refinement") or not 0 < row["duration_ms"] <= 3000:
        return None
    token = _compact(row["text"]).replace("過", "过").replace("殺", "杀")
    pair = _words(candidates)
    if not token or not all(pair):
        return None
    exit_match = _EXIT.fullmatch(token)
    if token in pair and exit_match:
        side = exit_match[1]
        if all((hit := _EXIT.fullmatch(t)) and hit[1] == side for t in pair) and any(
                "他们A" in t for t in pair):
            return "exit"
    if any(re.search("[?？吗么嘛]", t) for t in [token, *pair]):
        return None
    if token in pair and all(_CT.fullmatch(t) for t in pair):
        return "ct"
    if token in pair and all(t == token for t in pair) and token in ("过斜坡了", "过A斜坡了"):
        return "ramp"
    # A routed caption may have supplied the B while both initial decodes
    # retained only its sound. Never turn a numeric floor into a health claim.
    if token in pair or any(_compact(t) == token for k, t in candidates.items() if k.startswith(("q06-", "q17-"))):
        kind = _route_kind(token, pair)
        if kind:
            return kind
    sand = _SAND.fullmatch(token)
    if sand and token in pair and all(_SNIPER.fullmatch(t) for t in pair):
        rank = _ranker()._rank(sand[1])
        if (rank["best"]["location"] == "sand" and rank["best"]["distance"] <= .25
                and rank["margin"] >= .20):
            return "sand"
    return None


def needs_terms(row, candidates):
    return _kind(row, candidates) in ("sand", "exit", "hp", "leg")


def _movement(row, text, uncertain=False):
    # '过 B' describes a defender crossing from Mid Doors. Neither possible
    # destination is an assertion of occupancy at the time of this utterance.
    kind = "crossing-review" if uncertain else "crossing"
    return dict(_change(row, kind, text, []),
                movement=dict(side="CT", origin="mid_doors", toward="site_b",
                              possible=["sand", "site_b"]))


def resolve_terms(row, candidates):
    kind = _kind(row, candidates)
    if not kind:
        return row
    text = row["text"]
    if kind == "ct":
        return _change(row, "ct-spawn", text, [dict(location="ct_spawn", count=None)])
    if kind == "ramp":
        return dict(_change(row, "ramp-motion", text, []), hint_location="a_ramp")
    if kind == "cross":
        return _movement(row, text)
    views = [{_compact(candidates.get(model + "-" + label, "")).replace("過", "过")
              for label in _PROMPTS} - {""} for model in ("small", "medium")]
    if kind == "exit":
        side = _EXIT.fullmatch(_compact(text))[1]
        tail = "他们A" + side + "出了"
        if all(any(re.fullmatch(r"(?:要[吗么]\?)?" + tail + "[啊呀]?", t) for t in v) for v in views):
            fixed = ("要吗？" if "?" in _compact(text) else "") + tail + "。"
            return _change(row, "exit-report", fixed, [dict(location=_locations()["A"+side], count=None)])
    if kind == "sand":
        # The two Whisper models must each hear the opening syllable and
        # weapon. A different explicit landmark vetoes the phonetic repair.
        if any(any(alias in s and key != "sand" for alias, key in _locations().items())
               for v in views for s in v):
            return row
        if all(any(_SNIPER.fullmatch(t) and t.startswith(("沙", "砂")) for t in v) for v in views):
            original = _SAND.fullmatch(_compact(text))[1]
            return _change(row, "sand-phonetic", text.replace(original, "沙地", 1),
                           [dict(location="sand", count=None)])
    if kind == "hp":
        exact = re.compile(r"过B[1一][滴D](?:血|了|的)?")
        routed = any(exact.fullmatch(_compact(t)) for k, t in candidates.items() if k.startswith(("q06-", "q17-")))
        hits = sum(any(exact.fullmatch(t) for t in v) for v in views)
        if hits and (routed or hits == 2 or "B" in _compact(text)):
            return _movement(row, "过B一滴" + ("的" if _compact(text).endswith("的") else "") + "。")
    if kind == "leg":
        if all(any(re.fullmatch("过B[^没无不别你我?？12]{2}", t) for t in v) for v in views):
            return _movement(row, "过B狙腿。", uncertain=True)
    return row
