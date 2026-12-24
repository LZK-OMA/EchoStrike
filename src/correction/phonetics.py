"""Mandarin syllable costs for short location names."""
import re
import unicodedata
from functools import lru_cache

from pypinyin import Style, lazy_pinyin


_SPOKEN = {"a": "ei", "b": "bi", "l": "el", "c": "xi", "t": "ti",
           "v": "wei", "1": "yi1", "2": "er4"}
_SYLLABLE = re.compile(r"(zh|ch|sh|[bpmfdtnlgkhjqxrzcswy])?([a-z]+)([1-5]?)")
_INITIAL_PAIRS = {"zh z", "ch c", "sh s", "l n", "f h"}
_FINAL_PAIRS = {"an ang", "en eng", "in ing", "ian iang", "uan uang"}


def syllables(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    parts = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True,
                        errors=lambda unknown: list(unknown))
    return tuple(_SPOKEN.get(part, part) for part in parts if not part.isspace())


def readings(entry):
    """Use canonical tones only where the dictionary agrees on the syllable."""
    canonical = syllables(entry["name"])
    variants = {canonical, *(syllables(alias) for alias in entry["aliases"])}
    for pronunciation in entry["pronunciations"]:
        parts = pronunciation.split()
        if len(parts) == len(canonical):
            parts = [base if base.rstrip("12345") == part else part
                     for base, part in zip(canonical, parts)]
        if not parts:
            raise ValueError("Empty location pronunciation")
        variants.add(tuple(parts))
    return sorted(variants)


def _cost(a, b, pairs, near, far):
    if a == b:
        return 0.0
    return near if f"{a} {b}" in pairs or f"{b} {a}" in pairs else far


@lru_cache(maxsize=4096)
def substitution(source, target):
    if source == target:
        return 0.0
    # Letter A in a mixed Chinese/English call, heard as ai or yi.
    if target == "ei" and source.rstrip("12345") in ("ai", "yi"):
        return 0.24
    left, right = _SYLLABLE.fullmatch(source), _SYLLABLE.fullmatch(target)
    if not left or not right:
        return 1.0
    i, f, tone = left.groups("")
    j, g, other = right.groups("")
    return (_cost(i, j, _INITIAL_PAIRS, 0.14, 0.42)
            + _cost(f, g, _FINAL_PAIRS, 0.16, 0.50)
            + (0.08 if tone and other and tone != other else 0.0))


def distance(source, target):
    """Weighted edit cost divided by the longer syllable sequence length."""
    previous = list(range(len(target) + 1))
    for i, a in enumerate(source, 1):
        current = [i]
        for j, b in enumerate(target, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + substitution(a, b)))
        previous = current
    return previous[-1] / max(1, len(source), len(target))
