"""按读音检索整句候选。候选只用于复听，不能直接当作报点。"""
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from .clauses import landmarks

# 只列语义不同或常有别读的地点。B1、B2 均按层数读。
_TERMS = ("A大", "A门", "A小", "小道", "A斜", "斜坡", "A包", "A点", "A台", "平台", "台下",
          "大坑", "蓝车", "蓝箱", "沙地", "警家", "CT", "匪家", "中门", "中远", "中路", "匪口",
          "暗道", "L位", "X箱", "油桶", "大箱", "B一", "B二", "B通", "B洞", "B门", "狗洞",
          "B包", "B点", "后花", "忍者位")
_READINGS = {"A": ("ei", "ai", "yi"), "B": ("bi",), "C": ("xi", "si"), "L": ("el", "ei", "ai"),
             "X": ("cha", "xia"), "T": ("ti",), "1": ("yi",), "2": ("er",)}
# A place in a sentence and a site-only rotation are different hypotheses.
_SUFFIX = ("", "的", "后", "里", "近点", "还有", "有", "有人", "来了", "上了", "进了", "出了",
           "上去了", "贴了", "走路", "脚步", "狙", "一把狙", "有狙", "有把狙", "一滴", "多", "被顶了")
_COUNTS = ("一个", "两个", "三个", "四个", "五个", "俩")
_FILLER = re.compile(r"^(?:(?:啊|嗯|哎|诶|呃|哦|唉|我操|我靠)+)(?=..)")
_REPEAT = re.compile(r"(.{1,8}?)\1{1,5}")
_INVALID = re.compile(r"(我(?:们|要|去|来|给|先|在)|咱|你们|请问|有没|倒了|没[有进人]|死了|"
                      r"给我|帮我|帮忙|小心|注意|不要|别[去上跑打急]|那把|要不|应该|可能|我想|"
                      r"打算|去抢|去拿|能上|能去|下把|没事|买|发把|捡|怎么|哪[里个]|吗|么样|是吧|吧$)")


def compact(text):
    return re.sub(r"[^A-Z0-9一-鿿]", "", unicodedata.normalize("NFKC", text).upper())


def unit(text):
    token = compact(text)
    repeat = _REPEAT.fullmatch(token)
    if repeat:
        return repeat[1], len(token)//len(repeat[1])
    return token, 1


@lru_cache(maxsize=8192)
def sounds(text):
    from src.correction.phonetics import syllables
    return tuple(s.rstrip("12345") or s for s in syllables(text))


@lru_cache(maxsize=4096)
def cost(phone, target):
    from src.correction.phonetics import substitution
    return min(substitution(phone, other) for other in _READINGS.get(target, sounds(target)))


@dataclass(frozen=True)
class Reading:
    name: str
    text: str
    count: int | None = None
    kind: str = "place"

    @property
    def location(self):
        return landmarks()[0][self.name]


def _forms():
    for name in _TERMS:
        for end in _SUFFIX:
            yield Reading(name, name+end)
        for q, value in zip(_COUNTS, (1, 2, 3, 4, 5, 2), strict=True):
            yield Reading(name, q+name, value)
            yield Reading(name, name+q, value)
        for end in ("上一个", "有一个", "还有一个"):
            yield Reading(name, name+end, 1)
    for site in ("A", "B"):
        for phrase in ("打{}了", "去{}了", "转{}了", "全{}", "全{}了"):
            yield Reading(site, phrase.format(site), kind="site")
        for end in ("进", "进了", "进来了", "过了", "来了", "出了", "有人"):
            yield Reading(site, site+end)
        for n, count in zip(_COUNTS, (1, 2, 3, 4, 5, 2), strict=True):
            yield Reading(site, site+n, count)
            yield Reading(site, n+site, count)
    for name in ("小道", "L位", "A小", "A大", "中门", "B门", "警家"):
        yield Reading(name, name+"一", 1, "cut")
    yield Reading("L位", "中远L位")
    yield Reading("X箱", "中门X箱后")


@lru_cache(maxsize=1)
def _vocabulary():
    import numpy as np

    words = tuple(_forms())
    alphabet = sorted(set("".join(w.text for w in words)))
    codes = {ch: n for n, ch in enumerate(alphabet)}
    matrices = {}
    for n in sorted({len(w.text) for w in words}):
        values = [w for w in words if len(w.text) == n]
        matrices[n] = (tuple(values), np.array([[codes[ch] for ch in w.text] for w in values]))
    return alphabet, matrices


@lru_cache(maxsize=1024)
def _costs(phone):
    import numpy as np

    return np.array([cost(phone, ch) for ch in _vocabulary()[0]], dtype=np.float32)


@lru_cache(maxsize=8192)
def nearest(token):
    """发音距离对齐整个短语。允许吞掉一个音节，但不能省略整段。"""
    import numpy as np

    phones = sounds(token)
    n = len(phones)
    if not 1 < n <= 8:
        return ()
    grid = np.stack([_costs(p) for p in phones])
    ranked = []
    for width, (words, matrix) in _vocabulary()[1].items():
        if abs(width - n) > 1 or min(width, n) < 2:
            continue
        size = min(width, n)
        left = grid[np.arange(size), matrix[:, :size]]
        if n == width:
            costs = left.sum(axis=1)
        else:
            right = grid[np.arange(n-size, n), matrix[:, width-size:]]
            # Minimum over all possible positions of the single skipped syllable.
            costs = right.sum(axis=1) + .66 + np.minimum(
                0, (left-right).cumsum(axis=1).min(axis=1))
        costs = costs / max(n, width)
        for i in np.argsort(costs, kind="stable")[:12]:
            if costs[i] <= .47:
                ranked.append((round(float(costs[i]), 4), words[i]))
    return tuple(sorted(ranked, key=lambda pair: pair[0])[:16])


def fragments(text):
    token = compact(text)
    if not 2 <= len(token) <= 18:
        return ()
    parts = re.split(r"[,，。.!！?？、;；]", text)
    units = [token, _FILLER.sub("", token)]
    if len(token) > 4:
        units.extend(compact(w) for w in parts if len(w) >= 2)
    # Speech without a comma often runs straight from a finished action
    # into the next noun phrase, or from a count into a repeated order.
    units.extend(p for p in re.split(r"(?<=了)|(?=别.{1,4}别)|(?<=个)(?=[我你])", token) if len(p) >= 2)
    if (echo := re.fullmatch(r"(.{2,5}?)(.{2,5}?)\2{1,3}", token)):
        units.extend(echo.groups())
    return tuple(dict.fromkeys(unit(w.rstrip("啊呀哦"))[0] for w in units if w))


def propose(texts):
    """每个模型家族只计一次支持，复读、变速和多提示不重复计票。"""
    support = {}
    for key, text in texts.items():
        family = key.split("-")[0]
        for word in fragments(text):
            for error, hypothesis in nearest(word):
                by_family = support.setdefault(hypothesis, {})
                by_family[family] = min(error, by_family.get(family, 1.))
    ranked = []
    for hypothesis, scores in support.items():
        ordered = sorted(scores.values())
        # Cap evidence at three distinct decoders.
        merit = ordered[0] - sum(max(0, .40-v)*.24 for v in ordered[1:3])
        ranked.append((round(merit, 4), hypothesis))
    return sorted(ranked, key=lambda entry: (entry[0], entry[1].text))


def eligible(row):
    if not 300 <= row["duration_ms"] <= 4500 or not row.get("text"):
        return False
    word = compact(row["text"])
    if not 2 <= len(word) <= 22 or _INVALID.search(word):
        return False
    if row["calls"]:
        return len(row["calls"]) == 1 and row["calls"][0]["location"] in ("b1", "b2", "b_tunnels", "sand")
    return row.get("refinement") in (None, "barrel-review", "ramp-review", "pit-motion",
                                    "floor-review", "short-side-review", "site-review")
