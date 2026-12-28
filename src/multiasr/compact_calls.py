"""Recover complete, short location statements from live acoustic hypotheses."""
import re

from .short_voice import _change, _compact, _locations

_DIGITS = str.maketrans("一两二三四五俩", "1223452")
_QTY = r"[1-5]个?"
_EXIT = re.compile(r"(A[大小])(?:要?出了?)?(?:\1出了){1,3}")
_SPLIT = re.compile(rf"(?P<n>{_QTY})中(?:路)?(?P<k>{_QTY})A?小")
_REPEAT = re.compile(r"(?P<n>[1-5])中(?:路)?(?P<phrase>(?P=n)中(?:路)?[1也音]小)(?P=phrase)")
_LAST = re.compile(rf"(?:还有|还剩|剩下)?({_QTY})中(?:路)?(?:呢|的)?")
_WEAPON = r"(?:法[玛马]斯|M[4四]|AK|鸟狙|大狙|AWP|冲锋枪)"
_GUNS = re.compile(rf"(?P<place>A大|A小|小道|中路|中门|暗道|沙地|B门)(?:位)?(?:你)?(?:一[把个]?|有)?"
                   rf"{_WEAPON}(?:一[把个]?{_WEAPON})?[啊呀]?")
_MID_KILL = re.compile(rf"([1-5])中(?:路)?杀人的(?:1个)?{_WEAPON}(?:1个)?{_WEAPON}")
_AMBIGUOUS = re.compile(r"啊到了|按[到道哪大][一1]个.{0,6}|(?:按到|暗到|安道|按道|安到)(?:位|[一1]个?|按到|安道|暗到|按道|安到)")
_DARK = re.compile(r"(?:暗道|按到|安到|暗到|按道|安道)(?:[一1]个|有个|位|里)?")
_L_END = re.compile(r"[^?吗么我你看去架守别没不]{1,9}[哎诶]L位")


def _word(text):
    return _compact(text).replace("M四", "M4").replace("法马斯", "法玛斯")


def _parts(row, evidence):
    return [_word(t) for t in (row["text"], evidence.get("q06-terms", ""), evidence.get("q17-team", ""))]


def _split(word):
    # Accept an initial false start only when both location/count pairs follow it.
    word = re.sub(r"^不是吧\??", "", word).translate(_DIGITS)
    word = re.sub(r"^([1-5]个中)[1-5]个1(?=\1)", "", word)
    hit = _REPEAT.fullmatch(word)
    if hit:
        return int(hit["n"]), 1
    hit = _SPLIT.fullmatch(word)
    if hit:
        return int(hit["n"][0]), int(hit["k"][0])


def _call(location, count=None):
    return dict(location=location, count=count)


def _eligible(row):
    return not row.get("refinement") and not row["calls"] and 0 < row["duration_ms"] <= 3200


def needs_support(row, evidence):
    if not _eligible(row):
        return False
    word, a, b = _parts(row, evidence)
    if row["duration_ms"] <= 1600 and _AMBIGUOUS.fullmatch(word):
        return any(re.match(r"(暗[道到]|按[大到道]|安[到道])", t) for t in (a, b))
    if _L_END.fullmatch(word):
        return all(t.endswith(("哎L位", "诶L位")) for t in (a, b))
    return bool(_MID_KILL.fullmatch(word.translate(_DIGITS)))


def _dark(row, pair, views, ctc):
    normalized = [re.sub("暗到|安道|按到|安到|按道", "暗道", t).replace("1", "一") for t in pair]
    if normalized[0] == normalized[1] and normalized[0] in ("暗道一个", "暗道暗道"):
        target = normalized[0]
        if any(target in v for v in views) and (target in pair or all(target in v for v in views)):
            return _change(row, "dark-count", target + "。", [_call("dark_path", 1 if target.endswith("个") else None)])
    # A noisy tail after the quantity need not be invented to recover the report.
    if all(any(re.fullmatch(r"暗道[一1]个[^?吗么呢]{0,5}", t) for t in v) for v in views):
        if all(re.match(r"按[哪大到道][一1]个", t) for t in pair):
            return _change(row, "partial-dark", "暗道一个，…", [_call("dark_path", 1)])
    if all(_DARK.fullmatch(t) for t in pair) and any(t.startswith("暗道") for t in pair):
        if all("暗道一个" in v for v in views):
            return _change(row, "dark-count", "暗道一个。", [_call("dark_path", 1)])
    if "暗道位" in pair and any(v == ["暗道里", "暗道里"] for v in views):
        if ctc in ("暗道位", "按到位", "暗到位", "安道位") and "啊到了" in pair:
            return _change(row, "dark-place", "暗道位。", [_call("dark_path")])
        return _change(row, "dark-review", row["text"], [])
    return row


def _long_conflict(row, evidence):
    word, a, b = _parts(row, evidence)
    if not (_eligible(row) and row["duration_ms"] <= 2100 and word in (a, b)):
        return False
    prefix = r"[我哇](?:操|艹|草|才)?[一A]?"
    if all(re.fullmatch(prefix + r"大(?:爷的|一大|了)", t) for t in (a, b)):
        return True

    # The final vowel of da can merge into the following letter A (dai).
    # Only widen the request for a second listen. Keep a literal 大 in the
    # longer transcript and require the short competing one to end in 了.
    for longer, shorter in ((a, b), (b, a)):
        if re.fullmatch(prefix + r"大(?:爷的|一大)", longer):
            hit = re.fullmatch(prefix + r"([\u4e00-\u9fff])了", shorter)
            if hit:
                from .voice_frames import syllable
                return syllable(hit[1]) in ("da", "dai")
    return False


def compact_call(row, evidence, support):
    # Flag a forced B1 decision if the free transcripts only repeat the site.
    if (row.get("selected") == "whisper-contrast" and not row.get("refinement")
            and row["calls"] == [_call("b1")] and row["duration_ms"] <= 1300
            and _word(row["text"]) == "B一B一B一"
            and _word(evidence.get("q06-terms", "")) == _word(evidence.get("q06-slow", "")) == "BBB"
            and _word(evidence.get("q17-team", "")) in ("BBB", "逼逼逼")
            and not any(re.search(r"B[一二12]", _word(v)) for v in evidence.values())):
        return dict(_change(row, "floor-review", row["text"], []), floor_candidate="B1")
    if not _eligible(row):
        return row
    words = _parts(row, evidence)
    word, a, b = words
    if not a or not b or word not in (a, b):
        return row
    def report(kind, *calls, text=None):
        return _change(row, kind, text or row["text"], list(calls))
    if _long_conflict(row, evidence):
        if all(re.fullmatch(r"[哇我](?:操|艹|草)?(?:[一A]大){2}", _word(support.get("medium-" + k, "")))
               for k in ("plain", "game", "radio")):
            # One Whisper checkpoint, even with several prompts, is one vote.
            return report("long-repeat-review")
    if needs_support(row, evidence):
        views = [[_word(support.get(f"{m}-{i}", "")) for i in (0, 1)] for m in ("q06", "q17")]
        if _AMBIGUOUS.fullmatch(word):
            return _dark(row, (a, b), views, _word(evidence.get("ctc-100", "")))
        if _L_END.fullmatch(word) and all(any(t.endswith(("哎L位", "诶L位")) for t in v) for v in views):
            return report("landmark-tail", _call("l_corner"))
        kill = _MID_KILL.fullmatch(word.translate(_DIGITS))
        if kill and all(any((h := _MID_KILL.fullmatch(t.translate(_DIGITS))) and h[1] == kill[1]
                            for t in v) for v in views):
            return report("mid-weapons", _call("mid", int(kill[1])))
        return row

    if all(_EXIT.fullmatch(t) and t[:2] == word[:2] for t in words):
        return report("route-exit", _call(_locations()[word[:2]]))
    split = _split(word)
    if split and _split(a) == _split(b) == split:
        n, k = split
        return report("mid-short", _call("mid", n), _call("short_a", k),
                      text=f"中路{n}个，A小{k}个。")
    weapon = _GUNS.fullmatch(word)
    if weapon and all(_GUNS.fullmatch(t) and t.replace("一个", "一") == word.replace("一个", "一")
                      for t in (a, b)):
        return report("weapon-place", _call(_locations()[weapon["place"]]))
    if a != b:
        return row
    last = _LAST.fullmatch(word.translate(_DIGITS))
    if last:
        return report("mid-count", _call("mid", int(last[1][0])))
    return row


def finish_compact(rows, evidence, models, waves, requests, classifier=None):
    indices = [i for i, row in enumerate(rows) if needs_support(row, evidence[i])]
    requests["compact-support"] = len(indices)
    extra = models.relisten(waves, indices, compact=True) if indices else []
    by_index = dict(zip(indices, extra, strict=True))
    requests["compact-ctc"] = 0
    for i in indices:
        if ("暗道位" in _parts(rows[i], evidence[i]) and _word(rows[i]["text"]) == "啊到了"
                and "ctc-100" not in evidence[i]):
            if classifier is None:
                classifier = models.cpu(False, True)[0][1]
            evidence[i]["ctc-100"] = classifier(waves[i])
            requests["compact-ctc"] += 1
    conflicts = [i for i, row in enumerate(rows) if _long_conflict(row, evidence[i])]
    requests["long-conflict"] = len(conflicts)
    if conflicts:
        heard = models.plain_sites(waves, conflicts, accents=set(conflicts))
        by_index.update(zip(conflicts, heard, strict=True))
    return [compact_call(row, ev, by_index.get(i, {}))
            for i, (row, ev) in enumerate(zip(rows, evidence, strict=True))]
