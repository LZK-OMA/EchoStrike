"""Sparse acoustic contrast for disputed short calls. No access to map or player states."""
import re
from dataclasses import dataclass
from math import isfinite
from statistics import mean

from .radio_cues import direct_report, key_for
from .short_voice import _change, _compact
from .voice_frames import align, syllable

_NAMES = ("A大", "A小", "小道", "A门", "中门", "B门", "中路", "中远", "暗道", "警家", "匪家", "L位")
_CHAT = ("没错", "没有", "我操", "知道", "找到", "老大", "好的", "很小", "很大", "太大", "还有", "没枪")
_BLOCK = re.compile(r"[?吗嘛]|没|不是|别去|不要|别打|别走|我去|我走|我来|我要|帮我|咱|可能|应该|好像|他们|我们")
_PERSON = re.compile(r"(.{1,4}?)(还有|有|近|进)([一二两三四五1-5]个)")
_NUM = str.maketrans("一二两三四五", "122345")
_FOOT = re.compile(r"[A哎诶L][喂位为](走路?|中|总)")
_EXIT = re.compile(r"..(出了(?:我退了)?|出人了?)")
_CHU = re.compile(r"(.)([大小门])([出初处厨]人?)")
_TAIL = re.compile(r".[到道刀][A一1]")
_MODELS = ("q06", "q17")


@dataclass(frozen=True)
class Panel:
    kind: str
    names: tuple
    suffixes: tuple
    controls: tuple
    previous: int | None = None

    @property
    def options(self):
        return tuple(dict.fromkeys([p+t for p in self.names for t in self.suffixes] + list(self.controls)))


def _earlier(clips):
    """Only the immediately preceding, completed utterance on this voice track."""
    latest, pairs = {}, {}
    for i in sorted(range(len(clips)), key=lambda j: clips[j].get("start_ms") or 0):
        row = clips[i]
        key = tuple(row.get(k) for k in ("match", "round", "source", "speaker"))
        if not all(key) or type(row.get("start_ms")) is not int or type(row.get("end_ms")) is not int:
            continue
        prev = latest.get(key)
        latest[key] = i
        if prev is None or not 0 <= row["start_ms"] - clips[prev]["end_ms"] <= 900:
            continue
        if (0 < clips[prev]["end_ms"] - clips[prev]["start_ms"] <= 3000
                and all(type(clips[j].get("onset_ms")) is int and
                        clips[j]["start_ms"] <= clips[j]["onset_ms"] < clips[j]["end_ms"]
                        for j in (i, prev))):
            pairs[i] = prev
    return pairs


def panel(row, evidence, previous=None):
    if (row["calls"] or row.get("refinement") not in (None, "close-review")
            or not 300 <= row["duration_ms"] <= 2200):
        return None
    word = _compact(row["text"])
    pair = tuple(_compact(evidence.get(k, "")) for k in ("q06-terms", "q17-team"))
    if not word or not all(pair) or _BLOCK.search(word):
        return None
    free = tuple(dict.fromkeys([word, *pair, *(_compact(s) for s in evidence.values()
                                            if s and len(s) <= 12 and "?" not in _compact(s))]))

    def build(kind, tails=("",), names=_NAMES, controls=(), prev=None):
        return Panel(kind, names, tails, tuple(dict.fromkeys(free + controls)), prev)

    # The vowel of a letter can be mis-segmented as a leading syllable.
    # Only probe when the selected caption itself has the letter sound,
    # both decodes have a distinct place syllable before chu, and one
    # contains ren. Never loosen the guard for 没出人 or A大没出人.
    fragments = [_CHU.fullmatch(t) for t in pair]
    if (word in pair and word[0] in "A哎诶" and all(fragments)
            and fragments[0][2] == fragments[1][2]
            and all(h[1] in "A哎诶一买卖美没" for h in fragments)
            and any(h[3].endswith("人") for h in fragments)):
        return build("homophone", ("出人",), controls=("没人", "没出人", "没出", "大厨"))
    if any(_BLOCK.search(t) for t in pair):
        return None
    exits = [_EXIT.fullmatch(t) for t in pair]
    if all(exits) and exits[0][1] == exits[1][1]:
        tail = exits[0][1]
        return build("exit", (tail,), controls=("中烟"+tail, "被打"+tail), prev=previous)
    counts = [_PERSON.fullmatch(t) for t in pair]
    if all(counts) and counts[0][3].translate(_NUM) == counts[1][3].translate(_NUM):
        quantity = counts[0][3]
        verbs = {m[2] for m in counts}
        if verbs == {"还有"} and any(m[1] == "门口" for m in counts):
            tail = "还有"+quantity
            controls = tuple(t+tail for t in ("我们", "我们那个", "他们", "这边", "那边", "那么"))
            return build("door", (tail,), _NAMES + ("门口",), controls)
        if previous is not None and (len(verbs) == 1 or verbs <= {"近", "进"}):
            tails = ("进"+quantity, "近"+quantity) if verbs <= {"近", "进"} else (counts[0][2]+quantity,)
            return build("count", tails, prev=previous)
    if all(_FOOT.fullmatch(t) for t in pair) and any("走" in t for t in pair):
        return build("steps", ("走路", "走"), controls=("哎喂走了", "哎我走了", "A位走", "A位走路"))
    if row.get("refinement") == "close-review" or all(re.fullmatch(r".{2,3}[点典]", t) for t in pair):
        return build("close", ("近点",), controls=("小的现在", "小到现在", "小了现在"))
    if all(re.fullmatch(".口摸过来了", t) for t in pair):
        return build("mouth", ("摸过来了",), _NAMES + ("A口", "B口", "门口", "洞口"))
    if row["duration_ms"] > 1200 or not all(1 <= len(t) <= 3 for t in pair):
        return None
    if all(re.fullmatch("[掉跳调叫脚]包", t) for t in pair):
        return build("bomb", names=("掉包", "跳包", "叫包", "脚步", "小包"))
    if any(_TAIL.fullmatch(t) for t in pair):
        return build("cut", ("", "一"), controls=_CHAT + ("找到一", "老大爷"))
    if (any(t in _NAMES for t in pair) or
            any(re.fullmatch("[A哎诶][小大门]", t) for t in free)):
        return build("name", controls=_CHAT)
    if all(len(t) == 2 and syllable(t[0]) in ("cai", "zai", "tai", "chao", "cao")
           and syllable(t[1]) in ("da", "de", "xiao", "men") for t in pair):
        return build("exclaim", controls=_CHAT + ("财大", "彩蛋", "在打"))


def contrast(job, replies):
    """Compare complete phrases, grouping suffix variants under their place.

    A partial silence correction reduces prompt bias. A high rank *among
    locations* alone never licenses a new call. Retain the competing ordinary
    speech score and both checkpoint decisions.
    """
    scores = {}
    options = job.options
    for model in _MODELS:
        pairs = replies[model]["scores"]
        if (len(pairs) != 2 or any(len(pair) != 2 or any(len(v) != len(options)
                or not all(isfinite(x) for x in v) for v in pair) for pair in pairs)):
            raise ValueError("Invalid acoustic score dimensions or values")
        scores[model] = {word: mean(voice[i] - .2 * quiet[i] for voice, quiet in pairs)
                         for i, word in enumerate(options)}
    average = {word: mean(d[word] for d in scores.values()) for word in options}

    def best(d, name):
        return max(d[name+t] for t in job.suffixes)

    order = sorted(job.names, key=lambda p: -best(average, p))
    name = order[0]
    runner = order[1]
    winner = max((name+t for t in job.suffixes), key=average.get)
    rivals = [average[t] for t in job.controls if t != winner]
    return dict(name=name, candidate=winner, runner=runner, gap=best(average, name)-best(average, runner),
                control=average[winner]-max(rivals, default=average[winner]),
                votes=sum(best(d, name) > max(best(d, p) for p in order[1:]) for d in scores.values()))


def _in_order(ctc, target, minimum, *, clipped=False):
    """Count supporting views, never treat speed changes as independent speakers."""
    if len(target) != len(minimum):
        raise ValueError("Missing syllable threshold")
    return sum(all(mass >= limit for mass, limit in zip(
        align(view["frames"], target, clipped=clipped), minimum, strict=True)) for view in ctc)


def _joined(job, summary, previous, replies):
    """Require an intact second clause in both decodes, beyond the previous place."""
    if not previous or summary["votes"] < 2 or summary["gap"] < .5 or summary["control"] < -10:
        return None
    name = summary["name"]
    if (key_for(name) not in {c["location"] for c in previous["calls"]}
            and previous.get("refinement") != "flash-side"):
        return None
    mentions = _compact(previous["text"]).count(name)
    if not mentions:
        return None
    matches = []
    for model in _MODELS:
        endings = set()
        for tag, text in replies[model]["free"].items():
            if not tag.startswith("joined"):
                continue
            word = _compact(text)
            if word.count(name) <= mentions:
                continue  # A repeated word entirely in the prior clip is not new evidence.
            if (job.kind == "count" and (other := re.search(name + r"(?:还有|有|进|近)([一二两三四五1-5]个)$", word))
                    and other[1].translate(_NUM) != job.suffixes[0][-2:].translate(_NUM)):
                return None
            for tail in job.suffixes:
                end = name + tail
                if word.endswith(end) and name in word[:-len(end)]:
                    endings.add(tail)
        if not endings:
            return None
        matches.extend(endings)
    if job.kind == "exit":
        return name + matches[0].replace("我退了", "，我退了"), None
    # Both current free decodes already agree on the number. Never take
    # it from the preceding report, even within a few milliseconds.
    tail = next((s for s in matches if s.startswith("近")), matches[0])
    return name + tail, int(tail[-2].translate(_NUM))


def resolve(row, job, reply, previous=None):
    summary = contrast(job, reply)
    name, gap, control = summary["name"], summary["gap"], summary["control"]
    agreed = summary["votes"] == 2
    ctc = reply["ctc"]
    heard = [_compact(v["text"]) for v in ctc]
    views = [[_compact(t) for t in reply[m]["free"].values()] for m in _MODELS]

    def repair(kind, caption, basis, *, place=None, count=None, hint=None):
        calls = [dict(location=key_for(place), count=count)] if place else []
        detail = dict(summary, basis=basis, gap=round(gap, 3), control=round(control, 3))
        if hint:
            detail["hint"] = hint
        return dict(_change(row, kind, caption, calls), acoustic=detail)

    def review(hint):
        return repair("acoustic-review", row["text"], "不同读法仍有分歧", hint=hint)

    if job.kind in ("exit", "count"):
        joined = _joined(job, summary, previous, reply)
        if joined:
            caption, count = joined
            if count and sum(t.translate(_NUM).endswith(str(count)+"个") for t in heard) < 2:
                return row
            return repair("acoustic-context", caption+"。", "前句同人连读，当前片段独立评分",
                          place=name, count=count)
        if job.kind == "exit" and agreed and gap >= 3 and control >= -1:
            target = summary["candidate"]
            if all(target in group for group in views):
                # 中烟 and 中远 are competing meanings, even when a prompted
                # recognizer strongly favours the map vocabulary.
                if name == "中远" and any(re.match("中[烟演眼]", t) for t in heard):
                    return review("“中远”和“中烟”难以区分")
                if sum(t == target for t in heard) >= 2:
                    return repair("acoustic-exit", target+"。", "出人短句与音节一致", place=name)
    elif job.kind == "homophone" and agreed and gap >= 2 and control >= 0:
        # An actual negative must win over a place hypothesis. Reject any
        # clear mei in the frame model, even in a non-greedy path.
        target = name+"出人"
        if (name == "A"+_compact(row["text"])[1]
                and all(max((f.get("mei", 0.) for f in v["frames"]), default=0.) < .10 for v in ctc)
                and not any(_BLOCK.search(t) for group in views for t in group)
                and all(any(re.fullmatch("[A哎诶]"+name[1]+"[出初处厨]人", t) for t in group)
                        for group in views)
                and any(target in group for group in views)
                and _in_order(ctc, target, (.1, .08, .2, .2)) >= 2):
            return repair("acoustic-exit", target+"。", "两路复听及出人音节一致", place=name)
    elif job.kind == "name" and agreed and gap >= 2 and control >= -1:
        if (name in job.controls and any(name in group for group in views)
                and _in_order(ctc, name, (.25, .08)) >= 2):
            return repair("acoustic-name", name+"。", "短词自由转写与音节一致", place=name)
    elif job.kind == "close" and agreed and gap >= 3 and control >= -9:
        if (all(any(t.startswith(name) for t in group) for group in views)
                and _in_order(ctc, name+"近点", (.15, .15, .12, .04)) >= 1
                and _in_order(ctc, name+"近", (.15, .15, .12)) >= 2):
            return repair("acoustic-close", name+"近点。", "点位与近点音节交叉核对", place=name)
    elif job.kind == "steps" and agreed and gap >= 3 and control >= -9:
        if (name == "L位" and any(t.endswith("走路") for group in views for t in group)
                and _in_order(ctc, "L位走", (.3, .2, .15)) >= 3
                and _in_order(ctc, "L位走路", (.3, .2, .15, .04))):
            return repair("footsteps", "L位走路。", "走路复听与逐帧音节一致", place=name)
    elif job.kind == "exclaim" and name in ("A小", "A门", "A大"):
        # A compressed exclamation can merge with the letter A. Require an
        # independent full, unprompted CTC reading including the interjection.
        if (summary["votes"] and gap >= .5 and control >= -13
                and any(re.fullmatch(r"[我哇][草操艹][一A]" + name[1], t) for t in heard)
                and _in_order(ctc, "草"+name, (.3, .1, .5)) >= 2
                and all(any(t.endswith(name[1]) for t in group) for group in views)):
            return repair("acoustic-name", "…"+name+"。", "感叹词后听到独立的 A 音节", place=name)
    elif job.kind == "cut" and agreed and gap >= 3 and control >= -9:
        if (name == "小道" and _in_order(ctc, "小道一", (.5, .4, .09), clipped=True) >= 2
                and any(re.fullmatch(".[到道]一", t) for t in heard)):
            if sum(t in ("小道一", "小到一") for t in heard) >= 2:
                return repair("clipped-number", "小道一…", "截断尾音有明确报数", place=name, count=1)
            return repair("number-review", "小道…", "首音不完整，尾音不足以确认人数", place=name)
    elif job.kind == "door" and agreed and name == "门口" and gap >= 2:
        if any(re.search("[AB中]门", t) for group in views for t in group):
            return review("“门口”和具体门名存在分歧")
        if all(summary["candidate"] in group for group in views) and control >= -1:
            return repair("relative-door", summary["candidate"]+"。", "两次复听均为门口")
    elif job.kind == "mouth" and agreed and name == "A口" and gap >= 2 and control >= -4:
        if summary["candidate"] in heard:
            if any(summary["candidate"] in group for group in views):
                return repair("acoustic-name", summary["candidate"]+"。", "A 口按 A 门解释", place="A门")
            return review("首音可能是“A 口”，即 A 门")
    elif job.kind == "bomb" and all("掉包" in group for group in views):
        if _in_order(ctc, "掉包", (.03, .4)) >= 2:
            return repair("bomb-sound", "掉包。", "两次自由复听与包的音节一致")
    return row


def finish_acoustic(rows, evidence, clips, models, waves, requests):
    source = [direct_report(r, e) for r, e in zip(rows, evidence, strict=True)]
    previous = _earlier(clips)
    jobs = [(i, task) for i, row in enumerate(source)
            if (task := panel(row, evidence[i], previous.get(i)))]
    requests["acoustic"] = len(jobs)
    requests["acoustic-joined"] = sum(j.previous is not None for _, j in jobs)
    result = list(source)
    if jobs:
        replies = models.score_radio(waves, jobs)
        for (i, job), answer in zip(jobs, replies, strict=True):
            prior = source[job.previous] if job.previous is not None else None
            result[i] = resolve(source[i], job, answer, prior)
            if result[i].get("refinement") == "acoustic-context" and prior and prior.get("id"):
                gap = clips[i]["start_ms"] - clips[job.previous]["end_ms"]
                result[i]["acoustic"].update(peer_id=prior["id"], gap_ms=gap)
    return result
