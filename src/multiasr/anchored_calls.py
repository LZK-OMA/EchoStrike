"""在完整短语中核实弱读地名。地名、修饰语和报数共用一条时间轴。"""
import re

from .clauses import _DIGIT, landmarks
from .lexicon import _TERMS, compact, sounds, unit
from .phonetic_evidence import _near
from .short_voice import _change
from .side_calls import UNMAPPED
from .voice_frames import align

# Only compare two-syllable names here. Never split a floor or treat a
# bare site letter as a new location.
_NAMES = tuple(n for n in (*_TERMS, *UNMAPPED.values()) if len(n) == 2 and n != "CT")
_CANCEL = re.compile(r"^(?:你|我(?!操|靠)|咱|请|让|来|去|看|守|架|别|帮|先|打|给|等|注意|小心)|"
                     r"[吗么嘛吧?？]|没|不要|可能|好像|应该|刚才|以为|一起|你们|掉了|死了")
_FLANK = re.compile(r"(.{1,2}?([左右]手))\1{1,4}")
_PUSH = re.compile(r"(.([大小])了)\1{1,4}")
_ENTER = re.compile(r"((?:我操|我靠|操|哎|啊|诶)?)(..)((?:钻|转|摸|拉|走|冲|顶|绕|跳)?(?:出来|进来|过来|上来|下去)了)")
_NUM = r"([一二两三四五1-5])个"
_ECHO = re.compile(rf"[啊嗯呃哦走多有]?((..){_NUM})\1((?:听到|听见|有)?(?:脚步声?|走路)(?:了|的)?)?")
_PARALLEL = re.compile(rf"(.{{1,2}}){_NUM}([AB]?[大小通]){_NUM}((?:还?剩|另外)[一二两三四1-4]个(?:不知道|没看到|不清楚))?")
_FAMILIES = ("q06-terms", "q17-team")


def _match(word):
    for pattern in (_FLANK, _PUSH, _ENTER, _ECHO, _PARALLEL):
        if hit := pattern.fullmatch(word):
            return hit


def needs_anchor(row):
    if row["calls"] or row.get("refinement") or not 450 <= row["duration_ms"] <= 4500:
        return False
    word = compact(row["text"])
    return bool(not _CANCEL.search(word) and _match(word))


def _report(row, text, name, reason, count=None):
    call = dict(location=landmarks()[0][name], count=count)
    out = _change(row, "phonetic-report", text, [call])
    out["comparison"] = dict(basis=reason)
    return out


def _direction(row, pair, views, matches):
    """Require one intact reading and two separate repetitions in the audio."""
    directions = {m[2] for m in matches}
    times = {unit(w)[1] for w in pair}
    if len(directions) != 1 or len(times) != 1:
        return
    side = directions.pop()
    options = {m[1][:-2] for m in matches if m[1][:-2] in _NAMES}
    if len(options) != 1:
        return
    name = options.pop()
    if any(min(align(v["frames"], (name+side)*2)) >= .35 for v in views):
        text = "，".join([name+side]*times.pop())+"。"
        return _report(row, text, name, "两次方向词前分别听到相同地名，另有整句转写支持")


def _fused(row, views, matches):
    # Fast 打 + A can collapse into a single 'dai'. Do not infer the
    # missing boundary here. A preceding explicit call is still required.
    heads = {sounds(m[1][0])[0] for m in matches}
    if len({m[2] for m in matches}) != 1 or "dai" not in heads or any(not p.endswith("ai") for p in heads):
        return
    name = "A"+matches[0][2]
    term = "逮"+name[1]+"了"
    if sum(min(align(v["frames"], term*2)) >= .20 for v in views) < 2:
        return
    text = "，".join(["打"+name+"了"]*unit(row["text"])[1])+"。"
    return dict(row, fused_candidate=dict(location=landmarks()[0][name], text=text))


def _entry(row, views, matches):
    # A strong action alone is never a place. Require a shared movement,
    # an independently decoded first syllable and both place syllables on
    # the same ordered path as the verb. Reject competing landmarks.
    if len({m[3] for m in matches}) != 1 or len({m[2] for m in matches}) != 2:
        return
    action = matches[0][3]
    onset = {sounds(m[2])[0] for m in matches}
    names = []
    for name in _NAMES:
        if sounds(name)[0] not in onset:
            continue
        paths = [align(v["frames"], name+action) for v in views]
        if sum(min(p[:2]) >= .03 and min(p[2:]) >= .015 for p in paths) < 2:
            continue
        if any(min(p[:2]) >= .12 and min(p[2:]) >= .015 for p in paths):
            names.append(name)
    if len(names) != 1 or any(m[2] in _NAMES and m[2] != names[0] for m in matches):
        return
    name = names[0]
    return _report(row, row["text"].replace(matches[0][2], name, 1), name,
                   "多次复听支持动作前的两个地名音节")


def _echo_count(row, views, matches):
    # A nasal coda is sometimes lost in rapid repetitions. The onset and
    # second syllable must agree, and each count has its own strong frames.
    if len({(sounds(m[2]), m[3], m[4]) for m in matches}) != 1:
        return
    name_part, qty, tail = matches[0].groups()[1:]
    initial, end = sounds(name_part)
    choices = [n for n in _NAMES if sounds(n)[1] == end and sounds(n)[0] in (initial+"n", initial+"ng")]
    if len(choices) != 1 or name_part in _NAMES:
        return
    count = int(qty.translate(_DIGIT))
    classifier = (qty if qty == "两" else "一二三四五"[count-1])+"个"
    paths = [align(v["frames"], (name_part+classifier)*2) for v in views]
    if sum(min(p) >= .15 and min(p[2:4]+p[6:8]) >= .65 for p in paths) < 2:
        return
    name = choices[0]
    text = "，".join([name+classifier]*2+([tail] if tail else []))+"。"
    out = _report(row, text, name, "鼻韵尾弱读，两次地名与人数分别核实", count)
    if tail:
        out["sound_warning"] = True
    return out


def _soft_onset(frames, name):
    # Only the first phone can borrow probability from a similar reading.
    # The soft score cannot contribute a letter or either count.
    label = sounds(name)[0]
    for frame in frames:
        mass = sum(p * max(_near(phone, name[0]),
                           .55*_near(phone+"g", name[0]) if phone.endswith("n") else 0.)
                   for phone, p in frame.items())
        yield dict(frame, **{label: mass})


def _parallel(row, views, matches):
    """A clipped place followed by two quantities, then possibly a team total."""
    if (len({m.groups()[1:] for m in matches}) != 1 or {len(m[1]) for m in matches} != {1, 2}
            or len({sounds(m[1])[-1] for m in matches}) != 1):
        return
    first, left, second, right, tail = matches[0].groups()
    if not tail and len(second) < 2:
        return
    second = {"大": "A大", "小": "A小", "通": "B通"}.get(second, second)
    n, m = int(left.translate(_DIGIT)), int(right.translate(_DIGIT))
    if second not in _NAMES or n + m > 5:
        return
    if tail and n + m + int(re.search("[一二两三四1-4]", tail)[0].translate(_DIGIT)) > 5:
        return
    one, two = (("两" if ch == "两" else "一二三四五"[int(ch.translate(_DIGIT))-1])+"个" for ch in (left, right))
    choices = []
    for name in _NAMES:
        if (name == second or not sounds(name)[0].endswith(("n", "ng"))
                or sounds(name)[1] != sounds(first)[-1]):
            continue
        seq = name+one+second+two
        paths = [align(list(_soft_onset(v["frames"], name)), seq) for v in views]
        if sum(p[0] >= .02 and p[1] >= .25 and p[4] >= .05 and p[5] >= .3
               and min(p[2:4]+p[6:]) >= .75 for p in paths) >= 2:
            choices.append(name)
    if len(choices) != 1 or any(hit[1] in _NAMES and hit[1] != choices[0] for hit in matches):
        return
    name = choices[0]
    text = "，".join([name+one, second+two]+([tail] if tail else []))+"。"
    out = _report(row, text, name, "开头弱读，两处各有独立的数量词，其他人数不分配给地点", n)
    out["calls"].append(dict(location=landmarks()[0][second], count=m))
    return out


def anchor(row, evidence, views):
    if not needs_anchor(row):
        return row
    sources = [evidence.get(k, "") for k in _FAMILIES]
    pair = [compact(t) for t in sources]
    word = compact(row["text"])
    if word not in pair or any(_CANCEL.search(compact(s)) or re.search("[?？]", s) for s in [*sources, row["text"]]):
        return row
    matches = [_match(t) for t in (word, *pair)]
    if not all(matches) or len({m.re for m in matches}) > 1:
        return row
    pattern = matches[0].re
    if pattern is _FLANK:
        return _direction(row, pair, views, matches) or row
    if pattern is _PUSH:
        return _fused(row, views, matches) or row
    if pattern is _ENTER:
        return _entry(row, views, matches) or row
    if pattern is _PARALLEL:
        return _parallel(row, views, matches) or row
    return _echo_count(row, views, matches) or row
