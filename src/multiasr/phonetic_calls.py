"""Apply conservative pronunciation repairs after the existing live passes."""
import re

from .anchored_calls import anchor, needs_anchor
from .clauses import interpret, landmarks
from .dialogue_context import needs_prefix, prefix_candidate
from .lexicon import compact, eligible, sounds, unit
from .phonetic_evidence import _loss, proximity, supports
from .sequences import resolve_sequence
from .short_voice import _change
from .voice_frames import align

# Negative words that must not be silently discarded when matching a subspan.
_BLOCK = re.compile(r"^(?:我(?!操|靠)|咱|帮|他妈的|等|给|向|看|先|别|想|叫|让|开|架|拿|去个|"
                    r"去[一二两三四五1-5]个|你[去打看给先])|(?:不知道|回去|没有|没[人劲]|不懂|烟|雷|"
                    r"丢|炸|要不要|不要|吗|一枪|打死|掉了|下把|能上|或者|刚才|过去了|不了|抢|枪位|呗$)")
_NUMBER = re.compile(r"([一二两三四五1-5俩仨])(?:个|人|名)")
_DIGITS = str.maketrans("一二两三四五俩仨", "12234523")
_ANSWER = re.compile(r"(?:嗯|啊|哦|哎)*(?:对的|对啊|没错|好的|好啊|知道了|可以|是的|行的|收到|懂了){1,3}")
_REPEATED_SITE = re.compile(r"^(?:还?有|还剩|剩下|来了)?([一两二三四五1-5]?)个(B{2,3})(还?有|在|进了|出了|来了|$)")


def _update(row, caption, calls, basis, support=None):
    info = dict(basis=basis)
    if support:
        info.update(models=support.agreement, margin=round(support.gap, 2),
                    contrast=round(support.signal, 2), syllables=round(support.strength, 4))
    result = _change(row, "phonetic-report", caption, calls)
    result["comparison"] = info
    for k in ("floor_candidate", "hint_location"):
        result.pop(k, None)
    return result


def _existing(row, evidence, views, streams):
    """Retain the original location. Check a classifier separately from a floor."""
    if len(row["calls"]) != 1:
        return row
    call = row["calls"][0]
    name = call["location"]
    options = [compact(t) for t in evidence.values()]
    sounds_ctc = [compact(v["text"]) for v in views]
    if name == "b1" and call["count"] is None:
        # B1 itself is never a head count. Listen for the final measure
        # word and require support from the independent CTC recognizer.
        if (re.fullmatch(r"(?:B[1一]个?){1,3}", compact(row["text"]))
                and any(re.fullmatch(r"(?:[B比逼第][一1]个){1,3}", t) for t in options)
                and sum(t.endswith("一个") for t in sounds_ctc) >= 2
                and max(min(align(v["frames"], "一个")) for v in views) >= .4):
            return _update(row, row["text"], [dict(call, count=1)], "已确认 B 一层，另有量词“个”的转写和音节证据")
    if call["count"] == 1:
        # A clipped 有 is not 一个. Look for a complete competing reading
        # with the same location, never change the selected place.
        guided = {compact(t) for k, t in streams.items() if "-focus" in k}
        for word in options:
            if (word.endswith("有") and word in guided and landmarks()[0].get(word[:-1]) == name
                    and sum(t.endswith("一个") for t in sounds_ctc) < 2):
                return _update(row, word+"。", [dict(call, count=None)], "复听支持“有”，具体人数证据不足")
    return row


def _has_number(form, candidates):
    """A number from another instruction or a different location is not a vote."""
    if not form.count:
        return True
    for sentence in candidates:
        # ASR may insert a pause inside a spoken letter name.
        joined = re.sub(r"^([哎诶AEL])[，,、]\s*", r"\1", sentence, flags=re.I)
        for part in re.split(r"[,，;；、。!！?？]|(?:你们?|我|咱们?|帮忙|然后|但是|别去|请)", joined):
            part = compact(part)
            if form.text in part:
                return True
            if _loss(unit(part.lstrip("嗯啊呃哦"))[0], form.text) > .32:
                continue
            if any(int(hit[1].translate(_DIGITS)) == form.count for hit in _NUMBER.finditer(part)):
                return True
            if (form.count == 2 and "俩" in part) or (form.count == 3 and "仨" in part):
                return True
    return False


def _counted_floor(row, evidence, views):
    """A classifier before a repeated site needs a separate peak for each floor."""
    token = compact(row["text"])
    hit = _REPEATED_SITE.match(token)
    if not hit or not hit[1] or re.search(r"你|我|去|打|站|看|别|吗|[?？]", row["text"]):
        return
    for key in ("q06-terms", "q17-team"):
        other = _REPEATED_SITE.match(compact(evidence.get(key, "")))
        if (not other or other[2] != hit[2] or other[1] and
                other[1].translate(_DIGITS) != hit[1].translate(_DIGITS)):
            return
    count = int(hit[1].translate(_DIGITS))
    number = "两" if hit[1] == "两" else "一二三四五"[count-1]
    repeats = len(hit[2])
    options = []
    for digit in ("一", "二"):
        term = "B"+digit
        word = number+"个"+term*repeats+hit[3]
        votes = 0
        for v in views:
            peaks = align(v["frames"], word)
            # Exclude the following clause, including any later head count.
            end = 2+2*repeats
            if (min(peaks[:2]) >= .25 and min(peaks[2:end:2]) >= .65
                    and min(peaks[3:end:2]) >= .02 and min(peaks[end:], default=1) >= .25):
                votes += 1
        if votes >= 2:
            options.append(term)
    if len(options) != 1:
        return
    site = options[0]
    span = re.search(r"B(?:[\s,，、]*B){"+str(repeats-1)+r"}", row["text"], re.I)
    if span:
        text = row["text"][:span.start()]+"，".join([site]*repeats)+row["text"][span.end():]
        return _update(row, text, [dict(location=landmarks()[0][site], count=count)],
                       "人数在前，连报的每个 B 后都有单独的楼层音节")


def _caption(text, form, readings, strength):
    """Replace only a matched span. Preserve other clauses and their wording."""
    word = form.text
    current = compact(text)
    if form.kind == "site" and word.endswith("了") and len(word) == 3:
        # Keep a clipped final repeat clipped. Only repair a completely
        # homogeneous run, never the same syllable in an unrelated clause.
        stem = current[:2]
        if (stem[:1] == word[0] and sounds(stem[1:]) == sounds(word[1])
                and re.fullmatch(r"(?:" + re.escape(stem) + r"了){2,5}" + re.escape(stem) + r"了?", current)):
            return text.replace(stem, word[:2])
    if word in current:
        # Keep a complete independently decoded statement. Merely repeating
        # a word already present in a rejected instruction is not evidence.
        if word == form.name and strength > .3:
            return next((t for t in readings if compact(t) in ("有"+word, "还有"+word)), None)
        return None
    trimmed = re.sub(r"^(?:啊|哦|嗯|呃|我操|我靠|哎呀)+", "", current)
    trimmed = re.sub(r"[哎诶]{2,}$", "", trimmed)
    base, n = unit(trimmed)
    width = len(word)
    if (strength >= .3 and width >= 3 and len(trimmed) == 2*width-1
            and _loss(trimmed[:width-1], word[1:]) <= .12 and _loss(trimmed[width-1:], word) <= .12):
        return word + "，" + word + "。"
    if len(base) <= len(word)+1 and (_loss(base.rstrip("啊呀"), word) <= .42 or strength >= .24):
        if n > 1 or len(current) <= len(word)+2:
            return "，".join([word]*n)+"。"
    # Accept a single complete alternative, including any adjacent instruction.
    for candidate in readings:
        if word in compact(candidate) and abs(len(current)-len(compact(candidate))) <= 2:
            if compact(candidate).endswith(word+"A") or compact(candidate).endswith(word+"B"):
                continue
            return candidate
    # For run-on speech, restore only a phonetically grounded span. No
    # changing final questions, or expanding a two-character answer to a list.
    for size in (len(word), len(word)-1):
        if size < 2:
            continue
        for pos in range(len(text)-size+1):
            part = text[pos:pos+size]
            if len(compact(part)) == size and _loss(compact(part), word) <= .15:
                return text[:pos] + word + text[pos+size:]
    if form.text == form.name and len(trimmed) <= len(word)+1 and strength >= .12:
        return word+"。"
    return None


def _allowed(r, x, token, near):
    if r.kind == "cut" or x.error > .4 or x.strength < .01:
        return False
    if r.kind == "site":
        return (x.gap > 1 and x.whole >= .12 and (x.literal or x.guided or near >= .24)
                and not re.fullmatch("[A-Z]+", token))
    if r.name in ("A", "B"):
        if r.count:
            return (x.literal > 0 and x.similar >= 2 and near > .5 and x.gap > 0 and
                    unit(token)[1] > 1 and r.text.startswith(r.name))
        # A rotating player, a floor digit, and a homophonous everyday
        # word are not sufficient evidence for a new enemy report.
        return (not r.count and x.similar and x.error < .05 and x.whole >= .04
                and (x.gap >= 0 or near >= .3) and x.strength >= .04)
    if r.text.endswith(("脚步", "走路")) and not (x.literal or x.guided):
        return False
    # A spoken letter embedded in a longer landmark is often dropped
    # in writing. It still needs a separate frame between the two words.
    if (not r.count and len(r.text) >= 4 and re.search("[A-Z]", r.text[1:-1])
            and x.agreement == 2 and x.gap >= 2 and x.signal > -5
            and x.minimum >= .01 and x.whole >= .08 and near >= .10):
        return True
    if near >= .12 and x.error <= .18 and x.whole >= .01 and len(token) >= len(r.text)-1:
        return True
    if near >= .38 and x.strength >= .4 and x.error <= .22:
        return True
    if x.ctc >= 2 and x.minimum >= .08:
        return True
    if x.literal and (x.guided or x.literal > 1) and x.error < .18:
        return x.gap > -3 or x.minimum > .02
    if x.whole >= .55 and x.minimum >= .1 and x.error <= .12:
        return True
    if x.signal > -3 and x.gap > 1 and (x.guided or x.strength >= .10):
        return True
    if x.error <= .22 and x.minimum >= .015 and x.whole >= .1:
        return x.agreement == 2 and x.gap >= 1
    return False


def _initial_statement(row, evidence, views, job, streams):
    """Resolve a possible clause boundary before a separate follow-up question.

    Keep the question audible and visible. Require both an unambiguous clause
    boundary in other readings and high, ordered support for every syllable.
    """
    text = row["text"]
    if re.search(r"谁的|捡|拿|丢|掉|发|买|给我|地上|要一把|帮我|不是|没有", text):
        return row
    variants = {t for k, t in streams.items() if "-focus" in k}
    for x in supports(job, evidence, views, streams):
        r = job.readings[x.index]
        if (r.kind != "place" or r.count or not r.text.endswith(("有人", "有狙", "有把狙", "脚步", "来了", "出了"))
                or x.agreement != 2 or x.gap < 3 or x.signal < -3):
            continue
        if not compact(text).startswith(r.text):
            continue
        tail = compact(text)[len(r.text):]
        if not re.fullmatch(r"干嘛|怎么办|怎么打|怎么走|谁去|要不要退|还去不去", tail):
            continue
        versions = {s for s in variants if compact(re.split(r"[,，。！!]", s, 1)[0]) == r.text}
        if (len(versions) < 2 or not any(compact(s) == compact(text) for s in versions)
                or not any(not re.search(r"[?？吗么嘛]", s) for s in versions)):
            continue
        if sum(min(align(v["frames"], r.text)) >= .30 for v in views) < 2:
            continue
        return _update(row, r.text+"，"+tail+"？", [dict(location=r.location, count=None)],
                       "两路候选评分和逐帧音节支持前句，后半句有分歧，请复听", x)
    return row


def resolve(row, evidence, views, job, streams):
    """Keep high-confidence calls and require both sound and compatible intent."""
    if row["calls"]:
        return _existing(row, evidence, views, streams)
    token = compact(row["text"])
    if row.get("refinement") == "pit-motion" or _BLOCK.search(token):
        return row
    if token.startswith(("你", "我")) and len(token) <= 2 and not token.endswith(("通", "门", "洞")):
        return row
    candidates = [*evidence.values(), *(v for k, v in streams.items() if "-focus" in k)]
    audios = [compact(v["text"]) for v in views]
    # One checkpoint can echo the same suggested place under multiple
    # prompts. Keep an ordinary reply confirmed by the unprompted model.
    if _ANSWER.fullmatch(token) and any(_ANSWER.fullmatch(t) for t in audios):
        return row
    if repeated := _counted_floor(row, evidence, views):
        return repeated
    if (not row.get("refinement") and unit(token)[1] >= 2 and
            all(ch in "哔比逼B" for ch in token) and
            sum(t.count("B") >= 2 for t in audios) >= 2 and
            any(re.fullmatch("B{2,4}", compact(t)) for t in candidates)):
        return _update(row, "，".join("B"*unit(token)[1])+"。",
                       [dict(location="site_b", count=None)], "字母连报，多路复听未发现楼层或报数")
    question = "?" in row["text"] or "？" in row["text"]
    if question and len(token) > 5:
        return _initial_statement(row, evidence, views, job, streams)
    if re.search(r"一把狙|一把枪|^带|^来把|^[一两二三四五]个$|^打[一二两]枪", token):
        return row
    choices = []
    for x in supports(job, evidence, views, streams):
        form = job.readings[x.index]
        if question and not (x.guided and x.literal):
            continue
        near = proximity(views, form.text)
        if not _allowed(form, x, token, near):
            continue
        if form.count and not _has_number(form, candidates):
            continue
        if form.name in ("B一", "B二") and form.count and not any(
                form.text in compact(t) for t in candidates):
            # A floor and a person count require two distinct spoken numbers.
            continue
        if form.count and (x.whole < .1 or x.minimum < .002 or x.signal < -8 and near < .1):
            continue
        caption = _caption(row["text"], form, candidates, near)
        if not caption:
            continue
        if len(compact(caption)) > 2*len(form.text) and job.repeats == 1 and form.text == form.name:
            continue
        # No large place prior can make an unsupported count win.
        merit = (x.whole + x.strength + near + .4*x.guided + .35*x.literal + .2*x.similar
                 + .15*min(x.ctc, 2) - 2*x.error + max(-.6, min(.6, x.gap*.06)))
        choices.append((merit, form, x, caption))
    if not choices:
        return row
    choices.sort(key=lambda z: -z[0])
    value, form, support, caption = choices[0]
    if any(value-v < .24 and r.location != form.location for v,r,x,t in choices[1:]):
        return row
    basis = "音节与整句复听交叉核对"
    if form.kind == "site":
        repaired = _update(row, caption, [], basis, support)
        repaired["side_reports"] = [dict(kind="site", location=form.location, count=None)]
        return repaired
    return _update(row, caption, [dict(location=form.location, count=form.count)], basis, support)


def _prompt_echo(row, evidence):
    """Reject unsupported short words if a different stream recites the prompt."""
    if (row.get("refinement") or len(row["calls"]) != 1 or not 0 < row["duration_ms"] <= 1100
            or len(compact(row["text"])) < 3):
        return False
    names, pattern = landmarks()
    target = row["calls"][0]["location"]
    support = set()
    echo = False
    for key, text in evidence.items():
        places = {names[m[0]] for m in pattern.finditer(compact(text))}
        if len(places) >= 3:
            echo = True
        elif target in places:
            support.add(key.split("-")[0])
    return echo and len(support) <= 1


def finish_dialogue(rows, evidence, models, waves, requests):
    """Choose acoustic jobs using only the utterance and model candidates."""
    from .relisten import shortlist
    indices = [i for i, row in enumerate(rows) if eligible(row) and not _BLOCK.search(compact(row["text"]))]
    if not hasattr(models, "compare_speech"):
        indices = []
    requests["phrase-ctc"] = len(indices)
    streams = models.observe_speech(waves, indices) if indices else []
    views = dict(zip(indices, streams, strict=True))
    jobs = [(i, work) for i in indices if (work := shortlist(rows[i], evidence[i], views[i]))]
    requests["phrase-contrast"] = len(jobs)
    replies = models.compare_speech(waves, jobs) if jobs else []
    result = list(rows)
    for (i, job), reply in zip(jobs, replies, strict=True):
        result[i] = resolve(rows[i], evidence[i], views[i], job, reply)
    for i, (row, ev) in enumerate(zip(result, evidence, strict=True)):
        if _prompt_echo(row, ev):
            result[i] = _change(row, "phonetic-review", row["text"], [])
        else:
            result[i] = interpret(resolve_sequence(row, ev), ev)
    for label, check, repair in (("anchor-ctc", needs_anchor, anchor), ("prefix-ctc", needs_prefix, prefix_candidate)):
        pending = [i for i, row in enumerate(result) if check(row)] if hasattr(models, "observe_speech") else []
        missing = [i for i in pending if i not in views]
        requests[label] = len(missing)
        if missing:
            views.update(zip(missing, models.observe_speech(waves, missing), strict=True))
        for i in pending:
            result[i] = repair(result[i], evidence[i], views[i])
    return result
