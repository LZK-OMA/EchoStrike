"""Short radio messages with separate death, movement and current-contact semantics."""
import re

from .short_voice import _change, _compact, _locations

_HOME = re.compile(r"(?:我们家){2,4}|(?:就)?在我们家(?:里|了)?|我们家(?:有)?(?:人|[一两二三四五1-5]个)")
_NUMBER = r"[一两二三四五1-5]"
_DROP = re.compile(rf"(?P<place>.{{1,5}}?)掉了?(?P<dead>{_NUMBER})个(?:人)?"
                   rf"(?:(?P=place)?还(?:有|剩)(?P<live>人|{_NUMBER}个(?:人)?))?")
_CUT = re.compile(r"(.{1,4})掉\1")
_SOUNDS = re.compile(r"[AB]调了?[一1]个|[AB]一?[项向]在后[面边]|"
                     r"(?:哎|诶)?跑了按到了?|要上[国广]等一下")
_SITES = {"A": "site_a", "B": "site_b", "中远": "top_mid"}
_DIGITS = str.maketrans("一两二三四五", "122345")


def _number(word):
    return int(word[0].translate(_DIGITS)) if word and word != "人" else None


def home_count(text):
    word = _compact(text)
    return _number(word[-2]) if _HOME.fullmatch(word) and word.endswith("个") else None


def _key(place):
    return _SITES.get(place) or _locations().get(place)


def _event(row, text):
    word = _compact(text)
    hit = _DROP.fullmatch(word)
    cut = _CUT.fullmatch(word)
    if not hit and not cut:
        return row
    place = (hit or cut)[1]
    key = _key(place)
    if not key or any(c["location"] != key for c in row["calls"]):
        return row
    if cut:
        # An interrupted "掉" does not say how many died or who is still there.
        return dict(_change(row, "drop-review", text, []), hint_location=key)
    calls = [dict(location=key, count=_number(hit["live"]))] if hit["live"] else []
    return dict(_change(row, "enemy-down", text, calls),
                enemy_down=dict(location=key, count=_number(hit["dead"])))


def needs_place_pass(row):
    return (not row.get("refinement") and not row["calls"] and 0 < row["duration_ms"] <= 2400
            and bool(_SOUNDS.fullmatch(_compact(row["text"]))))


def resolve_short(row, evidence, extra):
    if row.get("refinement") or not 0 < row["duration_ms"] <= 3500:
        return row
    text = row["text"]
    word = _compact(text)
    if _HOME.fullmatch(word) and not row["calls"]:
        if all(_compact(evidence.get(k, "")) == word for k in ("q06-terms", "q17-team")):
            # Only the replay can resolve this relative place. Keep it out of ASR.
            return _change(row, "home-report", text, [])
        return row
    if not needs_place_pass(row):
        return _event(row, text)
    views = [[_compact(extra.get(f"{model}-{i}", "")) for i in (0, 1)] for model in ("q06", "q17")]
    def agree(target):
        return all(target in pair for pair in views)
    if "调" in word and agree(word.replace("调", "掉")):
        return _event(row, text.replace("调", "掉", 1))
    if word.startswith("要上") and agree("要闪光等一下"):
        return _change(row, "flash-request", "要闪光，等一下。", [])
    if word.startswith(("A", "B")) and "后" in word:
        target = word[0] + "箱后" + word[-1]
        variant = target.replace("箱", "项")
        if agree(target) or (views[1] == [target, target] and variant in views[0]):
            # A nearby prior mention of a box must still confirm the noun.
            return _change(row, "cover-sound-review", text, [])
    if "跑了按到" in word:
        target = word.replace("按到", "暗道")
        if agree(target):
            return dict(_change(row, "dark-motion", text.replace("按到", "暗道"), []),
                        hint_location="dark_path")
        if any(pair == [target, target] for pair in views):
            return _change(row, "dark-review", text, [])
    return row


def finish_short(rows, evidence, models, waves, requests):
    indices = [i for i, row in enumerate(rows) if needs_place_pass(row)]
    requests["place-relisten"] = len(indices)
    extra = models.relisten(waves, indices, places=True) if indices else []
    by_index = dict(zip(indices, extra, strict=True))
    resolved = [resolve_short(r, ev, by_index.get(i, {}))
                for i, (r, ev) in enumerate(zip(rows, evidence, strict=True))]
    return check_contrast(resolved, evidence, models, waves, requests)


def needs_short_contrast(row, evidence):
    """Only check complete acoustic conflicts; no generic expansion of B or A."""
    if not 0 < row["duration_ms"] <= 4000:
        return False
    word = _compact(row["text"])
    if row.get("refinement"):
        return row["refinement"] == "dark-review"
    if not row["calls"]:
        if word in ("B一B", "比一比", "逼逼") and row["duration_ms"] <= 1200:
            return all(_compact(evidence.get(k, "")) == "BB" for k in ("small-E", "q06-slow"))
        if word in ("沙二小沙二小", "沙一小沙一小", "上一小上一小"):
            return _compact(evidence.get("q06-terms", "")) == "上一小上一小"
    return ("中路沙地" in word and "中路杀的" in _compact(evidence.get("q06-slow", ""))
            and {c["location"] for c in row["calls"]} == {"mid", "sand"})


def resolve_contrast(row, evidence, views):
    if not needs_short_contrast(row, evidence):
        return row
    def view(model, prompt):
        return _compact(views.get(model + "-" + prompt, "")).replace("殺", "杀")
    if row.get("refinement") == "dark-review":
        if all(re.fullmatch("哎?跑了暗道了?", view(m, "game")) for m in ("small", "medium")):
            return dict(_change(row, "dark-motion", row["text"].replace("按到", "暗道"), []),
                        hint_location="dark_path")
    elif row["calls"]:
        # "杀的" is phonetically close to 沙地. Keep the unambiguous mid count.
        if all("中路杀" in view(m, "plain") for m in ("small", "medium")):
            return _change(row, "sand-conflict", row["text"],
                           [c for c in row["calls"] if c["location"] != "sand"])
    elif "小" in row["text"]:
        if view("medium", "game") == "上A小上A小" and view("medium", "plain") in ("上一小", "上A小"):
            return _change(row, "short-action", "上A小，上A小。", [])
    elif all(view(m, "plain") == "BB" for m in ("small", "medium")):
        return _change(row, "site-letter", "B，B。", [dict(location="site_b", count=None)])
    return row


def check_contrast(rows, evidence, models, waves, requests):
    indices = [i for i, row in enumerate(rows) if needs_short_contrast(row, evidence[i])]
    requests["short-contrast"] = len(indices)
    if not indices:
        return rows
    prompted = {i for i in indices if "小" in rows[i]["text"] or rows[i].get("refinement") == "dark-review"}
    answers = models.plain_sites(waves, indices, accents=prompted)
    result = list(rows)
    for i, views in zip(indices, answers, strict=True):
        result[i] = resolve_contrast(rows[i], evidence[i], views)
    return result
