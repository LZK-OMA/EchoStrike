"""Conservative whole-caption evidence for non-floor warnings on development data."""
import re
from collections import defaultdict

from experiments.asr4_challenger import echo
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import _MAP, _parts, unsafe, visible_locations
from experiments.compare_models import normalize
from src.correction.phonetics import distance, syllables


# Keep the inherited veto even when other transcripts have a strong majority.
_RISK = re.compile(r"我|咱|你|您|没|不|别|无|否|吗|么|嘛|吧|啥|谁|哪|几|多少|能否|或者|也许|应该"
                   r"|队友|自己|给|帮|烟|闪|火|雷|枪|买|捡|丢|投|扔|守|架|控|去|打|封|抢|往|回|转|走|看")
_LEAD = re.compile(r"[一二三四五六七八九十两俩仨个名把颗半多几双单第有在上下前后左右从过到站跑来进出压摸包"
                   r"退冲顶盯防推攻保要报掉留补清绕跟换等拉搜蹲躲藏向点快慢能让带救开跳蹦塞按切拿瞄查]")
_REPEATED = re.compile(r"(.{2,5}(?:进了|来了|上了))\1")
_EXCLUDED = {"site_a", "site_b", "b1", "b2"}


def _safe(text, ms):
    return bool(text.strip() and not re.search("[�？?]", text) and not _RISK.search(normalize(text))
                and not unsafe(text) and not echo(text, ms))


def _place(word):
    name = _MAP.aliases.get(word)
    return name if name not in _EXCLUDED else None


def _views(alternatives, ms):
    for name, text in alternatives.items():
        model = name.partition("-")[0]
        if (model in ("q06", "q17", "small", "turbo") and not name.endswith("-floor")
                and _safe(text, ms)):
            yield name, model, text, normalize(text)


def _near(a, b):
    return distance(syllables(a), syllables(b)) <= .35


def _zone(primary, before, views):
    """The first part names a zone. Preserve every following report as parsed."""
    parts = _parts(primary)
    if not parts or not parts[0][0].endswith("区") or len(parts) > 2:
        return
    loc = _place(parts[0][0][:-1])
    if not loc or any(c["location"] == loc for c in before):
        return
    if len(parts) == 2 and (not before or parse_short(parts[1][0]) != before):
        return
    if len(parts) == 1 and before:
        return
    # Confirm both the name and clause boundary on another checkpoint, even
    # when the final sound of the first clause was transcribed differently.
    head = parts[0][0][:-1]
    tail = parts[1:]
    support = {model for _, model, t, _ in views
               if (p := _parts(t)) and p[1:] == tail and p[0][0][:-1] == head}
    if len(support) >= 2 and any(t == primary for _, _, t, _ in views):
        return "zone", "primary", primary, [{"location": loc, "count": None}, *before]


def _clipped(token, views):
    """A bare name must be audible as a whole caption on a separate checkpoint."""
    if (not re.fullmatch(r"[\u3400-\u9fff].{2,4}", token) or _LEAD.fullmatch(token[0])
            or not (loc := _place(token[1:])) or visible_locations(token) != {loc}):
        return
    tail = token[1:]
    variants = {model for _, model, _, s in views if len(s) == len(token) and s.endswith(tail)}
    if len(variants) < 2 or not _near(token, tail):
        return
    for key, model, text, s in views:
        if model not in variants and s == tail and parse_short(text) == [{"location": loc, "count": None}]:
            return "bare-view", key, text, parse_short(text)


def refine(primary, duration_ms, alternatives):
    """Return (reason, source, intact caption, calls) or None to keep the input."""
    if duration_ms <= 0:
        raise ValueError("Expected a positive original duration")
    if not _safe(primary, duration_ms):
        return
    token = normalize(primary)
    repeated = _REPEATED.fullmatch(token)
    if "区" not in token and not repeated and not _place(token[1:]):
        return
    before = parse_short(primary)
    views = list(_views(alternatives, duration_ms))
    if parsed := _zone(primary, before, views):
        return parsed
    if before:
        return
    if visible_locations(primary):
        return _clipped(token, views)
    # Count distinct checkpoints. Extra prompts on one checkpoint never
    # substitute for agreement across models.
    groups = defaultdict(list)
    for key, model, text, s in views:
        if s != token and len(s) == len(token):
            groups[s].append((key, model, text))
    choices = []
    for s, sources in groups.items():
        if len({model for _, model, _ in sources}) < 2 or not _near(token, s):
            continue
        key, _, text = sources[0]
        if token.endswith("区") and s.endswith("区") and (loc := _place(s[:-1])):
            if len(_parts(text)) == 1 and not parse_short(text):
                choices.append(("zone-agreement", key, text, [{"location": loc, "count": None}]))
        elif repeated and (match := _REPEATED.fullmatch(s)):
            loc = _place(match[1][:-2])
            calls = parse_short(text)
            if (loc and repeated[1][-2:] == match[1][-2:]
                    and sum(a != b for a, b in zip(match[1], repeated[1], strict=True)) == 1
                    and calls == [{"location": loc, "count": None}]):
                choices.append(("arrival-agreement", key, text, calls))
    if len(choices) == 1:
        return choices[0]
