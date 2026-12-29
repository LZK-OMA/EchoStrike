"""从单条完整转写中解析并列报点和指令，不跨候选拼地点或人数。"""
import re
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache

from .short_voice import _change, _locations
from .side_calls import UNMAPPED

_DIGIT = str.maketrans("一二两三四五俩仨", "12234523")
_PEOPLE = r"(?:[一二两三四五1-5](?:个(?:人)?|人|名)|俩|仨)"
_BEFORE = re.compile(rf"({_PEOPLE})(?:在|去|到|从|是)?$")
_CORRECTION = re.compile(rf"^(?:不对|不|还有|是|好像是)?({_PEOPLE})(?:抢|压|架|守|在|过来|进来|上来|一起)")
_WHERE = r"(?:那边|这边|近点?|里面?|外面?|后面?|旁边|边上|上|左手|右手|左边|右边)"
_AFTER = re.compile(rf"^{_WHERE}?(?:也|又)?"
                    rf"(?:还?有|还剩|[上出进回过]来了?|来了?|进了?|去了?|出了?|上了?|摸了?|回了?|到了|压了|跳了)?({_PEOPLE})")
_THROWN = r"(?:过点|开局|反清|反|快|高|手)?(?:烟雾弹|闪光弹|烟|闪|火|雷|道具|炸雷)"
_UTILITY_COUNT = re.compile(rf"^{_WHERE}?(?:还|又)?(?:有|给|要|来|扔|丢|补)?"
                            rf"(?:[一二两三四五1-5]?[个颗]|俩|仨){_THROWN}")
_ORDERS = re.compile(r"(?:我[们俩]?|咱们?|你们?|队友|帮忙|帮我|让他|给我|一起|直接|先|赶紧|记得|准备|可以|打算|去|来|别|别管|快|请)"
                     r"(?:再|来|去|直接|先|从|给|扔|丢|帮|走|守|搜|盯|查|看|打|架|补|压|清|封|抢|占|控|冲|摸|拉|夹|上|下|在|到|回|转|绕|留|看住|一下|一眼|个|把|颗|一颗){0,5}$"
                     r"|(?:小心|注意|防着|盯住|盯|搜|守住?|架住|看住|清一下|看一下|搜一下|封|补|丢|扔|去抢|抢|夹|转去|回防|帮忙看)$")
_UNCERTAIN = re.compile(r"要不|是不是|有没有|如果|要是|的话|没准|说不定|可能|好像|大概|应该|估计|感觉|猜|以为|下把|下局|或者|要么|万一|假如|也许")
_FRIENDLY = re.compile(r"(?:我(?:们|俩)?|你们?|咱们?|队友)(?:跟着?|和|带着?)他们?(?:去|打|到|在|转|回|上|进|往)*$")
_DIRECTED = re.compile(r"(?:让|叫|请|安排|提醒)他们?(?:全|都|全部)?(?:去|转|在|打|上|守|看|搜|架|回|进){0,2}$")
_ASSIGN = re.compile(rf"^(?:我们?|你们?|咱们?|帮忙|先|再)?(?:派|留|安排){_PEOPLE}(?:在|去|到|守|看|架)$")
_HELP = re.compile(rf"^(?:再|快|能不能)?来{_PEOPLE}(?:接我|替我|跟我打|帮我|补防|支援我)")
_DID_NOT = re.compile(r"(?:没(?:有)?(?:听到|听见|看到|看见|见到|发现|听清|听|看)|听不[见到清]|看不[到见])(?:过|有|那边)?$")
_LISTEN_ORDER = re.compile(r"(?:^|你们?|咱们|大家|注意|给我|帮我|帮忙|先|记得|别|去|再|要|想|仔细)听(?:听|一下|下|好|着|清楚)?$")
_NO_CONTACT = re.compile(rf"^(?:连)?(?:还有?|有|的)?(?:{_PEOPLE})?(?:脚步|脚步声|走路的|人)?"
                         r"(?:(?:都|也)?没(?:有|见|听到|听见|看到|看见)|是(?:我|你|咱|队友|自己人))")
_WITHDRAWN = re.compile(r"^(?:都|这边|里面|那边|刚才)?(?:没|不|空了?|清了|没人|掉了?|死了?|能上|可以|别|要不|要给|有烟|给|来个|烟|快烟|炸雷|丢|扔|架住|帮|守住|搜|看住|小心|注意|封)")
_REPORT = re.compile(rf"^(?:上面|{_WHERE})?(?:也|都|又)?"
                     r"(?:还?有(?:人|个|狙|脚步)|还?有人?在|还剩|很多|好多|人多|多[啊呀了]?|来人|出人|"
                     r"来了|进来了|进了|出了|出来了|转出来|上去[了的]|上来了|上了|过来了|贴了|贴脸|摸过来了|摸了|被顶了|"
                     r"(?:听见|听到|有)?(?:走路|脚步)|狙|大狙|一滴|残了|有人|杀的我|打的我|打头的|蹲着|蹲了|在蹲|在架)")
_SMOKE_EDGE = re.compile(r"烟雾?(?:里(?:边|面)?|后(?:边|面)?|边上?|内)(?=.)")
_ENEMY = re.compile(r"(?:敌人|对面|他(?:们)?|有人|包匪|最后一个)(?:全|都|已经)?(?:去|在|从|打|摸|转|到|上|进|来|是|往|了|躲|藏|跑){0,4}$")
_JOIN = ("和", "还有", "以及", "另外")
_DEATH = re.compile(rf"^(?:(?:倒|掉|死)了?{_PEOPLE}|{_PEOPLE}(?:倒|掉|死))了?(?:还(?:有|剩)(人|{_PEOPLE}))?$")
_SURVIVORS = re.compile(rf"还(?:有|剩)(?:人|{_PEOPLE})")
_SHARED = re.compile(rf"(?:各(?:有|来了)?({_PEOPLE})|都有(?:人|脚步|脚步声)|(?:一共|总共|合计){_PEOPLE}|"
                     rf"(各(?:去|来|留|站|派|守|安排|补|上|分){_PEOPLE}))[啊呢]?$")
_ASK_ACTION = re.compile(rf"(有人|脚步|走路|进来了|贴了|被顶了|上来了|出了|{_PEOPLE})"
                         r"(?=怎么办|怎么打|怎么走|谁去|要不要|能不能|能给|要我|你能|还打|还去)")
_SPECIFIC = {
    "b_tunnels": {"b1", "b2"},
    "mid_doors": {"x_box"},
    "top_mid": {"l_corner"},
    "long_doors": {"blue_box", "yellow_car"},
}
_SIDES = {"A": "site_a", "B": "site_b"}
_GUN = r"(?:AK|M4|M四|AWP|鸟狙|大狙|狙|法玛斯|咖喱|加利尔|沙鹰|步枪)"
_HIT = r"(?:大?狙(?:一枪|残了|一滴血?))"
_WEAPON = re.compile(rf"(?:有|还是|是|那)?(?:一?把)?{_GUN}(?:一滴|一枪)?")
# Keep the punctuation as separators until each question has been scoped.
_BREAK = re.compile(r"[^,，。.!！?？、;；]+[?？]?")
_COMMAND = re.compile(r"(?=他(?:们)?(?:不在|没在|没去)|你(?:们|先|直接|搜|去|看|守|退|帮|别|封|盯|架|可以|小心|注意)|"
                      r"(?<!是)我(?:们(?!家)|去|先|退|给|来|回|帮|守|看|封|在|架|盯|搜)|咱们|别(?:去|上|打|露|漏|急|看|管|进|拉)|"
                      r"赶紧|帮我|直接(?:打|去|上|夹|转)|然后|但是|不过)")
_NEXT = re.compile(rf"(?:(?:还有|另外|以及|和)(?:{_PEOPLE})?|全(?:在|去)?|再|去|打|搜|看|守住?|注意|小心|封|夹|清|再去|别去|你去|他(?:们)?没去|有没有)$")


@lru_cache(maxsize=1)
def landmarks():
    names = {**_locations(), "A口": "long_doors", "CT": "ct_spawn", "斜坡": "a_ramp",
             "中远": "top_mid", "我们家": "home", **_SIDES,
             **{name: key for key, name in UNMAPPED.items()}}
    # Word boundaries apply to Latin initials, not to a preceding Chinese
    # landmark in an unpunctuated chain such as 中门X箱 or B通B一.
    words = "|".join((r"(?<![A-Z])" if name[0].isascii() else "") + re.escape(name)
                     + (r"(?![A-Z])" if name[-1].isalpha() and name[-1].isascii() else "")
                     for name in sorted(names, key=len, reverse=True))
    return names, re.compile(words)


@dataclass(frozen=True)
class Mention:
    place: str
    kind: str
    count: int | None = None
    qualifier: str = ""
    explicit: bool = False
    footsteps: bool = False


def _number(hit):
    return int(hit[1][0].translate(_DIGIT)) if hit else None


# 只改紧邻的孤立数量或脚步，不跨过另一个动作或地点。
_OWN = r"(?:自己人|队友|(?:我们|咱们|我方)(?:自己)?的?(?:站位|分工|队友|人))"
_NUMBER_REFERENT = re.compile(
    r"(?:(?:我(?:刚才|刚刚)?|刚才|刚刚)?(?:说|报|指)的)?(?:都|全)?是"
    rf"(?:(?:[一二两三四五1-5][颗个])?{_THROWN}(?:的?(?:数量|个数))?|{_OWN})[啊呢]?(?:没人|没看到对面)?")
_RETRACTED = re.compile(rf"(?:还?有)?{_PEOPLE}(?:{_NUMBER_REFERENT.pattern}|{_OWN})")
_SOUND_OWNER = re.compile(rf"(?:都|全)?是(?:我|我们|咱们|{_OWN})的?")
_OUR_SOUND = re.compile(rf"(?:的|有)?(?:脚步声?|走路){_SOUND_OWNER.pattern}")


def _read(name, place, left, right, *, question=False):
    # One denied/commanded site must not veto another clause's valid report.
    left = left.lstrip("啊哎诶呃嗯")
    right = right.rstrip("啊呀哦诶啦哇哈呢")
    hostile = bool(_ENEMY.search(left))
    conditional = (name in _SIDES or name in ("A大", "A小", "小道", "B通")) and (
        left.endswith(("打", "去", "转")) and right in ("了", "了的") or
        left.endswith(("全", "全在", "全去")) and right in ("", "了", "的"))
    if question or re.search(r"吗|么|嘛|哪里|哪儿|几个|谁|[?？]|没$|吧$", right) or (
            "还是" in right and not _WEAPON.fullmatch(right)):
        return Mention(place, "question")
    if _UNCERTAIN.search(left + right) or re.search("不在|没有|没在|不是|别去|没去", left):
        return Mention(place, "uncertain")
    if name in _SIDES or name in ("A大", "A小", "小道", "B通"):
        if (re.match(r"^(?:了|都|又)?(?:白给|没去)", right)
                or re.search(r"白给(?:了|在|打|去|转)?$", left)):
            return Mention(place, "withdrawn")
    if _DIRECTED.search(left) or _ASSIGN.fullmatch(left) or _HELP.match(right):
        return Mention(place, "order")
    if (_RETRACTED.fullmatch(right) or _OUR_SOUND.fullmatch(right)
            or _BEFORE.fullmatch(left) and _NUMBER_REFERENT.fullmatch(right)):
        return Mention(place, "withdrawn", qualifier="retracted")
    if _DID_NOT.search(left):
        return Mention(place, "withdrawn")
    if _LISTEN_ORDER.search(left) or re.match(r"^(?:先|你)?(?:别|不要|不用)(?:走路|动|出声|漏脚步|露脚步)", right):
        return Mention(place, "order")
    # 有明确地名和独立敌情时，烟是局部方位。纯道具沟通与无地名的“烟后”
    # 不在这里补报，后者仍由复盘时刻的烟雾事件单独解释。
    if edge := _SMOKE_EDGE.match(right):
        tail = right[edge.end():]
        if _UTILITY_COUNT.match(tail) or not (_REPORT.match(tail) or _AFTER.match(tail)):
            return Mention(place, "withdrawn")
        right = tail
    if _FRIENDLY.search(left) or _NO_CONTACT.match(right) or re.match(rf"^{_WHERE}(?:没|不在|清了|空了)", right):
        return Mention(place, "withdrawn")
    if _UTILITY_COUNT.match(right) and not _BEFORE.search(left):
        return Mention(place, "withdrawn")
    if not hostile and conditional and left in ("打", "去", "转", "全", "全在", "全去", "都去", "都打"):
        return Mention(place, "site")
    prior = _BEFORE.sub("", left)
    if not hostile and (_ORDERS.search(prior) or re.search(r"(?:你|我|一起|自己|队友|剩下的).{0,6}(?:去|上|加|留|站|占|跟|带)$", prior)
                        or prior in ("去", "来", "打", "转", "冲", "上", "下", "回", "抢", "控", "看", "搜", "守", "压", "架",
                                     "丢", "要", "盯", "进", "补", "清", "封", "绕", "别", "别打", "别看", "去看")):
        return Mention(place, "order")
    if shot := re.fullmatch(rf"(?:{_HIT}({_PEOPLE})|({_PEOPLE}){_HIT})", right):
        # 狙击手受伤时“一枪”表示伤害，人数仍需另有明确的量词。
        return Mention(place, "contact", int((shot[1] or shot[2])[0].translate(_DIGIT)))
    if death := _DEATH.fullmatch(right):
        if not death[1]:
            return Mention(place, "withdrawn")
        return Mention(place, "contact", None if death[1] == "人" else _number(death))
    if re.match(r"^(?:这里|这边|那里|那边|里面|也|都)?(?:没[有了人]|不在|空了?|清了|死了|掉了?)", right):
        return Mention(place, "withdrawn")
    if re.match(rf"^(?:(?:有|那|一把)?{_GUN})(?:死|掉|倒|没了)", right):
        return Mention(place, "withdrawn")
    if _WITHDRAWN.search(right) or re.search("刚才|上把|之前|捡|掉的|给我|买|发把|帮我|拿把", left+right):
        return Mention(place, "other")
    if name in ("A大", "A小") and right == "爆闪" and not left:
        return Mention(place, "flash")
    first, last = _number(_BEFORE.search(left)), _number(_AFTER.search(right))
    if first or last:
        # Do not erase the location between a preceding player count and a
        # following weapon. “一个中门狙” and “中门一个烟” have different heads.
        if re.search(rf"个(?:烟|闪|火|雷|道具|包(?!点|匪)|双架|枪|{_GUN}|位置|身位)", right):
            return Mention(place, "other")
        count = None if first and last and first != last else first or last
        return Mention(place, "contact", count)
    # “B 是把狙”中的单字母和吞掉尾音的楼层无法仅凭武器消歧。
    if not left and (_REPORT.match(right) or (name not in _SIDES and
            re.fullmatch(r"(?:还是|是|有|那)(?:一?把)?狙(?:一滴)?", right))):
        return Mention(place, "contact", qualifier=name if name in _SIDES else left, explicit=True)
    if not left and _WEAPON.fullmatch(right):
        return Mention(place, "weapon")
    if hostile or _REPORT.search(right) or right in ("近点", "有", "还有", "也有", "在", "在的", "左手", "右手"):
        return Mention(place, "contact", qualifier=name if name in _SIDES else left,
                       explicit=hostile or bool(_REPORT.search(right)))
    if (not left or left in ("在", "就在", "就是", "有", "还有", "还有个", "是", "都在", "和", "以及", "另外")) and right in (
            "", "了", "的", "后", "后面", "里面", "里", "上", "边上", "外", "外面", "那边", "旁边", "左边", "右边"):
        if name in _SIDES and not left and not right:
            return Mention(place, "letter")
        return Mention(place, "bare" if not left else "contact", qualifier=left)
    return Mention(place, "other")


def _group(text, names, pattern):
    matches = list(pattern.finditer(text))
    start = 0
    previous = None
    for i, match in enumerate(matches):
        stop = matches[i+1].start() if i+1 < len(matches) else len(text)
        left, right = text[start:match.start()], text[match.end():stop]
        if i+1 < len(matches):
            # In “一个甲两个乙” the second quantity belongs to 乙. In
            # “甲一个乙两个” it belongs to 甲. Consume it exactly once.
            next_count = _BEFORE.search(right)
            following = text[matches[i+1].end():matches[i+2].start() if i+2 < len(matches) else len(text)]
            # “小道还有一个中门两个”中，中门有独立的尾数，前一个数量仍属小道。
            if (next_count and right.startswith("还有") and _AFTER.fullmatch(right)
                    and (_AFTER.match(following) or _NO_CONTACT.match(following) or following.startswith("没人"))
                    and not _BEFORE.search(left)):
                pass
            elif _DEATH.fullmatch(right) and (_AFTER.match(following) or _REPORT.match(following)):
                # 后一地点的独立报数，不能吞掉前一地点剩下的人数。
                pass
            elif next_count and _BEFORE.search(left):
                right = right[:next_count.start()]
            elif (next_count and not _DEATH.fullmatch(right) and i+2 < len(matches)
                  and (not following or _BEFORE.fullmatch(following))):
                # In an assignment followed by “两个甲一个乙”, both counts
                # precede their places. Do not give the assignment a count.
                before = right[:next_count.start()]
                prior = _read(match[0], names[match[0]], left, before)
                if prior.kind in ("order", "uncertain", "withdrawn", "question"):
                    right = before
            elif (subject := re.search(r"(?:对面|敌人|他们?)(?:都|又)?在$", right)):
                right = right[:subject.start()]
            elif (order := _NEXT.search(right)):
                right = right[:order.start()]
        name = match[0]
        item = _read(name, names[name], left, right, question=right.endswith("?"))
        # “我在 A 门外黄车蹲着”的方位词属于同一地点。单纯相邻时，
        # “你看中门 X 箱两个”的后半句有独立报数，不能跟着前一句被排除。
        nested = (previous and item.place in _SPECIFIC.get(previous.place, ()) and not left and
                  (item.kind == "bare" or not item.count and
                   re.fullmatch(_WHERE, text[matches[i-1].end():match.start()])))
        if previous and previous.kind in ("order", "uncertain", "withdrawn") and (
                left in ("和", "以及") or nested):
            item = Mention(item.place, previous.kind)
        if previous and previous.kind in ("question", "uncertain") and not left and (
                text[:match.start()].endswith(("还是", "或者", "要么", "或"))):
            item = Mention(item.place, previous.kind)
        if (item.kind == "contact" and re.search(r"脚步|走路", right)
                and not re.search(r"没(?:听到|听见|有)?(?:人|听到|听见)?(?:脚步|走路)|别走路|不走路", right)):
            item = replace(item, footsteps=True)
        yield item
        previous = item
        start = match.end()+len(right)


def _enumerate_places(head, names, pattern):
    """Only bare place lists can share a predicate. Exclude orders and assignments."""
    keys, pos = [], 0
    for m in pattern.finditer(head):
        gap = head[pos:m.start()]
        if gap not in (("", "和", "以及", "跟") if keys else ("", "对面", "他们", "敌人")):
            return []
        place = names[m[0]]
        if place == "home" or m[0] in _SIDES or place in keys:
            return []
        keys.append(place)
        pos = m.end()
    return keys if pos == len(head) else []


def _clauses(text, names, pattern):
    """Join only unambiguous shared counts and explicit surviving-player clauses."""
    # 先切离并列分配或合计之后的指令，以便无标点时也能识别共享谓语。
    pieces = []
    for part in _BREAK.findall(text):
        begin = 0
        for cmd in _COMMAND.finditer(part):
            if _SHARED.search(part[begin:cmd.start()]):
                pieces.append(part[begin:cmd.start()])
                begin = cmd.start()
        pieces.append(part[begin:])
    pending = []
    for i, piece in enumerate(pieces):
        if pending and pending[-1].endswith(("脚步", "脚步声", "走路")) and _SOUND_OWNER.fullmatch(piece):
            pending[-1] += piece
            continue
        if pending and _NUMBER_REFERENT.fullmatch(piece):
            last = pending[-1]
            lead = re.match(rf"{_PEOPLE}", last)
            if re.search(rf"{_PEOPLE}$", last) or lead and pattern.fullmatch(last[lead.end():]):
                pending[-1] += piece
                continue
        if pending and re.fullmatch(rf"(?:还有|有|还剩)?{_PEOPLE}", piece):
            # 量词必须单独成句。前一句只允许含一个确定地名和可选的方位词。
            last = pending[-1]
            target = re.sub(r"^(?:就在|在|是)", "", last)
            p = pattern.match(target)
            after = pieces[i+1] if i+1 < len(pieces) else ""
            before = pending[-2] if len(pending) >= 2 else ""
            # “你看一下，A 门，两个人”可能在分配守点。“A 门，两个，过点烟”在数烟。
            order = _ORDERS.search(before) or re.search(r"(?:架|蹲|守|看|去|站|在|上|下|扔|丢|封|盯|搜)(?:一下|一眼|住|着|好|防)?$", before)
            if re.match(rf"^(?:{_THROWN}|武器|枪|{_GUN})", after):
                pending.append(piece)
                continue
            if (p and p[0] not in _SIDES and not order and
                    re.fullmatch(rf"(?:{_WHERE}|{_HIT})?", target[p.end():])):
                pending[-1] += piece
                continue
        if pending and _SURVIVORS.fullmatch(piece):
            # No second location or subsequent noun such as a weapon.
            last = pending[-1]
            match = pattern.match(last)
            if match and _DEATH.fullmatch(last[match.end():]+piece):
                pending[-1] += piece
                continue
        if not (shared := _SHARED.search(piece)):
            pending.append(piece)
            continue
        head = piece[:shared.start()]
        while pending and _enumerate_places(pending[-1], names, pattern) and len(head) < 32:
            head = pending.pop()+"和"+head
        keys = _enumerate_places(head, names, pattern)
        count = _number(shared) if shared[1] else None
        if 2 <= len(keys) <= 5 and (not count or count*len(keys) <= 5):
            yield from pending
            pending.clear()
            kind = "order" if shared[2] else "contact"
            yield [Mention(key, kind, count, "和", footsteps="脚步" in shared[0]) for key in keys]
        else:
            pending.append(head+piece[shared.start():])
    yield from pending


def _split_latin(text):
    # 仅在第一字母已有去向或守点词、第二个位置是完整地名时才拆开。
    latin = r"(?:A[大小门包点台斜]|B[一二12门包点通洞]|L位|X箱|CT(?![A-Z]))"
    # 同字母紧随守点指令更像口吃。不能把“守 AA 平台”拆成两个动作。
    text = re.sub(r"((?:守|看|盯|架)([AB]))\2(?=平台|包点|大|小|通|洞|门|一|二)", r"\1", text)
    text = re.sub(rf"((?:全(?:在|去)?|打|去|转|在|守住?|看住?|盯住?|架住?)[AB])(?={latin})", r"\1,", text)
    # “CTCT”独立重复是警家。保留普通英文词的边界。
    text = re.sub(rf"(?<![A-Z])(?:CT){{2,5}}(?=$|[^A-Z]|{latin})",
                  lambda m: "警家"*(len(m[0])//2), text)
    text = re.sub(rf"(?<![A-Z])CT(?={latin})", "警家", text)
    return text


def _split_moves(text, pattern):
    lane = r"(?:A大|A小|小道|B通|[AB](?![A-Z一二12门台通洞坑点包]))"
    move = rf"(?:(?:打|去|转){lane}了|全(?:在|去)?{lane})"
    text = re.sub(rf"全部(?=(?:去|在){lane})", "全", text)
    # 复述只规约谓语，不剪掉“我们/没有/别”等主语和否定词。
    text = re.sub(rf"({move})(?:\1)+", r"\1", text)
    # 只在前面的动作已经可以独立成句时断开。保留“我们退去 B 了”等己方行动。
    end = r"(?:(?:你们?就?先?|赶紧|都先)(?:撤|后撤|退)(?:一下|回来|回去)?|你们?先?别(?:露头?|压|急|去了)|退回来|撤吧|快退回去)"
    # 只切分完整的指令和下一条独立报点。前面有主语或否定词时保留。
    before = rf"(?:^|[,、。!]|{_PEOPLE}|有人|来了|贴了|出了|有脚步)"
    def finish(m):
        # “我们两个人退回来”属于己方动作。人数之前必须有完整地点与报敌谓语。
        if m[1] and m[1] not in ",、。!":
            prefix = re.split(r"[,、。!]", text[:m.end(1)])[-1]
            prior = list(pattern.finditer(prefix))
            if not prior:
                return m[0]
            at = prior[-1]
            part = _read(at[0], landmarks()[0][at[0]], prefix[:at.start()], prefix[at.end():])
            if part.kind != "contact" or not (part.count or part.explicit):
                return m[0]
        rest = text[m.end():]
        location = pattern.match(rest)
        if re.match(move, rest) or (location and _AFTER.match(rest[location.end():])):
            return m[0] + ","
        return m[0]
    return re.sub(rf"({before}){end}", finish, text)


def _correct_numbers(text):
    names, pattern = landmarks()
    revised = set()
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
    # 只接受明确承认报错、并且改口数字没有指向别处的数量更正。
    def correction(m):
        last = list(pattern.finditer(text, 0, m.start()))
        if not last or last[-1].end() != m.start():
            return m[0]
        tail = text[m.end():]
        if re.match(rf"{_THROWN}(?:$|[,、。!])", tail):
            return m[2]
        site = pattern.match(tail)
        if (not tail or tail[0] in ",、。!" or site and _AFTER.match(tail[site.end():])):
            revised.add((names[last[-1][0]], int(m[2][0].translate(_DIGIT))))
            return m[2]
        return m[0]
    text = re.sub(rf"({_PEOPLE})[,、]?(?:不对|说错了)[,、]?是({_PEOPLE})", correction, text)
    return text, revised


def mentions(text):
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
    if not text or len(text) > 256:
        return []
    # 统一量词前的“一”。不要把 B1 楼层、AK 或连续数字改成人数。
    text = re.sub(r"(?<![A-Z0-9])1(?=把|颗|枪|滴)", "一", text)
    text = re.sub(r"(?<=中门)[,、]?(?:插|叉|查|X)BO(?:SS|X)", "X箱", text)
    text = re.sub(r"((?:我|你|他|咱)们?俩?|队友|对面|敌人)[,、](?=(?:去|转|打|全)[AB])", r"\1", text)
    # “我丢的”明确认领了紧邻的闪光。另一个独立指令不改变这颗闪的归属。
    text = re.sub(r"(A[大小]爆闪)[,、。!]?(?:是)?(?:我们?|队友)(?:给|扔|丢)的(?=$|[,、。!])", r"我给\1", text)
    names, pattern = landmarks()
    text = _split_latin(text)
    # 补充确认打残的反馈仅说明敌人存在。“一枪”不作人数。
    text = re.sub(r"(?:挨了|吃了)?一枪[,、。!]?我(?:已经|把他)?打残了(?=$|[,、。!])", "残了", text)
    # 仅处理能独立收尾的“小道一”，不能截取一枪、一把、一颗等数量。
    text = re.sub(r"(小道|A小)一[,、]一?(?=[个颗把]?(?:反|快|过点|高)?(?:烟|雷|闪|火|枪|狙))", r"\1一", text)
    text = re.sub(r"(小道|A小)一(?:啊|呀)?(?=$|[,、。!](?![枪把发颗滴个一]))", r"\1一个", text)
    # 两个明确人数对应两个省略后的地点。前有主语或行动动词时不改。
    compact = re.match(r"^([一两二三四五俩仨])中([一两二三四五俩仨])小(?=$|[,、。!]|你|别|先)", text)
    if compact and sum(int(n.translate(_DIGIT)) for n in compact.groups()) <= 5:
        text = "中路" + compact[1] + "个,A小" + compact[2] + "个" + text[compact.end():]
    text = _split_moves(text, pattern)
    # “有人吗” questions the report, “有人怎么办” asks what to do next.
    text = _ASK_ACTION.sub(r"\1,", text)
    if "不对" in text or "说错了" in text:
        text = re.sub(rf"({_PEOPLE})[,、](?={_THROWN}(?:$|[,、。!]))", r"\1", text)
        text, _ = _correct_numbers(text)
    # 先报告烟被顶，随后报地点再提醒队友。反序“小心某处”仍然属于指令。
    warning = re.fullmatch(
        r"(?:[烟火](?:雾|被)?(?:顶|压|穿|冲|钻|踩)(?:了|出来了|进来了)[,、。!]*)+"
        r"([^,、。!?]{2,5})[,、。!]?(?:要)?(?:小心|注意|当心)[。!]*", text)
    if warning and warning[1] in names and names[warning[1]] != "home":
        return [Mention(names[warning[1]], "contact")]
    # 连续否定后的独立地名可作更正。要求明显停顿，避免截去“没有A大的脚步”。
    corrected = re.fullmatch(r"(?:没有[,、。!]*){2,5}([,、。!])([^,、。!?]{2,5})[。!]*", text)
    if corrected and corrected[2] in names and names[corrected[2]] != "home":
        return [Mention(names[corrected[2]], "contact")]
    repeated = re.fullmatch(r"(出(.{2,4}?)了)(?:[,、。!]?\1){1,4}[。!]*", text)
    if repeated and repeated[2] in names and names[repeated[2]] != "home":
        return [Mention(names[repeated[2]], "contact")]
    # “在某地，帮我扔一颗闪”中的地名是投掷要求的一部分。句中已经报告的敌人单独保留。
    text = re.sub(rf"((?:在|到|从)?(?:{pattern.pattern}))[,、]?"
                  r"(?=(?:你(?:们)?|麻烦|请)?帮(?:忙|我|我们)(?:丢|扔|给|投|封|补|抓|打|架|看|搜))",
                  r"\1给,", text)
    found = []
    follows_location = False
    for piece in _clauses(text, names, pattern):
        if isinstance(piece, list):
            found.extend(piece)
            follows_location = False
            continue
        # A later team total cannot correct the count at one location after
        # another (possibly unlocated) player has been mentioned.
        if follows_location and found[-1].count and (update := _CORRECTION.match(piece)) and not pattern.search(piece):
            prior = found[-1]
            if _number(update) != prior.count:
                found[-1] = Mention(prior.place, "disputed")
        before = len(found)
        for group in _COMMAND.split(piece):
            if group:
                # “上小道上小道”中的第二个地名仍是去向。保留重复的纯地名和报数供后续复听。
                if repeated := re.fullmatch(r"((?:我|你|咱|上|下|来|去|看|搜|帮|抢|转|守|清|给|出|压|架).{1,22}?)\1{1,4}", group):
                    group = repeated[1]
                found.extend(_group(group, names, pattern))
        follows_location = len(found) > before
    return found


def _collect(parts):
    # A bare zone followed by a nested landmark is a specification. A second
    # explicit contact or a conjunction gives two independent reports.
    calls, contingent, removed, disputed = {}, [], set(), set()
    for i, part in enumerate(parts):
        key = part.place
        if part.kind in ("site", "flash") or key == "home" and part.kind == "contact":
            item = dict(kind="home" if key == "home" else part.kind, location=key, count=part.count)
            if item not in contingent:
                contingent.append(item)
        elif part.kind == "disputed":
            calls[key] = None
            disputed.add(key)
        elif part.kind in ("contact", "bare", "weapon") and key != "home":
            if i and part.qualifier not in _JOIN:
                prior = parts[i-1]
                # A stuttered site letter may interrupt the clarification.
                if (i >= 2 and prior.qualifier == "B" and prior.count is None and
                        key in _SPECIFIC["b_tunnels"] and parts[i-2].place == "b_tunnels"):
                    calls.pop(prior.place, None)
                    removed.add(prior.place)
                    prior = parts[i-2]
                if (prior.kind == "bare" and key in _SPECIFIC.get(prior.place, ())
                        and prior.place in calls and calls[prior.place] is None):
                    del calls[prior.place]
                    removed.add(prior.place)
            if key in disputed:
                continue
            if key not in calls or part.count is not None and calls[key] is None:
                calls[key] = part.count
            elif part.count and calls[key] != part.count:
                calls[key] = None
                disputed.add(key)
    return calls, contingent, removed


def sound_places(parts, locations):
    """只给肯定且已经计入的同一处报点加脚步提醒。"""
    return sorted({p.place for p in parts if p.footsteps and p.kind == "contact" and p.place in locations})


def _shouted(text, parts):
    """只接纳明确的地名复述。指令、否定、疑问或地点外的未解释词不参与。"""
    if not parts or any(p.kind not in ("bare", "contact") or p.place == "home" for p in parts):
        return set()
    _, pattern = landmarks()
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
    # 不用原文的任意子串作报点。整句只允许地点、报数和明确接敌词。
    residue = pattern.sub(" ", _split_latin(s))
    residue = re.sub(rf"(?:还有|有)?{_PEOPLE}|有人|有狙|有脚步|来了|出了|贴了|后面|右手|左手", "", residue)
    if re.search(r"[^,、。! ]", residue):
        return set()
    simple = [p.place for p in parts if p.kind == "bare"]
    # 单喊只接受两个独立转写都给出的完整地点，禁止从句子中截取。
    words = s.strip("，,、。!.")
    if len(parts) == len(simple) == 1 and pattern.fullmatch(words) and words not in _SIDES and words not in ("B一", "B二"):
        return set(simple)
    # 反复报出的地点按同一点计，不累加。
    return {k for k in simple if k in UNMAPPED or simple.count(k) >= 2}


_CORRECTED = r"(?:我确认|我确定|不对|说错了|报错了)"


def _terminal_people(text):
    """只处理有“人”作单位的明确报数。改口后允许另报一处独立人数。"""
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
    if len(text) > 256:
        return None
    text = re.sub(rf"({_PEOPLE})(?={_CORRECTED})", r"\1,", text)
    counted = r"([^,、。!?]{2,5}?)只?有([一二两三四五1-5])个?人"
    m = re.search(rf"(?:^|[,、。!])({_CORRECTED})[,、]?" + counted, text)
    corrected = bool(m)
    if not m:
        m = re.search(r"(?:^|[,、。!])(我看到|我看见|敌人|对面)?" + counted + r"[。!]*$", text)
    names, pattern = landmarks()
    if not m or not (site := names.get(m[2])) or site == "home":
        return None
    tail = text[m.end():].strip("。!").lstrip(",、")
    if tail:
        next_site = pattern.match(tail)
        if (not corrected or not next_site or names[next_site[0]] == site
                or not _AFTER.fullmatch(tail[next_site.end():])):
            return None
    prior = mentions(text[:m.start()]) if m.start() else []
    if m.start() and not m[1] and not any(p.kind == "contact" for p in prior):
        return None
    start = m.start(1) if m[1] else m.start(2)
    phrase = text[:start] + m[2] + "有" + text[m.start(3):]
    count = int(m[3].translate(_DIGIT))
    replaces = any(p.place == site and p.count and p.count != count for p in prior)
    return (site, count), phrase, corrected, replaces


def interpret(row, evidence):
    """Add grounded contacts only. Leave relative references to the replay."""
    if not row.get("text") or row.get("refinement") not in (None, "split-sites", "sand-conflict"):
        return row
    text = row["text"]
    texts = [evidence.get(tag) or "" for tag in ("q06-terms", "q17-team")] if evidence else []
    # 只在同地点、同人数均有据时把“只有”读成“有”。保留原始字幕和未确认的报点。
    correction = None
    if texts and any("只" in s or re.search(_CORRECTED, s) for s in (text, *texts)):
        readings = [_terminal_people(s) for s in (text, *texts)]
        if all(readings) and len({r[0] for r in readings}) == 1:
            # 只有覆盖同一地点前面的明确人数，才要求两条转写都有改口词。
            if all(r[2] for r in readings):
                correction = readings[0][0]
            if correction or not any(r[2] for r in readings) or not any(r[3] for r in readings):
                text, *texts = [r[1] for r in readings]
    parts = mentions(text)
    if correction:
        # 只有同一地点的旧人数失效，其他报点、指令、脚步属性原样保留。
        site, number = correction
        parts = [replace(p, count=number) if p.place == site and p.kind == "contact" else p for p in parts]
    if not parts:
        return row
    found, conditional, suppressed = _collect(parts)
    specified = suppressed.copy()
    current = {c["location"]: c["count"] for c in row["calls"]}
    if not found and not conditional and not current:
        return row
    cues = {(p.place, p.count) for p in parts if p.kind == "contact"}
    conflicting = {k for k in found if len({p.count for p in parts if p.place == k and p.count
                                            and p.kind == "contact"}) > 1}
    cues.update((k, None) for k in conflicting)
    # A weapon on the floor is not automatically a player. A repeated
    # callout followed by a weapon can identify a threat, with no count.
    for prev, current_part in zip(parts, parts[1:]):
        if (current_part.kind == "weapon" and prev.kind == "bare"
                and current_part.place == prev.place):
            cues.add((prev.place, None))
    if len(found) >= 2 and any(p.qualifier in _JOIN for p in parts):
        cues.update((p.place, None) for p in parts if p.kind == "bare")
    if evidence:
        sources = [parts if s == text else mentions(s) for s in texts]
        if shouts := _shouted(row["text"], parts):
            for txt, source in zip(texts, sources):
                if txt != row["text"]:
                    shouts.intersection_update(_shouted(txt, source))
            cues.update((key, None) for key in shouts)
        # 无主语转点按阵营解释。否定或明确己方行动会否决这一路，
        # 单纯没认出地名的读法不能抹去已通过术语复核的“打 B 了”。
        conditional = [c for c in conditional if c["kind"] not in ("site", "flash") or not any(
            p.place == c["location"] and p.kind in ("order", "question", "uncertain", "withdrawn", "other")
            for source in sources for p in source)]
        # Require a second complete reading of a new place. Do not transfer a
        # number or an action from another transcript to make the reading fit.
        cues = {(k, n) for k, n in cues if all(any(
            p.place == k and p.kind in ("bare", "contact", "weapon") and (not n or p.count == n)
            for p in source) for source in sources)}
    if row.get("refinement") == "sand-conflict":
        # A previous check ruled out 沙地. Preserve its decision, but a
        # separate, independently numbered group can still be recovered.
        cues = {(k, n) for k, n in cues if k != "sand" and n is not None}
        suppressed.clear()
        specified.clear()
    # A numbered bare B can also be a compressed floor name. Do not decide
    # the B / B1 / B2 contrast here on a single classifier.
    if all(p.place == "site_b" and p.count for p in parts):
        return row
    for p in parts:
        if p.kind in ("order", "question", "uncertain", "withdrawn", "site", "flash") and p.place not in found:
            suppressed.add(p.place)
    # 同地点若另有独立报点，只从仍有效的证据恢复。排除已撤回的初始人数。
    withdrawn = {p.place for p in parts if p.qualifier == "retracted"}
    suppressed.update(withdrawn)
    ordered = {k: n for k, n in current.items() if k not in suppressed}
    for p in parts:
        if (p.kind == "disputed" or p.place in conflicting) and p.place in ordered:
            ordered[p.place] = None
    revised = set()
    if current and evidence and re.search("不对|说错了", row["text"]):
        _, revised = _correct_numbers(row["text"])
        for tag in ("q06-terms", "q17-team"):
            revised.intersection_update(_correct_numbers(evidence.get(tag, ""))[1])
    if correction:
        revised.add(correction)
    for k, n in found.items():
        if (k, n) in cues and (k not in ordered or n is not None and (ordered[k] is None or (k, n) in revised)):
            ordered[k] = n
        if k not in ordered and any(k in _SPECIFIC.get(b, ()) for b in specified):
            ordered[k] = n
    if row.get("refinement") == "sand-conflict":
        additions = [dict(location=k, count=n) for k, n in ordered.items()
                     if k not in current and (k, n) in cues]
        return dict(row, calls=additions+row["calls"]) if additions else row
    footsteps = sound_places(parts, ordered)
    # 旧解析可能同时保留了改口前后的两条记录。仅比较字典会丢失这个差异。
    changed = withdrawn | {k for k, _ in revised}
    repeated = any(sum(c["location"] == k for c in row["calls"]) > 1 for k in changed)
    if not conditional and current == ordered and not repeated:
        return dict(row, sound_warning=True, sound_locations=footsteps) if footsteps else row
    kind = "team-context" if conditional else "clause-report"
    caption = re.sub(r"(中门[\s,，、]*)(?:插|叉|查|X)\s*BO(?:SS|X)", r"\1X箱", row["text"], flags=re.I)
    result = _change(row, kind, caption, [dict(location=k, count=n) for k, n in ordered.items()])
    if conditional:
        result["side_reports"] = conditional
    if footsteps:
        result.update(sound_warning=True, sound_locations=footsteps)
    elif row.get("sound_locations"):
        result.pop("sound_warning", None)
        result.pop("sound_locations")
    return result
