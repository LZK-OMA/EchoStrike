"""从一条复听候选还原报点。词法、人数与语气必须来自同一句。"""
from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from .clauses import _collect, _DIGIT, _GUN, _PEOPLE, _SMOKE_EDGE, landmarks, mentions
from .lexicon import compact, unit

# 声学模型的词表次序与展示顺序无关。未启用的旧别名不会变成新的报点。
NAMES = {
    "long_a": "A大", "long_doors": "A门", "short_a": "A小", "site_a": "A点",
    "a_platform": "A台", "a_ramp": "斜坡", "blue_car": "蓝车", "pit": "大坑",
    "under_platform": "台下", "site_b": "B点", "b1": "B一", "b2": "B二",
    "b_tunnels": "B通", "b_doors": "B门", "dog_hole": "狗洞", "ct_spawn": "警家",
    "t_spawn": "匪家", "mid": "中路", "mid_doors": "中门", "top_mid": "中远",
    "dark_path": "暗道", "l_corner": "L位", "x_box": "X箱", "sand": "沙地",
    "barrels": "油桶", "backyard": "后花", "blue_box": "蓝箱", "big_box": "大箱",
    "ac_unit": "空调", "yellow_car": "黄车", "car": "车位", "ninja": "忍者位",
}
SITES = {"site_a", "site_b"}
FLOORS = {"b1", "b2"}
LEADING = re.compile(
    r"^(?:再来|给|拿|买|你|咱|我(?![靠操草]|们家|看见|看到|听见|听到)|没|死|开|还要|如果|抢|过B|有没|"
    r"怎么|别|要不|来|看|去|盯|扔|丢|守|封|架|注意|小心|上不了|直接|先|准备|一起|让|叫|不用|不能|帮|"
    r"蹲|捡|要|搜|上小道|上[AB]|往|站个|压一下|那个时候|打[AB]|全[AB])")
REJECT = re.compile(
    r"下包|拆包|封烟|刚才|上把|之前|下把|给我|买|捡|发把|掉[了一两]|掉枪|掉包|包掉|死了|想打|一起|"
    r"直接|你去|我去|我来|我在|我给|我上|能上|能不能|行不行|没见|没了|上不了|不在|回防|帮我|快烟|丢|扔|"
    r"好像|感觉|应该|先去|抢|我拿|过B|队友|自己|抓闪|架住|没有人|是我|不知道|如果|可能|建议|或者|肯定|"
    r"道具|小心点|走吧|可以|别急|不用|等我|都别|给个|来个|让他|别去|有没|有烟|还打|是不是|来[AB]大|"
    r"[谁吗嘛吧么呗？?]|几个|多少|为什么|什么|哪儿|等一下|还要|打算|下局|我方|你们")
TACTICAL = re.compile(r"脚步|走路|贴了|来人|来了|还有|出来|进了|打的我|打头|敲头|打残|杀的我|上了|压了|"
                      r"被顶|了一?个|出了|架着|一滴|残了|有狙|把狙|有人|摸了|对面|敌人")
_EQUIPPED = re.compile(rf"(?:那|这|是|有|还是|还有|还|他是|是个)?(?:一?把)?{_GUN}(?:一枪|一滴|残了|一滴血|啊|的|呢|呀)*")
_MOVED = re.compile(r"打头的|一枪头|近点|左手边?|右手边?|附近|走路|有脚步|脚步|贴了|上来了|有人|过了|"
                    r"多|回了|出了|出来了|来人|回来了|快进来了|摸烟出了|被顶了|上了|上去了|压出来了|"
                    r"摸过来了|下来了|露了|杀的我|敲头|过来了|跳了|一滴|残了|架着|一滴血|顶了|有脚|脚步声|"
                    r"下了|后面?|蹲着|来人了|进了|进来了|冲了|冲出来了|出人了")
_PREFIX = re.compile(r"^(?:哎呀|[哦啊哎唉欸嗯诶呃]|我[靠操草]|卧[槽操])+(?=..)")
_EXTRAS = re.compile(rf"个(?:包$|{_GUN}|枪|火|烟|雷|闪|双架|道具|身位)")


def normalize(text):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).upper()
    s = _PREFIX.sub("", s).replace("B1", "B一").replace("B2", "B二").replace("A小道", "A小")
    # 重复报数的边界不能切在后一组量词之前。例如“两个B两个B”。
    if repeated := re.fullmatch(rf"({_PEOPLE}[AB])(?:\1){{1,4}}", s):
        s = "，".join([repeated[1]] * (len(s)//len(repeated[1])))
    # “B一，一个”中有两个独立的一。只有量词独占最后一个分句时才合并。
    counted = re.fullmatch(rf"([^,、!。?]{{2,5}})[,、]({_PEOPLE})[。!]?", s)
    if counted and landmarks()[0].get(counted[1]) in NAMES:
        s = counted[1] + counted[2]
    # “B一个”中“一”修饰量词，“B一一个”中第一个“一”才是地名尾音。
    s = re.sub(r"(?<![A-Z])([AB])(?=[一二两三四五1-5]个)", r"\1点", s)
    s = re.sub(r"(?<![A-Z])B(?=一[枪滴把发颗])", "B点", s)
    s = re.sub(r"(?<![A-Z])CT(?:CT)+(?![A-Z])", lambda m: "警家"*(len(m[0])//2), s)
    s = re.sub(r"(?:[做坐左]?[叉插查])箱|XBOX", "X箱", s)
    s = re.sub(r"(^|[,。!、]|[一二俩两仨三四五个])中(?=[中小一两俩三仨四五1-5AB有出了多狙,。!、]|$)", r"\1中路", s)
    s = re.sub(r"(?<=中路)一小(?!道)", "一个A小", s)
    s = re.sub(r"(?<=中路)([一两俩三二])(?=[AB]小|小道)", r"\1个", s)
    s = re.sub(r"(?<=B[一二])层", "", s)
    s = re.sub(r"(?<=门)还有个(?!烟|枪|雷|闪|火)", "还有一个", s)
    # 口语的“一”必须独立收尾。后接枪、伤害或道具的数量不能改成人数。
    s = re.sub(r"(^|[,、。!]|(?<=个))(小道|A小)一(?=$|[,、。!](?![枪把发颗滴]))", r"\1\2一个", s)
    return s.replace("法马斯", "法玛斯")


@dataclass(frozen=True)
class Sentence:
    text: str
    calls: tuple = ()
    kind: str = ""
    caution: bool = False


def _short(text):
    """短语需要整句匹配。没有人数词的移动、枪械、伤害和脚步都不带人数。"""
    names, pattern = landmarks()
    s, n = unit(text)
    match = pattern.search(s)
    if not match or (loc := names[match[0]]) not in NAMES:
        return
    left, right = s[:match.start()], s[match.end():].rstrip("啊呀哦呢呃")
    if not left and right in ("", "的", "儿", "那边", "后面", "旁边", "里边", "外面") and loc not in SITES:
        return loc, "repeat" if n > 1 else "place"
    if not right and loc not in SITES and re.fullmatch(rf"有(?:一把)?{_GUN}[啊呀呢]?", left):
        return loc, "weapon"
    if left in ("", "那", "在", "就是", "他在", "对面", "他们在", "就在", "看见了", "还有", "有", "都在", "还是"):
        if _EQUIPPED.fullmatch(right) and match[0] not in ("A", "B"):
            return loc, "weapon"
        if _MOVED.fullmatch(right) or right == "来了":
            return loc, "motion"
    if left == "出" and right == "了" and n > 1:
        return loc, "motion"


def _scoped(clean, parts, contacts):
    """地名和谓词按分句就近关联。只允许指令之外另有独立证据的地点。"""
    if (not contacts or any(m.kind in ("site", "flash", "disputed") for m in parts)
            or re.search(r"可能|如果|感觉|应该|是不是|不是|好像|还是|没准|不确定", clean)):
        return False
    # “你看，中门中门”和“给我一个，A门”可能只是语气停顿，不能截出地名。
    if re.search(r"(?:看|去|等|守|架|帮我|封|搜|抢|别|给我一个|小心|注意|你们?|我们?)"
                 r"(?:一下|着|住|下|一眼)?[,、。!]", clean):
        return False
    if any(p.place in contacts and p.kind in ("order", "question", "uncertain", "withdrawn", "other")
           for p in parts):
        return False
    if not (any(p.kind in ("order", "withdrawn") for p in parts) or
            re.search(r"你看|你去|别去|我去|我来|我给|我架|我退|帮我|你给|你先|给了|来个|等我|你们|丢闪|扔烟", clean)):
        return False
    supported = {m.place for m in parts if m.kind == "contact" and (m.count is not None or m.explicit)}
    # 有明确接敌动词，或者整段是重复呼喊的地名，才能带着未知人数通过。
    for part in re.split(r"[,、。!]|(?=你看|你去|我给|我去|我来|别去|我退|你先|帮我)", clean):
        short = _short(part)
        if short and short[1] in ("motion", "repeat", "weapon"):
            supported.add(short[0])
    return set(contacts) <= supported


@lru_cache(maxsize=4096)
def parse(text):
    clean = normalize(text)
    token, n = unit(clean)
    if not token or len(token) > 96:
        return Sentence(clean)
    # 在分句器已认可的完整表述中，烟雾可以是被突破的障碍物。
    breakthrough = bool(re.match(r"^(?:[烟火](?:雾|被)?(?:顶|冲|钻|穿|踩|压)了)+.{2,4}(?:小心|注意|当心)$", token)
                        or re.fullmatch(r".{2,4}被顶了(?:[烟火]被顶了)+(?:[烟火].{0,5})?", token))
    if re.fullmatch(r"(?:没有){2,5}.{2,4}", token):
        # 无标点的更正须另有带停顿的读法才能通过评分。
        word = re.sub(r"^(?:没有){2,5}", "", token)
        if (loc := landmarks()[0].get(word)) in NAMES and "?" not in clean:
            return Sentence(clean, ((loc, 0),), "correction")
    risk = bool(REJECT.search(clean) or LEADING.search(token) or
                re.search(r"(?:别管|我看|我守|我盯|我去架|你去看)(?:一下|住|着|下|了)?[,、。!]", clean) or
                not breakthrough and re.search(r"注意|小心|烟|闪|雷|火|没有|没见|先去|别上|我退",
                                                _SMOKE_EDGE.sub("", token)))
    if _EXTRAS.search(re.sub(rf"有个(?={_GUN})", "有", token)):
        return Sentence(clean, caution=True)
    parts = mentions(clean)
    contacts, contingent, removed = _collect(parts)
    if contingent or any(p.kind == "disputed" for p in parts):
        return Sentence(clean, caution=True)
    scoped = risk and _scoped(clean, parts, contacts)
    if scoped:
        risk = False
    if risk:
        # 保留明确分句的混合指令。没有完整人数或接敌动作的地名不参与补报。
        reported = {p.place for p in parts if p.kind == "contact" and p.place in NAMES}
        if not (reported and reported == contacts.keys() and
                any(p.kind == "order" for p in parts) and
                all(v is not None for v in contacts.values()) and
                not re.search(r"可能|如果|感觉|应该|还是|不是|[吗吧?]", clean)):
            return Sentence(clean, caution=True)
    if not risk and (short := _short(clean)):
        key, kind = short
        if len(parts) and all(p.place == key for p in parts):
            return Sentence(clean, ((key, 0),), kind)
    if not contacts or not contacts.keys() <= NAMES.keys() or len(contacts) > 3:
        return Sentence(clean)
    if any(p.kind in ("question", "uncertain", "withdrawn", "order") and p.place in contacts for p in parts):
        return Sentence(clean, caution=True)
    calls = tuple(sorted((key, n or 0) for key, n in contacts.items()))
    known = sum(v for _, v in calls)
    if known > 5 or (known and not re.search(_PEOPLE, token)):
        return Sentence(clean, caution=True)
    if len(calls) > 1:
        if any(p.kind == "other" and p.place not in removed for p in parts):
            return Sentence(clean, caution=True)
        return Sentence(clean, calls, "list", risk)
    key, count = calls[0]
    if scoped:
        return Sentence(clean, calls, "mixed")
    if not count and (shot := re.fullmatch(rf"(.{{2,4}}?)狙一枪({_PEOPLE})", token)):
        if landmarks()[0].get(shot[1]) == key:
            return Sentence(clean, ((key, int(shot[2][0].translate(_DIGIT))),), "count")
    if count:
        return Sentence(clean, calls, "count", risk)
    # 大范围后面只跟一个具体位置。两处要来自同一句，且前一句不能是指令。
    if (removed and not risk and all(m.kind in ("contact", "bare", "weapon") for m in parts)
            and any(m.kind == "bare" and m.place == key for m in parts)):
        return Sentence(clean, calls, "place")
    if breakthrough:
        return Sentence(clean, calls, "warning")
    if any(p.place == key and p.kind == "contact" for p in parts) and TACTICAL.search(token):
        return Sentence(clean, calls, "motion")
    return Sentence(clean, caution=risk)
