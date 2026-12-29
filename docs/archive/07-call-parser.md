# ASR-3 · 沙二字幕报点解析与回放联调

## 复盘侧直接加载

使用 [examples/replay](../../examples/replay) 下同一场虚构比赛的三个文件。

- [match.json](../../examples/replay/match.json) 提供 `m01` 第 3 回合、两队名单和 125 ms 采样间隔。
- [states.jsonl](../../examples/replay/states.jsonl) 仅含 185400 ms 的一帧，共四名玩家。
- [utterances.jsonl](../../examples/replay/utterances.jsonl) 含两队的 6 条虚构字幕、5 个报点。按 `speaker` 和名单筛选队伍。音频路径故意没有对应文件，界面应提示缺音频并保留字幕。

| ID | 解析结果 | 复盘侧预期 |
|---|---|---|
| u01 | `long_a × 2` | 定位到 183400 ms，开口在 185400 ms。p06、p07 存活，p08 已死亡。开口时人数匹配，前两秒帧不足，窗口范围未知 |
| u02 | `mid_doors × null` | 未报人数。开口距上一帧 1000 ms，位置也无法验证 |
| u03 | `[]` | 己方行动，仅显示字幕 |
| u04 | `long_a × 2`、`mid_doors × 1` | 同一字幕按原顺序展示两条，分别核对，缺帧时均显示无法验证 |
| u05 | `b1 × null` | 紧邻重复只显示一条，地名里的 1 不计人数 |
| u06 | `[]` | 问句，仅显示字幕 |

当前样例只验证数据接口和单帧核对。需要测试音频播放时可单独使用 [ASR-1 样例](05-asr-baseline.md)，两套样例的比赛和时间轴不同。

## 运行方法

从仓库根目录运行。已有字幕只需 Python 3.12 标准库，无需模型、录音、玩家状态或标注。

```powershell
python -m src.nlu examples/replay/utterances.jsonl --output outputs/nlu-check/utterances.jsonl
python -m unittest discover -s tests -p test_nlu.py -v
```

应得到 6 条字幕、5 条报点，逐行解析 JSON 后应与原样例相同。命令只根据 `text` 重算 `calls`，保留原有字段和行序。输入需有唯一的 `(match, id)` 和字符串 `text`，允许空文本。输出必须为新文件。处理私有缓存时建议输出到输入目录下的新文件名，使相对音频路径仍然有效。请将真实字幕留在私有目录。

从音轨重新导出时，在 [ASR-1 命令](05-asr-baseline.md) 后加 `--calls`。原文与时间戳保持不变，`run.json` 的 `nlu` 对象记录地图、词典版本和报点数。默认关闭此开关以复现 ASR-1。

```python
from src.nlu import parse_calls

assert parse_calls("A大两名，中门有人") == [
    {"location": "long_a", "count": 2},
    {"location": "mid_doors", "count": None},
]
```

## 规则边界

解析器按[点位词典](../../data/dictionaries/de_dust2/locations.json)最长别名匹配，兼容大小写、全半角、空格及部分繁体字。先识别地名，再提取人数。支持“中门还有一个”“两个人在蓝车”“中门好几个”等短语。按标点分句，也支持“A大两名中门一个”这样的连续报点。相邻相同点位和人数去重，人数变化保留。

按本队约定，「A小狙」「沙地一把狙」表示至少有 1 名敌人，`count` 为 `null`。「一把」表示武器数量。已明确报出人数的「两个匪口」「警家回一个」分别记中路 2 人、警家 1 人。

单独地名、缺地点、否定、常见问句和己方指令不产生报点。规则只接受明确的短句表达，不跨分句补全，复杂长句可能漏报。空数组只表示没有提取到明确报点。样例 u01 人工设置了两版文本，用于核对界面和验证解析器读取 `text`。本模块不做拼音纠错，也不根据敌方状态补写结果。
