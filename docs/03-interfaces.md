# 技术架构与数据接口

**开发约定 v0.2 · Dust II**。以下文件用于离线联调，均为虚构样例。图中模块是计划交付的接口，已验证范围见[预实验记录](archive/02-feasibility.md)。文件按比赛分目录，采用 UTF-8。JSONL 文件每行一个完整 JSON 对象，不在行间加逗号。

## 1. 数据流与责任边界

```mermaid
flowchart TD
    D[比赛录像] --> V[分人音轨与分段]
    X[外部语音与手动校时 · 可选] --> V
    D --> P[玩家状态与时间映射]
    V --> W[Whisper 基线与可选上下文]
    M[共享点位词典] --> W
    W --> C[纠错与报点提取]
    M --> C
    M --> P
    P --> S[states.jsonl]
    C --> U[utterances.jsonl]
    S --> R[报点核对与二维回放]
    U --> R
    U --> E[离线评分]
    H[独立人工标注] --> E
```

语音侧可以读取地图名称、预先固定的词表、匿名玩家映射及时间映射。敌方坐标、存活人数和人工答案不进入识别或纠错模块。复盘侧读取已经生成的语音结果，不改写预测。优先用本地文件完成一次完整联调。

### 第一轮联调交付

| 文件 | 生产方 | 消费方与用途 |
|---|---|---|
| `match.json` | 复盘侧 | 双方读取回合、队伍和时间基准。真实身份到匿名 ID 的对照另存本地 |
| `locations.json` | 语音侧 定 ID 和别名，复盘侧 补边界 | ASR 只用术语，复盘用几何信息。先合并词表再补边界 |
| `utterances.jsonl` 和相对路径音频 | 语音侧 | 播放器加载原声和两版字幕，核对模块消费 `calls` |
| `states.jsonl` | 复盘侧 | 地图和核对模块按时间取帧。预实验 CSV 须转换列名及类型 |
| `references.jsonl` | 两人独立听写，语音侧 汇总 | 只进入[离线评分](04-evaluation.md)，不送入推理或回放 |

## 2. 共同约定

`match.json` 以下仅含一个四人测试回合。队伍成员按匿名 ID 固定，当前阵营以状态帧为准。下例的校时通过状态仅供测试。

```json
{"match":"m01","map":"de_dust2","teams":{"alpha":["p01"],"bravo":["p06","p07","p08"]},"rounds":[{"round":3,"start_ms":160000,"end_ms":230000}],"sample_ms":125,"sync":{"verified":true,"offset_ms":0}}
```

| 字段 | 格式与约束 |
|---|---|
| `match` | 匿名比赛 ID，例如 `m01`，跨文件一致 |
| `round` | 正式回合从 1 开始，排除热身，换边和加时继续编号 |
| `speaker`、`player` | 同一套匿名编号，同场比赛不随换边改变。真实 ID 映射只留在本地 |
| `start_ms`、`onset_ms`、`end_ms`、`time_ms` | 从 DEMO 回放起点累计的非负整数毫秒，包含回放保留的暂停。区间左闭右开，结束必须晚于开始 |
| `tick` | 原始游戏刻度，保留用于排错。由复盘侧提供 tick、回合与时间映射，禁止预设固定换算比例 |
| `location` | 共享词典中的小写 ID。无法可靠定位的玩家状态用 `null` |
| `count` | 明确报出的正整数，已确认有敌人但确切人数未知时用 `null`，表示至少 1 人。第一版不解析“没人”之类的否定陈述 |

语音侧先将音轨时间校准到回放时间，再按回合边界分配片段。若分段跨回合，先切分或标记人工复核。以 `sync.offset_ms = 回放时间 − 整轨时间` 为约定，导出时加一次偏移，播放器不重复校正。`start_ms` 是含留白的片段起点，`onset_ms` 是估计开口时间，满足 `start_ms ≤ onset_ms < end_ms`。无法定位开口时用 `null`，跳过核对。语音与状态按比赛、回合和时间关联，禁止用回合倒计时直接连接。

## 3. 点位词典 · 双方维护

沙二的[点位词典](../data/dictionaries/de_dust2/locations.json)由语音侧维护叫法，复盘侧维护几何范围。v1.3 保留 v1.2 的 25 个 ID，新增 4 个，共 29 个。9 个已有区域标定，另外 20 个仅有语音词条。未标定的点位可用于语音评测，回放核对时返回未知。跨模块使用稳定的 `id`。地图提示只按文件顺序读取 `name`。`aliases` 保留书写变体和简称，`pronunciations` 存放候选读音（音节用空格分隔，暂不标声调）。读音相近不能单独作为替换依据。另有[通用术语词典](../data/dictionaries/terms.json)，包含武器、动作和状态等 12 个词条，本次地图提示未使用这些词条。

| v1.2 新增点位 | ID | 其他叫法或标注提示 |
|---|---|---|
| X箱 | `x_box` | Xbox、叉箱、艾克斯箱，与中门分开 |
| 狗洞 | `dog_hole` | B狗洞、B窗，与 B通分开 |
| 台下 | `under_platform` | 按原话保留，不推断为警家 |
| A斜坡 | `a_ramp` | A斜、A点斜坡 |
| 暗道 | `dark_path` | 不与小道合并 |
| 后花园 | `backyard` | 后花、T家斜坡，不泛化为匪家 |

| v1.3 新增点位 | ID | 别名 |
|---|---|---|
| A平台 | `a_platform` | 平台、A台 |
| 大坑 | `pit` | A坑、A大坑 |
| 蓝箱 | `blue_box` | 蓝箱子 |
| 大箱 | `big_box` | 大箱子 |

本队确认「匪口」归中路（`mid`），单说「平台」指 A平台。「A包」归 A包点（`site_a`）。「B洞」归入 B通（`b_tunnels`），单说「小道」归入 A小（`short_a`）。明确说「B小道」仍是 B小（`short_b`）。「B包」归入 B包点（`site_b`）。同一次报点中，别名归一后地点和人数都相同的连续重复只计一次。听写保留实际用词和重复次数。地名参考[国服沙二点位说明](https://www.csgo.com.cn/news/gamenews/20170922/206454.shtml)和[中英文报点对照](https://games.sina.cn/esports/2018-08-22/edetail-ihhzsnea9794855.d.html)，队内用法以本场约定为准。

| v1.1 新增叫法 | ID | 记录口径 |
|---|---|---|
| 油桶 | `barrels` | 保留玩家说出的地标。沙二有多处油桶，未指明区域时不能唯一定位，见[国服地图介绍](https://www.csgo.com.cn/news/gamenews/20171012/206786.shtml) |
| 沙地 | `sand` | 中路附近的单独叫法，和中门分开记录，参见[沙二地图说明](https://wiki.biligame.com/csgo/%E7%82%99%E7%83%AD%E6%B2%99%E5%9F%8E_Dust_2) |
| B通 | `b_tunnels` | 通道泛称，只有明确说出 B1 或 B2 才标对应楼层，参见[中英报点对照](https://www.bilibili.com/opus/628245924619613945) |
| B门 | `b_doors` | B 区双门，与 B 通、中门分开，参见[中英报点对照](https://www.bilibili.com/opus/628245924619613945) |

**队内复盘口径**　[扩展地图](07-replay.md#扩展复盘地图)对历史词典另作解释。单说“大箱”指 B 点。油桶有中路和 B 包点两处，未指明区域时不判断人数。队内不使用 B 小，旧数据中的 `short_b` 仅保留记录。以上规则不改动冻结评测词典和历史标注。

以下只展示示例词条和虚构区域。

```json
{
  "map": "de_dust2",
  "locations": [
    {"id":"long_a","name":"A大","aliases":["A大","A大道"],"polygon":[[0,0],[10,0],[10,10],[0,10]],"z_min":null,"z_max":null},
    {"id":"mid_doors","name":"中门","aliases":["中门","中路门"],"polygon":[[20,0],[30,0],[30,10],[20,10]],"z_min":null,"z_max":null}
  ]
}
```

区域顶点使用游戏世界 XY 坐标，依次连接并闭合。高度范围下界包含、上界不包含，空值表示不限。空多边形表示未标定；若点在共享边界或同时命中多个区域且高度无法区分，标为未知。地图像素坐标只用于绘制。

## 4. 语音输出 · 语音侧

每个实验组单独保存一份 `utterances.jsonl`。同一批片段跨组使用相同 `id`，以 `(match, id)` 唯一定位一条语音。

```jsonl
{"match":"m01","round":3,"id":"u01","speaker":"p01","source":"demo","audio":"audio/u01.wav","start_ms":185200,"onset_ms":185400,"end_ms":187100,"raw_text":"诶大两名","text":"A大两名","calls":[{"location":"long_a","count":2}]}
{"match":"m01","round":3,"id":"u02","speaker":"p06","source":"demo","audio":"audio/u02.wav","start_ms":186200,"onset_ms":186400,"end_ms":188300,"raw_text":"中门有人","text":"中门有人","calls":[{"location":"mid_doors","count":null}]}
{"match":"m01","round":3,"id":"u03","speaker":"p01","source":"demo","audio":"audio/u03.wav","start_ms":190000,"onset_ms":190200,"end_ms":191200,"raw_text":"我去A大","text":"我去A大","calls":[]}
```

- `audio` 相对本场数据目录，指向包含留白的本地片段。音频缺失时仍显示字幕并提示无法试听。语音源 `source` 取 `demo`、`playback`、`external` 或 `staged`。外部混音可用 `speaker: null`，独立校时后导出回放时间，首版不做自动说话人分离。无身份时不做个人核对。
- [合并识别](08-short-merge.md)限同一玩家、同一回合，保留原始停顿及每个片段 ID。按词时间映射回原片。不能可靠分配时在 `merge_windows.jsonl` 标为 `review`，回放使用重新独立识别的字幕。每次运行另存模型、词典版本、提示和历史策略，避免混用结果。
- `raw_text` 保留当前配置的模型原文，`text` 保存纠错后文本。关闭纠错时两者相同。
- `calls` 按出现顺序保存所有明确敌情。普通聊天或己方指令使用空数组。不同玩家的时间可以重叠。使用 [ASR-3 报点解析](archive/07-call-parser.md) 可从已有字幕的 `text` 重新生成此字段，或在导出时加 `--calls`。
- 纠错日志单独保存片段 ID、原词、替换词、候选得分与触发规则。预测文件不含参考答案。

## 5. 玩家状态 · 复盘侧

`states.jsonl` 在同一采样点为每名在场玩家各写一行，键为 `(match, round, tick, player)`。下例仅展示一帧中用于测试的四名玩家。

```jsonl
{"match":"m01","round":3,"time_ms":185400,"tick":11866,"player":"p01","side":"CT","alive":true,"health":100,"x":-450,"y":1950,"z":-115,"location":"mid_doors"}
{"match":"m01","round":3,"time_ms":185400,"tick":11866,"player":"p06","side":"T","alive":true,"health":85,"x":1370,"y":1480,"z":0,"location":"long_a"}
{"match":"m01","round":3,"time_ms":185400,"tick":11866,"player":"p07","side":"T","alive":true,"health":100,"x":1510,"y":1600,"z":0,"location":"long_a"}
{"match":"m01","round":3,"time_ms":185400,"tick":11866,"player":"p08","side":"T","alive":false,"health":0,"x":1450,"y":1800,"z":0,"location":"long_a"}
```

`side` 取当前回合的 `T` 或 `CT`，`alive` 为布尔值，`health` 为当时血量。预实验 CSV 的 `place_hint` 仅供排查，不直接赋给 `location`。先按 XYZ 标定区域，再填 ID。抽样间隔由 `match.json` 提供，换边时保持队伍成员不变。死亡玩家的最后位置可保留但不计数。缺失玩家不能默认死亡。

## 6. 报点核对与异常处理

由 复盘侧 实现查询与展示，语音侧 提供结构化报点和边界样例。语音侧 只评价转写与人工标注是否一致，两项评分分开。

1. 对每个报点取 `onset_ms` 作为开口时间 t。在同一比赛和回合内，取不晚于 t 的最近一帧。若与 t 相差超过一个约定采样间隔，标为无法验证。
2. 找到说话人的当时阵营。只统计对方存活且位于目标区域的不同玩家。对 `[t−2000, t]` 内每帧独立计数，截断在该回合起点。
3. 输出开口时人数、窗口最少和最多人数、位置是否匹配及人数是否一致。开口时人数大于零表示位置匹配。明确有敌人但未报确切人数时，`reported_min_count=1`，按 `minimum_match` 核对下限，`count_match` 保持未知。不得用窗口内最有利的一帧替代开口时结果。
4. 若校时未通过、说话人阵营未知、采样不全或区域歧义影响判断，相关字段为空并显示原因。窗口缺帧时可单独展示可靠的开口帧，不输出完整窗口范围。

**联调自测** 将上述四人视为测试帧的全部名单，假设校时已通过。`u01` 的说话人为 CT，A大 内有两名存活的 T，位置和人数均匹配。死亡的 `p08` 不计数。只有一帧不能推断前两秒的人数范围。`u02` 的开口时间距唯一样例帧 1000 ms，超过 125 ms 采样间隔，不能判为错误报点。`u03` 只显示字幕。把 `verified` 改为 `false` 后，即使 `u01` 有完整当前帧也只能显示未校时。

[共享字幕样例](../examples/replay/utterances.jsonl) 使用同目录的比赛清单和四人状态帧。前三行沿用上述时间与文本，来源统一记为 `staged`。另含一句多点、重复报点与询问。样例不含音频。

## 7. 离线比赛库

[离线入口](../studio/offline.py)和完整服务使用相同的比赛库和播放器页面。运行 `python -m studio.offline --sample` 会在临时目录创建一个虚构回合，合成测试音与玩家轨迹使用同一时钟。已有存档的目录结构见[本机使用说明](本地使用说明.md#查看离线存档)。

| 请求 | 离线模式的行为 |
|---|---|
| `GET /api/health` | 服务名为 `EchoStrikeOffline`，与完整识别服务区分 |
| `GET /api/library` | 返回 `offline: true` 和已准备好的 `items`。模拟比赛的 `origin` 为 `sample`，本机存档为 `offline` |
| `GET /watch/<id>/api/round/<n>/verification` | 返回第 n 回合的字幕、音频可用性和人数核对结果 |
| `POST /api/upload` 及识别任务操作 | 拒绝请求，返回 HTTP 403。网页只提供浏览、回放与退出服务功能 |

可选的 `counts.json` 以回合号字符串为键，值为该回合的报点位置数与提醒语音段数。例如模拟回合的统计为 `{"1":[2,2]}`。未提供时按播放器的核对结果计算，不向存档写入缓存。
