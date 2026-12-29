# REP-3 · 字幕、音频与地图核对

REP-3 在 REP-2 viewer 中读取同一回放目录下的 utterances.jsonl。播放器不改写 ASR 输出，原文保存在 raw_text，纠错文本保存在 text，结构化报点保存在 calls。

## 运行

设置 PYTHONUTF8=1 后运行 python -m src.replay outputs/replay-sample，然后打开 http://127.0.0.1:8765/。

点击字幕后，地图从 `max(回合起点, onset_ms - 2000)` 开始播放，到 `start_ms` 才播放片段。开口时间为空时从片段起点播放，保留字幕并跳过核对。播放器不会再次叠加 `sync.offset_ms`。重叠片段可同时播放，暂停、跳转、静音、倍速和换回合由播放器统一控制。缺失音频时字幕旁提示无法试听。

多人同时说话时，自动播放和拖动进度条优先展示有点位或移动方向的报点，其次为伤害提示。手动点选字幕时保留该句的核对结果直到片段结束。再次拖动或换回合会清除选择。所有重叠片段仍按原时间播放。

多模型回放里，连喊“我们家”或说“就在我们家”时，仅在校时有效且开口时能确定说话人阵营的情况下解析。T 对应匪家，CT 对应警家，换边以该回合为准。单句“我在我们家”“回我们家”不标记敌情。原始输出保留相对表述，核对接口附上实际地点。新回放的 `run.json` 用 `transcript_calls` 记录转写阶段点位数，`calls` 记录包含已解析相对位置的点位数。

## 爆闪和烟雾

明确听到“A 大爆闪”时，转写阶段保留文字和 `flash-side` 标记，复盘阶段取开口时的阵营。T 方按道具沟通处理。CT 方按外侧有人丢闪处理，人数未知。投掷者可能在区域外，区域人数仅供参考。未校时或缺少有效帧时不判断阵营。

新版多模型导出按回合和实体编号配对 `smokegrenade_detonate` 与 `smokegrenade_expired`，只保留起止 tick 和中心坐标。白色虚线圈标示录像中正在生效的烟雾中心，不表示真实形状。缺事件的旧回放仍可使用。

“烟后有一个”“烟里一个狙”等明确短句用 `smoke_hint` 单列，武器不换算人数。校时有效且开口帧说话人存活时，仅在高度差不超过 96、三维距离不超过 700、次近候选至少远 160 个世界单位时，用黄圈提示推测的烟。阈值为开发设置。没有可信候选则只保留语音提醒，不核对敌人数。烟雾位置不参与语音解码。

## “门口”和脚步提醒

“门口还有一个”中的“门口”默认指 A 门。仅当校时有效、采样间隔不超过 250 毫秒、开口时说话人存活且位于 B 门附近，才按 B 门解释。附近暂定为 B 门标定多边形内或距最近边不超过 240 个游戏单位，同时符合 B 门的高度范围。这个距离是开发设置。位于中路或中远不会自动推断成中门。明确说出“A 门口”“中门口”“B 门口”时直接保留门名。

转写阶段保留不带地点的 `relative-door` 标记。复盘阶段用 `door_basis` 记录按习惯解释（`default`）或靠近 B 门（`nearby`）。报出的人数保持不变。地图显示推测区域及实况作为参考，位置与人数的匹配标记留空。听辨时若“门口”与具体门名相互矛盾，只提示复听。上述选择都不读取敌方位置。

“L 位走路”“小道有脚步”按对应地点有敌情处理，显示“脚步提醒”，人数未知。默认 L 位在中远，带 A 小限定词时按 A 小的 L 位解释。询问、没有脚步、我方行动和“别走路”等指令不触发这条规则。

## 回放 ASR-4 开发结果

从仓库根目录运行。已有本机回放包时，直接启动播放器，打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。按 Ctrl+C 停止，换回合时把 `replay-r07` 换成对应的目录名。

```powershell
$env:PYTHONUTF8 = "1"
$view = "outputs/ASR4-Dust2/runs/dev-viewer-v1"
python -B -m src.replay "$view/replay-r07"
```

第 7 回合有 20 段原声、9 条报点、726 帧。点击字幕后可以听原声、观察地图并调整播放速度。比赛尚未校时，报点旁显示“无法验证（未校时）”。第 10、22 回合各有一条由声学候选评分选出的字幕，没有对应的原始自由转写。播放器标明“原始转写不可用”，鼠标悬停在原文栏可查看来源和选句原因。

### 从本机缓存重新导出

按[开发记录](10-asr4-experiments.md)设置 Python 环境。下面的命令仅使用 01、02、04 批次，读取 `dev-fast-v1/comparison/private/both.jsonl` 及模型候选，不加载模型或标注。每次使用新的 `dev-viewer-*` 目录名。已有目录不会被覆盖。

```powershell
$name = "dev-viewer-v2"
python -B -m experiments.asr4_viewer_adapter --name $name --round 7 10 22
if ($LASTEXITCODE) { throw "Development export failed" }
$view = "outputs/ASR4-Dust2/runs/$name"
python -B -m src.replay "$view/replay-r07"
```

适配器校验缓存摘要，按来源、比赛、片段、音频摘要和时长回查原文。`compatible.jsonl` 保留全部 435 条预测，`raw_status` 区分 424 条原有转写、9 条找回的转写和 2 条不可用转写。不可用时 `raw_text` 用空串兼容冻结导出器。请使用适配器生成的回放包，单独调用旧导出器会丢失来源和状态字段。说话人、时间、音频和校时状态均沿用原清单。缓存、回放包及逐条内容只在本机使用。

可用以下命令复查。浏览器检查需要 Chrome 和 Node.js 能找到的 `playwright-core`。省略回放目录时仅检查合成样例。

```powershell
python -B -m unittest experiments.test_asr4_viewer_adapter -q
node tests/browser_replay.cjs "$view/replay-r07" "$view/replay-r10" "$view/replay-r22"
```

也可以传入 `src.multiasr` 生成的单回合目录，例如 `node tests/browser_replay.cjs outputs/match-alpha-r07`。检查脚本会读取该目录的 `run.json`，核对字幕、报点和地图帧数，逐段核对播放器返回的 WAV 摘要。存在语音时还会检查跳转、播放和静音。

## 核对规则

- 每个报点使用同一回合中不晚于 onset_ms 的最近状态帧。
- 最近帧与开口时间相差超过 sample_ms 时显示无法验证。
- 说话人所在队伍由匿名成员清单确定，只统计另一队的存活玩家。
- 当前人数是开口帧中目标区域内的不同存活玩家数。
- 前两秒范围按每一帧分别计算，输出最小值和最大值。
- 缺失玩家、缺失帧、未校时、未知说话人或未标定区域都返回未知，不当作死亡或零人。
- 如果玩家没有匹配到已知点位，但 XYZ 明确在目标区域外，该玩家不计入目标人数。落在目标边界、存在重叠歧义或缺少坐标时仍然无法判断。
- 两秒窗口不完整时，单独显示可靠的开口帧人数和位置结论，窗口范围保持未知。
- 确认有敌人但未报确切人数时，`reported_count` 和 `count_match` 保持为空。`reported_min_count` 为 1，`minimum_match` 表示当前人数是否达到下限。无法核实时保留未知。明确报人数时按确切数值核对。

接口提供以下本地 JSON 路由。

| 路由 | 用途 |
|---|---|
| /api/round/<round>/utterances | 原文、纠错文本和 calls |
| /api/round/<round>/verification | 每个报点的当前人数、两秒范围、未知原因及片段是否可用（audio_available） |
| /audio/<relative-path> | 只提供出现在字幕文件中且位于回放目录内的音频 |

## 校时

src.replay.verification.calibrate_sync 接收四个锚点。前三个锚点的 replay_ms - audio_ms 中位数作为偏移，第四个锚点只用于独立验证。四个绝对误差都小于 1000 ms 时才返回 verified: true。校时未通过时，报点核对保持未知。

按前、中、后、独立复核的顺序记录同一句话在整轨上的开口时间 `audio_ms` 和原始录像里的开口时间 `replay_ms`，单位为整数毫秒。请从原始录像开头累计时间。不要使用回合倒计时或从本工具生成的字幕反推录像时间。

### 多模型入口

使用从 DEMO 分轨时生成的 `sync-template.json` 副本。保留 `match`、`demo_sha256`，填写 `anchors` 数组中的四对时间。使用同一份 DEMO 和相同比赛编号，运行原命令并加上 `--anchors 私有文件路径`，同时换用新输出目录。输入文件不匹配、测量缺失或残差超限时会在识别前停止。未提供文件时继续以未校时模式导出。

### 单模型入口

将四个测量对象直接写成 JSON 数组，存为私有目录中的 `anchors.json`。如果已经填写了多模型模板，请只取其中的 `anchors` 数组。

以下 PowerShell 命令沿用 [运行指南](../README.zh-CN.md) 中的路径变量。它会生成新的清单，原始清单保持不变。

```powershell
@'
import json
import sys
from pathlib import Path
from src.replay.verification import calibrate_sync

folder, anchors = map(Path, sys.argv[1:])
match = json.loads((folder / "match.json").read_text(encoding="utf-8-sig"))
sync = calibrate_sync(json.loads(anchors.read_text(encoding="utf-8-sig")))
print("Offset and residuals (ms)", sync["offset_ms"], sync["errors_ms"])
if not sync["verified"]:
    raise SystemExit("Check the anchors before exporting ASR.")
match["sync"] = sync
with (folder / "match-synced.json").open("x", encoding="utf-8") as out:
    json.dump(match, out, indent=2)
'@ | & $py - $replay "$private\anchors.json"
```

成功后，将语音导出命令的 `--match` 参数改为 `"$replay\match-synced.json"`，选择新输出目录并重新导出。切勿对已有字幕再次叠加偏移。

当前仓库只包含合成联调样例，没有真实录音或人工盲标数据。真实比赛目录和原声必须留在本地私有目录。

### 离线 DEMO 时钟的独立检查

播放器的原声和字幕都使用导出时间，两者对上不能证明地图时钟正确。多模型入口还支持独立解码录像内的 Opus 语音，用波形定位同一个发音，再从它所在的游戏 tick 读取录像时间。界面显示“DEMO 校时”。这个检查只覆盖离线录像的状态时钟，不能衡量游戏客户端、耳机或声卡的延迟。

在已有 DEMO 解析环境中增加可选依赖 `av==19.1.0`。下列命令只用于本机已准备好校时参考片段的比赛。每次使用新的输出路径。

```powershell
python -B -m src.multiasr.clock_check $demo $private --output "$private/demo-clock.json"
if ($LASTEXITCODE) { throw "Clock check failed" }
python -B run_multiasr.py $demo --match-id m02 --team both --round 18 `
  --anchors "$private/demo-clock.json" --output outputs/clock-review
```

- 参考目录内的 `sync.draft.json` 提供 `match` 和解压后 DEMO 的 `demo_sha256`。按前、中、后、独立复核的顺序准备四段互不重叠的单人片段，分别来自四个回合。每段 WAV 为 16 kHz 单声道。
- `candidates.json` 是按上述顺序排列的对象数组。每项包含文件名 `file`、文件摘要 `sha256`、回合号 `round`、匿名说话人 `speaker`、整轨片段起点 `track_start_ms`、片段内开口时间 `candidate_onset_in_clip_ms` 和 `isolated: true`。只使用未叠加偏移的整轨时间。
- 对每位说话人的全场原始语音包独立解码，按包所在 tick 读取 `game_time`，扣除 tick 0 的时刻。在开口后 600 毫秒内选能量最高的 160 毫秒波形，全场搜索同一说话人。相关系数至少 0.92，与不重叠的次高峰至少相差 0.10。只支持每包一个 10 毫秒 Opus 帧。
- 按匹配样本位置回推开口时间。包时钟离散范围超过 55 毫秒、跨断包或匹配到其他回合时拒绝输出。能量分帧的左边界允许比首个包最多早 20 毫秒，记录为 `lead_ms`。拟合只用前三处，第四处仅复核。保留各点残差和时间分辨率，避免把拟合残差解释成物理播放精度。
