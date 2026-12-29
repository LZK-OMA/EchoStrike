# ASR-1 · 一回合单队语音与基线字幕

从仓库根目录运行。以下命令使用 PowerShell 和 Python 3.12。程序读取[复盘侧约定的 match.json](../03-interfaces.md)，只根据队伍成员选择音轨。玩家的 CT/T 阵营可以在比赛中改变。

## 复盘侧先试用

不需要真实 DEMO、模型、CUDA 或玩家身份。使用[虚构比赛](../../examples/asr1/match.json)和[预期字幕](../../examples/asr1/utterances.jsonl)即可先做界面。以下命令会生成完整的本地联调目录。

```powershell
$env:PYTHONUTF8 = '1'
python -m pip install numpy scipy soundfile
python -m examples.asr1.build_sample outputs/asr1-sample
python -m unittest discover -s tests -v
```

打开 `outputs/asr1-sample/match.json` 与同目录的 `utterances.jsonl`，用目录作为音频相对路径的根。每次运行都用新输出目录，防止覆盖已有记录。

- 这是测试音和预设字幕，不能用于评估 ASR 准确率。p01 和 p02 的测试音分别在回放第 1520 和 1720 ms 开始，两人有重叠。
- 音频相对于整轨的偏移 +120 ms 已经计入时间戳。播放短片段从 `start_ms` 开始，定位报点用 `onset_ms`。播放保留静音的长轨使用 `run.json` 中该轨的 `start_ms`。不要再次叠加偏移。
- 第三段有音频、文本为空，应能播放。p03 是静音轨，p04 无文件，p05 属于对方，不应出现在结果中。

## 运行真实比赛

### 1. 准备依赖与私有输入

1. 在独立虚拟环境安装适合本机的 PyTorch 2.6.0，再运行 `python -m pip install -r requirements-asr.txt`。预实验使用 Python 3.12、PyTorch 2.6.0+cu124 和 openai-whisper 20250625。
2. 准备来自可信来源的 [Whisper 多语言 small](https://github.com/openai/whisper) 本地权重 `small.pt`。程序只读取本地文件。默认自动选择 CUDA 或 CPU，可用 `--device cpu` 强制 CPU。
3. 处理 DEMO 时，下载 [csgo-voice-extractor v3.1.7](https://github.com/akiver/csgo-voice-extractor/releases/tag/v3.1.7) 对应平台的压缩包，保留可执行文件旁的编解码库。预留足够的系统临时空间给全场音轨。直接读整轨 WAV 时可跳过这一步。
4. 示例命令假设文件位于本机 `EchoStrike` 私有目录。将获准使用的录像、匿名比赛信息、模型、工具和身份对照表按实际路径准备好。仓库里没有真实比赛数据或模型。

| 输入 | 约定 |
|---|---|
| `match.json` | 包含比赛 ID、地图、固定成员名单、回合和校时信息。只含匿名数据。按 `teams.alpha` 选队，别名在整场内不变 |
| `roster.json` | 本机 JSON 对象，键为匿名玩家 ID，值为 17 位 SteamID64 字符串。与复盘侧共用映射，例如 `{"p01":"10000000000000001","p02":"10000000000000002"}` 为虚构格式示意。应覆盖所选队伍，禁止提交 |
| `match.zip` 或 `match.dem` | ZIP 中只能有一份 DEMO。抽取时按名单过滤，保留原始静音间隔，不将玩家名写入导出的文件名 |

### 2. 从录像生成单队回放目录

```powershell
$env:PYTHONUTF8 = '1'
$private = Join-Path $env:LOCALAPPDATA 'EchoStrike'
python -m src.asr --match "$private/match.json" --team alpha --round 1 `
  --demo "$private/match.zip" --roster "$private/roster.json" `
  --extractor "$private/tools/csgove.exe" --model "$private/models/small.pt" `
  --output "$private/alpha-r01"
```

也可以保留 `--match`、`--team`、`--round`、`--model` 和 `--output`，将上述 DEMO、名单和提取器三个参数替换为以下一种输入。

- `--tracks <目录>` 读取已导出的整场分轨。文件按匿名 ID 命名，例如 `p01.wav`，各自从同一整轨起点开始，不接受去掉静音后拼接的音轨。
- `--external <文件.wav>` 导入单队外部混音。用独立的输入清单设置这条录音的 `sync.offset_ms`，等于回放时间减去录音时间。输出 `speaker: null`、`source: external`，不推断个人身份。

### 3. 检查输出

| 文件 | 说明 |
|---|---|
| `match.json` | 输入比赛清单副本。若 `verified` 为假，只能预览，不得认定画面已对齐 |
| `tracks/` | 各选中成员与目标回合相交的原采样率单声道 WAV，包含停顿。外部混音为 `team.wav` |
| `audio/` | 独立切片，16 kHz、单声道、PCM16。Whisper 读取同一文件 |
| `utterances.jsonl` | 每段一行，按开口时间排序。同一回合、同一人和同一整轨起声时间生成稳定 ID。保留空文本，基线 `text == raw_text`，默认 `calls` 为空。沙二可加 [`--calls`](07-call-parser.md) 解析报点 |
| `run.json` | 模型、设备、校时状态、音轨状态、切片数和空输出数。成功运行后最后写入 |
| `corrections.jsonl` | 仅开启 `--correct` 时写出。按 `(match, id)` 关联字幕，记录候选及是否替换 |
| `merge_windows.jsonl` | 仅开启 [`--merge-short`](../08-short-merge.md) 时写出。每个实际合并的窗口一行，记录原 ID 列表、停顿、联合转写和对齐状态 |

`missing` 表示未得到对应文件，`no_coverage` 表示没有与该回合相交的采样，`no_activity` 表示本回合未检出满足阈值的片段。三者都不能证明玩家没有交流。提取器报错时检查编解码库、录像和临时目录权限。失败留下的目录不作结果使用。

**基线规则**　按 20 ms 帧估计 RMS，阈值 0.003，相邻活跃帧相隔超过 500 ms 时分组，至少 7 个活跃帧。前后分别留 200 和 220 ms，裁在回合范围内。各片独立做中文转写，温度 0，无提示或历史文本。根据[首回合验证记录](02-feasibility.md)，这套规则用于后续对照，不能保证捕获所有极短或微弱的声音。

**校时与片段 ID**　20 ms 帧从原始整轨的 0 ms 起算。片段 ID 使用首个活跃帧在整轨上的起点。对于完整落在回合内的片段，调整校时只平移回放时间戳，例如整轨 2000 ms 开口，偏移 +7 ms 后，ID 仍以 `000002000` 结尾，`onset_ms` 为 2007。回合首尾的残帧只统计回合内的采样，导出的音频和时间戳也限制在回合内。若校时改变了回合内可用的语音内容，边界片段可能变化。

## ASR-3 可选处理

在同一条导出命令上选择下表中的参数。各开关默认关闭，可独立使用。可在任一组追加 `--merge-short`，从同一玩家的回合分轨恢复短句之间的停顿并联合转写。解析器读取最后的 `text`，保留模型输出 `raw_text`、时间和片段 ID。已有 A/B 缓存可直接运行[纠错对照实验](../../experiments/README.md)，短句合并实验则需重新识别音频。

| 配置 | 导出含报点的字幕所需参数 |
|---|---|
| A | `--calls` |
| B | `--map-prompt --calls` |
| C | `--correct --calls` |
| D | `--map-prompt --correct --calls` |

纠错仅对沙二短句中具有敌情表达的候选词生效。已有地名、单独地名、问句和常见己方指令保留原文。候选来自点位标准名、别名和词典读音，不使用坐标、标注、人数真值或通用武器词。比如“诶大两名”可得到“A大两名”，“我去诶大”保留原文。

`pinyin-v2` 沿用 v1 的 pypinyin 0.55.0 和距离参数，增加了人数前置、狙击手提醒和带人数的移动短句。音节插入或删除代价为 1，普通声母和韵母差异分别为 0.42 和 0.50，近音对降到 0.14 和 0.16。双方声调已知且不同时加 0.08。字母 A 的 ai、yi 混读代价为 0.24。按较长序列长度归一化，对同地点的多种读音取最小值。开发集采用距离上限 0.18、与第二个不同点位的距离差下限 0.10。并列最佳时拒绝替换。

可选的 `--map-prompt --guard-prompt` 在原始转写的字母及数字字符数（含汉字，NFKC）超过 `max(24, 12 × 音频秒数)` 时关闭地图提示，重新识别该片段一次。整段采用重试结果，包括对应的字时间戳。运行记录包含重试次数。这个规则用于单独的 E 组，A～D 沿用原始解码。

`run.json` 的 `initial_prompt` 记录实际提示，启用纠错时 `correction` 记录阈值、规则、词典版本与校验值。日志中 `start`、`end` 是原文字符的左闭右开区间。每个候选记录原词、替换词、前两名点位和距离、差值及原因。距离过高记为 `too_far`，差值不足记为 `ambiguous`，通过记为 `report_match`。没有需比较的词时 `decisions` 为空。

真实输入、输出和含原声的页面仅保存在私有目录。报告和 GitHub 只分享汇总数字与合成样例。
