# ASR-4 · 沙二语音盲标

本机文件集中在项目的 `outputs/ASR4-Dust2/` 下。已有数据时直接打开对应 HTML，无需再次生成。该目录已被 Git 忽略，云盘仍可能同步原声、身份对照表及人工答案，请勿公开分享整个目录。

| 相对目录 | 内容 |
|---|---|
| `solo/LZK-OMA/` | 单人版 01～05 试听页面，可将导出的 JSONL 和草稿放在对应页面旁 |
| `quality/` | 首次独立标注后的复核页和另存的复核结果，保留原始导出 |
| `collected-solo/` | 按批次或开发集范围回收的单人参考答案 |
| `pages/` | 双人版页面和分人压缩包 |
| `dataset/` | 开发集、测试集、统计清单和 `audio/` 切片 |
| `replay/` | 比赛信息、状态和私有阵容 |

浏览器可能按文件路径保存进度。移动后如页面显示未开始，可在同一批次用“导入进度”打开已导出的 JSONL 或草稿。删除或重新生成前请先备份人工标注。

## 选择地点

[词典 v1.3](03-interfaces.md#3-点位词典--双方维护) 共 29 个点位。新增 A平台、大坑、蓝箱和大箱。按本队约定，单说「平台」选 A平台，「匪口」选中路，「A包」选 A包点。旧版草稿和导出仍可导入原批次。两个点位选择区都会在标准名旁显示别名。

- 听写保留原话，选择位置时按同一选项归类。本队的「B洞」选 B通，「小道」选 A小。「狗洞」和「暗道」各有自己的选项。「A斜」选 A斜坡，「后花」选后花园，「B包」选 B包点。
- 「Xbox 一个，X箱一个」连续重复同一报点，听写两遍，明确敌情只记 X箱 1 人一次。听不清是小道还是暗道时标待复核，不用中路代替。

- 只喊「沙地」或说「我给 B 门封烟」时，选择「提到点位，无敌情」。可以点选多个地名，选中的 ID 写入可选字段 `mentioned_locations`，`calls` 保持为空。即便提到了地点，也不用为了记录地点而选择敌情。
- 说「B通有人」时选「明确敌情报点」，选择 B通，人数留空，表示至少 1 人。「A小狙」「沙地一把狙」同样处理。若明确是在捡枪、买枪或问队友，则不记敌情。说「油桶两个」时填 2。没有说出具体区域就保留原叫法。
- 本队说「B进了」「小道上了」「小道来了」且没有己方行动的提示时，默认在提醒敌人到达。前者选 B包点，后两者选 A小，人数留空。「B通，B1 来了」只记 B1 一条敌情。只说 B 时不推断为 B1、B2 或 B通。己方行动、问句、否定和单独地名仍不报敌情。
- 旧导出不会自动改变。若旧标注曾借用相近地点，请在对应批次重听并重新选取后另存。双人标注的可选地名不一致时按标注人保存，不改变敌情评分资格。

## 单人完成全部新增语音

单人包保留双人版的第 01 批和本人任务编号。已经开始时可以在旧页面继续完成 01，导出的 JSONL 可直接回收。切换页面或设备前先备份草稿，再导入新版 01。其余批次请用单人版，避免漏掉另一人的任务。

按 **01（20 段）→ 02（93 段）→ 04（322 段）** 完成开发集，固定识别方案后再标 **03（54 段）→ 05（167 段）**。每批只需一份 JSONL。全程共 656 段，不含已曝光的首回合。结果记录实际标注人和 `annotation_mode=solo`，不能据此报告双人一致性。

复核页中橙框表示尚需确认，蓝线表示可选复听。待复核状态可以保留，填好原因再确认。全部确认后导出完整 JSONL，复核进度与盲标分开保存。接下来按[实验步骤](10-asr4-experiments.md)打包同一版本的参考答案。

在项目根目录执行以下命令。已有单人包时跳过生成步骤。单人复核页导出的 JSONL 放在 `quality/` 下。示例按文件名依次选取 `-checked`、`-reviewed`、单人原版，01 还可回退到双人版中的本人导出。若浏览器给文件名加了序号，请直接指定实际路径。再次回收同一批时，输出目录换成未使用过的名称。

~~~powershell
$root = Join-Path (Get-Location) 'outputs\ASR4-Dust2'
if (-not (Test-Path -LiteralPath "$root\solo")) {
    python -m experiments.blind_pages --dataset "$root\dataset" --output "$root\solo" --solo LZK-OMA
}
$b = '01'
$base = "dust2-solo-$b-LZK-OMA"
$inputs = @(
    "$root\quality\$base-checked.jsonl"
    "$root\quality\$base-reviewed.jsonl"
    "$root\solo\LZK-OMA\$base.jsonl"
    if ($b -eq '01') { "$root\solo\LZK-OMA\dust2-01-LZK-OMA.jsonl" }
)
$labels = $inputs | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $labels) { throw "找不到第 $b 批的导出文件" }
Write-Host "本次回收 $labels"
python -m experiments.collect_blind --pages "$root\solo" --batch $b --inputs $labels --output "$root\collected-solo\$b"
~~~

## 双人版从第 01 批开始

两人各自打开自己目录里的 `01-标注人.html`，也可以先解压对应的 ZIP。浏览器直接打开即可，原声已内嵌，无需服务器或模型。页面只显示批次、标注人和片段序号。请只在获准的组员间传递各自的页面，不要公开原声、结果或身份映射。

1. 第 01 批的 20 段完全相同，顺序一致。先各自独立听写、标注并导出 JSONL，再对照分歧。不要参考另一人的答案、模型输出或比赛画面。
2. 依照[标注方案](04-evaluation.md)保留原话和重复词。分清无点位词、提及点位但无敌情、明确敌情。多人多点可逐条添加，人数未知留空。地点超出词典时在备注记下原话并标待复核。待复核和排除都要写明原因。
3. 点击波形定位，使用循环、调速或 `Alt + R` 重听。`Ctrl + Enter` 确认并播放下一个未完成片段。已确认的片段改动后须再次确认。
4. 本机进度按任务隔离。浏览器可能限制本地文件存储，关页、换设备或移动文件前请点“备份草稿”。“导入进度”接受同一任务的草稿 JSON 或完整 JSONL。全部确认后点“导出标注”，保留双方原文件。
5. 先统一规则，再标第 02 批。若扩展，先完成第 04 批。确定评测范围、词表、阈值和模型后再打开测试批次。测试集不参与调参，不能看过测试结果再决定使用哪些回合。

| 批次 | 用途 | LZK-OMA | 0Oqg | 不重复片段 |
|---|---|---:|---:|---:|
| 01 | 首批开发集，双方独立盲标 | 20 | 20 | 20 |
| 02 | 首批开发集，分工 | 47 | 46 | 93 |
| 03 | 首批测试集，分工 | 27 | 27 | 54 |
| 04 | 扩展开发集，分工 | 161 | 161 | 322 |
| 05 | 扩展测试集，分工 | 83 | 84 | 167 |
| 合计 | 新增语音 | 338 | 338 | 656 |

## 划分与局限

本次只有一场沙二比赛，按完整正式回合划分。第 3、6、9、12、15、18、21、24 回合为测试集，其余 16 回合为开发集。全场两队 10 名玩家的音轨均已取得，开发和测试均覆盖这 10 名匿名玩家。说话人和录音环境重复，结果只能解释为同场留出回合的表现。未做画面校时，不据此评价报点和实际局势是否一致。

首回合 17 段、16.88 秒已用于预实验，只归开发集，不进入新盲标。新清单采用 REP-1 的固定队伍编号。已核对首回合全部切片的时间边界和阵营，旧预实验按全场身份排序，不能按旧说话人号或旧的 u 序号直接拼表。

| 范围 | 开发段数 | 开发秒数 | 测试段数 | 测试秒数 |
|---|---:|---:|---:|---:|
| 第 2～7 回合，首批 | 113 | 136.590 | 54 | 63.500 |
| 第 8～24 回合，扩展 | 322 | 420.408 | 167 | 230.942 |
| 全场，含预实验 | 452 | 573.878 | 221 | 294.442 |

按原计划的 120～200 段规模，首批连续取第 2～7 回合的 167 段。各组按匿名片段键排序，从首批开发集取前 20 段共同标注，其余交替分配，分配不读取转写和玩家状态。每段只出现一次，共同标注的两份答案只对应一个评测样本。

沿用 [ASR-1](archive/05-asr-baseline.md) 的整轨帧网格、能量阈值、留白和稳定 ID。时长为各切片之和。673 段中 247 段短于 1 秒，19 段接触回合边界。179 段有估计的同队重叠，按开口至末尾扣除 220 ms 留白的区间与队友求交，裁边时可能低估。静音、极弱或极短发声可能漏检。聊天、敌情、确切人数及排除项要等人工标注后统计。

## 本机复现

在仓库根目录使用 Python 3.12，安装 `requirements-replay.txt`、NumPy、SciPy 和 soundfile，并按 [ASR-1](archive/05-asr-baseline.md) 准备带编解码库的 csgo-voice-extractor v3.1.7。不需要 Whisper 权重。输入使用同一份获准的 DEMO 或单录像 ZIP。每次写到新目录，示例中的输入和工具路径按本机位置替换。

~~~powershell
$env:PYTHONUTF8 = '1'
$demo = 'D:\private\match.dem'
$exe = 'D:\private\tools\csgove.exe'
$root = Join-Path (Get-Location) 'outputs\ASR4-Dust2'
python -m src.demo_parser $demo --match-id m01 --output "$root\replay"
python -m experiments.prepare_asr4 --demo $demo --extractor $exe --replay "$root\replay" --output "$root\dataset"
python -m experiments.blind_pages --dataset "$root\dataset" --output "$root\pages"
python -m unittest -v experiments.test_blind
~~~

- `replay/` 含私人阵容和比赛状态，仅本机保管。提取阶段读取比赛清单和阵容。临时整轨需要约 2 GB 空间，完成后释放。若需合并短句，可从同一录像按原名单恢复带静音的分轨。
- `dataset/dev.jsonl`、`dataset/test.jsonl` 记录匿名 ID、相对音频路径、时间、SHA-256 及分组。音频为 16 kHz 单声道 PCM16。每条都保留 `pilot` 标记。`summary.json` 包含来源校验、清单散列、逐回合音轨覆盖和汇总。制作页面会校验两份清单和新增音频。
- `pages/` 下每人的 ZIP 仅包含该人的 5 个 HTML。另存的 `key.jsonl`、`tasks.jsonl` 和 `locations.json` 用于本地回收，不随页面发送。浏览器导出只包含任务与盲标键及人工标注，不会上传文件。

## 回收和裁决

将两份完整 JSONL 放到 `outputs/ASR4-Dust2/returns/` 目录。下面命令只核验一个批次，两人文件顺序不限。其他批次一起替换批号及文件名即可。

~~~powershell
$root = Join-Path (Get-Location) 'outputs\ASR4-Dust2'
$b = '01'
python -m experiments.collect_blind --pages "$root\pages" --batch $b --inputs "$root\returns\dust2-$b-LZK-OMA.jsonl" "$root\returns\dust2-$b-0Oqg.jsonl" --output "$root\collected\$b"
~~~

程序核验任务、片段顺序、完整性、点位 ID、人数和复核原因。按盲标键还原 `(match, id)`。同一段在状态、原话、是否含点位词或报点上不一致时，两份原始答案和页内序号都写入 `disagreements.jsonl`，对应的 `references.jsonl` 行暂记 `review`。双方重新听原声，在副本记录最终判断及修改理由。没有把握的继续保留待复核。只有冻结后的 `ok` 项进入评分，待复核和排除项仍须计数。
