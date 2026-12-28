# EchoStrike

[English](README.md) · **简体中文**

EchoStrike 将 CS2 沙二比赛回放与中文队内语音放在同一条时间轴上。点击一句字幕，可以回看开口前两秒的局势，对照原始转写和纠错文本，核对报点区域内的存活敌人数。

播放器在本机运行，界面与字幕为中文。顶部链接可切换本指南的语言。

[中文总结报告](report/EchoStrike.zh-CN.md) · [生成离线报告](report/README.zh-CN.md) · [验收状态](docs/01-requirements.md#12-月-29-日开发状态)

**当前进度**　已能离线演示。第一场开发方案命中 110/152 个点位，第二场全场回查命中 48/63 个。第三场已调六回合命中 48/49 个，独立抽查第 7、8、10 回合仅命中 2/10 个。不同版本和标注口径分开报告，正式留出集尚未评测。

## 两条命令体验回放

使用 Python 3.12，在仓库根目录打开 PowerShell。合成样例只需 Python 标准库，包含一个 16 秒回合、预设字幕和两段测试音。无需安装 CS2、模型或显卡驱动。

~~~powershell
python -m examples.replay.build_sample outputs/replay-sample --with-audio
python -m src.multiasr.review outputs/replay-sample
~~~

用 Chrome 打开 [127.0.0.1:8765](http://127.0.0.1:8765/)，点击第一条字幕 **A大两名**。地图从第 4.2 秒开始播放，第 6.0 秒进入片段，第 6.2 秒听到测试音。该样例刻意保留了**未校时**状态，因此不判定报点是否正确。

要收藏某段语音，可在同一份回放的网址末尾加上 `#round=1&clip=1`。前一个数字是实际回合号，后一个是本回合内从 1 开始的字幕序号。打开[样例第一段](http://127.0.0.1:8765/#round=1&clip=1)时，播放器会暂停在开口前最多两秒处，点击播放即可复听。

在终端按 Ctrl+C 停止。下次打开同一回放只需第二条命令。为防止覆盖旧数据，生成样例或导出结果时需使用新目录。

仓库不附带再分发许可尚未核实的雷达图。缺少底图时，扩展播放器会标明“区域示意”，直接显示标定区域和玩家位置。若本地已有相同投影的获准底图 `frontend/dust2-overview.png`，播放器会自动加载。两种显示方式使用同一套世界坐标核对人数。

**验证已知结果时**，停止上一个服务后运行 `python -m src.multiasr.review examples/replay`。第一条字幕应显示 A 大当前 2 人、人数一致。这个样例只有一帧且没有音频，因此无法计算前两秒的范围，也无法试听。

| 操作 | 控件 |
|---|---|
| 播放或暂停 | 空格或中间的播放按钮 |
| 前后跳转 5 秒或逐帧移动 | 左右方向键或逗号、句号 |
| 跳到开局或结尾 | Home / End |
| 调整速度或关闭所有语音 | 播放速度 / 静音 |
| 查看玩家、移动轨迹或标定区域 | 玩家编号 / 轨迹 / 区域 |

## 回放自己的比赛

准备一份获准处理的沙二 `.dem` 文件或仅含一份录像的 ZIP。录音、原始转写、坐标和身份对照表请留在本地私有目录。以下示例使用仓库外的本机目录，请根据实际情况调整输入路径。

~~~powershell
$env:PYTHONUTF8 = '1'
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-replay.txt
$private = Join-Path $env:LOCALAPPDATA 'EchoStrike'
$demo = Join-Path $private 'match.dem'
$replay = Join-Path $private 'm01'
& $py -m src.demo_parser $demo --match-id m01 --output $replay
& $py -m src.multiasr.review $replay
~~~

解析后会生成 `match.json`、`states.jsonl`、`checks.json` 和私有身份对照表。没有语音也能查看地图。先停止播放器，再在同一 PowerShell 窗口继续。

## 加入中文语音识别

先安装适合本机 CPU 或 GPU 的 PyTorch 2.6.0，再安装语音依赖。将来源可信的多语言 Whisper 权重放在 `$private\models\small.pt`。若使用 DEMO 内嵌语音，将 [csgo-voice-extractor v3.1.7](https://github.com/akiver/csgo-voice-extractor/releases/tag/v3.1.7) 解压至 `$private\tools`，保留配套编解码库。

**校时顺序很重要。** DEMO 导出默认未校时。如需核对人数，请在录音和回放时间轴上测量四组对应事件，按照[校时说明](docs/09-replay-verification.md#校时)将 `calibrate_sync` 的结果写入 `match.json` 的 `sync` 字段，**再执行语音导出**。如按校时说明生成了新清单，请将下面的输入改为 `--match "$replay\match-synced.json"`。没有锚点时仍可查看字幕，请勿手动将真实比赛标为已校时。

~~~powershell
& $py -m pip install -r requirements-asr.txt
$voice = Join-Path $private 'm01-alpha-r01'
& $py -m src.asr --match "$replay\match.json" --team alpha --round 1 `
  --demo $demo --roster "$replay\private\roster.json" `
  --extractor "$private\tools\csgove.exe" --model "$private\models\small.pt" `
  --map-prompt --correct --calls --output $voice
if ($LASTEXITCODE -ne 0) { throw 'ASR export failed' }
Copy-Item -LiteralPath "$replay\states.jsonl" -Destination $voice
& $py -m src.multiasr.review $voice
~~~

语音导出目录包含比赛清单、字幕和音频。复制**同一场比赛**的状态文件后即可回放。只有所选队伍和回合包含语音。已有按匿名编号命名的整场 WAV 分轨时，用 `--tracks "$private\tracks"` 替换 `--demo`、`--roster` 和 `--extractor` 三个输入参数及对应的路径。务必保留静音区间。可加 `--device cpu` 强制使用 CPU。

## 理解核对结果

播放器选取不晚于开口时间的最近有效帧，统计目标区域内的存活敌人数，另行计算此前两秒的最少和最多人数。历史窗口不完整时仍可显示可靠的当前人数。开口时间未知、边界歧义、玩家缺失或未校时都可能导致无法判断。

[沙二共享词典](data/dictionaries/de_dust2/locations.json) v1.3 共有 29 个点位。新版复盘使用 1024 × 1024 透明雷达图，直接标定 26 个词典点位，另加复盘专用的中远区域。按队内约定，T 报中路核对中门，CT 报中路核对暗道、中路和中远。单说 L 位默认中远左侧，明确说 A 小时用 A 小。油桶区分中路和 B 包点，队内不用 B 小。语音没说明是哪处油桶时，播放器可以根据开口前 750 毫秒的说话人位置提示候选，不据此核对敌人数。

明确有敌人、确切人数未知时按**至少 1 人**核对下限。详见 [ASR-4 实验步骤](docs/10-asr4-experiments.md)和[开发集结果](report/asr4-development.md)。

当前以[中文审阅稿](report/EchoStrike.zh-CN.md)为准。仓库中的[历史英文稿](report/EchoStrike.md)记录早期实验，后续待中文稿确认后翻译更新。

## 从新录像运行多模型识别

适用于获准使用、含队内语音的沙二 DEMO 或仅含一份 DEMO 的 ZIP。使用本机现有模型环境时，在仓库根目录执行下面的命令，把示例路径换成实际文件。选择 `alpha`、`bravo` 或 `both`，队伍按固定阵容划分，换边后不变。

~~~powershell
python -B run_multiasr.py "$env:LOCALAPPDATA\EchoStrike\match.dem" --team alpha --round 7 --output outputs/match-alpha-r07 --serve
~~~

脚本从录像重新解析阵容和地图，分轨后只识别所选回合，最后启动[本地播放器](http://127.0.0.1:8765/)。控制台会打印实际地址。按 Ctrl+C 停止服务。再次查看无需加载模型，运行 `python -B -m src.multiasr.review outputs/match-alpha-r07` 即可。每次重新识别要指定新目录。输出包含原声，须留在本机。

多模型播放器使用[扩展点位](docs/07-replay.md#扩展复盘地图)。打开“区域”可见轮廓，点击字幕会突出相应位置。旧的 `src.replay` 入口继续使用原有 9 个区域。

新导出的短语音会按完整短句复核，两路 Qwen 的候选用于检查同音点名和连续报点。“剩个 A 的狙”一类短句还需 SenseVoice 复核，只提示区域。“下坑了”只标记动向。“第一”“第一个”等容易与 B 层混淆的短句标为“待听辨”，不补楼层或人数。点击字幕可从开口前两秒复听，悬停纠错标签可查看修正前的字幕。`run.json` 的 `refined` 包括纠错和提示，不能当作新增报点数。

开发播放器对有分歧的极短语音增加[声学候选评分](docs/08-short-merge.md#声学候选评分)。悬停标签可查看同类首选、分差及复听依据。点位间分差大时，普通对话仍有可能得分更高。带“同人连报复听”的片段可以点“连听两句”查看前后文，人数只取自本句。“脚步提醒”按人数未知处理。“门口”默认 A 门，只有说话人开口时可靠地位于 B 门附近才按 B 门解释。明确说出的门名优先。推测的门只提供实况参考。

“A 大有人，你直接退”可以保留指令前的独立报点。“小道小心”和“沙地左手刚才有”仅高亮点位，不核对当前敌人数。孤立的“比”只有在两路 Qwen 一致、Whisper small 和 medium 无提示转写都支持 B 时才改为区域提醒。额外复核会增加处理时间，`requests.short-check` 和 `requests.site-check` 分别记录送给 SenseVoice 和两套 Whisper 的片段数。新导出按回合显示缺轨和未覆盖提示，无字幕时也会显示未检测到语音的轨数。

选中带“关联待确认”或“连报”标记的字幕后，点击“连听两句”可从第一段开头播放到第二段末尾，保留原停顿和同时间的其他声音。普通点击仍从开口前两秒回放。只有同一人紧邻的单一点名和明确人数才可能自动关联。详见[人数关联和短句复核](docs/08-short-merge.md#多模型复盘中的人数关联)。

“下一条报点”在本回合内循环跳转到含有报点或“过 B”动向的语音。连续喊“CT”和“CT 杀的我”按警家核对。一般阵营讨论不触发警家报点。“过 B”指防守方从中门往 B 走，黄色虚线箭头表示报出的方向，沙地和 B 包点的虚线轮廓仅示意可能去向。系统不据此推断终点、人数或楼层。选中其他字幕或切换回合会清除方向提示。

- 入口使用两路 Qwen，按需调用 Whisper、SenseVoice 和楼层复核。它不会读取旧预测、人工标注或评分结果。新回合的批量大小不同，可能产生不同字幕。冷启动时间含模型加载和多次切换。
- 没有语音时仍导出地图。`run.json` 中 `missing` 表示缺轨，`no_coverage` 表示音轨未覆盖该回合，`no_activity` 表示没有达到切片阈值的片段。已提取整场分轨时可用 `--tracks` 指定保留静音的目录，文件名使用本场匿名编号，如 `p01.wav`。
- 新录像默认未校时，不能据此判断人数。连续语音达到 30 秒时分成较短片段，后续片段不推断新的开口时间。声学候选没有对应的自由转写时，播放器提示原文不可用。
- 从 DEMO 分轨时，首次导出会生成 `sync-template.json`。复制后按[校时说明](docs/09-replay-verification.md#校时)实测四处开口时间。保留比赛编号和摘要，再用同一录像、同一 `--match-id` 加 `--anchors 实测文件路径` 导出到新目录。校时仅在切片时应用一次。外部 `--tracks` 不能复用这份校时文件。
- 需要支持 BF16 的 CUDA GPU、本地模型及提取器。原来的 Whisper 单模型命令保持可用。

### 配置多模型推理环境

在 Python 3.12 独立环境安装适配显卡的 PyTorch 2.6.0，并设置下列路径。只看模拟回放不需要这一节。完整的异机复验仍待完成。

~~~powershell
python -m pip install -r requirements-replay.txt -r experiments/requirements-chinese.txt onnxruntime==1.25.0
$private = Join-Path $env:LOCALAPPDATA 'EchoStrike'
python -B -m src.multiasr "$private\match.dem" --team alpha --round 7 `
  --extractor "$private\tools\csgove.exe" --whisper-dir "$private\models" `
  --output outputs/match-alpha-r07 --serve
~~~

在 `$private\models` 准备官方多语言 Whisper 权重 `tiny.pt`、`base.pt`、`small.pt`、`medium.pt` 和 `large-v3-turbo.pt`。在 `outputs/ASR4-Dust2/models` 下准备 `Qwen3-ASR-0.6B`、`Qwen3-ASR-1.7B` 和 `sensevoice-2024` 三个独立目录。前两者保留原始权重和分词配置，后者包含 `model.int8.onnx` 和 `tokens.txt`。详见[模型文件与版本](report/chinese-asr-methods.md#local-requirements)。不要将权重、语音或身份文件提交到仓库。

## 常见问题

| 现象 | 处理方法 |
|---|---|
| 端口占用 | 在播放器命令末尾加 `--port 8766`，打开 [8766 端口](http://127.0.0.1:8766/)。 |
| 缺少音频或无法试听 | 检查片段相对于回放目录的路径、静音按钮和浏览器声音权限。 |
| 没有字幕 | 切到导出的回合，确认 `utterances.jsonl`、`match.json` 和 `states.jsonl` 在同一目录。 |
| 模型加载失败 | 使用 `Get-FileHash "$private\models\small.pt" -Algorithm SHA256` 与可信发布方的校验值比较。替换不完整的权重后使用新输出目录重试。 |
| 输出目录已存在 | 直接用播放器打开旧目录，或使用新名称再次导出。 |

## 运行测试

第一条命令只测试回放与报点核对，无需外部依赖。完整 Python 测试还包含 DEMO 解析、语音处理和实验模块。

~~~powershell
python -m unittest tests.test_replay tests.test_verification
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-replay.txt -r experiments/requirements.txt pytest
& $py -m pytest -q
~~~

可选的浏览器回归测试需要安装 Node.js 22 和 Chrome，且能在终端运行 `python`。

~~~powershell
npm install --prefix outputs/browser-tests playwright-core
$env:NODE_PATH = (Resolve-Path outputs/browser-tests/node_modules).Path
node tests/browser_replay.cjs
$env:REVIEW_MAP = '1'
node tests/browser_replay.cjs
~~~

[数据接口](docs/03-interfaces.md) · [录像解析](docs/06-demo-parser.md) · [语音识别](docs/05-asr-baseline.md) · [地图操作](docs/07-replay.md) · [报点核对](docs/09-replay-verification.md)
