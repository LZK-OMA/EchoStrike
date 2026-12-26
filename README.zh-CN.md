# EchoStrike

[English](README.md) · **简体中文**

EchoStrike 将 CS2 沙二比赛回放与中文队内语音放在同一条时间轴上。点击一句字幕，可以回看开口前两秒的局势，对照原始转写和纠错文本，核对报点区域内的存活敌人数。

播放器在本机运行，界面与字幕为中文。顶部链接可切换本指南的语言。

## 两条命令体验回放

使用 Python 3.12，在仓库根目录打开 PowerShell。合成样例只需 Python 标准库，包含一个 16 秒回合、预设字幕和两段测试音。无需安装 CS2、模型或显卡驱动。

~~~powershell
python -m examples.replay.build_sample outputs/replay-sample --with-audio
python -m src.replay outputs/replay-sample
~~~

用 Chrome 打开 [127.0.0.1:8765](http://127.0.0.1:8765/)，点击第一条字幕 **A大两名**。地图从第 4.2 秒开始播放，第 6.0 秒进入片段，第 6.2 秒听到测试音。该样例刻意保留了**未校时**状态，因此不判定报点是否正确。

在终端按 Ctrl+C 停止。下次打开同一回放只需第二条命令。为防止覆盖旧数据，生成样例或导出结果时需使用新目录。

**验证已知结果时**，停止上一个服务后运行 `python -m src.replay examples/replay`。第一条字幕应显示 A 大当前 2 人、人数一致。这个样例只有一帧且没有音频，因此无法计算前两秒的范围，也无法试听。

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
& $py -m src.replay $replay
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
& $py -m src.replay $voice
~~~

语音导出目录包含比赛清单、字幕和音频。复制**同一场比赛**的状态文件后即可回放。只有所选队伍和回合包含语音。已有按匿名编号命名的整场 WAV 分轨时，用 `--tracks "$private\tracks"` 替换 `--demo`、`--roster` 和 `--extractor` 三个输入参数及对应的路径。务必保留静音区间。可加 `--device cpu` 强制使用 CPU。

## 理解核对结果

播放器选取不晚于开口时间的最近有效帧，统计目标区域内的存活敌人数，另行计算此前两秒的最少和最多人数。历史窗口不完整时仍可显示可靠的当前人数。开口时间未知、边界歧义、玩家缺失或未校时都可能导致无法判断。

[沙二共享词典](data/dictionaries/de_dust2/locations.json) v1.3 共有 29 个点位，其中 9 个已完成区域标定。玩家处于所有已命名区域之外时，仍可根据 XYZ 判断其是否明确位于目标区外。报点目标本身未标定时保留未知。

明确有敌人、确切人数未知时按**至少 1 人**核对下限。详见 [ASR-4 实验步骤](docs/10-asr4-experiments.md)和[开发集结果](report/asr4-development.md)。

[英文报告](report/EchoStrike.md)包含系统流程、开发集评估和局限。另见[报告生成与正式测试说明](report/README.md)。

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
~~~

[数据接口](docs/03-interfaces.md) · [录像解析](docs/06-demo-parser.md) · [语音识别](docs/05-asr-baseline.md) · [地图操作](docs/07-replay.md) · [报点核对](docs/09-replay-verification.md)
