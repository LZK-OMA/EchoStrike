# ASR-4 开发集实验

从[单人盲标导出](09-asr4-blind.md)继续。结果与局限见[英文开发记录](../report/asr4-development.md)。以下命令在项目根目录执行，使用 Python 3.12、可用 CUDA 的 PyTorch 和 `experiments/requirements.txt`。使用同一台设备、同一份词典和已下载的 Whisper 官方多语言权重。所有语音、逐句文本、标注、回放、权重和缓存仅在本机使用。

## 1. 确认开发集版本

`$root` 下单人版 01、02、04 共 435 段。第 1 回合的 17 段预实验已曝光，程序按清单排除。保留原始导出与修改记录。dev-v3 包含复核后的原始 04，dev-v4 在副本中应用最新队内口径。下方用 dev-v4 的输入复算。每次换用新的输出目录。

~~~powershell
$root = Join-Path (Get-Location) 'outputs\ASR4-Dust2'
$data = "$root\dataset"
$run = "$root\runs\dev-next"
$files = foreach ($b in '01','02','04') {
    "$root\runs\dev-v4\inputs\dust2-solo-$b-LZK-OMA-rules.jsonl"
}
python -m experiments.asr4_data --dataset $data --pages "$root\solo" --split dev --inputs $files --output "$run\labels"
~~~

`snapshot.json` 记录原始输入摘要、参考版本、词典、回合、人数和排除数量。每条参考按 `(match, id)` 对齐。明确敌情有地点但人数留空表示至少 1 人，只有明确报出人数的条目才参与人数联合评分。`review` 和 `exclude` 保留 ID 但不计分。优先复听标记与标注状态相互独立。

## 2. 缓存并评分

以下示例把三个已校验的检查点放在同一个目录。模型位置可分别指定。运行 A 组和 B 组时不读取听写、敌人坐标或生存状态。每段独立解码，固定中文、温度 0、FP16、批量 1，预热后计时。默认跑一遍，可用 `--repeats 3` 检查输出一致性并取得耗时中位数。若已有完全相同的缓存，可直接使用原路径，无需重跑。

~~~powershell
$models = 'D:\private\models'
$paths = foreach ($m in 'small','medium','large-v3-turbo') {
    "$run\A\$m.json"
}
foreach ($m in 'small','medium','large-v3-turbo') {
    python -m experiments.asr4_decode --dataset $data --split dev --model "$models\$m.pt" --output "$run\A\$m.json"
    if ($LASTEXITCODE) { throw "A $m" }
}
foreach ($m in 'small','large-v3-turbo') {
    python -m experiments.asr4_decode --dataset $data --split dev --model "$models\$m.pt" --prompt --output "$run\B\$m.json"
    if ($LASTEXITCODE) { throw "B $m" }
    $paths += "$run\B\$m.json"
}
python -m experiments.asr4_score --dataset $data --labels "$run\labels" --caches $paths --guard-prompt --output "$run\scores"
~~~

| 组 | 输入与处理 |
|---|---|
| A、C | 同一无提示缓存。A 直接解析，C 在解析前做拼音纠错 |
| B、D | 同一固定地图提示缓存。B 直接解析，D 在解析前做拼音纠错 |
| E | 可选探索组。若 B 的字母及数字字符数（含汉字）超过 `max(24, 12 × 秒数)`，改用同一 ID 的 A，再统一纠错解析。实际导出用 `--map-prompt --guard-prompt --correct --calls` |

评分脚本拒绝错序、缺行、不同权重或设备、不同提示及修改过的参考。每组保存原始文本、最终文本、纠错记录和报点。`summary.csv` 便于横向比较，`summary.json` 另含点位词、其他语音和不足 1 秒的子集数据。`parser_on_transcripts` 只用于开发集诊断，在所有预测完成后单独用人工原话测试解析器。E 从现有两份缓存选择结果，未实测按需重试时，RTF 和峰值显存留空。

可对候选配置进行一次真实重试计时。程序核对每一条原始预测、重试次数和运行环境，完全匹配时才补入 E 的计时结果。

~~~powershell
python -m experiments.asr4_decode --dataset $data --split dev --model "$models\small.pt" --prompt --guard-prompt --output "$run\E\small.json"
python -m experiments.asr4_score --dataset $data --labels "$run\labels" --caches $paths --guard-prompt --guard-caches "$run\E\small.json" --output "$run\verified"
~~~

## 3. 同人短句

复用[生成切片](09-asr4-blind.md)时的 `$demo` 和 `$exe`，保留原始停顿。每个片段短于 1.5 秒，间隔至多 1.5 秒，窗口至多 8 秒，禁止跨人、跨回合拼接。准备阶段核验同源的整轨和切片。独立识别组复用已有缓存，只对实际合并窗口新增推理。

~~~powershell
$demo = 'D:\private\match.dem'
$exe = 'D:\private\csgove.exe'
python -m experiments.asr4_windows prepare --dataset $data --split dev --demo $demo --extractor $exe --replay "$root\replay" --output "$run\windows"
foreach ($m in 'small','large-v3-turbo','medium') {
    python -m experiments.asr4_windows compare --dataset $data --windows "$run\windows" --cache "$run\A\$m.json" --references "$run\labels\references.jsonl" --model "$models\$m.pt" --output "$run\merge\$m.json"
    if ($LASTEXITCODE) { throw "merge $m" }
}
~~~

提示组比较需同时指定 `--prompt` 和 B 缓存并使用新输出文件。窗口 CER 只选成员都为 `ok` 的相同窗口，包括无法映射词时间的窗口。`playback` 按原始 ID 计分，时间无法可靠分配时回退到逐条解码。查看 `playback.raw.short` 或 `playback.corrected.short` 比较原始不足 1 秒的片段。窗口整体短于 1 秒是不同的口径。

## 4. 回放与测试限制

以下命令仅导出选定开发回合，使用模型预测与实际源时间。未通过校时时，允许听原声及查看字幕，禁止据此判断玩家报点是否属实。

~~~powershell
python -m experiments.asr4_replay --dataset $data --replay "$root\replay" --predictions "$run\scores\small-E.jsonl" --round 7 --output "$run\replay-r07"
python -m src.replay "$run\replay-r07"
~~~

原 Whisper 对照实验以 Small E 逐段识别为主。Small 和 large-v3-turbo 均测试 A～E，Medium 仅测试 A、C。同人合并对照使用三种模型的 A、C 和前两种模型的 B、D。合并与 E 不叠加。词典、模型、提示、回退、纠错、切分、解析规则和代码版本保存在本机 `runs/dev-v4/test-plan.json`。

## 5. 正式测试

根据 [01、02、04 的开发结果](../report/asr4-chinese-models.md)，正式测试的主方案固定为三路整句选择。默认使用带队内词表的 Qwen3-ASR 1.7B，再参考带标准点位词表的 Qwen3-ASR 0.6B 和 Whisper Small E。每段只保留一路完整字幕，不能从另一句借人数。三路方案与原 Small E 的差异还包含解析规则的改动，不能把全部提升归因于更换模型。

[补充方案](../experiments/asr4_trio_plan.json)与本机 `runs/dev-cn1/trio-plan.json` 必须逐字节相同。保留原开发记录、两份 Qwen 缓存和 `models` 下的两个 Qwen 模型目录。原有的 22 组 Whisper 对照不变。补充表按固定顺序列出原 Small E、单路 1.7B、双路 Qwen、三路组合，共计 25 个不同配置。六路探索方案不进入正式测试。

按顺序独立盲标 03、05，每批导出一份完整的 JSONL，放到 `outputs/ASR4-Dust2/quality`。请保留导出文件名。若同批存在多个版本，脚本优先选择文件名带 `-checked` 的版本，其次是 `-reviewed`，最后才是原名。也可用 `--inputs` 按 03、05 的顺序明确指定两份文件。

在已安装[中文模型依赖](../report/chinese-asr-methods.md)的环境中运行 `python -B -m experiments.asr4_test_run`。预检核对两份方案、代码、模型文件和依赖版本。对测试标注只检查文件是否存在且非空，不读取测试内容或启动推理。当前工作区可在项目根目录使用本机快捷入口。

~~~powershell
python -B outputs/ASR4-Dust2/run.py
~~~

所有 `checks` 都为真后，核对 `selected_exports` 的两条路径。确认均为最终版后，给预检命令加上 `--execute` 才会开始。脚本只封存一次标注，复用 Small E 的原始识别结果，分两次加载 Qwen。中断后按[运行说明](../report/README.md)恢复，已完成的阶段会核验后跳过。正式测试只运行一次，保留所有结果。

主结果见 `runs/test-v1/trio-report/results.md`，原 Whisper 汇总见 `runs/test-v1/report/results.md`。两处都有 CSV 和 JSON。点位 F1、字符错误率、误报、人数与地点同时正确的比例均按同一份有效标注计算。仅提示敌人出现但人数未知的样本参与点位评分，人数留空。真实语音和逐条结果仅留在本地。
