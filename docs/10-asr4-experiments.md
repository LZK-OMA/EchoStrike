# ASR-4 开发集实验

本页记录第一场比赛的开发复现与留出评测。先阅读[中文报告](../report/EchoStrike.zh-CN.md)了解分母与结果，再按需运行相应工具。安装环境参见[多模型推理配置](archive/command-line.md#配置多模型推理环境)。复算需本机相应的预测、标注和摘要。若没有私有缓存，可以用[虚构回合](archive/command-line.md#两条命令体验回放)核对播放器功能。

第三场比赛抽查的第 7、8、10 回合和第一场的正式测试批次 03、05 无关。冻结主方案始终为三路整句选择。首轮增强播放器在同一批留出语音上单独评估。复查首轮结果见第 6 节，05 转入开发前后的对照见第 7 节，避免重复运行第 5 节的推理流程。

## 提前结束提示复读与楼层复核（dev-fast-v1）

仅使用 01、02、04，435 段全部重新识别，396 段计分。保留上轮 1.7B 地点提示的 256 段安排。Qwen 每生成 12 个词元检查一次提示复读，触发后沿用无提示重试。1,879 次 GPU 请求的最终原始字幕均与上轮一致。热机分阶段累计 384.59 秒，RTF 为 0.690。

推荐开发结果为新目录 `outputs/ASR4-Dust2/runs/dev-fast-v1/comparison/private/both.jsonl`。增加重复动作、重复 B 和短量词复核后，热机累计 462.75 秒，RTF 为 0.831。命中 110 条、错报 2 条、漏报 42 条，地点 F1 为 83.33%，CER 为 27.61%。楼层从 19/27 提到 22/27，保留全部旧命中，人数和地点同时正确 28/39，负样本误报 0/258。热机计时不含加载、预热和文件读写，未测流式延迟。

另存 `all.jsonl` 作为短 B2 敏感性分析，楼层达到 23/27。唯一一段不足一秒的 B2 在十种条件下从 7 次命中提高到 9 次，增益来自去除连续前置数字静音。20 dB 信噪比下仍未通过。其他检查点未独立确认 B2，因此暂不纳入推荐结果。

在原开发环境运行以下命令，核对[实验记录](../experiments/asr4_fast_plan.json)并复算分数。若另有[开发回放导出](09-replay-verification.md#从本机缓存重新导出)，可给第二条命令加上 `--viewer dev-viewer-v1`，其中目录名换成实际名称。程序将核验回放适配前后的预测一致性。离线报告按[中文说明](../report/README.zh-CN.md)生成。

~~~powershell
python -B -m experiments.asr4_fast_audit
python -B -m experiments.asr4_dev_review
~~~

## 按需三路识别与批次回归（dev-cascade-v1）

只用 01、02、04。新方案按两路 Qwen 的分歧与文本线索，将 Whisper Small E 从 435 段减到 136 段，公共三路结果完全一致。额外识别先缩到 648 次。实际解码发现一条短 B1 被识别成普通 B，逐段重跑仍未恢复。仅恢复 Qwen 1.7B 地点提示原来的 256 段批次后，第二阶段共 873 次，原报点逐条复现，再经四项完整字幕检查新增 4 条正确地点。

推荐开发条件为 `batch-results/private/restored.jsonl`，107 条命中、3 条错报、45 条漏报，F1 为 81.68%，CER 为 27.78%，地点和人数同时正确 28/39，负样本误报 0/258。楼层 19/27，短句地点 32/52。热机计时从上一轮 1,309.30 秒降到本轮 647.62 秒，分阶段相加，不计加载和预热。实时因子仍为 1.163。短 B1 量词判定与短 B2 二选一各改善 1 条，均缺少独立样本，单列分析，不计入推荐方案。

用下文的本机开发环境运行 `python -B -m experiments.asr4_cascade_audit`，可核对[开发记录](../experiments/asr4_cascade_plan.json)。逐段输出保留在 `outputs/ASR4-Dust2/runs/dev-cascade-v1/`。以往对照及正式入口不变。

## 楼层漏报与按需识别实测（dev-route-ac1）

仅使用 01、02、04。接电后重跑三路公共识别，以及全量和按需两组的 12 路额外识别。计入公共三路、按需筛选和选句后，热机阶段累计用时从 1,887.45 秒降到 1,294.32 秒，节省 31.4%。435 段最终字幕、报点和人数一致。原音频共 556.998 秒，仍达不到实时速度。未计模型加载、预热、文件读写或打分。早先电池供电的部分结果保存在 `dev-route-v1`，单独列示。

楼层检查只对 4 段额外运行 CPU 声学模型，按需组实测再耗时约 15 秒。较保守的十候选比较加三项整句规则补回 4 条，楼层命中 19/27，总体 F1 为 79.84%。限制在两层之间比较可再补 1 条，楼层命中 20/27，总体 F1 为 80.31%。多出的命中只有一条短 B2，和普通话候选共同打分时没有胜出，单列为敏感性分析。两种方案都保留全部旧命中，负样本误报仍为 0/258。

在下节的本机开发环境中，可用以下命令核对[开发记录](../experiments/asr4_route_plan.json)。旧实验、原计划与正式入口保持不变。

~~~powershell
python -B -m experiments.asr4_route_audit
~~~

## 短音频与 B1、B2 开发补充（dev-short-v1）

在 01、02、04 上新增 13 组本机解码。先复验原 25 组及队内 11 组对照，再对 435 段逐一核对身份、原始时长及音频摘要。仅 396 段计分。相对上一轮 guarded，focused-parsed 的短句地点命中从 24/52 提至 31/52，短句 CER 从 44.69% 降至 39.61%。楼层敌情从 6/27 提至 15/27，其中 B1 为 10/19，B2 为 5/8。该轮未命中唯一一条短于 1 秒的 B2，只模拟了按需请求数。

在原开发环境中运行以下命令可核对结果、回放按需调用策略。保留原始运行目录，重新解码请使用新目录名。

~~~powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B -m experiments.asr4_short_eval --verify
python -B -m experiments.asr4_short_route
~~~

结果位于 `outputs/ASR4-Dust2/runs/dev-short-v1/results/`。逐段内容和模型留在本机。[版本记录](../experiments/asr4_short_plan.json)用于复现开发分析。新增解码条件未加入正式方案。

## 队内口径补充实验（dev-v5）

队内复核后确认，单喊或重复喊明确地名默认报敌情，连续不同地点各记一次。没有明确人数时用 `null`，不从武器数量、地点数或其他片段推算人数。己方行动、道具请求、否定和问句仍须区分。01、02、04 的 396 段可用标注共 152 条敌情。下文第 1 至 4 节保留 dev-v4 旧实验的复现步骤，不能把其中 91 条的分母用于新版。

在原实验依赖环境中，从仓库根目录运行下列命令。需要本机原开发缓存及 dev-v5 副本。每次使用新目录名。可省略 `--extra` 跳过三份额外开发缓存。

~~~powershell
python -B -m experiments.asr4_team_eval --name dev-team-replay --extra
~~~

程序会先复验两份原计划及 25 组旧条件，再固定已选字幕换解析器，最后单独评估整句重选。输出在 `outputs/ASR4-Dust2/runs/dev-team-replay/`。逐段预测和审计仅留本机。详见[中文报告](../report/EchoStrike.zh-CN.md)和[开发方案](../experiments/asr4_team_plan.json)。这是复核后增加的分析。原三路主方案及正式入口不变。

从[单人盲标导出](09-asr4-blind.md)继续。结果与局限见[早期开发记录](../report/asr4-development.md)。以下命令在项目根目录执行，使用 Python 3.12、可用 CUDA 的 PyTorch 和 `experiments/requirements.txt`。使用同一台设备、同一份词典和已下载的 Whisper 官方多语言权重。所有语音、逐句文本、标注、回放、权重和缓存仅在本机使用。

## 1. 确认开发集版本

`$root` 下单人版 01、02、04 共 435 段。第 1 回合的 17 段预实验已曝光，程序按清单排除。保留原始导出与修改记录。dev-v3 包含复核后的原始 04，dev-v4 在副本中应用当时的到达预警口径。下方用 dev-v4 的输入复算。每次换用新的输出目录。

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

## 5. 正式测试的冻结流程

根据 [01、02、04 的开发结果](../report/asr4-chinese-models.md)，正式测试的主方案固定为三路整句选择。默认使用带队内词表的 Qwen3-ASR 1.7B，再参考带标准点位词表的 Qwen3-ASR 0.6B 和 Whisper Small E。每段只保留一路完整字幕，不能从另一句借人数。三路方案与原 Small E 的差异还包含解析规则的改动，不能把全部提升归因于更换模型。

[补充方案](../experiments/asr4_trio_plan.json)与本机 `runs/dev-cn1/trio-plan.json` 必须逐字节相同。保留原开发记录、两份 Qwen 缓存和 `models` 下的两个 Qwen 模型目录。原有的 22 组 Whisper 对照不变。补充表按固定顺序列出原 Small E、单路 1.7B、双路 Qwen、三路组合，共计 25 个不同配置。六路探索方案不进入正式测试。

按顺序独立盲标 03、05，每批导出一份完整的 JSONL，放到 `outputs/ASR4-Dust2/quality`。请保留导出文件名。若同批存在多个版本，脚本优先选择文件名带 `-checked` 的版本，其次是 `-reviewed`，最后才是原名。也可用 `--inputs` 按 03、05 的顺序明确指定两份文件。

在已安装[中文模型依赖](../report/chinese-asr-methods.md)的环境中运行 `python -B -m experiments.asr4_test_run`。预检核对两份方案、代码、模型文件和依赖版本。对测试标注只检查文件是否存在且非空，不读取测试内容或启动推理。当前工作区可在项目根目录使用本机快捷入口。

~~~powershell
python -B outputs/ASR4-Dust2/run.py
~~~

所有 `checks` 都为真后，核对 `selected_exports` 的两条路径。确认均为最终版后，给预检命令加上 `--execute` 才会开始。脚本只封存一次标注，复用 Small E 的原始识别结果，分两次加载 Qwen。恢复机制见[运行脚本](../experiments/asr4_test_run.py)，已完成的阶段会核验后跳过。原正式测试已完成并保留所有结果。

主结果见 `runs/test-v1/trio-report/results.md`，原 Whisper 汇总见 `runs/test-v1/report/results.md`。两处都有 CSV 和 JSON。点位 F1、字符错误率、误报、人数与地点同时正确的比例均按同一份有效标注计算。仅提示敌人出现但人数未知的样本参与点位评分，人数留空。真实语音和逐条结果仅留在本地。

## 6. 留出结果与复算

第一场第 3、6、9、12、15、18、21、24 回合组成 03 和 05 两个测试批次，分别有 54 和 167 段。先固定播放器的识别代码、评分方法和第一场开发回合测得的 −9 毫秒偏移。按比赛一次送入全部 221 段，核对音频摘要、时长、来源和片段身份。识别后按各自回合做对话关联和说话人解释。对手的实际位置不参与识别、选句或评分。

冻结的 25 组包含 12 组逐段 Whisper、10 组同人合并以及 3 组 Qwen 或组合方案。A 为直接转写，B 为加地图提示，C 为 A 加术语纠错，D 为 B 加术语纠错，E 为检测提示词复读后回退并纠错。合并实验按原始片段计分，无法分配时间的窗口沿用独立转写。三路补充表中的 Small E 与首表是同一组，只列一次。增强播放器单列。

### 冻结对照与播放器首轮结果

共 202 段可判断，14 段待复核，5 段剔除。71 段报点含 73 处地点，其中 16 处有明确人数。其余 131 段无固定地点敌情。字错率使用全部可判断语音的 1,208 个参考字符。整段正确率只使用 71 段报点。下表保留所有条件，包括提示引发复读、字错率超过 100% 的条件。

| 条件 | 整段 | 正确率 | 点位对 / 多 / 漏 | 精确率 | 召回率 | F1 | 地点人数 | 负例误报 | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 逐段 small A | 1/71 | 1.41% | 1 / 0 / 72 | 100.00% | 1.37% | 2.70% | 1/16 | 0/131 | 59.85% |
| 逐段 small B | 4/71 | 5.63% | 6 / 2 / 67 | 75.00% | 8.22% | 14.81% | 5/16 | 0/131 | 63.08% |
| 逐段 small C | 4/71 | 5.63% | 4 / 0 / 69 | 100.00% | 5.48% | 10.39% | 3/16 | 0/131 | 60.02% |
| 逐段 small D | 5/71 | 7.04% | 7 / 2 / 66 | 77.78% | 9.59% | 17.07% | 6/16 | 0/131 | 63.00% |
| 逐段 small E | 5/71 | 7.04% | 7 / 2 / 66 | 77.78% | 9.59% | 17.07% | 6/16 | 0/131 | 54.22% |
| 逐段 large-v3-turbo A | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 91.47% |
| 逐段 large-v3-turbo B | 2/71 | 2.82% | 4 / 2 / 69 | 66.67% | 5.48% | 10.13% | 4/16 | 0/131 | 185.76% |
| 逐段 large-v3-turbo C | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 91.39% |
| 逐段 large-v3-turbo D | 2/71 | 2.82% | 4 / 2 / 69 | 66.67% | 5.48% | 10.13% | 4/16 | 0/131 | 185.76% |
| 逐段 large-v3-turbo E | 2/71 | 2.82% | 4 / 2 / 69 | 66.67% | 5.48% | 10.13% | 4/16 | 0/131 | 78.06% |
| 逐段 medium A | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 74.01% |
| 逐段 medium C | 3/71 | 4.23% | 4 / 0 / 69 | 100.00% | 5.48% | 10.39% | 4/16 | 0/131 | 73.68% |
| 合并 small A | 1/71 | 1.41% | 1 / 0 / 72 | 100.00% | 1.37% | 2.70% | 1/16 | 0/131 | 59.52% |
| 合并 small B | 4/71 | 5.63% | 6 / 2 / 67 | 75.00% | 8.22% | 14.81% | 5/16 | 0/131 | 63.00% |
| 合并 small C | 4/71 | 5.63% | 4 / 0 / 69 | 100.00% | 5.48% | 10.39% | 3/16 | 0/131 | 59.69% |
| 合并 small D | 5/71 | 7.04% | 7 / 2 / 66 | 77.78% | 9.59% | 17.07% | 6/16 | 0/131 | 62.91% |
| 合并 large-v3-turbo A | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 90.81% |
| 合并 large-v3-turbo B | 2/71 | 2.82% | 4 / 2 / 69 | 66.67% | 5.48% | 10.13% | 4/16 | 0/131 | 183.94% |
| 合并 large-v3-turbo C | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 90.73% |
| 合并 large-v3-turbo D | 2/71 | 2.82% | 4 / 2 / 69 | 66.67% | 5.48% | 10.13% | 4/16 | 0/131 | 183.94% |
| 合并 medium A | 2/71 | 2.82% | 2 / 0 / 71 | 100.00% | 2.74% | 5.33% | 2/16 | 0/131 | 72.93% |
| 合并 medium C | 3/71 | 4.23% | 4 / 0 / 69 | 100.00% | 5.48% | 10.39% | 4/16 | 0/131 | 72.60% |
| 单路 Qwen 1.7B | 7/71 | 9.86% | 9 / 2 / 64 | 81.82% | 12.33% | 21.43% | 5/16 | 0/131 | 36.34% |
| 双路 Qwen | 7/71 | 9.86% | 9 / 2 / 64 | 81.82% | 12.33% | 21.43% | 5/16 | 0/131 | 36.34% |
| 冻结三路 | 8/71 | 11.27% | 10 / 2 / 63 | 83.33% | 13.70% | 23.53% | 5/16 | 0/131 | 35.84% |
| 增强播放器（单列） | 37/71 | 52.11% | 39 / 5 / 34 | 88.64% | 53.42% | 66.67% | 7/16 | 5/131 | 32.20% |

冻结三路从 221 段中选用 219 段 1.7B 和 2 段 Whisper 的整句。双路选择没有采用 0.6B 的整句，因此单路与双路数值相同。逐段 small B 相比 A 组多命中 5 处地点，也多报了 2 处。10 组合并对照的整段答对数均与对应逐段条件相同。每种解码有 14 个合并窗口，其中 4～10 个窗口无法完整分配，按预先约定沿用原转写。

首轮增强播放器新增 29 段完整正确，没有丢掉冻结三路已答对的语音。5 段新增误报中，有 4 段在原标注中提到了地名。未向识别器提供敌方位置，也未修改测试标注。运行成本与各条件的差值见[评估说明](04-evaluation.md#5-留出评估的用时与结果)。

### 已有结果怎样复算

在已完成的本地评测目录运行以下命令。第一条只复算 25 个冻结条件。第二条追加同批语音的独立播放器结果，路径为示意。两条均不加载模型。

~~~powershell
$run = "outputs/ASR4-Dust2/runs/test-v1"
python -B -m report.callout_tables_zh $run
python -B -m report.callout_tables_zh $run --player "outputs/private-player/bound.jsonl"
~~~

[汇总工具](../report/callout_tables_zh.py)先检查运行完成状态、记录摘要和原始结果表。按合并窗口还原每段，再复算原有指标并与冻结结果逐项核对。全部相符后才输出[整段报点正确率](11-callout-accuracy.md)。脚本不回写原运行目录。

## 7. 05 验证记录与转开发后的回查

第一场第 3、6 回合为 03 批次，共 54 段。第 9、12、15、18、21、24 回合为 05 批次，共 167 段。首轮播放器在这 221 段上完整识别 37/71 段正例。随后 03 转入开发。第二次先排除 03 的全部录音，再用固定代码和参数识别 05。保存预测后才读取参考，按比赛、片段编号、音频摘要和时长逐一核对。05 共 50 段正例、100 段非报点、12 段待复核、5 段剔除，目标至少 43/50。看到 31/50 的验证结果后，05 也转入开发。后续沿用相同权重和完整样本，逐段检查地点、人数与重复次数。

第一场 05 批次转入开发前，整段正确 **31/50（62.00%）**，未达到 85%。分析错误并修改识别规则后，重新处理全部 167 段原声。开发回查为 **47/50（94.00%）**，非报点误报从 2/100 降至 0/100。两次使用同一份参考。新版尚无独立验收成绩。详见[领域适配与分组统计](11-callout-accuracy.md#领域适配后的结果)。05 子集成绩与原表分母不同，未改动冻结方案或原始成绩。

有本地封存结果时，用相同批次的完整参考和预测可单独复算。以下命令只统计指定批次，核对录音身份，不再运行模型。

~~~powershell
python -B -m report.callout_tables_zh "$private\runs\test-v1" --batch 05 --player "$private\player-05\bound.jsonl"
~~~
