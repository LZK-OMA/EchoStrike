# ASR-2 / ASR-3 · Dust II 首回合模型与术语预实验

新增回合见 [ASR-4 单人和双人盲标](../docs/09-asr4-blind.md)、[实验步骤](../docs/10-asr4-experiments.md)和[开发集结果](../report/asr4-development.md)。下文仅记录已曝光的开发样本。

针对 01、02、04 的第二轮优化见[中文语音模型对照](../report/asr4-chinese-models.md)和[复现说明](../report/chinese-asr-methods.md)。Qwen3-ASR、SenseVoice 和多模型选择均为独立的开发集实验。原正式测试入口仍按已冻结的 Whisper 方案执行。

仅用于开发阶段比较模型。数据来自同一场比赛的首回合，已参与错误分析。语音、逐句转写和人工标注只在本地保存。

## 复现方法

在仓库根目录使用 Python 3.12 和支持 CUDA 的 PyTorch，安装 `experiments/requirements.txt` 中的依赖。为每个模型准备 Whisper 原版的多语言权重文件。脚本会核对本机 Whisper 包记录的 SHA-256 值。下载权重不涉及上传录音。

需要原始试听数据目录下的 `clips.json` 和相邻 WAV 文件，以及试听页导出的 `dust2-r01-review.jsonl`。按匿名说话人和时间边界关联，再核对阵营、采样率、声道和时长。ASR-1 的单队输出只覆盖一方，无法替代此次双队样本。

```powershell
$env:PYTHONUTF8 = '1'
python -m unittest -v experiments.test_compare_models

# 按本地文件位置设置这三个目录。每轮实验使用新输出目录。
$pilot = 'D:\private\dust2-pilot'
$models = 'D:\private\models'
$results = 'D:\private\results-r01'
foreach ($name in @('small', 'medium', 'large-v3-turbo')) {
    python -m experiments.compare_models `
      --clips "$pilot/clips.json" --references "$pilot/dust2-r01-review.jsonl" `
      --review u04 u11 --locations u01 u02 u03 u05 u07 u10 u12 u15 u17 `
      --model "$models/$name.pt" --output "$results/$name.json"
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed for $name" }
}
```

每个 JSON 的 `summary` 是汇总值，`clips` 包含逐句听写、原始预测、编辑数和音频校验值，不能提交到公开仓库。复现实验前检查音频校验值、分组、模型版本和解码参数是否一致。

## 评测口径

- 双方共 17 段、16.88 秒。u04 听不清，u11 的肯定或否定无法确定，仅展示预测。评分使用其余 15 段共 68 个参考字符。含点位 9 段共 38 字，其他 6 段共 30 字。短于 1 秒的 10 段共 32 字，和两组均有重叠。
- 基线无提示。两组均无纠错、无历史，温度 0，中文转写。沿用 ASR-1 的 `WhisperBaseline`，同一批 16 kHz 单声道录音。按 NFKC、简体和小写归一，保留字母数字和汉字，去掉空格、标点。累计字符编辑数除以参考字符总数。空预测也计入，待复核片段除外。
- 含点位 CER 统计含点位片段的全部字符，包含问句和单独地名。当前没有完整的结构化敌情标注，不报告敌情点位 F1 或人数联合准确率。
- RTX 4060 Laptop 8 GB，PyTorch 2.6.0+cu124，openai-whisper 20250625，CUDA FP16 解码。每模型单独进程，批量大小 1。首次预热后，对全部 17 段计时 3 次，取中位数，计时前后同步 GPU。RTF = 中位推理秒数 / 16.88 秒。计时不含权重加载、读盘或预热。显存为 PyTorch 计时期间峰值分配量，包含常驻权重，不含驱动等开销。

## A 组 · 无提示

| 模型 | 整体 CER | 含点位 CER | 其他 CER | 不足 1 秒 CER | 整句一致 | 空输出 | 中位时间 | RTF | 峰值 MiB |
|---|---|---|---|---|---|---|---|---|---|
| small | 29/68 (42.65%) | 27/38 (71.05%) | 2/30 (6.67%) | 14/32 (43.75%) | 4/15 | 1/17 | 6.15 s | 0.364 | 1066 |
| medium | 38/68 (55.88%) | 33/38 (86.84%) | 5/30 (16.67%) | 19/32 (59.38%) | 6/15 | 0/17 | 10.09 s | 0.598 | 3171 |
| large-v3-turbo | 28/68 (41.18%) | 25/38 (65.79%) | 3/30 (10.00%) | 15/32 (46.88%) | 4/15 | 0/17 | 3.86 s | 0.229 | 3329 |

三个模型各自三轮的输出一致。在有效片段上，Turbo 相对 small 有 2 段编辑数下降、1 段上升、12 段持平。总共少 1 次编辑。Medium 的整句命中最多，但其余句子的累计编辑数更高。

逐条核对 9 段含点位语音，按归一后预测文本是否包含该段参考点位原词计数，每段最多计一次。small、medium、Turbo 分别命中 0、1、0 段。这个检查不做别名扩展，不能替代敌情点位 F1。

## B 组 · 固定沙二点位提示

复用上面的路径变量。新建输出目录，避免覆盖 A 组。每段只用[预实验词典 v1.0](pilot-locations-v1.0.json) 的 15 个标准名。三个模型使用完全相同的 `initial_prompt`，不加入别名、读音、动作词、人数、该回合坐标或逐句标注。

首回合预实验的 `compare_correction`、`compare_merge`、`score_merge` 命令默认使用这份快照，保留原始提示和纠错校验值。处理当前词典的数据时，三个命令都使用 `--dictionary data/dictionaries/de_dust2/locations.json`，并使用由同版提示生成的缓存。常规 `src.asr`、`src.nlu` 和盲标页默认使用当前词典。

> 这是CS2沙二的中文队内语音。常用点位有A大、A小、A门、A包点、蓝车、L位、忍者位、中路、中门、警家、匪家、B1、B2、B小、B包点。

```powershell
$promptResults = 'D:\private\results-r01-map'
foreach ($name in @('small', 'medium', 'large-v3-turbo')) {
    python -m experiments.compare_models `
      --clips "$pilot/clips.json" --references "$pilot/dust2-r01-review.jsonl" `
      --review u04 u11 --locations u01 u02 u03 u05 u07 u10 u12 u15 u17 `
      --dictionary experiments/pilot-locations-v1.0.json `
      --model "$models/$name.pt" --output "$promptResults/$name.json"
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed for $name" }
}
```

对照 A 组已保存的结果，逐条确认音频校验值、人工听写、分组、权重和运行环境一致。B 组每个模型 3 轮输出均一致。完整提示词保存在输出的 `summary.initial_prompt` 中。

| 模型 | 整体 CER | 含点位 CER | 其他 CER | 不足 1 秒 CER | 整句一致 | 空输出 | 中位时间 | RTF | 峰值 MiB |
|---|---|---|---|---|---|---|---|---|---|
| small | 29/68 (42.65%) | 26/38 (68.42%) | 3/30 (10.00%) | 14/32 (43.75%) | 5/15 | 0/17 | 24.03 s | 1.424 | 1084 |
| medium | 39/68 (57.35%) | 27/38 (71.05%) | 12/30 (40.00%) | 18/32 (56.25%) | 3/15 | 0/17 | 11.91 s | 0.706 | 3193 |
| large-v3-turbo | 36/68 (52.94%) | 25/38 (65.79%) | 11/30 (36.67%) | 14/32 (43.75%) | 4/15 | 0/17 | 5.03 s | 0.298 | 3345 |

| 模型 | 参考点位命中 A → B | 编辑数下降 / 持平 / 上升（段） | 含点位编辑数变化 | 其他编辑数变化 |
|---|---|---|---|---|
| small | 0/9 → 2/9 | 2 / 10 / 3 | −1 | +1 |
| medium | 1/9 → 1/9 | 5 / 7 / 3 | −6 | +7 |
| large-v3-turbo | 0/9 → 1/9 | 2 / 10 / 3 | 0 | +8 |

- Small 新命中蓝车和忍者位。待复核的 u04 从空输出变为 223 个字符的重复输出。该段参与计时，不参与 CER，解读速度时需要考虑异常输出。
- Medium 含点位句少了 6 次编辑，但只命中了蓝车。部分读音更接近参考词，字母和汉字混读仍然出错。
- Turbo 新命中蓝车，但在其他点位上有退步。u09 漏掉开头和两次重复短语，单句多 8 次编辑。其余 14 段合计编辑数持平。

三个模型均未因固定提示而降低整体 CER。词典选词参考过本批语音，结果只能用于开发。

## C / D 组 · 加权拼音纠错

同一份 [纠错规则](../src/correction/corrector.py) 处理全部模型。C 直接读取 A 的逐条预测，D 读取 B 的逐条预测。A、B 保留原文。四组使用同一个 [NLU 解析器](../src/nlu/parser.py)。这轮未重跑 Whisper。仅向纠错和解析模块传入预测文本。人工听写、是否含点位和复核标记只用于配对检查与评分。

### 结果

共 17 段音频，15 段有效，分母为 68 个字符。下表列出整体 CER 和累计编辑数。完整分组、空输出、整句一致、耗时和 RTF 见 [12 组汇总 CSV](pilot-abcd.csv)。

| 模型 | A 无提示 | B 提示 | C 仅纠错 | D 提示与纠错 |
|---|---:|---:|---:|---:|
| small | 42.65% (29) | 42.65% (29) | 39.71% (27) | 39.71% (27) |
| medium | 55.88% (38) | 57.35% (39) | 55.88% (38) | 54.41% (37) |
| large-v3-turbo | 41.18% (28) | 52.94% (36) | **38.24% (26)** | 50.00% (34) |

| 模型与组别 | 含点位编辑数 / 38 | 其他编辑数 / 30 | 较对应原始组改善 / 持平 / 变差（段） | 输出报点数 | RTF |
|---|---:|---:|---:|---:|---:|
| small C | 25 | 2 | 1 / 14 / 0 | 1 | 0.36463 |
| small D | 24 | 3 | 1 / 14 / 0 | 1 | 1.42363 |
| medium C | 33 | 5 | 0 / 15 / 0 | 0 | 0.59771 |
| medium D | 25 | 12 | 1 / 14 / 0 | 1 | 0.70591 |
| large-v3-turbo C | 23 | 3 | 1 / 14 / 0 | 1 | 0.22889 |
| large-v3-turbo D | 23 | 11 | 1 / 14 / 0 | 1 | 0.29791 |

五组改善全部来自同一个开发片段。该片段重复了两次同一报点，每次替换少一次编辑，解析后只计一个报点。Medium C 的最近候选距离 0.41，超过阈值，保留了原文。各组不足一秒子集的编辑数均未因纠错而变化。6 段不含点位的语音没有被改写，样本不足以估计误改风险。单独地名和问句仍可能转写错误。

Turbo C 相比 A 少 2 次编辑，CER 下降 2.94 个百分点。Turbo D 相比 B 也少 2 次编辑，但仍比 A 多 6 次。暂用 Turbo C 作为后续开发配置。数据参与过词典、规则和阈值设计，未做独立验证。报点数只统计解析器输出，缺少完整人工 calls 标注，不能据此报告点位 F1、人数联合准确率或无报点误报率。

### 复现 C / D

使用上文生成的两个缓存目录，每个目录须含三个同名模型 JSON。若只处理缓存，在已安装 NumPy 和 soundfile 的 Python 3.12 环境里补齐以下依赖即可。无需 GPU、权重或原始音频。

```powershell
python -m pip install pypinyin==0.55.0 opencc-python-reimplemented==0.1.7 rapidfuzz==3.14.7
python -m unittest -v experiments.test_compare_models experiments.test_compare_correction
python -m experiments.compare_correction `
  --baseline "$results" --prompted "$promptResults" `
  --max-distance 0.18 --min-margin 0.10 `
  --output 'D:\private\results-r01-cd'
```

先按 ID 核对六份缓存的音频散列、标注、分组和时长，再按模型核对权重、提示和环境，并复算原始 CER。旧 A 组缓存可以没有 `initial_prompt` 字段。输出目录必须为新目录。每组的 JSON 含输入文件散列、运行参数、逐段参考与预测、纠错决策、报点和编辑数，仅保存在本地。仅汇总表 `summary.csv` 可公开。

CSV 中 `changed` 是改写片段数，`replacements` 是实际替换次数，`calls` 是去重后输出的报点总数。改善、持平和变差按每段编辑数与其 A 或 B 缓存比较。质量指标只统计有效段，空输出数及耗时覆盖全部 17 段。先预热，再对整批后处理计时 5 次取中位数，各组均计入解析。RTF 估计值为（缓存中原 ASR 中位秒数 + 后处理中位秒数）/ 16.88，未计读盘、加载、预热和评分。计时会随设备及负载变化。

## 同一玩家短句合并

### 样本与方法

使用首回合 17 段原音，在离线试听页按 WAV 的 SHA-256 恢复切片。唯一满足[合并条件](../docs/08-short-merge.md)的两段同属一名玩家，时长 1100 和 1200 ms，中间从本人分轨读取 780 ms 原始停顿。窗口共 3080 ms，另一人的插话不进入音频。其余 15 段独立。10 段不足一秒的样本都没有合并。

新版人工复核纳入 u04，末尾存疑的单字在主分析中省略，另做保留该字的计算。u11 仍待复核，仅参加识别和计时。16 段有效语音组成 15 个可评分窗口，共 75 个参考字符。先前 A～D 使用 15 段、68 字，分母不同，不能跨表直接比较。

Small 和 large-v3-turbo 分别从音频重新解码。两种方式都用中文、温度 0、FP16、无提示、无历史、词级时间戳和同一版拼音纠错。两模型的独立原始预测各 17 条均与旧 A 缓存一致。每种模型预热后交替运行两种方式各三轮，重复预测一致。词时间对齐未能使用 Triton 加速，Whisper 自动采用较慢的实现。

### 相同窗口上的结果

独立组在同一窗口内按顺序拼接各段预测。合并组使用真实联合预测，无法拆分时仍整窗评分。两组拼接同一批人工原文，按窗口计算编辑距离后累加。纠错按每次解码的输出执行。下表所有 CER 的分母为 75。

| 模型与方式 | 原始 CER | 纠错后 CER | 唯一合并窗口纠错后编辑数 / 15 | 无法分配的片段 | 中位秒数 | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Small 独立 | 36/75 (48.00%) | 34/75 (45.33%) | 7 | 0 | 10.520 | 0.6232 |
| Small 合并 | 31/75 (41.33%) | 31/75 (41.33%) | 4 | 0 | 10.632 | 0.6299 |
| Turbo 独立 | 35/75 (46.67%) | 33/75 (44.00%) | 7 | 0 | 10.735 | 0.6360 |
| Turbo 合并 | 35/75 (46.67%) | 35/75 (46.67%) | 9 | 2 | 10.351 | 0.6132 |

计时包含模型推理、时间对齐和纠错，不包含读盘、拼接、加载、评分或回放回退。独立组解码 17 次，合并组 16 次。实际输入分别为 16.88 和 17.66 秒，RTF 统一除以原始 16.88 秒。计时与此前不启用词时间戳的实验口径不同。不足一秒的 10 段共 32 字，Small 两组均为 14 次编辑，Turbo 均为 15 次。这些片段都没有合并，无法判断合并对该子集的效果。

### 回放端逐段结果

按原 ID 逐段评分。能分配就先拆分再纠错，不能分配则用本次独立预测模拟回退。另用两模型实际导出首回合 CT 五人分轨，12 条字幕的 ID 和时间均与原导出一致，原文和纠错文本也与这一回放策略一致。真实分轨重切存在 PCM 量化差异，主对照统一使用经过散列校验的原始切片。

| 模型 | 独立 | 合并并按需回退 | 保留存疑尾字时，独立 → 合并 |
|---|---:|---:|---:|
| Small | 34/75 (45.33%) | 29/75 (38.67%) | 35/76 → 30/76 |
| Turbo | 33/75 (44.00%) | 33/75 (44.00%) | 34/76 → 34/76 |

Small 恢复了原先为空的第二段。拆回后第一段又能触发两处纠错，较整窗纠错少两次编辑。Turbo 的联合预测出现重复，词时间横跨停顿且含零时长词，实际回放回退两段。保留存疑尾字时两模型的变化方向不变。结论只来自一个合并窗口，默认保持关闭，待更多回合复验。[脱敏汇总 CSV](pilot-merge.csv) 中 `raw` 和 `corrected` 按窗口统计，`playback` 按片段统计。

### 复现与复算

依赖同上。准备 A 组目录（含 `small.json` 和嵌入 WAV 的 `comparison.html`）、零偏移首回合 ASR-1 导出目录及复核版 JSONL。标注保留原 `match/round/id/speaker/side/start_ms/end_ms/transcript`，增加 `status`，可选 `alternative`。只有 `ok` 参加评分。实际推理只接收音频及分段信息。下例中的目录均指本地私有输入，输出须用新路径。

```powershell
python -m experiments.compare_merge --cache "$results" --references "$refsV2" `
  --bundle "$bundle" --models "$models/small.pt" "$models/large-v3-turbo.pt" `
  --output "$mergeResults" --device cuda --repeats 3
python -m experiments.score_merge --results "$mergeResults" --references "$refsV2" `
  --output "$mergeResults/playback.csv"
```

首条命令生成私有输入清单、逐模型预测及 `summary.csv`。第二条无需 GPU，核对标注、词典和对齐，复算窗口指标并导出含回放指标的汇总。原声页面、逐条结果和标注均不得公开。
