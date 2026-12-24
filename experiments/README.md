# ASR-2 · Dust II 首回合模型预实验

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

复用上面的路径变量。新建输出目录，避免覆盖 A 组。每段只用[沙二词典 v1.0](../data/dictionaries/de_dust2/locations.json) 的 15 个标准名。三个模型使用完全相同的 `initial_prompt`，不加入别名、读音、动作词、人数、该回合坐标或逐句标注。

> 这是CS2沙二的中文队内语音。常用点位有A大、A小、A门、A包点、蓝车、L位、忍者位、中路、中门、警家、匪家、B1、B2、B小、B包点。

```powershell
$promptResults = 'D:\private\results-r01-map'
foreach ($name in @('small', 'medium', 'large-v3-turbo')) {
    python -m experiments.compare_models `
      --clips "$pilot/clips.json" --references "$pilot/dust2-r01-review.jsonl" `
      --review u04 u11 --locations u01 u02 u03 u05 u07 u10 u12 u15 u17 `
      --dictionary data/dictionaries/de_dust2/locations.json `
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

三个模型均未降低整体 CER。词典选词参考过本批语音，结果只能用于开发。下一步保留无提示 Turbo 作为基线，对照[评估文档](../docs/04-evaluation.md)的 C 组验证拼音纠错，单独跟踪误改和重复输出。正式选型还需要独立比赛、双人盲标和敌情语义标注。
