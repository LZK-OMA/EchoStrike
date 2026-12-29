# 模型、依赖与复现条件

[项目首页](../README.md)　·　[中文小组报告](EchoStrike.md)　·　[领域识别依赖](../experiments/requirements-domain.txt)

## 本地环境

本机使用 Windows x64、Python 3.12.2、PyTorch 2.6.0+cu124 和 RTX 4060 Laptop GPU。网页优先通过项目内置 Python 启动，源码版可使用项目根目录的 `.venv`。安装步骤见[首页](../README.md#配置识别环境)。基础依赖按用途分为[语音处理](../requirements-asr.txt)、[比赛回放](../requirements-replay.txt)和[实验工具](../experiments/requirements.txt)。

识别环境还包含 qwen-asr 0.0.6、transformers 4.57.6、sherpa-onnx 1.12.33 和 onnxruntime 1.25.0 等。[领域识别依赖](../experiments/requirements-domain.txt)包含中文模型与复盘相关依赖。本组的领域参数及第三方模型、分轨工具需另行准备。仅安装 Python 依赖还不能识别新录像。

<a id="local-requirements"></a>

## 识别资源

| 本地位置 | 来源与用途 |
|---|---|
| `models/whisper/` | [OpenAI Whisper](https://github.com/openai/whisper/tree/v20250625) 多语言权重。保留 `tiny.pt`、`base.pt`、`small.pt`、`medium.pt`、`large-v3-turbo.pt`，供基线与候选复听使用。 |
| `models/Qwen3-ASR-0.6B/`、`models/Qwen3-ASR-1.7B/` | [0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) 与 [1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 分别保留权重、配置及分词文件，用于整句与分句候选。 |
| `models/sensevoice-2024/` | [SenseVoiceSmall 的 ONNX 导出版本](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17)，需要 `model.int8.onnx` 和 `tokens.txt`。参见[模型说明](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/MODEL_LICENSE.md)。 |
| `models/domain/` | 本组训练的识别参数，包括 `profile.json` 与对应的 10 份参数文件。上游预训练模型不包含这些参数。加载时由[参数检查模块](../src/multiasr/domain_profile.py)核对。 |
| `data/local/tools/csgove/` | [csgo-voice-extractor 3.1.7](https://github.com/akiver/csgo-voice-extractor/releases/tag/v3.1.7) 的 Windows x64 程序与配套的 `opus.dll`、`tier0.dll` 和 `vaudio_celt.dll`，用于按玩家分轨。 |

## 数据与地图

[demoparser2 0.42.2](https://pypi.org/project/demoparser2/0.42.2/) 读取回合和玩家状态。[拼音转换](https://pypi.org/project/pypinyin/0.55.0/)、[繁简转换](https://pypi.org/project/opencc-python-reimplemented/0.1.7/)和[编辑距离](https://pypi.org/project/RapidFuzz/3.14.7/)分别辅助术语匹配与文字评估。

本机网页使用已标定的 `frontend/dust2-overview.png`。仓库中的[区域示意图](../frontend/dust2.svg)参考了 [Awpy 的比赛样例](https://github.com/pnxenopoulos/awpy-fixtures/releases/tag/esea-de_dust2-2c5bdd12)中的匿名坐标。两者投影不同，不能简单改名互换。区域与高度范围见[复盘区域文件](../data/dictionaries/de_dust2/review-regions.json)。模型来源、底图来源和第三方工具应分别记录，分发前需核对各自的使用条件。

## 可以复现哪些结果

- 只有源码时，可以打开空比赛库，也可按[首页的模拟回合说明](../README.md#只有源码时体验模拟回合)运行虚构回放。样例中的字幕已经写好，无需模型、真实录音或 GPU。网页上传前的资源检查只确认文件和模块是否可用，识别进程仍会校验模型及显卡环境。
- 启动网页后访问[资源检查](http://127.0.0.1:8866/api/resources)可以查看缺项。收齐依赖、模型和工具后可导入自己的录像。
- 要重算实录成绩，还需私有标注、对应批次的模型参数和原始预测。按比赛排除训练样本的评估结果与使用全量领域参数的新导入结果应分开记录。
