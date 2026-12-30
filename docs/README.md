# EchoStrike 目录说明

[项目首页](../README.md) · [本地使用说明](本地使用说明.md) · [报告目录](../report/README.md) · [旧命令行指南](archive/command-line.md)

路径均相对项目根目录。本文说明各目录的职责，完整工作目录的文件名清单保存在本机 `outputs/目录文件清单.txt`。清单只记录整理时的相对路径，不包含文件内容。只拿到源码时，部分本机资源和回放目录不会出现。

## 根目录

| 文件或目录 | 用途 |
|---|---|
| [README.md](../README.md) · [README.en.md](../README.en.md) | 中英文运行说明、模拟回合、录像导入和回放操作 |
| `replays/` | 可选的本机只读存档，详见[离线存档说明](本地使用说明.md#查看离线存档)。此目录不纳入版本管理 |
| `启动网页.vbs` | 优先使用内置 Python，找不到时使用 `.venv`。比赛库就绪后打开浏览器，默认端口 8866 |
| `requirements-asr.txt`、`requirements-replay.txt` | 语音与回放依赖，实验环境还会引用这两个文件 |
| `.git/`、`.gitignore`、`.gitattributes` | Git 历史、忽略规则及换行约定。整理交付材料时不需要复制 Git 的内部数据库 |

## 网页与算法

一次导入经过 `studio/ingest.py`、`studio/prepare.py` 和 `studio/worker.py`。算法在 `src/` 中执行，按回合保存结果。播放器再将语音信息与比赛状态关联。

### [studio/](../studio/) · 当前比赛库

| 文件 | 职责 |
|---|---|
| `__main__.py`、`server.py` | 启动本地服务，处理网页、比赛数据与播放请求 |
| [offline.py](../studio/offline.py) | 在临时目录生成模拟回合，或只读打开本地存档，不启动识别任务 |
| `ingest.py`、`storage.py` | 校验上传、计算录像摘要、读写比赛和回合记录 |
| `resources.py` | 上传前检查分轨工具、模型文件和识别依赖，向页面返回缺项 |
| `library.py`、`locks.py` | 队列、优先回合、暂停与继续、比赛库及 GPU 使用锁 |
| `prepare.py`、`alignment.py` | 整场解析、音频分轨、切分和自动校时 |
| `worker.py`、`weights.py` | 后台模型推理与模型文件校验 |
| `playback.py`、`terms.py` | 组合回放数据，按队内用语解释短句 |
| `static/` | 比赛库页面 `index.html`、`library.css`、`library.js`，复盘页面 `player.html`、`player.css`、`player.js` |

### [frontend/](../frontend/) · 共用播放器

`app.js` 和 `style.css` 仍由新版网页加载。`index.html` 用于独立回放页面，`dust2.svg` 是区域示意图。`dust2-overview.png` 是本机网页使用的标定底图，`dust2.png` 为另一份本地地图素材。地图文件的投影不同，不能仅靠改名互换。

### [src/](../src/) · 识别与复盘算法

| 子目录 | 主要文件及用途 |
|---|---|
| `demo_parser/` | `export.py`、`timeline.py` 和命令行入口，解析比赛回合、玩家坐标及状态 |
| `audio/` | `extract.py` 调用玩家分轨工具，`segments.py` 按短时能量切分语音 |
| `asr/` | `whisper.py`、`prompt.py`、`merge.py`、`pipeline.py`，用于 Whisper 基线、词表提示、短句合并和回合切片 |
| `correction/` | `phonetics.py` 和 `corrector.py`，按读音修正专业术语 |
| `nlu/` | `parser.py` 从文字中解析报点 |
| `multiasr/` | `pipeline.py` 组织识别流程，`models.py` 调用模型，`recognize.py` 选择候选，`domain_*.py` 负责领域适配，`phonetic_*.py` 提供发音证据，`clauses.py`、`count_links.py` 等处理分句与人数，`review.py` 和 `clip_metrics.py` 用于复盘与评分 |
| `map/` | `__init__.py` 读取点位、判断区域归属和坐标投影 |
| `replay/` | `__init__.py` 读取回放，`verification.py` 校时并核对报点，`__main__.py` 提供基础播放器服务 |

### [experiments/](../experiments/) · 训练、评估及推理共用模块

- `prepare_asr4.py`、`blind_pages.py`、`collect_blind.py` 和 `blind.html` 用于准备样本及盲标。
- `fit_callouts.py`、`callout_fit_frames.py` 训练领域适配参数和帧级分类器。`callout_batch.py`、`callout_score.py` 用于批量识别和评分。
- `asr4_*.py`、`*_plan.json` 包含解码、候选比较、复核、评分与实验配置。**当前模型推理仍会导入其中一部分，不能整体移走。**
- `compare_*.py`、`pilot-*`、`test_*.py` 和 `requirements*.txt` 分别保存对照程序、早期样本统计、检查用例与依赖。

### [examples/](../examples/) 与 [tests/](../tests/) · 模拟数据与功能检查

`examples/asr1/` 和 `examples/replay/` 都有 `build_sample.py`、`match.json`、`utterances.jsonl`，回放样例另有 `states.jsonl`。样例使用预设数据。真实比赛在本机数据目录中。

`tests/` 包含 `test_offline.py`、`test_studio.py`、`test_demo_parser.py`、`test_multiasr.py`、`test_verification.py` 等 Python 检查用例和浏览器回归脚本 `browser_replay.cjs`。

## 本机环境、模型与数据

### data/ · 词典、运行环境与原始材料

| 相对路径 | 内容 |
|---|---|
| [data/dictionaries/](../data/dictionaries/) | `terms.json`、`de_dust2/locations.json`、`de_dust2/review-regions.json`，分别记录术语、地图点位和复盘区域 |
| `data/maps/` | 整理时为空。当前网页底图位于 `frontend/` |
| `data/local/` | `start.py` 初始化本地环境，`packages.json` 记录包版本，`app-files.json`、`runtime-files.json`、`assets.json`、`matches.json` 用于核对本机资源 |
| `data/local/python/` | 隔离的 `python.exe`、`python312._pth`、DLL、标准库和 `Lib/site-packages/` 下的第三方库 |
| `data/local/tools/` | `csgove/` 下的 `csgove.exe` 与三个编解码 DLL，`node/` 下的旧报告排版和浏览器工具 |
| `data/local/demos/`、`data/local/calibration/` | 本机原始录像与对应的校时文件，公开仓库不含这些文件 |
| `data/local/replay/` | 早期实验按数据划分保存的回放。网页版整场数据另存于 `outputs/studio/` |
| `data/local/history/`、`data/local/report/` | 早期计划与交接说明，以及 11 页版报告的 Markdown、HTML、PDF、配图和排版脚本 |

### models/ · 本地识别权重

| 子目录 | 文件 |
|---|---|
| `Qwen3-ASR-0.6B/` | `model.safetensors`、模型及分词配置、词表 |
| `Qwen3-ASR-1.7B/` | 两个分片权重、`model.safetensors.index.json`、配置和词表 |
| `whisper/` | `tiny.pt`、`base.pt`、`small.pt`、`medium.pt`、`large-v3-turbo.pt` |
| `sensevoice-2024/` | `model.int8.onnx` 和 `tokens.txt` |
| `domain/` | `profile.json` 以及 10 个本组训练的 `.safetensors` 文件，分为 q06、q17、sense、encoder 四组 |

### outputs/ · 比赛库与实验记录

| 子目录 | 内容 |
|---|---|
| `studio/` | 网页比赛库，包含 `matches/`、服务日志及实例锁。全新源码首次启动时为空库 |
| `studio/matches/<比赛编号>/` | `source.json` 登记来源，`match.json` 和 `states.jsonl` 保存比赛和地图状态，`audio/` 存放原声，`parts/` 存放逐回合切片和识别结果，`utterances.jsonl` 汇总字幕，`prepared.json` 记录准备过程 |
| `ASR4-Dust2/` | `dataset/`、`pages/`、`quality/`、`runs/`、`replay/` 等原始样本、标注、冻结实验和回放存档 |
| `general-v2/`、`cross-team-v1/` | 跨比赛训练、预测、标注和评分依据。前者的 `catalog/` 是样本索引，`measured-g7/` 保存开发评估记录 |
| `m02-listen-v1/`、`m02-phonetics-v1/`、`m03-acoustic-v1/`、`m03-clips-v1/`、`m03-local-v1/`、`m03-short-v1/` | 第二、三场的听辨、音频切片、短句和声学分析，部分仍由样本索引引用 |
| `archive/`、`output/`、`report-review-ecae097/` | 第二场历史材料、早期报告输出和审阅核对记录 |
| `local-setup-ecae097/`、`local-cache/` | 前者保存网页验证与清理记录，后者是可重新生成的本机工作缓存 |

更多信息见本机 `outputs/README.md`。真实录音、身份映射、实验标注、模型及完整 Python 环境请留在本机。文件清单也可能包含私人文件名。

## 报告与文档

### [report/](../report/README.md)

- [EchoStrike.md](../report/EchoStrike.md) 介绍网页、语音识别流程和实验结果。
- [chinese-asr-methods.md](../report/chinese-asr-methods.md) 介绍模型与依赖。两份 `asr4-*.md` 是早期对照记录。`callout_tables_zh.py` 负责汇总数据，`figures/` 保存图表和截图。
- `EchoStrike.zh-CN.md`、`README.zh-CN.md`、`render_zh.py`、`report-zh.css` 和相关插图属于旧排版流程。历史报告和本机完整性检查依赖这些文件的位置，故保留原路径。

### docs/ 与 [docs/archive/](archive/)

- [本地使用说明](本地使用说明.md) 说明导入录像、复盘操作和已完成比赛的数据口径。
- [需求与分工](01-requirements.md)、[数据接口](03-interfaces.md)、[评估方案](04-evaluation.md)、[录像解析](06-demo-parser.md)、[地图回放](07-replay.md) 记录设计与实现。
- [短句合并](08-short-merge.md)、[语音盲标](09-asr4-blind.md)、[报点核对](09-replay-verification.md)、[开发实验](10-asr4-experiments.md)、[识别准确率](11-callout-accuracy.md) 记录方法与结果。
- 归档区包含[旧命令行指南](archive/command-line.md)、[预实验](archive/02-feasibility.md)、[单队语音基线](archive/05-asr-baseline.md)、[早期解析与联调](archive/07-call-parser.md)、[旧单回合入口](archive/run_multiasr.py)和[旧报告截图脚本](archive/capture_zh.cjs)。旧开发环境已清理，日常操作请使用根目录的网页入口。
