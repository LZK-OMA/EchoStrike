# 报告与实验依据

| 文稿 | 用途 |
|---|---|
| [EchoStrike.md](EchoStrike.md) | 当前网页版的项目报告 |
| [EchoStrike.zh-CN.md](EchoStrike.zh-CN.md) | 历史实验长稿，供旧排版工具和实验数据复核使用 |

两份文稿都使用 [figures/](figures/) 中的插图。移动或复制正文时请保留相对路径。下文的图号以 `EchoStrike.md` 为准。

## 编辑时看哪里

| 课程要求 | 正文位置 | 核对材料 |
|---|---|---|
| 要解决的问题 | 第 1 节 | [项目需求与开发记录](../docs/01-requirements.md) |
| 选题和相关方法综述 | 第 2 节 | [词表和拼音纠错对照](asr4-development.md)、[中文模型比较](asr4-chinese-models.md) |
| 程序结构、流程与功能 | 第 3 节 | [网页任务管理](../studio/library.py)、[整场准备](../studio/prepare.py)、[后台识别](../studio/worker.py)、[地图核对](../src/multiasr/review.py) |
| 性能评估 | 第 4 节 | [按段评分](../src/multiasr/clip_metrics.py)、[分组结果](../docs/11-callout-accuracy.md)、[实验复算](../docs/10-asr4-experiments.md) |
| 方法优点与局限 | 第 5 节 | 字幕误差、队伍差异、未覆盖音轨、计算成本与后续独立评估 |

## 需要分开的三组数字

- 54 个开发回合、1,122 段语音用于主表，279 段为报点正例。262/279 衡量整段报点正确率。
- 03、05 原有 8 个回合、221 段语音。05 原验证为 31/50，针对错误改进后同批回查为 47/50。两行使用相同录音。
- 本地整场回放实验覆盖 65 回合、1,361 段语音。服务器显示的地点数与含提醒的语音段数计法不同，均不代表正确率。

## 图表和历史记录

报告使用[回放时间示意](figures/time-zh.svg)、[数据流程](figures/workflow-zh.svg)和[分场结果](figures/cross-match-zh.svg)。图 2 的[离线比赛库](figures/studio-library.png)和图 4 的[回放界面](figures/studio-sample.png)都使用虚构样例。

在仓库根目录使用 Python 3.12 运行 `python -m studio.offline --sample` 即可体验回放。点击第一条字幕，画面从第 4.2 秒开始播放，第 6.2 秒响起测试音。样例用于检查回放与时间定位，不运行语音识别。

[早期 Whisper 对照](asr4-development.md)和[中文模型对照](asr4-chinese-models.md)保留当时的标注口径。原实验的 25 组条件已执行并保存，查看结果可使用[汇总复算脚本](callout_tables_zh.py)和[实验记录](../docs/10-asr4-experiments.md#6-留出结果与复算)。

[旧版中文长稿](EchoStrike.zh-CN.md)、[原渲染说明](README.zh-CN.md)和相关工具与已核对的实验快照绑定。本地 `data/local/report/` 中的 11 页版也是网页版集成前的存档。旧排版脚本读取各自的旧稿，不会同步当前 Markdown 修改。
