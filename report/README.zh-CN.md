# EchoStrike 历史中文长稿与排版说明

本页对应网页集成前的版本。当前文稿与实验材料见[报告目录](README.md)。

[阅读中文审阅稿](EchoStrike.zh-CN.md) · [程序运行说明](../docs/archive/command-line.md) · [实验步骤](../docs/10-asr4-experiments.md)

报告按问题、相关研究、程序流程与功能、性能评估、优缺点五部分组织。历史英文稿记录早期版本。当前审阅以中文稿为准，确认内容后再翻译。阅读本轮结果可先看第 4.11 至 4.14 节。首轮留出为 37/71。05 单列验证为 31/50，转入开发后回查为 47/50。两次 05 使用同一批语音。三场主表共 54 个开发回合，分开报告两个阶段，保留早期 47 回合的结果。查看[完整留出对照](../docs/10-asr4-experiments.md#6-留出结果与复算)可复算 25 个冻结条件和单列的增强播放器。

## 查看和生成

直接在仓库阅读 Markdown 即可。生成离线版时，在仓库根目录使用 Python 3.12 和 Markdown-It。插图直接嵌入 HTML，正文中的本仓库相对链接转到 GitHub。生成文件保存在忽略的 `outputs/output/pdf/`，重复执行会更新同名报告。可用 `--output 另一个目录` 改变输出目录。

~~~powershell
python -m pip install markdown-it-py==4.0.0
python -B report/render_zh.py
~~~

导出 PDF 另需 Chrome、Node.js 22 和 playwright-core。请安装可用的中文字体，生成器在正文超出 A4 版面时会停止。正式评测和打包均与生成中文报告无关。

~~~powershell
npm install --prefix outputs/browser-tests playwright-core@1.60.0
$env:NODE_PATH = (Resolve-Path outputs/browser-tests/node_modules).Path
python -B report/render_zh.py --pdf
~~~

## 核对插图和数字

- 图 1 的时间取自 `examples/replay/build_sample.py`。图 2 表示语音与状态的依赖方向。图 4 按第一场开发漏报中的 3、6、33 个地点绘制。
- 图 3 使用新建的虚构回合。运行 `node docs/archive/capture_zh.cjs` 可重新生成 `figures/replay-zh.png`。脚本测量两段测试音的起点，校准临时副本，强制使用无底图的区域示意，并检查 6.2 秒时的字幕及人数不一致提示。它不接受私人比赛路径。通常只需使用已附截图。
- 表 1 的旧口径数据可对照[历史开发记录](asr4-development.md)。表 2 的推荐结果可用[复算脚本](../experiments/asr4_dev_review.py)核查，必须另有相应开发缓存。没有这些私有文件时仍可运行模拟演示。表 3 的新三回合是对第三场比赛的首轮开发抽查，第三场比赛与正式留出批次编号互不相关。
- 首轮开发抽查中，声学复核没有触发。后续对额外候选的分析没有回写首轮预测。已调六回合的高分只能用于确认已知缺陷是否复发。
- 表 5 至 9 为第一阶段的开发对照，表 10 为首轮留出。表 11 至 13 列出第二阶段三场回查，表 14 并列 05 原验证和后续开发回查。见[整段评分与复算](../docs/11-callout-accuracy.md)。
- 图 5 依次取表 11 的三场与合计，以及表 14 转开发前的验证值。给定整段命中数 `k`、正例数 `n`，取 `p = k/n`、`z = 1.959964`，Wilson 区间为 `(p + z²/(2n) ± z√(p(1−p)/n + z²/(4n²))) / (1 + z²/n)`。按语音计算的区间只作描述，正文另做按比赛分层的配对回合重抽样。

公开版不含真人语音、逐段真实字幕、个人身份、完整比赛、模型文件或未授权雷达图。
