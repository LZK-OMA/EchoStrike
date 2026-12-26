# REP-2 · 沙二二维回放与点位审核

## 启动

在仓库根目录使用 Python 3.12。已生成 [REP-1 比赛目录](06-demo-parser.md)时，直接运行播放器。回放只依赖 Python 标准库。

```powershell
python -m src.replay outputs/rep1-check/review
```

没有真实比赛时，用以下命令生成一个 16 秒的虚构回合。第一次生成需要新的输出目录，以后只运行第二条命令。去掉 `--with-audio` 可测试音频缺失时的界面。

```powershell
python -m examples.replay.build_sample outputs/replay-sample --with-audio
python -m src.replay outputs/replay-sample
```

在浏览器打开 [本机回放](http://127.0.0.1:8765/)，按 Ctrl+C 退出。端口被占用时加 `--port 8766`。服务只监听本机，界面与地图不需联网。请勿将比赛目录作为静态网站根目录。

样例在第 3 至 4 秒缺少 p03 的状态，第 13 秒起 p02 剩 42 HP，第 14.5 秒起 p08 阵亡。点击第一条字幕从 4.2 秒开始播放，6.2 秒听到测试音。另一个[四人样例](../examples/replay)只有一帧，适合检查开口时人数和缺失历史的提示。

## 播放与审核

首次打开时，画面预览冻结结束后的阵形。切换回合后暂停在新回合起点。时间条显示回合内时长，“录像”显示从 DEMO 起点累计的时间。

| 操作 | 用途 |
|---|---|
| 播放键、空格 | 播放或暂停，到达结尾后再播放会从头开始 |
| 拖动时间条、左右方向键 | 跳到指定时刻，方向键每次调整 5 秒 |
| Home、End、时间条下方三角 | 回到开局、跳到回合结束、跳到冻结结束 |
| 逗号、句号 | 暂停并切换到上一帧或下一帧 |
| 点击编号或阵容卡片 | 高亮玩家并显示 XYZ，再次点击取消 |
| 轨迹、区域 | 切换最近两秒的移动轨迹与标定轮廓，轨迹遇到缺帧即停止 |

蓝色表示 CT，橙色表示 T，阵营按当前回合显示。存活玩家用编号，阵亡玩家用叉号。人数旁的问号表示状态缺失。播放器取不晚于当前时间的最近帧，超过一个采样间隔就隐藏旧位置。详见[语音与核对规则](09-replay-verification.md)。

## 地图来源、许可与边界

[战术图](../frontend/dust2.svg)为本项目手绘 SVG，参考 [Awpy 公开 ESEA Dust II 测试录像](https://github.com/pnxenopoulos/awpy-fixtures/releases/tag/esea-de_dust2-2c5bdd12)中的匿名位置分布绘制通道。未复制 Valve 雷达贴图、游戏模型或第三方地图文件。项目内可直接使用此图，未单独授予对外再分发许可。墙体、箱子和楼梯仅供示意，不能据此判断碰撞、视线或区域。

图幅为 1100 × 1100，世界 X 向右、Y 向上。绘图使用 `u = (X + 2400) / 4` 和 `v = (3200 - Y) / 4`。点位判定使用世界坐标，Z 范围含下界、不含上界。共享边界、重叠区域与缺失坐标均保留未知。文字标记为避免遮挡有所偏移，具体范围以“区域”开关显示的轮廓为准。

地图与语音模块共同使用[沙二词典](../data/dictionaries/de_dust2/locations.json)的 25 个 ID。A大、A小、A门、A包点、中路、中门、警家、匪家和 B包点已有多边形。其余 16 个点位尚未标定，不能用附近区域代替。请独立核对相邻区域、楼层高度与叫法，按[标注规范](04-evaluation.md)盲标时隐藏地图和模型输出。

## 本地复验与导出

公开 ESEA 样例共 19 回合、18,039 帧、179,571 条玩家状态。可抽查首回合 tick 18563 到 18571 的阵亡变化、第 13 回合的换边，以及首回合 tick 18923 的 A 包点和第二回合 tick 21537 的 B 包点。地图覆盖率不能代替独立的语音或点位准确率评估。

导出时使用新的目标文件。原始文件保持不变，已有目标不会被覆盖。

```powershell
python -m src.replay outputs/rep1-check/review --export-states outputs/located-states.jsonl
python -m unittest tests.test_replay tests.test_verification
```

所有真实输出仅保存在本地私有目录。完整测试的依赖见[运行指南](../README.zh-CN.md)。
