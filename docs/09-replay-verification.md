# REP-3 · 字幕、音频与地图核对

REP-3 在 REP-2 viewer 中读取同一回放目录下的 utterances.jsonl。播放器不改写 ASR 输出，原文保存在 raw_text，纠错文本保存在 text，结构化报点保存在 calls。

## 运行

设置 PYTHONUTF8=1 后运行 python -m src.replay outputs/replay-sample，然后打开 http://127.0.0.1:8765/。

点击字幕后，地图跳到 onset_ms - 2000，并将对应片段音频从 start_ms 开始播放。音频时间已经是 ASR 导出的回放时间，播放器不会再次叠加 sync.offset_ms。音频文件缺失时仍显示字幕和核对结果。

## 核对规则

- 每个报点使用同一回合中不晚于 onset_ms 的最近状态帧。
- 最近帧与开口时间相差超过 sample_ms 时显示无法验证。
- 说话人所在队伍由匿名成员清单确定，只统计另一队的存活玩家。
- 当前人数是开口帧中目标区域内的不同存活玩家数。
- 前两秒范围按每一帧分别计算，输出最小值和最大值。
- 缺失玩家、缺失帧、未校时、未知说话人或未标定区域都返回未知，不当作死亡或零人。
- 未报告人数时只核对位置，不评价人数。

接口提供以下本地 JSON 路由。

| 路由 | 用途 |
|---|---|
| /api/round/<round>/utterances | 原文、纠错文本和 calls |
| /api/round/<round>/verification | 每个报点的当前人数、两秒范围和未知原因 |
| /audio/<relative-path> | 只提供出现在字幕文件中且位于回放目录内的音频 |

## 校时

src.replay.verification.calibrate_sync 接收四个锚点。前三个锚点的 replay_ms - audio_ms 中位数作为偏移，第四个锚点只用于独立验证。四个绝对误差都小于 1000 ms 时才返回 verified: true。校时未通过时，报点核对保持未知。

当前仓库只包含合成联调样例，没有真实录音或人工盲标数据。真实比赛目录和原声必须留在本地私有目录。
