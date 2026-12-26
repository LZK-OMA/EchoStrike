# REP-3 · 字幕、音频与地图核对

REP-3 在 REP-2 viewer 中读取同一回放目录下的 utterances.jsonl。播放器不改写 ASR 输出，原文保存在 raw_text，纠错文本保存在 text，结构化报点保存在 calls。

## 运行

设置 PYTHONUTF8=1 后运行 python -m src.replay outputs/replay-sample，然后打开 http://127.0.0.1:8765/。

点击字幕后，地图从 `max(回合起点, onset_ms - 2000)` 开始播放，到 `start_ms` 才播放片段。开口时间为空时从片段起点播放，保留字幕并跳过核对。播放器不会再次叠加 `sync.offset_ms`。重叠片段可同时播放，暂停、跳转、静音、倍速和换回合由播放器统一控制。缺失音频时字幕旁提示无法试听。

## 核对规则

- 每个报点使用同一回合中不晚于 onset_ms 的最近状态帧。
- 最近帧与开口时间相差超过 sample_ms 时显示无法验证。
- 说话人所在队伍由匿名成员清单确定，只统计另一队的存活玩家。
- 当前人数是开口帧中目标区域内的不同存活玩家数。
- 前两秒范围按每一帧分别计算，输出最小值和最大值。
- 缺失玩家、缺失帧、未校时、未知说话人或未标定区域都返回未知，不当作死亡或零人。
- 如果玩家没有匹配到已知点位，但 XYZ 明确在目标区域外，该玩家不计入目标人数。落在目标边界、存在重叠歧义或缺少坐标时仍然无法判断。
- 两秒窗口不完整时，单独显示可靠的开口帧人数和位置结论，窗口范围保持未知。
- 确认有敌人但未报确切人数时，`reported_count` 和 `count_match` 保持为空。`reported_min_count` 为 1，`minimum_match` 表示当前人数是否达到下限。无法核实时保留未知。明确报人数时按确切数值核对。

接口提供以下本地 JSON 路由。

| 路由 | 用途 |
|---|---|
| /api/round/<round>/utterances | 原文、纠错文本和 calls |
| /api/round/<round>/verification | 每个报点的当前人数、两秒范围、未知原因及片段是否可用（audio_available） |
| /audio/<relative-path> | 只提供出现在字幕文件中且位于回放目录内的音频 |

## 校时

src.replay.verification.calibrate_sync 接收四个锚点。前三个锚点的 replay_ms - audio_ms 中位数作为偏移，第四个锚点只用于独立验证。四个绝对误差都小于 1000 ms 时才返回 verified: true。校时未通过时，报点核对保持未知。

如需在真实比赛上校时，先将四个测量值按前、中、后、独立复核的顺序写入私有目录中的 `anchors.json`。文件是一个有四个对象的 JSON 数组，每个对象包含整轨时间 `audio_ms` 与对应的录像时间 `replay_ms`，单位为整数毫秒。不要将回合倒计时当作录像时间。

以下 PowerShell 命令沿用 [运行指南](../README.zh-CN.md) 中的路径变量。它会生成新的清单，原始清单保持不变。

```powershell
@'
import json
import sys
from pathlib import Path
from src.replay.verification import calibrate_sync

folder, anchors = map(Path, sys.argv[1:])
match = json.loads((folder / "match.json").read_text(encoding="utf-8-sig"))
sync = calibrate_sync(json.loads(anchors.read_text(encoding="utf-8-sig")))
print("Offset and residuals (ms)", sync["offset_ms"], sync["errors_ms"])
if not sync["verified"]:
    raise SystemExit("Check the anchors before exporting ASR.")
match["sync"] = sync
with (folder / "match-synced.json").open("x", encoding="utf-8") as out:
    json.dump(match, out, indent=2)
'@ | & $py - $replay "$private\anchors.json"
```

成功后，将语音导出命令的 `--match` 参数改为 `"$replay\match-synced.json"`，选择新输出目录并重新导出。切勿对已有字幕再次叠加偏移。

当前仓库只包含合成联调样例，没有真实录音或人工盲标数据。真实比赛目录和原声必须留在本地私有目录。
