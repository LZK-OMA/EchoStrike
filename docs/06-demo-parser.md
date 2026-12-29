# REP-1 · 沙二录像导出与人工审核

从仓库根目录运行。Python 3.12 和 demoparser2 0.42.2 已在 Windows 上验证。只需解析录像，无需安装 CS2、Whisper 或显卡驱动。

## 导出一场比赛

首次使用时创建虚拟环境并安装依赖。已有环境可以跳过前两条命令。

~~~powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-replay.txt
$env:PYTHONUTF8 = '1'
$python = './.venv/Scripts/python.exe'
& $python -m unittest discover -s tests -v
~~~

将输入路径换成你获准使用的沙二录像。支持单份 .dem 或只含一份 .dem 的 ZIP。每次使用新的输出目录，程序拒绝覆盖已有数据。

~~~powershell
$source = Join-Path $env:LOCALAPPDATA 'EchoStrike/match.zip'
$out = 'outputs/m01'
& $python -m src.demo_parser $source --match-id m01 --output $out
~~~

| 输出 | 用途 |
|---|---|
| `match.json` | 供语音侧和复盘侧共用的比赛编号、固定队伍、回合边界、采样间隔和校时状态 |
| `states.jsonl` | 每名玩家每个采样点一行，依次按回合和 tick 排列。点位几何标定由 REP-2 完成，当前 location 为 null |
| `checks.json` | 逐回合帧数、记录数、缺失区间、估算的边界 tick、死亡和换边抽查样本 |
| `private/roster.json` | 匿名 ID 到 SteamID64 字符串的对照，仅供本地匹配分轨，禁止公开 |

真实录像、坐标表和身份映射均留在本地。公开联调用 [虚构比赛](../examples/replay/match.json) 和 [四人状态帧](../examples/replay/states.jsonl)。这组数据对应 [接口文档](03-interfaces.md) 第 3 回合的示例，特意设置为已校时且已有点位。185400 ms 时，A 大两名存活的 T 是 p06 和 p07，死亡的 p08 不计数。

## 时间与匿名编号约定

- 回放起点为 tick 0。每帧时间为 `round((game_time - game_time_at_tick_0) * 1000)` 毫秒，保留录像时钟中的暂停。用相隔 8 tick 的实测时间差中位数估计采样间隔。缺少起点或时间倒退时停止导出。
- 跳过热身，从完整正式回合开始连续编号。每回合从开始 tick 起每 8 tick 取样，另补冻结结束和回合结束，重复 tick 只取一次。回合音频按左闭右开区间切片，结束 tick 的快照保留用于检查。首个正式回合可能从非零毫秒开始。
- 只保留 T 和 CT 玩家，排除教练。首回合最先观测到的 CT 成员归 alpha，T 成员归 bravo。分别按 SteamID64 升序分配 p01、p02 等匿名编号，先 alpha 后 bravo。后续换边只更新 side。当前版本要求固定阵容，出现无法匹配的替补或无有效身份的玩家时停止导出。
- 语音侧对同一份录像使用 `--match <输出目录>/match.json --roster <输出目录>/private/roster.json`。不要自行重新编号。默认 `sync.verified=false`，偏移为 0。REP-3 校时通过前只预览，不能据此判定真实报点是否正确。

## 人工审核

将 $out 指向一次成功导出的目录，依次检查以下内容。

~~~powershell
$m = Get-Content -Raw -Encoding UTF8 "$out/match.json" | ConvertFrom-Json
$c = Get-Content -Raw -Encoding UTF8 "$out/checks.json" | ConvertFrom-Json
$m.teams
$m.rounds | Format-Table
$m.sync
$c.rounds | Format-Table round,expected_frames,frames,records,incomplete_frames,missing_frames
$c.rounds[0].gaps | Format-Table
$c.examples.death | Format-Table
$c.examples.side_switch | Format-Table
Get-Content "$out/states.jsonl" -First 10
~~~

1. 核对队伍名单不重复，回合时间随录像递增。抽看状态行中的 XYZ、血量、存活、阵营、匿名 ID 和原始 tick。确认没有玩家昵称或真实 ID。
2. 检查首回合。使用[预实验原片](archive/02-feasibility.md)时，预期 tick 0 开始，1182 冻结结束，7811 回合结束，共 979 帧、9790 条状态。自动测试使用相同 tick 和模拟玩家验证采样规则。其他录像以实际结果为准。
3. 查看 gaps 中的缺失编号和 tick 范围。incomplete_frames 包含整帧缺失，missing_frames 仅统计整帧缺失。若 estimated_boundary_ticks 非空，应在录像中复核这些回合边界。缺失状态不会补为死亡。
4. 查找 examples.death 中同一编号从存活到死亡的相邻样本，再看 examples.side_switch 中同一编号在换边前后的阵营。可在 CS2 回放中跳到记录的 tick 附近逐帧核对。若没有对应事件，相关样例为空缺。
5. 在 Git 中检查 `git status --short --untracked-files=all`。确认只包含源码、依赖说明、文档、测试和虚构样例，真实输出目录应被忽略。

## 独立沙二录像复验

使用 [Awpy 的 ESEA Dust II 测试录像](https://github.com/pnxenopoulos/awpy-fixtures/releases/tag/esea-de_dust2-2c5bdd12)，按其公开清单核对 SHA-256。直接读取和单录像 ZIP 的四份输出逐字节一致。

| 项目 | 实测结果 |
|---|---|
| 正式比赛 | 19 回合，10 名玩家，18039 帧，179571 条记录 |
| 时间 | 实测 64 tick/s，采样间隔 125 ms，首回合从 tick 9627 开始 |
| 首回合 | 1202 帧，11201 条记录。tick 9627 到 16171 共 819 帧缺少 p08 的有效状态，整帧缺失 0 次 |
| 死亡 | p08 在 tick 18563 存活，18571 已死亡。原始 player_death 事件在 tick 18570 |
| 换边 | p01 在第 12 回合 tick 104747 为 CT，第 13 回合 tick 105291 为 T |
