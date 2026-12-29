# EchoStrike

**English** · [简体中文](README.zh-CN.md)

EchoStrike replays a CS2 Dust II match alongside Mandarin team communications. Select a caption to review the two seconds before a callout, compare the original transcript with its correction, and check how many opponents were alive in the reported area.

The viewer runs locally. Its controls and captions are in Chinese. The language links switch this guide.

## Try a replay in two commands

Run from the repository root in PowerShell with Python 3.12. The synthetic demo uses only the standard library. It includes a 16-second round, scripted captions and two test tones. No CS2 installation, model or GPU is required.

~~~powershell
python -m examples.replay.build_sample outputs/replay-sample --with-audio
python -m src.replay outputs/replay-sample
~~~

Open [127.0.0.1:8765](http://127.0.0.1:8765/) in Chrome. Click the first caption **A大两名**. The map starts at 4.2 s, the clip starts at 6.0 s and the tone begins at 6.2 s. The demo is intentionally uncalibrated. **未校时** means callout verification is disabled.

Press Ctrl+C in the terminal to stop. To reopen the same replay, run only the second command. Generators require a new output directory to protect previous exports.

**To check a known result**, run `python -m src.replay examples/replay` after stopping the first server. The first caption should show two opponents at Long A and a matching count. This fixture contains one frame and no audio, so the two-second range and listening are unavailable.

| Viewer action | Control |
|---|---|
| Play or pause | Space or the central button |
| Jump 5 seconds or step one frame | Left / Right or comma / period |
| Jump to the start or end | Home / End |
| Change speed or mute all voices | 播放速度 / 静音 |
| Inspect a player, show trails or show regions | Player number / 轨迹 / 区域 |

## Replay your own match

Use a Dust II `.dem` or a ZIP containing one DEMO that you have permission to process. Keep recordings, raw transcripts, coordinates and identity mappings private. This example uses a local directory outside the repository. Adjust the input path to your machine.

~~~powershell
$env:PYTHONUTF8 = '1'
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-replay.txt
$private = Join-Path $env:LOCALAPPDATA 'EchoStrike'
$demo = Join-Path $private 'match.dem'
$replay = Join-Path $private 'm01'
& $py -m src.demo_parser $demo --match-id m01 --output $replay
& $py -m src.replay $replay
~~~

The parser writes `match.json`, `states.jsonl`, `checks.json` and a private roster. The map works without audio. Stop the viewer before continuing in the same PowerShell session.

## Add Mandarin speech recognition

Install the appropriate PyTorch 2.6.0 build for your CPU or GPU, then install the ASR dependencies. Prepare a trusted multilingual Whisper checkpoint at `$private\models\small.pt`. For audio embedded in the DEMO, unpack [csgo-voice-extractor v3.1.7](https://github.com/akiver/csgo-voice-extractor/releases/tag/v3.1.7) to `$private\tools` with its codec libraries.

**Timing matters.** DEMO exports start unverified. For verified counts, measure four corresponding events on the recording and replay timelines and save the result of [calibrate_sync](docs/09-replay-verification.md#校时) as `match.json`’s `sync` field **before** ASR export. If you use the linked calibration example, pass its new file to ASR with `--match "$replay\match-synced.json"` instead of the original manifest below. Without anchors you can still replay captions. Never mark a real match verified by hand.

~~~powershell
& $py -m pip install -r requirements-asr.txt
$voice = Join-Path $private 'm01-alpha-r01'
& $py -m src.asr --match "$replay\match.json" --team alpha --round 1 `
  --demo $demo --roster "$replay\private\roster.json" `
  --extractor "$private\tools\csgove.exe" --model "$private\models\small.pt" `
  --map-prompt --correct --calls --output $voice
if ($LASTEXITCODE -ne 0) { throw 'ASR export failed' }
Copy-Item -LiteralPath "$replay\states.jsonl" -Destination $voice
& $py -m src.replay $voice
~~~

The ASR export contains its own match manifest, captions and audio. Copying the states from the **same match** completes the viewer directory. Only the selected team and round have speech. For pre-extracted full-length WAV tracks named by alias, replace the three input options `--demo`, `--roster` and `--extractor` with `--tracks "$private\tracks"`. Preserve silence. Add `--device cpu` to force CPU decoding.

## Interpret results

The viewer counts living opponents at the latest valid frame at or before speech onset. It reports the minimum and maximum separately over the preceding two seconds. A missing window can still leave a valid current count. An unknown onset, ambiguous boundary, absent player or unverified timing can prevent a verdict.

The [shared Dust II dictionary](data/dictionaries/de_dust2/locations.json) has 29 locations in v1.3. Nine have mapped regions. A player outside all named areas can still be excluded from a known target using XYZ. Unmapped targets remain unknown.

An enemy call with no exact count means **at least one**. Replay checks this lower bound separately. See the [ASR-4 experiment guide](docs/10-asr4-experiments.md) and [development results](report/asr4-development.md).

The [English report](report/EchoStrike.md) covers the system, development evaluation and limitations. See the [report build and evaluation guide](report/README.md) for the PDF and the separate held-out procedure.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Port in use | Append `--port 8766` to the viewer command and open [port 8766](http://127.0.0.1:8766/). |
| 缺少音频 or 无法试听 | Check the clip path relative to the replay directory, the mute button and browser audio permissions. |
| No captions | Select the exported round and check that `utterances.jsonl` is beside `match.json` and `states.jsonl`. |
| Model fails to load | Compare `Get-FileHash "$private\models\small.pt" -Algorithm SHA256` with the trusted publisher’s checksum. Replace incomplete weights before retrying in a new output directory. |
| Output directory exists | Reuse it with the viewer or choose a new name for the next export. |

## Run tests

The first command exercises the viewer and verification code without external packages. The full Python suite also includes the parser, ASR and experiment tests.

~~~powershell
python -m unittest tests.test_replay tests.test_verification
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-replay.txt -r experiments/requirements.txt pytest
& $py -m pytest -q
~~~

Optional browser regression test with Node.js 22 and Chrome installed, using the local Python on your PATH.

~~~powershell
npm install --prefix outputs/browser-tests playwright-core
$env:NODE_PATH = (Resolve-Path outputs/browser-tests/node_modules).Path
node tests/browser_replay.cjs
~~~

[Data contracts](docs/03-interfaces.md) · [DEMO export](docs/06-demo-parser.md) · [Speech pipeline](docs/05-asr-baseline.md) · [Map controls](docs/07-replay.md) · [Callout verification](docs/09-replay-verification.md)
