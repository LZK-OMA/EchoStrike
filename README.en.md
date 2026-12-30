# EchoStrike · Chinese callouts and replay for CS2

[中文](README.md) · [Project report (Chinese)](report/EchoStrike.md) · [Models and tools](report/chinese-asr-methods.md#local-requirements)

EchoStrike puts team audio, Chinese captions and player movement on one timeline. Click a callout such as **A大两名** (“Two at Long A”) to hear the lead-in and follow both teams on the map. When the audio and replay clocks are aligned, you can compare the reported count with the number of opponents in that area. Opponent positions never influence the transcript.

EchoStrike currently supports **Dust II** only. The interface is in Chinese. The controls below use the labels you will see on screen.

## Try a round in the browser

Clone or extract the repository. Open PowerShell in the folder containing this README and run the following command with **Python 3.12**. The sample uses only the standard library. You can try it without CS2, a GPU or model downloads.

```powershell
python -m studio.offline --sample
```

The command generates a fictional round and opens the offline match library. If the browser stays closed, open the address printed in the terminal (normally [127.0.0.1:8876](http://127.0.0.1:8876/)). Keep the terminal open while watching. Press **Ctrl+C** there to stop the server.

1. Select **进入复盘** (Open replay) or click a bar in the round chart.
2. Click **A大两名** in the caption list. Playback starts two seconds before the callout. Listen for a test tone and watch the markers move.
3. Turn on **轨迹** (Trails) and **区域** (Regions) to see recent movements and location boundaries. The viewer can draw these boundaries without a local radar image. In this example the callout reports two opponents, but the area is empty when the speaker calls. The viewer flags the mismatch.

![The replay viewer showing the fictional Dust II round](report/figures/studio-sample.png)

The [sample generator](examples/replay/build_sample.py) uses scripted movements, two preset captions and synthetic tones. It demonstrates playback without running speech recognition.

## Review saved matches

If you already have prepared offline replay folders, place them under `replays/` in the project root and run the following command. This mode reads existing results without loading speech models. The public repository includes no recorded matches.

```powershell
python -m studio.offline
```

The offline library is read-only. It rejects new recordings and shows only complete replay folders. Keep the original match ID as the folder name. See the [saved replay layout](docs/本地使用说明.md#查看离线存档) for the required files. Run `python -m studio.offline --check` to check the index. Add `--no-browser` to either launch command to print the URL without opening it. If port 8876 is busy, use the URL printed in the terminal.

Use **报点提醒** to filter for callouts and **原文** to see the original transcript alongside any corrections. **连播** continues into the next round. **未校时** means audio timing is unverified, so the opponent count is unknown.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| ← / → | Seek five seconds |
| `,` / `.` | Step one frame back or forward |
| N | Jump to the next callout |
| M | Mute or restore audio |

## Open the full match library on Windows

The Windows launcher opens a separate library for importing demos. An empty library (**还没有比赛**) is expected on a fresh clone. The generated sample stays in the offline viewer.

On Windows x64, create a virtual environment once with Python 3.12.

```powershell
python -m venv .venv
```

Double-click [启动网页.vbs](启动网页.vbs) to open [127.0.0.1:8866](http://127.0.0.1:8866/). The launcher checks `data/local/python/` first, then `.venv/`. If Windows blocks VBScript, run the following command and open the URL it prints.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m studio --ensure
```

The server keeps running after you close the browser. To stop it, pause recognition, wait for active tasks to finish and choose **使用说明 → 退出本地服务 → 确认退出** (Help → Stop local server → Confirm).

## Analyze a new demo

**New recordings require the project's separately trained weights.** The public repository and upstream model downloads omit these files. If you do not have them, you can still use the sample, browse the library and play prepared replays.

The recognition pipeline uses an NVIDIA GPU with BF16 support and a compatible driver. Install the project dependencies into the virtual environment created above.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r experiments\requirements-domain.txt
```

Follow the [model and tool links](report/chinese-asr-methods.md#local-requirements) to prepare the files below. EchoStrike reads these files locally.

| Path relative to the repository | What you need |
| --- | --- |
| `models/domain/` | The project’s `profile.json` and ten matching `.safetensors` files |
| `models/whisper/` | `tiny.pt`, `base.pt`, `small.pt`, `medium.pt`, `large-v3-turbo.pt` |
| `models/Qwen3-ASR-0.6B/` and `models/Qwen3-ASR-1.7B/` | Weights, configuration and tokenizer files for each model, with original filenames |
| `models/sensevoice-2024/` | `model.int8.onnx` and `tokens.txt` |
| `data/local/tools/csgove/` | `csgove.exe`, `opus.dll`, `tier0.dll`, `vaudio_celt.dll` |

1. Restart the full library. Check [local resources](http://127.0.0.1:8866/api/resources) for missing files and packages. An empty `missing` list passes this initial check. The recognition worker also checks the weights and GPU at runtime.
2. Choose **选择文件** (Choose file) and select a demo you have permission to process. Use a single `.dem` or an unencrypted ZIP containing exactly one `.dem`. The upload limit is 1 GiB and the extracted demo limit is 2 GiB.
3. Open the replay when the map is ready. Audio and captions appear as processing finishes. **优先识别** prioritizes a round after the current batch.

The server listens on the local machine. Imported matches, voice clips and transcripts are stored in `outputs/studio/matches/`. Keep that folder and `replays/` private. Check cloud sync settings before processing recordings.

## Standalone sample player

For the original single-round viewer, run both commands once. The first requires a new output folder. On subsequent visits, run only the second command.

```powershell
python -B -m examples.replay.build_sample outputs/replay-sample --with-audio
python -B -m src.multiasr.review outputs/replay-sample
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) and click the first caption. The player should start at 4.2 seconds and the tone should sound at 6.2 seconds. Press **Ctrl+C** in the terminal to stop the player.
