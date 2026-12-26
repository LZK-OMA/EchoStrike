# EchoStrike report and held-out evaluation

The [Chinese ASR comparison](asr4-chinese-models.md) is a development supplement. It covers Qwen3-ASR, SenseVoiceSmall and selection across recognizers. Its [reproduction guide](chinese-asr-methods.md) runs independently of the frozen Whisper procedure below.

The [English report](EchoStrike.md) covers the problem, related methods, replay workflow, development results, errors and limitations. Its final page is the [component appendix](component-sources.md). The [development tables](asr4-development.md) give additional counts and timings. The actual match clock remains unverified. Figure 2 uses a synthetic match.

Run all commands from the EchoStrike repository root in PowerShell. The report can be built from the checked-in files without access to recordings, model weights or labels.

## Build the HTML and PDF

The tested setup uses Python 3.12, Node.js 24, Google Chrome and fonts with Chinese coverage (Microsoft YaHei on Windows). The HTML embeds all four figures. The PDF build checks image decoding, page width and footer clearance.

~~~powershell
python -m pip install markdown-it-py==4.0.0
npm install --prefix outputs/browser-tests playwright-core@1.60.0
$env:NODE_PATH = (Resolve-Path -LiteralPath outputs/browser-tests/node_modules).Path
python -B report/render.py
~~~

Open `outputs/ASR4-Dust2/report/EchoStrike.pdf` or `EchoStrike.html`. Use `--html-only` to skip Node.js and Chrome. Edit the Markdown sources and rebuild to revise the report. Keep the page breaks aligned with the section list in [render.py](render.py).

The screenshot is already included. To recapture it, install the [correction dependencies](../requirements-asr.txt) and run `node report/capture-synthetic.cjs` before rendering. The script creates an isolated fixture, stages a homophone, checks the corrected caption and records the viewer. It calibrates only the fixture's known tones. For the standard sample with unverified timing, follow the [viewer guide](../README.md).

## Rehearse without held-out data

The experiment tools use Python 3.12 with [experiment dependencies](../experiments/requirements.txt). The original run used PyTorch 2.6.0+cu124, openai-whisper 20250625 and an NVIDIA GeForce RTX 4060 Laptop GPU. The following tests use generated labels and audio. They simulate model inference and the external extractor.

~~~powershell
python -B -m unittest experiments.test_asr4_test_run experiments.test_asr4_results
~~~

With access to the private development snapshot, rebuild the aggregate tables without decoding. This command accepts development data only. Existing different output is preserved.

~~~powershell
python -B -m experiments.asr4_results --development outputs/ASR4-Dust2/runs/dev-v4 --output outputs/ASR4-Dust2/runs/dev-rehearsal/verified-report
~~~

## Preflight for the private test

The default data root is `outputs/ASR4-Dust2`. Keep the original `dataset`, `solo`, `replay` and `runs/dev-v4` directories together. The public repository cannot recreate these private files. The program checks the digest of `runs/dev-v4/test-plan.json` and the exact bytes of its listed sources and development artifacts. Unrelated documentation changes do not invalidate the plan.

~~~powershell
python -B -m experiments.asr4_test_run
~~~

Check every value in `checks` and confirm the two paths under `selected_exports`. A missing export appears as `false`. This command checks model hashes, looks for the extractor and a candidate demo, and checks whether a fresh run directory is available. It checks export existence and size only. It does not open held-out annotations, the test manifest or audio, start inference or create a run. Execution verifies the actual demo, extractor, GPU environment and test data.

Use one full solo JSONL export per batch. Put batch 03 (54 clips) and batch 05 (167 clips) in `quality` under the data root. The runner looks for `dust2-solo-03-LZK-OMA-checked.jsonl`, then the same name with `-reviewed`, then without a suffix, then the unsuffixed file in `solo/LZK-OMA`. It uses the same order for 05. If multiple versions exist, specify the two final files explicitly with `--inputs PATH03 PATH05`. A draft JSON file is insufficient.

Override paths with `--root`, `--models` (the directory of the three named .pt files), `--small` (a separate small.pt), `--demo` and `--extractor`. Keep the same arguments for preflight and execution. With default paths the runner looks for the small checkpoint in the workspace, the larger checkpoints in the local EchoStrike model directory and the DEMO in the local demo cache.

## Execute once after blind annotation

Only start after both batches are complete and the fixed evaluation is authorized. Use the command below **once**. Adding the execution flag opens the held-out data.

~~~powershell
python -B -m experiments.asr4_test_run --execute
~~~

1. The runner locks the output location, validates the manifest, source and environment, and collects the two exports in staging. It checks coverage, batch identity, clip hashes, split, rounds and dictionary before creating `runs/test-v1`.
2. It restores pauses for adjacent short clips. It decodes A and B where planned, times the primary Small E directly and verifies that its retries match the selections from cached A and B predictions. The scorer derives C and D by correction and derives Turbo E from caches.
3. It scores 12 independent and 10 merged conditions. Only accepted clips contribute to quality. Timing includes every clip. The publisher recomputes independent metrics and measured real-time factors, checks paired baselines and denominators, and rejects incomplete results.
4. It writes `status.json` and the aggregate files below. A finished run cannot be restarted or resumed. Keep all attempted conditions, including poor results. Do not tune on these labels.

If an attempt stopped **after** the run was created, inspect `status.json` and address the failure first. Use `python -B -m experiments.asr4_test_run --execute --resume` with the same inputs. Resume verifies the plan, labels and recorded output hashes and skips completed stages. A changed input or an unrecorded partial output stops recovery for inspection. Preserve the original files and status record.

## Read the results

The three files under `runs/test-v1/report/` contain aggregate results only.

| File | Contents |
|---|---|
| `results.md` | English primary finding, denominators and both comparison tables |
| `conditions.csv` | One row per condition, subset CER, timing, memory, alignment failures and paired differences |
| `summary.json` | Machine-readable rows, split, primary configuration and annotation status totals |

Rates in the CSV use fractions. Independent differences use group A of the same model. Merged differences use the corresponding independent group. Unmeasured timing and undefined rates stay empty or N/A. The main result is independent Small E regardless of the observed ranking. Keep test and development results in separate sections when updating the paper. The runner leaves the original development PDF unchanged.

The rest of the run contains private references, timestamps and predictions. Keep those files, the source DEMO, audio, roster and annotation exports out of the submission and public repository.
