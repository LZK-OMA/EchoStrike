# Reproducing the Chinese ASR development comparison

The comparison uses only Dust II batches 01, 02 and 04. The development decoder checks the manifest, skips the pilot and enforces the original clip hashes. It has no test switch. Only the [official runner](README.md) combines the original Whisper study with the fixed three-source candidate on held-out data.

## Why compare Chinese models?

- The [Qwen3-ASR technical report, Table 3](https://arxiv.org/html/2601.21337v1#S4.T3) reports WenetSpeech meeting errors of 6.88% and 5.88% for 0.6B and 1.7B, versus 19.11% for Whisper large-v3. That Whisper model differs from the Turbo checkpoint used here.
- In the [VoxNexus preprint, Table 9](https://arxiv.org/html/2612.14803v2), the conversational Mandarin / code-switching CERs are 35.90% / 42.47% for Whisper large-v3-turbo, 14.98% / 9.00% for Qwen3-ASR 0.6B, 13.85% / 7.51% for 1.7B and 15.88% / 8.47% for Fun-ASR-Nano-2512. FireRedASR2-AED also merits a future comparison at 11.11% / 6.93%. Code-switching here refers to mixing languages. These corpora do not measure CS2 report recovery.
- The [official Qwen example](https://github.com/QwenLM/Qwen3-ASR/blob/main/examples/example_qwen3_asr_transformers.py) supports a space-separated context. A [community report](https://github.com/QwenLM/Qwen3-ASR/issues/186) describes errors with hotwords. Other projects [retrieve a shorter list from a first pass](https://github.com/Xiaoxx18/qwen3_asr_context_deploy). See also [two-stage hotword retrieval](https://arxiv.org/abs/2512.21828). For our small vocabulary, the first experiment uses fixed lists and retries suspect captions without a list.
- The [NIST ROVER paper](https://www.nist.gov/publications/post-processing-system-yield-reduced-word-error-rates-recognizer-output-voting-error) motivates testing combinations of recognizers. EchoStrike chooses a **whole** caption. It never combines a location from one caption with a number from another. The selector does not implement word-level ROVER.

## Local requirements

Use Python 3.12 on Windows and install the optional [experiment requirements](../experiments/requirements-chinese.txt) in a separate environment with CUDA PyTorch. Only the Transformers inference path is needed for Qwen. The tested local setup used a minimal set of wheels for that path and reused the existing audio and PyTorch dependencies. No forced alignment, vLLM, online API, external language model or fine-tuning is used.

Under `outputs/ASR4-Dust2/models`, keep each checkpoint in its own directory. Download the tokenizer, processor, generation settings, chat template, configuration, weight index where applicable and all safetensors files. Keep the original filenames. The runner checks the weights against SHA-256 digests. Do not distribute the weights with the project.

| Directory | Source | Inference |
|---|---|---|
| `Qwen3-ASR-0.6B` | [Qwen 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), Apache 2.0 | BF16, local Transformers |
| `Qwen3-ASR-1.7B` | [Qwen 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), Apache 2.0 | BF16, local Transformers |
| `sensevoice-2024` | [SenseVoiceSmall from FunAudioLLM](https://github.com/QwenAudio/SenseVoice#license), [sherpa-onnx export of 2024-07-17](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) | `model.int8.onnx` and `tokens.txt`, CPU, four threads, Chinese, inverse text normalization off |

The Qwen files were obtained from the official Qwen repositories on ModelScope. The [SenseVoiceSmall model license](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/MODEL_LICENSE.md) covers the weights. The ONNX files obtained via [ModelScope](https://www.modelscope.cn/models/burgess123/sherpa-onnx-SenseVoice-Small-onnx) matched the upstream export. Model downloads involve no player data.

## Decode and score

Run in the repository root. The files in the example use a new output directory. The original run is under `runs/dev-cn1`. Each decoder warms up on the same first waveform and performs one timed pass. Qwen receives a list of independent mono 16 kHz waveforms with separate prompts, Chinese selected and a 96-token maximum per clip. Model runtime includes decoding and any requested retries. Wall times depend on batch size, concurrent system load and device. The historical Whisper passes used batch size one.

~~~powershell
$root = 'outputs/ASR4-Dust2'
$work = "$root/runs/dev-cn-reproduction"
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
python -B -m experiments.asr4_challenger --dataset "$root/dataset" --model Qwen3-ASR-0.6B --directory "$root/models/Qwen3-ASR-0.6B" --variants plain terms map team guard-terms --batch-size 12 --output "$work/cache"
if ($LASTEXITCODE) { throw 'Qwen 0.6B failed' }
python -B -m experiments.asr4_challenger --dataset "$root/dataset" --model Qwen3-ASR-1.7B --directory "$root/models/Qwen3-ASR-1.7B" --variants plain guard-terms guard-team --batch-size 12 --output "$work/cache"
if ($LASTEXITCODE) { throw 'Qwen 1.7B failed' }
python -B -m experiments.asr4_challenger --dataset "$root/dataset" --model SenseVoiceSmall-int8 --directory "$root/models/sensevoice-2024" --batch-size 1 --output "$work/cache"
if ($LASTEXITCODE) { throw 'SenseVoice failed' }
$caches = (Get-ChildItem -LiteralPath "$work/cache" -Filter '*.json' -File | Sort-Object Name).FullName
python -B -m experiments.asr4_challenger_score --dev "$root/runs/dev-v4" --caches $caches --candidate --output "$work/report"
~~~

The context variants use a blank prompt (`plain`), the Whisper map sentence (`map`), the 29 canonical names separated by spaces (`terms`) or the names plus aliases and game vocabulary (`team`). A `guard-` prefix requests one unprompted retry when alphanumeric length exceeds max(24, 12 per second) or when five or more distinct map locations appear. Retrying changes the padded batch. The real retry pass supplies the reported results.

Raw rows use the existing parser. Corrected rows add the existing phonetic correction. Candidate rows keep the corrected text and apply additional rules to interpret spoken warnings. These include preposed numbers, movement phrases and near-homophones of the word for a sniper rifle. We require additional evidence for weak near-homophones. A weapon warning indicates at least one enemy with no exact count. A bare name alone does not consistently indicate an enemy.

`results.md`, `conditions.csv` and `summary.json` contain aggregate metrics. Keep the caches, model outputs and any viewer exports private. The comparison checks the eight original Whisper prediction files, reference digest, clip identity, order, duration, timing and model configuration. A leave-one-round-out check describes sensitivity to a single round. The candidate rules were developed using the full development set. These checks are not independent validation.

## Select complete captions

The [results](asr4-chinese-models.md) distinguish a single transcription from a combination of several outputs. The following commands reuse development predictions. They do not start a GPU pass. Each row adds one recognizer or one context variant to the preceding row in the specified order. The first two inputs in the recommended order also reproduce the two-Qwen comparison. Only the last row of each run is exported to the private predictions file.

~~~powershell
$dev = "$root/runs/dev-v4"
$order = @('Qwen3-ASR-1.7B-guard-team','Qwen3-ASR-0.6B-guard-terms','Whisper-small-E')
python -B -m experiments.asr4_select --dev $dev --cache "$work/cache" --order $order --output "$work/recommended" --predictions "$work/private/recommended.jsonl"
if ($LASTEXITCODE) { throw 'Caption selection failed' }
$extra = @('Qwen3-ASR-1.7B-guard-terms','Qwen3-ASR-0.6B-guard-terms','Qwen3-ASR-1.7B-guard-team','Whisper-small-E','Qwen3-ASR-0.6B-team','Qwen3-ASR-0.6B-map')
python -B -m experiments.asr4_select --dev $dev --cache "$work/cache" --order $extra --output "$work/extended" --predictions "$work/private/extended.jsonl"
python -B -m experiments.asr4_replay --dataset "$root/dataset" --replay "$root/replay" --predictions "$work/private/recommended.jsonl" --round 7 --output "$work/replay-r07"
python -B -m src.replay "$work/replay-r07"
~~~

The viewer should load 20 captions and 726 frames in development round 7. Clock verification remains disabled for this match. Stop the viewer with Ctrl+C. The selection function takes only predicted strings, clip duration and a corrector. Scoring joins the chosen captions to human labels by clip identity. An export records the chosen source, raw text, corrected text, location and optional count. Collecting multiple hypotheses increases inference work even where the first caption is retained.

Run the synthetic regression tests without downloading the new model weights.

~~~powershell
python -B -m unittest experiments.test_asr4_challenger experiments.test_asr4_challenger_score experiments.test_asr4_candidates experiments.test_asr4_select
~~~
