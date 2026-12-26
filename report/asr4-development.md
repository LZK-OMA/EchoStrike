# ASR-4 · Dust II development results

**Provisional choice for playback — Whisper small with the map prompt, selective retry and phonetic correction (E).** It recovered 17 of 86 enemy locations at 51.14% character error rate (CER). In the same configuration, large-v3-turbo recovered 11 at 58.80% CER. Even the preferred configuration missed 69 reports. Human review remains important, especially for short warnings without an exact count.

## Evaluation set

One annotator transcribed clips from one match without access to recognition output or enemy positions. The working copy incorporates team terminology and 40 structural label adjustments. Transcripts and acceptance statuses were preserved. The results below describe the dev-v2 snapshot before the remaining 29 priority checks. No inter-annotator agreement was measured.

- Batches 01, 02 and 04 cover 435 clips, 15 rounds, 10 speakers and 556.998 seconds. The exposed first-round pilot is separate. The 221 clips in batches 03 and 05 are held out. Speakers and recording conditions can recur across rounds.
- 393 accepted clips cover 510.326 seconds and 2,284 normalized reference characters. There are 136 clips under one second and 97 with estimated teammate overlap. We excluded 27 pending and 15 rejected clips from quality metrics, keeping all 435 for timing.
- 223 accepted clips mention a location. Of these, 78 contain 86 positive enemy calls. The other 315 accepted clips have no positive call. Calls are matched one-to-one by location within each clip. Exact count accuracy also requires the right location.
- 40 calls specify an exact number. The remaining 46 imply at least one enemy. For example, “沙地一把狙” warns of an enemy sniper at Sand. The classifier counts weapons. The replay checks for at least one opponent and leaves the exact comparison unset.

## Independent clips

A uses no prompt. B adds the fixed 29-name map prompt. C and D apply the same phonetic corrector to A and B, respectively. E is an exploratory extension of D motivated by long repetitions observed on this development set. If the prompted text has more than the larger of 24 alphanumeric characters and 12 per second, the decoder retries the same waveform once without the prompt before correction. See the [reproduction guide](../docs/10-asr4-experiments.md).

All rows have zero false positive locations and zero alarms in the 315 negative clips. Precision is therefore 100% on the few predictions made. Location recall is TP divided by 86. Joint hits are out of 40. CER is the total edit count divided by 2,284. Deltas are percentage points against A for the same model.

| Model | Group | TP / FN | Recall | F1 | Δ F1 | Joint hits | Edits | CER | Δ CER | RTF |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | A | 2 / 84 | 2.33% | 4.55% | 0.00 | 1 | 1653 | 72.37% | 0.00 | 0.423 |
| Small | B | 16 / 70 | 18.60% | 31.37% | +26.83 | 14 | 2142 | 93.78% | +21.41 | 0.355 |
| Small | C | 5 / 81 | 5.81% | 10.99% | +6.44 | 4 | 1653 | 72.37% | 0.00 | 0.423 |
| Small | D | 17 / 69 | 19.77% | 33.01% | +28.46 | 15 | 2142 | 93.78% | +21.41 | 0.356 |
| Small | E | 17 / 69 | 19.77% | 33.01% | +28.46 | 15 | 1168 | 51.14% | -21.23 | 0.476 |
| Medium | A | 1 / 85 | 1.16% | 2.30% | 0.00 | 1 | 1523 | 66.68% | 0.00 | 0.648 |
| Medium | C | 6 / 80 | 6.98% | 13.04% | +10.74 | 5 | 1520 | 66.55% | -0.13 | 0.648 |
| Turbo | A | 1 / 85 | 1.16% | 2.30% | 0.00 | 1 | 1429 | 62.57% | 0.00 | 0.245 |
| Turbo | B | 9 / 77 | 10.47% | 18.95% | +16.65 | 7 | 4868 | 213.13% | +150.57 | 0.357 |
| Turbo | C | 3 / 83 | 3.49% | 6.74% | +4.44 | 3 | 1428 | 62.52% | -0.04 | 0.245 |
| Turbo | D | 11 / 75 | 12.79% | 22.68% | +20.38 | 9 | 4868 | 213.13% | +150.57 | 0.357 |
| Turbo | E | 11 / 75 | 12.79% | 22.68% | +20.38 | 9 | 1343 | 58.80% | -3.77 | — |

Small E recovered 15 of 40 locations with explicit counts and 2 of 46 with only a lower bound. The corresponding CERs for clips with and without a location mention were 692/1,360 and 476/924. Replacing recognition with the reference transcript in a separate parser diagnostic recovered 57/86 locations (F1 79.72%) and 37/40 exact pairs. Both the acoustic transcription and the rule coverage limit recall. The diagnostic was run separately after prediction.

Prompted output sometimes repeated a short phrase hundreds of characters beyond the spoken content, making CER exceed 100%. The length rule affected 6/435 clips on small and 21/435 on turbo, including 5 and 19 accepted clips respectively. It preserved the location hits of D on both models. Medium was evaluated for A and C. Small led unprompted F1, and turbo had the lowest unprompted CER and RTF. Those two received the full prompt comparison.

## Same-speaker short windows

We recovered 26.50 seconds of original pauses between 73 short clips. The 435 clips formed 394 windows, including 32 multi-clip windows. Each member is shorter than 1.5 seconds, with gaps up to 1.5 seconds and total span up to 8 seconds. No window crosses a speaker or round boundary. Joint decoding uses word timestamps. The local runtime used Whisper's slower alignment fallback when Triton was unavailable.

All 23 multi-clip windows with every member accepted contribute to the paired window CER, including failed alignments. The two CER columns on the right use original clip IDs, falling back to independent predictions when attribution fails. The short subset has 136 clips and 415 reference characters. Arrows run from independent to merged decoding. A, B and D below retain their original settings without the E guard.

| Model / group | Multi-clip edits / 253 | Unassigned windows / 32 (clips) | All clip CER | Short clip CER | Location hits / 86 |
|---|---|---|---|---|---|
| Small A | 162 → 125 | 20 (47) | 72.37 → 71.89% | 102.65 → 100.72% | 2 → 2 |
| Medium A | 150 → 96 | 20 (48) | 66.68 → 65.37% | 68.67 → 66.99% | 1 → 4 |
| Turbo A | 136 → 102 | 8 (16) | 62.57 → 60.86% | 69.64 → 67.47% | 1 → 1 |
| Small B | 145 → 110 | 25 (57) | 93.78 → 93.13% | 65.30 → 64.58% | 16 → 18 |
| Small D | 145 → 110 | 25 (57) | 93.78 → 93.13% | 65.30 → 64.58% | 17 → 18 |
| Turbo B | 679 → 604 | 16 (35) | 213.13 → 202.36% | 405.30 → 403.37% | 9 → 10 |
| Turbo D | 679 → 604 | 16 (35) | 213.13 → 202.36% | 405.30 → 403.37% | 11 → 11 |

Small D gained one correct location with merging, but 25 of its 32 merged windows required fallback. We kept independent clips for the provisional viewer. The comparison does not establish the effect of combining E with merging.

## Measurement and limits

NVIDIA GeForce RTX 4060 Laptop GPU, Torch 2.6.0+cu124, openai-whisper 20250625, FP16, batch size 1, Mandarin, temperature zero, no transcript history. One timed pass followed warm-up. RTF includes recognition and text post-processing, excluding model load, file I/O and warm-up. C and D reuse the timing of their source caches. Direct small E decoding matched all 435 cached selections, including six retries. The unmeasured turbo E result uses cached selection. Merged runs reuse singletons, so their incremental times are unsuitable for a full-pass RTF comparison.

| Direct pass | Load (s) | Decode (s) | Peak allocated MiB |
|---|---|---|---|
| Small A | 4.36 | 235.51 | 1073.6 |
| Small B | 2.72 | 197.99 | 1097.9 |
| Small E | 2.54 | 265.08 | 1097.9 |
| Medium A | 9.01 | 360.90 | 3190.7 |
| Turbo A | 13.86 | 136.51 | 3332.7 |
| Turbo B | 11.32 | 198.94 | 3358.3 |

The local demonstration preserves the original unverified time alignment. These measurements compare speech recognition against speech labels only. A replay verdict on actual enemy presence requires independent synchronization and a calibrated target region. Nine of 29 locations currently have geometry. The held-out evaluation remains pending second-pass review and a fixed configuration.
