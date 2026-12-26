# ASR-4 · Dust II development results

**Selected configuration for held-out evaluation — Whisper small with the map prompt, selective retry and phonetic correction (E).** It recovered 18 of 91 enemy locations at 50.02% character error rate (CER). Under the same settings, large-v3-turbo recovered 12 at 57.68% CER. The preferred configuration missed 73 reports, particularly short warnings with no exact count.

## Evaluation set

One annotator transcribed the clips independently and reviewed all three development batches. The dev-v4 snapshot preserves the reviewed transcripts and acceptance statuses. It applies the team's interpretation of short arrival warnings such as “小道来了” (an enemy has reached Short A) when the speaker gives no sign of a friendly move. Six more clips therefore contribute a location with unknown exact count. No inter-annotator agreement was measured.

- Batches 01, 02 and 04 cover 435 clips, 15 rounds, 10 speakers and 556.998 seconds. The exposed first-round pilot is separate. The 221 clips in batches 03 and 05 are held out. Speakers and recording conditions can recur across rounds.
- 396 accepted clips cover 514.826 seconds and 2,311 normalized reference characters. There are 136 clips under one second and 97 with estimated teammate overlap. We excluded 27 pending and 12 rejected clips from quality metrics, keeping all 435 for timing.
- 226 accepted clips mention a location. Of these, 83 contain 91 positive enemy calls. The other 313 accepted clips have no positive call. Calls are matched one-to-one by location within each clip. Exact count accuracy also requires the right location.
- 39 calls specify an exact number. The remaining 52 imply at least one enemy. For example, “沙地一把狙” warns of an enemy sniper at Sand. The classifier counts weapons. The replay checks for at least one opponent and leaves the exact comparison unset.

## Independent clips

A uses no prompt. B adds the fixed 29-name map prompt. C and D apply the same phonetic corrector to A and B, respectively. E is an exploratory extension of D motivated by long repetitions observed on this development set. If the prompted text has more than the larger of 24 alphanumeric characters and 12 per second, the decoder retries the same waveform once without the prompt before correction. See the [reproduction guide](../docs/10-asr4-experiments.md).

All rows have zero false positive locations and zero alarms in the 313 negative clips. Precision is therefore 100% on the few predictions made. Location recall is TP divided by 91. Joint hits are out of 39. CER is the total edit count divided by 2,311. Deltas are percentage points against A for the same model.

| Model | Group | TP / FN | Recall | F1 | Δ F1 | Joint hits | Edits | CER | Δ CER | RTF |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | A | 2 / 89 | 2.20% | 4.30% | 0.00 | 1 | 1637 | 70.84% | 0.00 | 0.423 |
| Small | B | 17 / 74 | 18.68% | 31.48% | +27.18 | 14 | 2343 | 101.38% | +30.55 | 0.355 |
| Small | C | 5 / 86 | 5.49% | 10.42% | +6.12 | 4 | 1637 | 70.84% | 0.00 | 0.423 |
| Small | D | 18 / 73 | 19.78% | 33.03% | +28.73 | 15 | 2343 | 101.38% | +30.55 | 0.356 |
| Small | E | 18 / 73 | 19.78% | 33.03% | +28.73 | 15 | 1156 | 50.02% | -20.81 | 0.476 |
| Medium | A | 2 / 89 | 2.20% | 4.30% | 0.00 | 1 | 1509 | 65.30% | 0.00 | 0.648 |
| Medium | C | 7 / 84 | 7.69% | 14.29% | +9.98 | 5 | 1506 | 65.17% | -0.13 | 0.648 |
| Turbo | A | 2 / 89 | 2.20% | 4.30% | 0.00 | 1 | 1421 | 61.49% | 0.00 | 0.245 |
| Turbo | B | 10 / 81 | 10.99% | 19.80% | +15.50 | 7 | 5085 | 220.03% | +158.55 | 0.357 |
| Turbo | C | 4 / 87 | 4.40% | 8.42% | +4.12 | 3 | 1420 | 61.45% | -0.04 | 0.245 |
| Turbo | D | 12 / 79 | 13.19% | 23.30% | +19.00 | 9 | 5085 | 220.03% | +158.55 | 0.357 |
| Turbo | E | 12 / 79 | 13.19% | 23.30% | +19.00 | 9 | 1333 | 57.68% | -3.81 | — |

Small E recovered 15 of 39 locations with explicit counts and 3 of 52 with only a lower bound. The corresponding CERs for clips with and without a location mention were 690/1,378 and 466/933. Replacing recognition with the reference transcript in a separate parser diagnostic recovered 67/91 locations (F1 84.81%) and 36/39 exact pairs. Both the acoustic transcription and the rule coverage limit recall. The diagnostic was run separately after prediction.

Prompted output sometimes repeated a short phrase hundreds of characters beyond the spoken content, making CER exceed 100%. The length rule affected 6/435 clips on small and 21/435 on turbo, including the clips kept for reference scoring and those marked for review or exclusion. It preserved the location hits of D on both models. Medium was evaluated for A and C. All three baselines matched two locations. The prompt comparison covers small and turbo, the larger model with the lowest baseline CER and RTF.

## Same-speaker short windows

We recovered 26.50 seconds of original pauses between 73 short clips. The 435 clips formed 394 windows, including 32 multi-clip windows. Each member is shorter than 1.5 seconds, with gaps up to 1.5 seconds and total span up to 8 seconds. No window crosses a speaker or round boundary. Joint decoding uses word timestamps. The local runtime used Whisper's slower alignment fallback when Triton was unavailable.

All 23 multi-clip windows with every member accepted contribute to the paired window CER, including failed alignments. The two CER columns on the right use original clip IDs, falling back to independent predictions when attribution fails. The short subset has 136 clips and 414 reference characters. Arrows run from independent to merged decoding. A through D below retain their original settings without the E guard.

| Model / group | Multi-clip edits / 253 | Unassigned windows / 32 (clips) | All clip CER | Short clip CER | Location hits / 91 |
|---|---|---|---|---|---|
| Medium A | 150 → 96 | 20 (48) | 65.30 → 64.00% | 68.60 → 66.91% | 2 → 5 |
| Medium C | 150 → 96 | 20 (48) | 65.17 → 63.87% | 68.60 → 66.91% | 7 → 10 |
| Small A | 162 → 125 | 20 (47) | 70.84 → 70.36% | 102.66 → 100.72% | 2 → 2 |
| Small B | 145 → 110 | 25 (57) | 101.38 → 100.74% | 65.22 → 64.49% | 17 → 19 |
| Small C | 162 → 125 | 20 (47) | 70.84 → 70.36% | 102.66 → 100.72% | 5 → 5 |
| Small D | 145 → 110 | 25 (57) | 101.38 → 100.74% | 65.22 → 64.49% | 18 → 19 |
| Turbo A | 136 → 102 | 8 (16) | 61.49 → 59.93% | 69.08 → 66.91% | 2 → 1 |
| Turbo B | 679 → 604 | 16 (35) | 220.03 → 209.48% | 405.31 → 403.38% | 10 → 11 |
| Turbo C | 136 → 102 | 8 (16) | 61.45 → 59.89% | 69.08 → 66.91% | 4 → 3 |
| Turbo D | 679 → 604 | 16 (35) | 220.03 → 209.48% | 405.31 → 403.38% | 12 → 12 |

Small D gained one correct location with merging, but 25 of its 32 merged windows required fallback. We kept independent clips for the viewer and the primary test configuration. The comparison does not establish the effect of combining E with merging.

## Measurement and limits

NVIDIA GeForce RTX 4060 Laptop GPU, Torch 2.6.0+cu124, openai-whisper 20250625, FP16, batch size 1, Mandarin, temperature zero, no transcript history. One timed pass followed warm-up. RTF includes recognition and text post-processing, excluding model load, file I/O and warm-up. C and D reuse the timing of their source caches. Direct small E decoding matched all 435 cached selections, including six retries. Turbo E used cached selection and has no direct timing. Merged runs reuse singletons, so their incremental times are unsuitable for a full-pass RTF comparison.

| Direct pass | Load (s) | Decode (s) | Peak allocated MiB |
|---|---|---|---|
| Small A | 4.36 | 235.51 | 1073.6 |
| Small B | 2.72 | 197.99 | 1097.9 |
| Small E | 2.54 | 265.08 | 1097.9 |
| Medium A | 9.01 | 360.90 | 3190.7 |
| Turbo A | 13.86 | 136.51 | 3332.7 |
| Turbo B | 11.32 | 198.94 | 3358.3 |

The local demonstration preserves the original unverified time alignment. These measurements compare speech recognition against speech labels only. A replay verdict on actual enemy presence requires independent synchronization and a calibrated target region. Nine of 29 locations currently have geometry. The configuration is fixed before blind test annotation. All reported metrics are from development rounds.
