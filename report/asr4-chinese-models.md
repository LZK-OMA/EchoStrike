# EchoStrike | Chinese ASR development results

**A local comparison on Dust II batches 01, 02 and 04.** No held-out scores are reported. The [original Whisper study](asr4-development.md) and its test plan remain intact. This follow-up uses the same recorded audio, speaker boundaries, scoring scripts, dictionary and reviewed labels. It compares released checkpoints and new inference rules. We did not train on player recordings.

## What improved

Our recommended offline candidate uses Qwen3-ASR 1.7B as its default caption, then considers alternatives from Qwen3-ASR 0.6B and Whisper Small E. It found **40 of 91 enemy locations**, including 24 of 39 exact location and count pairs. Relative to the original Small E pipeline, it gained 24 locations and lost two. Character error rate (CER) fell from 50.02% to 31.24%.

The system still missed **51 of 91** locations. The principal gap is presence-only warnings. It recovered 16 of 52, compared with 24 of 39 reports that supplied a number. A replay reviewer should continue to have access to the source audio. The evaluation measures what was said. The actual tactical situation requires a separate clock and geometry check.

## Recognizing ordinary speech

All systems decoded the same 435 independent clips (556.998 seconds). Quality metrics use 396 accepted clips with 2,311 reference characters. The remaining 27 pending and 12 excluded clips contribute only to timing. The exposed pilot was excluded. The following rows use no prompt, spelling correction or new parser rules.

| Local recognizer | Edits | CER | Han without Latin | Han with Latin | Under 1 s |
|---|---:|---:|---:|---:|---:|
| Whisper small | 1,637 | 70.84% | 73.30% | 67.23% | 102.66% |
| Whisper medium | 1,509 | 65.30% | 51.91% | 60.55% | 68.60% |
| Whisper large-v3-turbo | 1,421 | 61.49% | 63.35% | 57.69% | 69.08% |
| SenseVoiceSmall INT8 | 895 | 38.73% | 32.54% | 45.71% | 54.11% |
| Qwen3-ASR 0.6B | 959 | 41.50% | 33.36% | 51.43% | 51.21% |
| Qwen3-ASR 1.7B | 868 | 37.56% | 31.49% | 44.64% | 53.62% |

There were 243 clips with Han characters and no Latin letters, 146 with both, and 136 under one second. The mixed subset includes location names such as “A大” (Long A). Other clips remain in the overall score. Insertions can push CER over 100%. SenseVoiceSmall processed all clips in 25.42 seconds on CPU, but its captions yielded very few correctly located reports.

## Recovering enemy warnings

The selected Whisper baseline used map prompting, a length guard, phonetic correction and the original parser. All subsequent rows use the same correction and the new parser. The latter handles movement, preposed numbers and likely misrecognitions of sniper warnings. Seven of the 14 additional Whisper hits depended on sniper near-homophones. Those gains need independent validation.

| Configuration | Locations / 91 | Location F1 | Joint / 39 | CER | Alarms / 313 |
|---|---:|---:|---:|---:|---:|
| Whisper small E, original | 18 | 33.03% | 15 | 50.02% | 0 |
| Whisper small E, new parser | 32 | 52.03% | 18 | 50.02% | 0 |
| SenseVoiceSmall, plain | 6 | 12.37% | 4 | 38.68% | 0 |
| Qwen 0.6B, guarded names | 32 | 52.03% | 20 | 34.57% | 0 |
| Qwen 1.7B, guarded names | 21 | 37.17% | 13 | 32.02% | 0 |
| Qwen 1.7B, guarded team vocabulary | 30 | 49.59% | 16 | 31.80% | 0 |
| Two Qwen outputs | 37 | 57.81% | 23 | 31.37% | 0 |
| **Two Qwen outputs and Whisper small E** | **40** | **61.07%** | **24** | **31.24%** | **0** |
| Six outputs, exploratory | 42 | 63.16% | 25 | 31.07% | 0 |

The 1.7B names-only variant made one false location prediction on a clip with a positive report. That error affects precision but falls outside the negative-clip alarm denominator. The other rows had zero false locations on these labels. With only one team vocabulary, one match and one annotator, zero observed alarms do not establish a zero error rate on future matches.

**The prompt needs a fallback.** Qwen 0.6B sometimes repeated the glossary. The 29-name list gave 58.03% raw CER, rising to 115.22% on short clips. Retrying 16 suspect decodes without a prompt reduced these to 34.66% and 43.96%. After spelling correction, 799 edits remained. Reusing precomputed unprompted alternatives would have given 798. Two raw strings differed when the batch composition changed. We use the real retries. Both guarded 1.7B variants retried one clip each.

**What the selector does.** We pass the complete captions through the same parser, reject likely list echoes and preserve the default for detected questions, negations and friendly cues. Where eligible reports compete, locations supported by more captions receive priority. Ties favor the earlier source. The three-source system chose 427 captions from 1.7B, five from 0.6B and three from Whisper. It does not borrow a number from a different caption. The models can make correlated mistakes.

**What the extra passes cost.** The two Qwen passes used 68.68 and 101.96 seconds of decoding on an RTX 4060 Laptop GPU with batches of 12. Whisper Small E used 265.08 seconds with batch size one. These are separate measurements under different system loads. We did not measure live latency for the combined system. The highest observed F1 used six outputs and a different priority order. It gained just two more locations and one more exact pair over the recommended three-source candidate.

## What remains uncertain

Dropping each of the 15 development rounds in turn left the three-source candidate ahead of the original Whisper baseline on both F1 and CER in all 15 comparisons. F1 differences ranged from +26.01 to +32.83 percentage points. These overlapping comparisons describe sensitivity to individual rounds. We selected the models, prompts, parser and priority order on these same development clips. Only a fresh held-out evaluation can assess generalization.

The [methods, sources and reproduction guide](chinese-asr-methods.md) records the checkpoint choices, context variants, selector order and limitations. Before held-out decoding we fixed the three-source candidate as the primary system in a [supplementary plan](../experiments/asr4_trio_plan.json). The [official runner](README.md) retains the original Whisper matrix and compares the three fixed stages on the same clips. The six-source exploration stays on development data.
