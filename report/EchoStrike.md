# EchoStrike

## Recognizing Mandarin team callouts in a Counter-Strike 2 replay

**Can a replay tool locate an enemy report without confusing it with a teammate's plan?** A call such as “A大两名” (two enemies at Long A) contains a map location and a count. “我去A大” (I am going to Long A) names the same place but describes a friendly move. A keyword search would flag both.

We built an offline tool for Dust II. It extracts a player's voice, transcribes each clip, identifies enemy reports and links them to a replay timeline. A reviewer can listen to the original audio and inspect the player positions before a call. The tool separates two questions. Did the recognizer preserve the report? Did the report agree with the game state?

![Development sample, location hits and joint hits](figures/overview.svg)

### Main finding

On 396 accepted clips from one match, the selected Whisper small configuration found **18 of 91** reported locations. The unprompted baseline found two. The system produced no false alarms in 313 clips without reports, but missed 73 locations. It can help a reviewer navigate a match. It cannot support a complete account of what the team knew.

A second pass used the same parser on human transcripts. It recovered 49 of the 73 missing locations. The 24 remaining misses indicate a separate limit in how short, contextual warnings are interpreted.

> **Evaluation status**
>
> Development results only. We fixed the recognition settings before blind annotation of the 221 held-out clips. The real match lacks verified clock alignment. All demonstrations of an enemy-count verdict use a synthetic scene.

<!-- page -->

## From a match recording to a reviewable claim

A single demo file supplies two streams. They share anonymous player IDs and a timeline. The recognizer never sees an opponent's position, a reference transcript or a target count. Replay verification starts after the prediction is complete.

![Two streams join only in the local replay viewer](figures/pipeline.svg)

*Figure 1. The upper path produces captions and structured claims. The lower path supplies a separate record of the game. Only the viewer joins them.*

### Why these methods

**Speech recognition.** [Radford et al. (ICML 2023)](https://proceedings.mlr.press/v202/radford23a.html) studied transfer from multilingual, weakly supervised training. We used three released Whisper checkpoints without training on player recordings. One-syllable names and English letters embedded in Mandarin make this a demanding use of a general recognizer.

**Context.** [Sun et al. (Interspeech 2023)](https://www.isca-archive.org/interspeech_2023/sun23e_interspeech.html) investigated learned contextual biasing for infrequent words. Our simpler intervention supplies 29 canonical names at inference time. The [Whisper prompting guide](https://developers.openai.com/cookbook/examples/whisper_prompting_guide) illustrates how spelling cues can influence output. The list is identical for every clip. It carries no indication of which names were actually spoken.

**Phonetic correction.** [Cheng et al. (ACL 2020)](https://aclanthology.org/2020.acl-main.81/) combined sound and character-shape similarity in SpellGCN. Here a small dictionary makes it practical to inspect each proposed substitution. We use a weighted syllable distance and a second-choice margin. A close pronunciation alone cannot establish enemy intent.

<!-- page -->

## How the system interprets a call

### Preserve timing and speaker identity

The extractor retains silence on separate player tracks. We measure energy in 20 ms frames on the original timeline. A clip needs seven active frames above an RMS threshold of 0.003. A gap over 500 ms splits activity. Padding adds up to 200 ms before speech and 220 ms after it, clipped to the round. Audio is converted to mono at 16 kHz. The first active frame estimates speech onset.

### Correct conservatively

The parser locates complete report phrases and excludes common questions, negations and friendly commands. Candidate names are compared against distinct map locations in pinyin. A replacement requires a normalized distance of at most 0.18 and a lead of at least 0.10 over the next location. The system retains the original text, selected text and decision trace. A reviewer can inspect the change.

| Constructed utterance | English meaning | Structured interpretation |
|---|---|---|
| A大两名 | Two at Long A | Long A, exactly 2 |
| 小道来了 | Enemies arriving at Short A | Short A, at least 1 |
| 沙地一把狙 | Enemy sniper at Sand | Sand, at least 1 |
| B1有人 | Someone at B1 | B1, at least 1 |
| 我去中门 | I am going to Mid Doors | Friendly move, no claim |
| A大有人吗 | Anyone at Long A? | Question, no claim |

*Table 1. Team-specific interpretations. The numeral in B1 belongs to the name. A weapon classifier does not establish an exact player count.*

### Connect each claim to the replay

The verifier uses the last valid frame at or before onset. It counts distinct living opponents in the named region and separately reports the minimum and maximum over the previous two seconds. A stale frame, uncertain boundary, unknown team or unverified clock can prevent a verdict. Missing history can leave the range unknown while a reliable current frame still supports the current count.

The shared map dictionary has 29 locations. Nine have calibrated geometry. The remaining 20 can be scored against speech labels, but the viewer cannot verify their spatial claims. It does not silently substitute a nearby area.

<!-- page -->

## A correct transcript can describe a false report

The following controlled example makes that distinction visible. The fixture contains ten simulated players and synthetic tones. We inserted a homophone into a staged caption, ran the project corrector and parser, and used the fixture's known timing. Whisper did not produce this example.

![Synthetic replay with a corrected call and a mismatching player count](figures/replay-synthetic.png)

*Figure 2. At 6.2 seconds, the active caption changes from “诶大两名” (a phonetic misspelling) to “A大两名” (two at Long A). The highlighted report says two opponents. The simulated region contains zero at onset and zero throughout the two-second lookback.*

**Read the display.** The map between the two team rosters shows anonymous positions. The active row below the map retains the raw and corrected captions. The verdict underneath compares the claim with the scene. In this example the location and count disagree with the simulated positions even though the intended words were recovered correctly.

**Real-match check.** A separate local playback test loaded 20 captions and 726 frames from development round 7. The viewer played the clip but withheld the spatial verdict because synchronization was unverified. Confirming the recording clock requires independently paired events. We do not report a real-match tactical accuracy.

<!-- page -->

## Evaluation design

### Keep complete rounds together

We reserved every third round for testing. The other rounds supplied development material, with one exposed pilot round kept separate. The split keeps nearby speech within its round. Players, microphones and team vocabulary can recur across both partitions because only one match was available.

| Partition | Rounds | Clips | Use |
|---|---:|---:|---|
| Exposed pilot | 1 | 17 | Early design, outside scored data |
| Development | 15 | 435 | Selection and error analysis |
| Held out | 8 | 221 | Pending blind annotation |
| Total | 24 | 673 | One match, ten speakers |

One person transcribed the clips without viewing model text or enemy positions. Review retained 396 clips (514.826 seconds), left 27 unresolved and excluded 12. No inter-annotator agreement was measured. Of the accepted clips, 136 were shorter than one second and 97 had estimated teammate overlap.

A location was mentioned in 226 accepted clips. Only 83 contained positive enemy reports. Those clips supplied 91 locations, including 39 with an exact count and 52 with a lower bound. The remaining 313 clips test for false alarms. These include 143 clips that name a location without making an enemy claim.

### What each metric counts

- **Location F1** matches location IDs one-to-one within each clip. We pool true positives (TP), false positives (FP) and misses (FN). F1 equals 2TP divided by (2TP + FP + FN).
- **False-alarm rate** counts negative clips with any predicted report. **Joint accuracy** counts exact location and number pairs out of 39 numbered reports. Missing a numbered report counts as an error.
- **Character error rate (CER)** divides total substitutions, insertions and deletions by the 2,311 reference characters. We normalize script, case and Unicode width and remove punctuation and spaces. Large insertions can take CER above 100%.
- **Real-time factor (RTF)** divides timed processing by 556.998 seconds of input. We time all 435 clips, including empty outputs, and exclude model loading, warm-up and file I/O.

<!-- page -->

## Prompting improved recall at a cost

We used Mandarin decoding at temperature zero, no previous text, FP16, batch size one and one timed pass after warm-up on an RTX 4060 Laptop GPU. A is plain decoding. B adds the map prompt. C corrects A and D corrects B. E uses D with one unprompted retry if the prompted text exceeds the larger of 24 alphanumeric characters or 12 per second. We explored E after observing repetition on development data.

| Model | Group | TP / FN | F1 | Exact / 39 | Edits | CER | RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| Small | A | 2 / 89 | 4.30% | 1 | 1,637 | 70.84% | 0.423 |
| Small | B | 17 / 74 | 31.48% | 14 | 2,343 | 101.38% | 0.355 |
| Small | C | 5 / 86 | 10.42% | 4 | 1,637 | 70.84% | 0.423 |
| Small | D | 18 / 73 | 33.03% | 15 | 2,343 | 101.38% | 0.356 |
| Small | E | 18 / 73 | 33.03% | 15 | 1,156 | 50.02% | 0.476 |
| Medium | A | 2 / 89 | 4.30% | 1 | 1,509 | 65.30% | 0.648 |
| Medium | C | 7 / 84 | 14.29% | 5 | 1,506 | 65.17% | 0.648 |
| Turbo | A | 2 / 89 | 4.30% | 1 | 1,421 | 61.49% | 0.245 |
| Turbo | B | 10 / 81 | 19.80% | 7 | 5,085 | 220.03% | 0.357 |
| Turbo | C | 4 / 87 | 8.42% | 3 | 1,420 | 61.45% | 0.245 |
| Turbo | D | 12 / 79 | 23.30% | 9 | 5,085 | 220.03% | 0.357 |
| Turbo | E | 12 / 79 | 23.30% | 9 | 1,333 | 57.68% | N/A |

*Table 2. Independent clips. Every row had zero false positive locations and zero false alarms in 313 negative clips. Turbo denotes large-v3-turbo. Its E result uses cached selection without a direct timing pass.*

### What changed for Small

The prompt increased the number of recovered locations by 15 but raised CER by 30.55 percentage points. Correction added one more hit. The retry in E reduced CER from 101.38% to 50.02% while retaining all 18 hits. Six of 435 clips triggered a retry. Direct decoding matched all 435 cached selections.

Small E used 1,098 MiB of peak allocated GPU memory. It processed 557 seconds of audio in about 265 seconds after 2.54 seconds of loading. Turbo A ran faster at 0.245 RTF but recovered just two locations. The three plain baselines tied on location hits. Small and the faster large model received the full prompt comparison.

<!-- page -->

## Where 73 locations were lost

We matched the same 91 reference calls twice, first against Small E output and then against the parser reading human transcripts. This comparison holds the parser fixed. The human transcripts never entered the recognizer.

![Paired outcomes for exact count and presence-only calls](figures/errors.svg)

*Figure 3. Each bar spans its own denominator. No location was recovered only from the system text. The 49 recoveries on human text reflect sensitivity to transcription, word choice and correction together.*

The system recovered 15 of 39 numbered calls and just 3 of 52 presence-only calls. Of the 24 that still failed on human transcripts, 21 lacked an exact count. A follow-up study should examine which fragmented warnings can be interpreted from one clip and which need evidence beyond that clip.

### Two different kinds of error

**A better location can cost a character.** In Small C, a phonetic substitution replaced a misspelled version of the local term “匪口” (a team nickname for Mid) with the canonical “中路” (Mid). That report became structurally correct, yet its edit count increased from one to two. Keeping the original caption lets the reviewer see what changed.

**Retries can also fail.** For one round 16 clip with a 24-character reference, Small returned 22 characters after retry. Turbo still returned 223. That clip alone contributed a 210-edit gap, greater than the 177-edit gap for the full set.

| Sensitivity check | Small E CER | Turbo E CER |
|---|---:|---:|
| All 15 development rounds | 50.02% | 57.68% |
| Other 14 rounds without round 16 | 48.93% | 47.80% |

Omitting each round in turn reversed the CER ranking only for round 16. Small retained more location hits in all 15 comparisons. All primary results include every accepted clip.

<!-- page -->

## The timing cost of merging short clips

We combined adjacent clips only for the same player in the same round. Each clip was shorter than 1.5 seconds, gaps were at most 1.5 seconds and a window lasted at most 8 seconds. The 32 combined windows contained 73 clips and 26.50 seconds of restored pauses. Of these windows, 23 had all members accepted and supplied 253 reference characters.

| Model and group | Window edits before / after | Unassigned / 32 | Clip CER before / after | Hits before / after |
|---|---:|---:|---:|---:|
| Medium A | 150 / 96 | 20 | 65.30% / 64.00% | 2 / 5 |
| Medium C | 150 / 96 | 20 | 65.17% / 63.87% | 7 / 10 |
| Small A | 162 / 125 | 20 | 70.84% / 70.36% | 2 / 2 |
| Small B | 145 / 110 | 25 | 101.38% / 100.74% | 17 / 19 |
| Small C | 162 / 125 | 20 | 70.84% / 70.36% | 5 / 5 |
| Small D | 145 / 110 | 25 | 101.38% / 100.74% | 18 / 19 |
| Turbo A | 136 / 102 | 8 | 61.49% / 59.93% | 2 / 1 |
| Turbo B | 679 / 604 | 16 | 220.03% / 209.48% | 10 / 11 |
| Turbo C | 136 / 102 | 8 | 61.45% / 59.89% | 4 / 3 |
| Turbo D | 679 / 604 | 16 | 220.03% / 209.48% | 12 / 12 |

*Table 3. Window errors include failed alignments. Clip metrics use original IDs and fall back to the separate predictions when timing cannot be assigned. Combined windows did not use E.*

Small D gained one location after combining short clips, yet 25 of 32 windows could not reliably assign words to the original clips. Timing matters because the reviewer needs to jump to a particular warning. We retained independent Small E for the primary test. Whether combining windows with E helps remains an open question.

### Limits and the next measurement

This workflow preserves timestamps, exposes substitutions and withholds unreliable spatial verdicts. It still misses most reports. The results depend on a single annotator, one map, one match and locally agreed vocabulary. We have no estimate of generalization to a new team.

The held-out protocol fixes 12 independent conditions and 10 merged conditions before annotation. Batches 03 and 05 contain 54 and 167 clips respectively. Only after both exports pass validation can the runner start the fixed comparison. The primary result, unsuccessful variants and costs will be reported together. Until then, no held-out score is available.

<!-- page -->

## Reproduction and sources

### Run the synthetic example

From the project root, use Python 3.12 and a browser. The basic example requires no checkpoint, private match or GPU. Its default clock is unverified. The Figure 2 capture script separately prepares the controlled scene and applies calibration only to the synthetic fixture.

~~~powershell
python -m examples.replay.build_sample outputs/paper-demo --with-audio
python -m src.replay outputs/paper-demo
~~~

Open the loopback address printed by the viewer, choose the first caption and watch the map rewind to two seconds before onset. The next command checks readiness for the private evaluation without launching it. It requires the original private development artifacts and the experiment dependencies.

~~~powershell
python -B -m experiments.asr4_test_run
~~~

### Research references

1. Radford, A. et al. (2023). [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html). ICML, PMLR 202.
2. Sun, G., Zheng, X., Zhang, C. and Woodland, P. C. (2023). [Can Contextual Biasing Remain Effective with Whisper and GPT-2?](https://www.isca-archive.org/interspeech_2023/sun23e_interspeech.html) Interspeech.
3. Cheng, X. et al. (2020). [SpellGCN](https://aclanthology.org/2020.acl-main.81/). Proceedings of ACL, pp. 871-881. DOI 10.18653/v1/2020.acl-main.81.
4. OpenAI. [Whisper prompting guide](https://developers.openai.com/cookbook/examples/whisper_prompting_guide). OpenAI Cookbook. The experiments used local inference.

### Evidence and release boundary

The evaluation used the dev-v4 snapshot and fixed recognition code at revision **96ff943**. The private run records the dictionary, checkpoints, decoding settings and file digests. The [development tables](asr4-development.md) include counts and timing. Recomputing the original speech metrics requires authorized local recordings and annotations. The synthetic example tests the interface only.

The accompanying [component appendix](component-sources.md) records upstream software and asset sources. No raw player audio, personal identifiers, individual reference files or real replay screenshots are included.
