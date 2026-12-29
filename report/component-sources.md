# Appendix · Core components and asset sources

Versions follow the [speech](../requirements-asr.txt), [evaluation](../experiments/requirements.txt) and [replay](../requirements-replay.txt) dependencies and the [extractor setup](../README.md). License names refer to the listed upstream components. Bundled codecs and other third-party libraries may carry separate notices.

| Component | Role in EchoStrike | Source and license |
|---|---|---|
| Whisper 20250625 | Mandarin transcription with multilingual small, medium and large-v3-turbo | [OpenAI release](https://github.com/openai/whisper/tree/v20250625#license) · MIT for code and model weights |
| PyTorch 2.6.0 | GPU inference with the CUDA 12.4 build | [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE) · BSD three-clause terms for the core code |
| pypinyin 0.55.0 | Convert Chinese text to syllables for candidate matching | [Package metadata](https://pypi.org/project/pypinyin/0.55.0/) · MIT |
| opencc-python-reimplemented 0.1.7 | Convert traditional characters to simplified forms for scoring | [Package](https://pypi.org/project/opencc-python-reimplemented/0.1.7/) · [Apache 2.0](https://github.com/yichen0831/opencc-python/blob/master/LICENSE.txt) |
| RapidFuzz 3.14.7 | Compute Levenshtein edit counts for character error rate | [Package and license](https://pypi.org/project/RapidFuzz/3.14.7/) · MIT |
| csgo-voice-extractor 3.1.7 | Extract per-player WAV tracks from demos that contain voice | [AkiVer release](https://github.com/akiver/csgo-voice-extractor/releases/tag/v3.1.7) · [MIT](https://github.com/akiver/csgo-voice-extractor/blob/v3.1.7/LICENSE) |
| demoparser2 0.42.2 | Read replay events and player states | [Python package](https://pypi.org/project/demoparser2/0.42.2/) · [MIT](https://github.com/LaihoE/demoparser/blob/v0.42.2/LICENSE) |
| Dust II schematic | Display approximate routes and positions in the viewer | [Project drawing](../frontend/dust2.svg) informed by anonymous positions from an [Awpy ESEA replay fixture](https://github.com/pnxenopoulos/awpy-fixtures/releases/tag/esea-de_dust2-2c5bdd12). The [map notes](../docs/07-replay.md) specify project use only. |

The Awpy fixture served as a drawing reference. The speech evaluation used a separate match. Software licenses do not establish permission to share player recordings. The project keeps match files, voice tracks, identity mappings and individual annotations private.
