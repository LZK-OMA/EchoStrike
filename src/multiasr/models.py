"""Local model calls for the fast selector. Load one CUDA checkpoint at a time."""
import gc
from pathlib import Path

import numpy as np

from experiments import asr4_cascade_probe as phrases
from experiments import asr4_fast_decode as fast, asr4_fast_probe as probes
from experiments import asr4_fast_quantity as quantity
from experiments import asr4_floor_probe as tiny, asr4_route_whisper as routed
from experiments.prepare_asr4 import sha256
from src.asr.prompt import map_prompt
from src.asr.whisper import WhisperBaseline
from src.nlu.parser import DICTIONARY

RAPID_TERMS = "CS2沙二队内沟通。A大、A门、A小、小道、中门、警家、中路、暗道、中远、B门、B洞、L位、近点、贴了、出人、敲头、爆闪、双架、烟后、掉包。"


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


class LocalModels:
    def __init__(self, whisper_dir=None, *, domain_profile=None):
        self.paths = dict(probes.MODELS, tiny=probes.MODELS["small"].with_name("tiny.pt"))
        if whisper_dir:
            self.paths = {k: Path(whisper_dir) / p.name for k, p in self.paths.items()}
        self.checked = set()
        self.retries = {}
        self.voice = None
        self.domain_paths = self.profile_digest = None
        self.domain_segments = domain_profile is not None
        if domain_profile is not None:
            from .domain_profile import check_profile
            self.domain_paths, self.profile_digest = check_profile(domain_profile)

    def _whisper(self, key, device="cuda"):
        import whisper
        path = self.paths[key]
        if key not in self.checked:
            if not path.is_file():
                raise FileNotFoundError(f"Missing local Whisper checkpoint: {path}")
            if sha256(path) != whisper._MODELS[path.stem].split("/")[-2]:
                raise ValueError(f"Unexpected Whisper checkpoint: {path.name}")
            self.checked.add(key)
        model = WhisperBaseline(path, device, initial_prompt=map_prompt(DICTIONARY), guard_prompt=True)
        model.load()
        model.model.eval()
        return model

    def decode(self, waves, jobs, arm):
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This recognition recipe requires a CUDA GPU supporting BF16")
        result = {}

        def emit(stage, group, outputs, info):
            result.update(outputs)
            self.retries[group] = info["retries"]

        for checkpoint, sources in fast.live.SOURCES.items():
            pending = {k: ids for k, ids in jobs.items() if ids and k in sources}
            if not pending:
                continue
            print(f"{arm} {checkpoint}", {k: len(v) for k, v in pending.items()}, flush=True)
            if checkpoint in fast.live.short.MODELS:
                # Uses only the local Qwen assets, public model plan and supplied waves.
                fast.qwen(checkpoint, waves, {arm: pending}, emit)
            else:
                model = self._whisper(checkpoint)
                for _, group, streams in routed._jobs(checkpoint, {arm: pending}, len(waves)):
                    if group in ("small-E", "turbo"):
                        result[group] = [model(waves[i]) for i in streams[group]]
                        self.retries[group] = model.retries
                    else:
                        outputs, retries, _ = routed._batched(model.model, waves, streams, group)
                        result.update(outputs)
                        self.retries.update(retries)
                del model
            release()
        return result

    def plain_sites(self, waves, indices, contrast=(), terms=(), accents=(), *, rapid=False):
        """Share the encoder across free decodes. Bare site checks stay unprompted."""
        import torch
        import whisper
        prompts = {"plain": None,
                   "game": "沙二，双架，架枪，烟里，烟边，闪光，油桶，狙一枪，暗道，A小，B点，中路，两个。",
                   "radio": "CS2 队内语音，B一个，A大，A小，中路，沙地，B2，两个，烟里，油桶，警家，双架。",
                   "terms": "CS2 沙二，A大，小道，斜坡，B一，B二，中路，警家。",
                   "digits": "CS2 游戏，警家，闪光，打闪，A小，A大，B1，B2，斜坡，蓝车。",
                   "team": "CS2 游戏，蓝车，警家，A大，A小，沙地，斜坡，B1，B2，过B，架枪，一滴，狙。",
                   "places": "沙二，A大，过B，中门，斜坡，B通，警家，蓝车，A小，小道，沙地，指令，双架。"}
        if rapid:
            prompts = {"chain": "CS2 沙二，A大，A小，A门，小道，中门，中路，暗道，警家，敲头，双架，烟后，爆闪，近点，出人。"}
        options = {name: whisper.DecodingOptions(language="zh", task="transcribe", temperature=0.,
                                                without_timestamps=True, fp16=True, sample_len=24 if rapid else 20,
                                                prompt=prompt)
                   for name, prompt in prompts.items()}
        result = [{} for _ in indices]
        for key in ("small", "medium"):
            model = self._whisper(key).model
            with torch.inference_mode():
                for i, answers in zip(indices, result, strict=True):
                    samples = _rapid_view(waves[i], 0) if rapid else waves[i]
                    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(samples),
                                                      n_mels=model.dims.n_mels, device="cuda")
                    encoded = model.encoder(mel[None].half())
                    for name, option in options.items():
                        if (rapid or name == "plain" or (i in accents and name in ("game", "radio"))
                                or (i in contrast and name in ("terms", "digits"))
                                or (i in terms and name in ("team", "places"))):
                            answers[key + "-" + name] = whisper.decode(model, encoded, option)[0].text.strip()
            del model
            release()
        return result

    def relisten(self, waves, indices, *, places=False, compact=False, rapid=False):
        """Two acoustic views per checkpoint, only on short disputed phrases."""
        import torch
        from scipy.signal import resample_poly
        prompts = (
            "CS2 沙二队内语音，普通话带口音。狙一枪、狙一枪的、暗道狙、中路、中远闪、要闪、斜坡、打闪、A小、A大、B一、B二、警家、包点、掉包。",
            "沙二战术交流，B2，B1，A小，A大，斜坡，闪光弹，暗道，中远，中门，中路，狙，打残，狙一枪，双架，烟里，油桶。",
        )
        if rapid:
            prompts = (
                RAPID_TERMS,
                "沙二报点，警家，小道，A小，A大，A门，中路，中门，暗道，B通，B点，B门，L位，近点，出了，烟里，闪光，敲头。",
            )
        elif compact:
            prompts = (
                "CS2 沙二，A大、A小、A门、中门、中路、暗道、近点、小道、L位、X箱、B一、B二、B洞、警家、蓝车、鸟狙、法玛斯、烟里、双架。",
                "队友正在报点，人数，武器，位置。沙二，沙地，警家，B通，A门，中门，小道，A大，A小，中路，暗道，近点，叉箱，L位，B1，B2，烟后，箱子。",
            )
        elif places:
            prompts = (
                "CS2 队友沟通，沙二点位，暗道，B洞，B通，B箱子后面，中远，A小，小道，X箱，L位，鸟狙，警家，斜坡，B一，B二，报点，掉了一个。",
                "沙二，警家、蓝车、狙位、包点、A大、A小、中门、中路、暗道、箱子后面、B洞、闪光、鸟狙、B一、B二、回防、斜坡。",
            )
        result = [{} for _ in indices]
        for checkpoint in ("q06", "q17"):
            net, _ = phrases._setup(checkpoint)
            with torch.inference_mode():
                for variant, prompt in enumerate(prompts):
                    for start in range(0, len(indices), 12):
                        batch = [waves[i] for i in indices[start:start + 12]]
                        if rapid:
                            samples = [(_rapid_view(w, variant), 16000) for w in batch]
                        else:
                            samples = [(resample_poly(w, 100, 92) if variant else w, 16000) for w in batch]
                        answers = net.transcribe(audio=samples, context=prompt, language="Chinese",
                                                 return_time_stamps=False)
                        for slot, wave, answer in zip(result[start:start + 12], batch, answers, strict=True):
                            text = answer.text.strip()
                            if len(text) <= 36 and not fast.live.cn.echo(text, round(len(wave) / 16)):
                                slot[f"{checkpoint}-{variant}"] = text
            del net
            release()
        return result

    def quantities(self, waves, indices):
        result = {}
        for key in ("q17", "q06"):
            print("classifier", key, len(indices), flush=True)
            result[key], _ = quantity.decode(waves, indices, key)
            release()
        return [dict(q17=a, q06=b) for a, b in zip(result["q17"], result["q06"], strict=True)]

    def panels(self, waves, jobs):
        result = {}
        for key in ("small", "medium", "base"):
            print("floor check", key, len(jobs), flush=True)
            result[key] = _panel(self._whisper(key).model, waves, jobs)
            release()
        return result

    def _voice(self):
        if self.voice is None:
            from .voice_frames import VoiceFrames
            self.voice = VoiceFrames(hidden=self.domain_paths is not None)
        return self.voice

    def domain_evidence(self, waves):
        from .domain_profile import observe
        if not self.domain_paths:
            raise ValueError("未指定本地领域参数")
        return observe(self.domain_paths, self._voice(), waves)

    def score_radio(self, waves, jobs):
        """The models get wave indices and alternatives, never identities or locations."""
        from .radio_scores import score
        return score(waves, jobs, self._voice())

    def observe_speech(self, waves, indices):
        from concurrent.futures import ThreadPoolExecutor
        from .relisten import observe

        voice = self._voice()
        # One shared CPU session, independent waveforms, deterministic order.
        with ThreadPoolExecutor(max_workers=3) as pool:
            return list(pool.map(lambda i: observe(voice, waves[i]), indices))

    def compare_speech(self, waves, jobs):
        from .relisten import compare_all
        return compare_all(waves, jobs)

    def cpu(self, need_tiny, need_ctc):
        import torch
        torch.set_num_threads(1)
        classifier = self._voice() if need_ctc else None
        if not need_tiny:
            return (None, classifier, None), {}
        model = self._whisper("tiny", "cpu").model
        tokenizer, encode, free = _phrase_decoder(model, "cpu")

        @torch.inference_mode()
        def transcribe(wave):
            x = encode(wave)
            return x, free(x)

        @torch.inference_mode()
        def scores(x, n):
            return tiny.inspect(model, tokenizer, x, n)

        with torch.inference_mode():
            quiet = encode(np.zeros(16000, dtype=np.float32))
            prior = {str(n): scores(quiet, n) for n in (2, 3)}
        return (scores, classifier, transcribe), prior


def _rapid_view(wave, variant):
    """Two alternative inputs for the same checkpoint, never exported as player audio."""
    from scipy.signal import butter, resample_poly, sosfilt
    if variant:
        return resample_poly(wave, 100, 82)
    x = sosfilt(butter(2, 120, fs=16000, btype="highpass", output="sos"), wave)
    scale = .45 / max(.02, np.percentile(abs(x), 99))
    return resample_poly(np.tanh(x * scale).astype("float32"), 100, 92)


def _phrase_decoder(model, device):
    import whisper
    tokenizer = whisper.tokenizer.get_tokenizer(True, language="zh", task="transcribe")
    half = device == "cuda"

    def encode(wave):
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(wave), n_mels=model.dims.n_mels, device=device)
        return model.encoder(mel[None].half() if half else mel[None])

    def free(x):
        return [whisper.decode(model, x, whisper.DecodingOptions(
            language="zh", task="transcribe", temperature=0., prompt=p, without_timestamps=True,
            fp16=half, sample_len=16))[0].text.strip() for p in tiny.FREE]

    return tokenizer, encode, free


def _panel(model, waves, jobs):
    """Contrast the same ten full hypotheses with a silent input for each prompt."""
    import torch
    tokenizer, encode, free = _phrase_decoder(model, "cuda")

    def score(x, task):
        return {mode: [probes.likelihood(model, x, tokenizer, prompt, phrases.words(task, mode == "digits"))
                       for prompt in tiny.CONTEXTS] for mode in phrases.MODES}

    records = []
    with torch.inference_mode():
        quiet = encode(np.zeros(16000, dtype=np.float32))
        priors = {t: score(quiet, t) for t in {t for _, t in jobs}}
        for i, task in jobs:
            x = encode(waves[i])
            records.append(dict(free=free(x), scores=score(x, task), prior=priors[task]))
    return records
