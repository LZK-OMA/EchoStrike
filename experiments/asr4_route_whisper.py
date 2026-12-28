"""Measure fresh Whisper E and shared-encoder probes on prevalidated dev audio."""
from time import perf_counter

from experiments.asr4_short_whisper import CHECKPOINTS, PROMPTS, ROOT, _decode_batch
from experiments.asr4_test_run import _frozen
from experiments.prepare_asr4 import sha256
from src.asr.whisper import WhisperBaseline


# Alternate which arm goes first. E uses the original per-clip transcribe API.
_GROUPS = {
    "small": (("small-E", ("common",), ("small-E",)),
              ("small-floor", ("routed", "full"), ("small-floor",))),
    "turbo": (("turbo", ("routed", "full"), ("turbo",)),
              ("turbo-pair", ("full", "routed"), ("turbo-map", "turbo-floor"))),
}
_BATCH = 8


def _jobs(checkpoint, requested, size):
    if checkpoint not in _GROUPS or set(requested) - {"common", "full", "routed"}:
        raise ValueError("Unexpected Whisper checkpoint or measurement arm")
    jobs = []
    for group, arms, keys in _GROUPS[checkpoint]:
        for arm in arms:
            row = requested.get(arm, {})
            sources = {key: list(row[key]) for key in keys if key in row}
            if not sources:
                continue
            for indices in sources.values():
                if (any(type(i) is not int or not 0 <= i < size for i in indices)
                        or len(set(indices)) != len(indices)):
                    raise ValueError("Invalid or duplicate Whisper clip index")
            jobs.append((arm, group, sources))
    if not jobs:
        raise ValueError("No Whisper sources requested")
    return jobs


def _serial(recognize, waves, key, indices, label):
    import torch

    recognize(waves[indices[0]])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    recognize.retries = 0
    texts = []
    start = perf_counter()
    for n, i in enumerate(indices, 1):
        texts.append(recognize(waves[i]))
        if n % 100 == 0:
            print(label, n, "/", len(indices), flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return {key: texts}, {key: recognize.retries}, dict(elapsed_s=elapsed, encoded_clips=len(indices),
        prompt_guard="length-v1", initial_prompt=recognize.initial_prompt, history=False)


def _batched(model, waves, sources, label):
    import torch
    import whisper

    def encode(indices):
        mels = [whisper.log_mel_spectrogram(whisper.pad_or_trim(waves[i]), n_mels=model.dims.n_mels,
                                            device="cuda") for i in indices]
        return model.encoder(torch.stack(mels).half())

    def decode(features, prompt):
        options = whisper.DecodingOptions(language="zh", task="transcribe", temperature=0.0,
                                          prompt=prompt or None, without_timestamps=True, fp16=True, sample_len=48)
        return [x.text.strip() for x in whisper.decode(model, features, options)]

    positions = {k: {i: n for n, i in enumerate(indices)} for k, indices in sources.items()}
    union = sorted(set().union(*positions.values()))
    prompts = {k: PROMPTS[k.split("-", 1)[1]] for k in sources}
    outputs = {k: [None] * len(ids) for k, ids in sources.items()}
    retries = dict.fromkeys(sources, 0)
    decoder_s = dict.fromkeys(sources, 0.0)
    encoder_s = 0.0
    with torch.inference_mode():
        decode(encode(union[:1]), next(prompts[k] for k in sources if sources[k]))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for offset in range(0, len(union), _BATCH):
            batch = union[offset:offset + _BATCH]
            step = perf_counter()
            features = encode(batch)
            torch.cuda.synchronize()
            encoder_s += perf_counter() - step
            for key, lookup in positions.items():
                slots = [n for n, i in enumerate(batch) if i in lookup]
                if not slots:
                    continue
                step = perf_counter()
                subset = features if len(slots) == len(batch) else features[slots]
                durations = [round(len(waves[batch[n]]) / 16) for n in slots]
                texts, count = _decode_batch(subset, decode, prompts[key], durations)
                torch.cuda.synchronize()
                decoder_s[key] += perf_counter() - step
                retries[key] += count
                for n, text in zip(slots, texts, strict=True):
                    outputs[key][lookup[batch[n]]] = text
            if (offset + len(batch)) // 100 != offset // 100:
                print(label, offset + len(batch), "/", len(union), flush=True)
        elapsed = perf_counter() - start
    return outputs, retries, dict(elapsed_s=elapsed, encoded_clips=len(union), prompts=prompts,
        shared_encoder_s=encoder_s, decoder_s=decoder_s, without_timestamps=True, sample_len=48,
        prompt_guard="length-or-list-v1")


def measure(checkpoint, waves, requested, emit):
    """Time requested clips per arm after warmup. Charge checkpoint load once across all groups."""
    jobs = _jobs(checkpoint, requested, len(waves))
    plan = _frozen(ROOT / "runs/dev-v4")
    weights = CHECKPOINTS[checkpoint]
    digest = sha256(weights)
    if digest != plan["checkpoints"][weights.stem]:
        raise ValueError("Whisper checkpoint changed")

    import torch
    import whisper

    if digest != whisper._MODELS[weights.stem].split("/")[-2] or not torch.cuda.is_available():
        raise ValueError("Expected the local CUDA Whisper release")
    recognize = WhisperBaseline(weights, "cuda", initial_prompt=plan["prompt"], guard_prompt=True)
    start = perf_counter()
    recognize.load()
    recognize.model.eval()
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    for arm, group, sources in jobs:
        label = f"{arm} {group}"
        counts = {key: len(ids) for key, ids in sources.items()}
        calls = sum(counts.values())
        print(label, counts, flush=True)
        serial = group in ("small-E", "turbo")
        if not calls:
            outputs = {k: [] for k in sources}
            retries = dict.fromkeys(sources, 0)
            stats = dict(elapsed_s=0.0, encoded_clips=0)
        elif serial:
            outputs, retries, stats = _serial(recognize, waves, group, sources[group], label)
        else:
            outputs, retries, stats = _batched(recognize.model, waves, sources, label)
        if any(len(outputs[k]) != counts[k] or any(not isinstance(t, str) for t in outputs[k]) for k in sources):
            raise ValueError("Whisper output does not match request")
        info = dict(model=weights.stem, weights={weights.name: digest}, load_s=load_s,
                    calls=calls, requests_by_source=counts, retries=sum(retries.values()), retries_by_source=retries,
                    batch_size=1 if serial else _BATCH, language="zh", temperature=0, precision="fp16",
                    torch=torch.__version__, package=whisper.__version__, device=torch.cuda.get_device_name(),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2 if calls else 0, **stats)
        emit(arm, group, outputs, info)
        print(label, round(info["elapsed_s"], 3), "s", info["retries"], "retries", flush=True)
