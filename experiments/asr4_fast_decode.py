"""Dev-only, staged recognition with early rejection of prompt echoes."""
import argparse
import re
from pathlib import Path
from time import perf_counter

from experiments import asr4_cascade_common as common, asr4_cascade_probe as probe
from experiments import asr4_cascade_decode as cascade, asr4_cascade_batch as batches
from experiments import asr4_route_decode as live, asr4_route_eval as bench, asr4_route_whisper as wh
from experiments.asr4_challenger_score import require
from experiments.prepare_asr4 import sha256

NAME = "dev-fast-v1"
STEP = 12


def root(name):
    if not re.fullmatch(r"dev-fast-[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Expected a fresh dev-fast-* directory")
    path = live.ROOT / "runs" / name
    require(not path.is_symlink() and not path.is_junction(), "Unexpected output link")
    return path


def early_flags(texts, durations):
    return [live.cn.echo(t, ms) for t, ms in zip(texts, durations, strict=True)]


def qwen(checkpoint, waves, jobs, emit):
    import torch
    from transformers import StoppingCriteriaList
    from qwen_asr.inference.utils import normalize_audios, parse_asr_output

    net, meta = probe._setup(checkpoint)

    @torch.inference_mode()
    def recognize(batch, prompt):
        audio = normalize_audios([(w, 16000) for w in batch])
        require(all(0 < len(w) < 16000 * 30 for w in audio), "Expected short unsplit speech")
        durations = [round(len(w) / 16) for w in audio]
        prefix = net._build_text_prompt(context=prompt, force_language="Chinese")
        inputs = net.processor(text=[prefix] * len(audio), audio=audio, return_tensors="pt", padding=True)
        inputs = inputs.to(net.model.device).to(net.model.dtype)
        offset = inputs["input_ids"].shape[1]

        def texts(ids):
            raw = net.processor.batch_decode(ids[:, offset:], skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
            return [parse_asr_output(s, user_language="Chinese")[1].strip() for s in raw]

        def stop(ids, scores, **kwargs):
            # EOS and the normal token ceiling remain active. A rejected prefix
            # is always passed to the existing unprompted retry, never to voting.
            if (ids.shape[1] - offset) % STEP:
                return False
            flags = early_flags(texts(ids), durations)
            return torch.tensor(flags, dtype=torch.bool, device=ids.device)

        opts = dict(stopping_criteria=StoppingCriteriaList([stop])) if prompt else {}
        ids = net.model.generate(**inputs, max_new_tokens=96, **opts).sequences
        return texts(ids)

    for arm, schedule in jobs.items():
        for key, indices in schedule.items():
            prompt, mode, size, guard = live.settings(key)
            require(guard, "Only guarded prompts can stop early")
            start = perf_counter()
            inputs = [live.short.transform(waves[i], mode) for i in indices]
            pre = perf_counter() - start
            texts, timing = live.cn.measure(inputs, recognize, prompt, size, torch.cuda, guard=True)
            emit(arm, key, {key: texts}, dict(**meta, **timing, context=prompt, transform=mode,
                 preprocess_s=pre, elapsed_s=pre + timing["median_s"], precision="bf16",
                 max_new_tokens=96, attention="sdpa", echo_interval=STEP))


def read(folder, base, jobs):
    blocks, times, hashes = bench.blocks(folder, base, jobs)
    from src.audio.extract import read_json
    for file in hashes:
        record = read_json(folder / file)
        info = record["summary"]
        require(info["fast_sha256"] == sha256(Path(__file__)) and
                (not record["group"].startswith("q") or info["echo_interval"] == STEP), "Changed decoder")
    return blocks, times, hashes


def pair_jobs(base):
    return {k: list(range(len(base))) for k in live.COMMON[:2]}


def extra_jobs(primary, recipe):
    jobs = cascade.schedule(primary, recipe, "enriched")
    jobs[batches.KEY] = batches.positions(primary, recipe, "restored")
    return jobs


def run(name, stage):
    folder = root(name)
    base, recipe = live.routing_inputs()
    waves = common.samples(base)
    folder.mkdir(exist_ok=False) if stage == "pair" else require(folder.is_dir(), "Run pair first")
    jobs = dict(common=pair_jobs(base))
    if stage != "pair":
        streams = read(folder, base, jobs)[0]["common"]
        pair = [streams[k] for k in live.COMMON[:2]]
        start = perf_counter()
        ids = small_jobs(pair)
        gate_s = perf_counter() - start
        jobs = {"common": {common.KEY: ids}}
        if stage == "extra":
            third = read(folder, base, jobs)[0]["common"][common.KEY]
            start = perf_counter()
            primary = common.reconstruct(pair, third)
            jobs = {"routed": extra_jobs(primary, recipe)}
            gate_s = perf_counter() - start

    for checkpoint in ("q17", "q06", "small", "turbo"):
        keys = live.SOURCES[checkpoint]
        pending = {arm: {k: v for k, v in schedule.items() if k in keys}
                   for arm, schedule in jobs.items() if set(keys).intersection(schedule)}
        if not pending:
            continue

        def emit(arm, group, outputs, info):
            info["fast_sha256"] = sha256(Path(__file__))
            live.save_block(folder / f"{arm}-{group}.json", base, pending, arm, group, outputs, info,
                            0. if stage == "pair" else gate_s)

        if checkpoint in live.short.MODELS:
            qwen(checkpoint, waves, pending, emit)
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        else:
            wh.measure(checkpoint, waves, pending, emit)


def small_jobs(pair):
    return common.requests(pair)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--stage", choices=("pair", "small", "extra"), required=True)
    run(**vars(cli.parse_args()))
