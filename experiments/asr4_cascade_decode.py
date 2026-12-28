"""Sparse second-pass ablations and fresh development recognition."""
import argparse
import re
from pathlib import Path
from time import perf_counter

from experiments import asr4_cascade_common as common, asr4_floor_select as floors
from experiments import asr4_cascade_evidence as evidence
from experiments import asr4_route_decode as live, asr4_route_resume as resume, asr4_route_eval as bench
from experiments.asr4_challenger_score import require
from experiments.asr4_short_select import _caption
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


POLICIES = ("original", "no-map", "balanced", "lean", "no-padding", "enriched")


def needs_confirmation(text, ms):
    """A zone, repeated arrival or clipped name can need cross-checkpoint evidence."""
    token = evidence.normalize(text)
    return bool(evidence._safe(text, ms) and ("区" in token or evidence._REPEATED.fullmatch(token)
                or (3 <= len(token) <= 5 and evidence._place(token[1:]) and not evidence._LEAD.fullmatch(token[0]))))


def route(text, duration_ms, keys, policy="lean"):
    """Use only guarded caption features and original duration. Preserve the source order."""
    if policy not in POLICIES:
        raise ValueError("Unknown development condition")
    initial = live.routes(text, duration_ms, keys)
    if policy == "enriched":
        keep = set(route(text, duration_ms, keys, "lean"))
        if needs_confirmation(text, duration_ms):
            keep.update(("q06-compact", "q17-compact", "turbo-map"))
        return tuple(k for k in keys if k in keep)
    if not initial or policy == "original":
        return initial
    old = _caption(text)
    weak = duration_ms < 1000 and not old.names and not old.calls
    safe_short = weak and not old.guarded
    latin = bool(re.search("[a-z]", old.token))
    # Keep both Turbo views for movement and classifier checks.
    structured = floors._MOTION.fullmatch(old.token) or floors._QUANTIFIED.fullmatch(old.token)
    keep = {
        "turbo": structured or re.search("没见|没看到|没人", old.token),
        "turbo-map": structured or floors._MONO.fullmatch(old.token) or "turbo-floor" in initial,
        "small-floor": True, "turbo-floor": True,
        "q06-slow": not old.guarded,
        "q06-compact": safe_short or (old.guarded and not weak),
        "q06-spoken": safe_short or old.calls,
        "q06-pad": weak and old.guarded,
        "q17-terms-pad": weak,
        "q17-terms": latin and not old.guarded,
        "q17-compact": safe_short and latin,
        "q06-map": False,
    }
    if policy == "no-padding":
        keep["q17-terms-pad"] = keep["q06-pad"] = False
    elif policy == "balanced":
        for key in ("q06-compact", "q06-spoken", "q06-slow", "q17-terms"):
            keep[key] = not old.guarded or (key == "q06-compact" and not weak)
        keep["q06-pad"] = weak
    elif policy == "no-map":
        for key in keep:
            if key.startswith("q") and key != "q06-map":
                keep[key] = True
    return tuple(k for k in initial if keep[k])


def schedule(primary, recipe, policy):
    keys = recipe["sources"]
    sets = [route(x["text"], x["duration_ms"], keys, policy) for x in primary]
    return {k: ids for k in keys if (ids := [i for i, s in enumerate(sets) if k in s])}


def primary(name):
    anchor, pair, _ = common.streams()
    third, _ = common.load(name, "gated", anchor, pair)
    result = common.reconstruct(pair, third)
    require(result == read_lines(common.verified("benchmark/private/common.jsonl")),
            "New primary differs from the parent arm. Re-evaluate request eligibility.")
    return result


def run(name, checkpoint):
    base = primary(name)
    _, recipe = live.routing_inputs()
    _caption.cache_clear()
    start = perf_counter()
    jobs = schedule(base, recipe, "enriched")
    planning = perf_counter() - start
    folder = common.root(name) / "live"
    folder.mkdir(exist_ok=True)
    requested = {"routed": {k: ids for k, ids in jobs.items() if k in live.SOURCES[checkpoint]}}
    require(requested["routed"], "Checkpoint has no jobs")
    saved, pending = resume.split_jobs(folder, checkpoint, requested)
    if saved:
        load(folder, base, saved)
    if not pending:
        print("Verified", checkpoint)
        return
    waves = common.samples(base)

    def emit(arm, group, output, info):
        info["cascade_sha256"] = sha256(Path(__file__))
        info["primary_sha256"] = sha256(Path(common.__file__))
        live.save_block(folder / f"{arm}-{group}.json", base, pending, arm, group, output, info, planning)

    if checkpoint in live.short.MODELS:
        resume._remaining_qwen(checkpoint, waves, pending, emit)
    else:
        from experiments.asr4_route_whisper import measure
        measure(checkpoint, waves, pending, emit)


def load(folder, base, requests):
    blocks, times, hashes = bench.blocks(folder, base, requests)
    for fname in hashes:
        meta = read_json(folder / fname)["summary"]
        require(meta["cascade_sha256"] == sha256(Path(__file__))
                and meta["primary_sha256"] == sha256(Path(common.__file__)), "Changed routing code")
    return blocks["routed"], times, hashes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=common.NAME)
    cli.add_argument("--checkpoint", required=True, choices=live.SOURCES)
    run(**vars(cli.parse_args()))
