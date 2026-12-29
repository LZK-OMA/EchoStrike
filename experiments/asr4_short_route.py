"""Simulate pre-decode routing on dev-short-v1. No model calls or timing claims."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from experiments import asr4_short_cache as cache
from experiments.asr4_challenger_score import require
from experiments.asr4_short_eval import _correct, _plan, _reparse, _select
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_select import _caption, _PREDICATE
from experiments.asr4_team import unsafe
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json
from src.correction import Corrector


# Loose front-end filter for the spoken letter and floor number. It can request
# another transcription but never generates a location or a count.
_NEAR_B = re.compile(r"(?:b|p|d)(?:i|ie|ei|ian|iao|ing|in|ia)[1-5]?")


def routes(primary, duration_ms, keys):
    """Return candidate names using only the guarded caption and original length."""
    if duration_ms <= 0:
        raise ValueError("Invalid duration")
    old = _caption(primary)
    if not old.token or old.floors or old.token == "b":
        return ()
    plausible = "b" in old.token or any(_NEAR_B.fullmatch(s) for s in old.phones)
    if duration_ms >= 1000 and not plausible:
        return ()
    recurring = (bool(_PREDICATE.fullmatch(old.token) or re.fullmatch("(b层){2,3}", old.token))
                 and not unsafe(primary))
    return tuple(k for k in keys if not k.endswith("-floor") or recurring)


def replay():
    plan = _plan()
    directory = cache.qwen.cache_dir(plan["recorded_run"]).parent / "results"
    require(sha256(directory / "plan.json") == sha256(cache.PLAN), "Changed plan")
    guarded = directory / "private/guarded.jsonl"
    require(sha256(guarded) == cache.GUARDED, "Changed routing input")
    base = read_lines(guarded)
    recipe = plan["recipes"]["focused"]
    keys = recipe["sources"]
    requests = [routes(r["text"], r["duration_ms"], keys) for r in base]
    raw, hashes, _ = cache.load(plan["recorded_run"], base)
    require(hashes == plan["cache_sha256"], "Changed recognition inputs")
    engine = Corrector()
    masked = []
    full = []
    for k in keys:
        clips = list(_correct(k, raw[k], engine))
        full.append(clips)
        masked.append([r if k in request else dict(r, raw_text="", text="", calls=[])
                       for r, request in zip(clips, requests, strict=True)])
    restricted = [keys.index(k) for k in recipe["recurring_only"]]
    original, routed = (_reparse(_select(base, candidate, restricted=restricted)) for candidate in (full, masked))
    require(original == read_lines(directory / "private/focused-parsed.jsonl"), "Changed full-pool selections")
    refs = read_lines(cache.ROOT / "runs/dev-v5/labels/references.jsonl")
    verified = evaluate(refs, base, original)
    summary = read_json(directory / "summary.json")
    require(verified == summary["metrics"]["focused-parsed"], "Recorded quality changed")
    usage = Counter(key for req in requests for key in req)
    return dict(split="dev", version=1, source_sha256=sha256(Path(__file__)), plan_sha256=sha256(cache.PLAN),
                simulation=True, total_clips=len(base), rerouted_clips=sum(bool(r) for r in requests),
                full_requests=len(keys) * len(base), requested=sum(usage.values()),
                by_source={k: usage[k] for k in keys},
                full_new_requests=len(base) * len(set(keys).intersection(cache.NEW)),
                new_requests=sum(usage[k] for k in cache.NEW),
                different_rows=sum(a != b for a, b in zip(original, routed, strict=True)),
                paired=evaluate(refs, original, routed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.parse_args()
    data = replay()
    path = cache.qwen.cache_dir("dev-short-v1").parent / "routing.json"
    if path.exists():
        require(data == read_json(path), "Routing replay changed")
    else:
        with path.open("x", encoding="utf8") as out:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")
    print(path, data["requested"], "/", data["full_requests"], "different rows", data["different_rows"])
