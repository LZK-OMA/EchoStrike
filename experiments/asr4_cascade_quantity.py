"""Presence-only sensitivity for a clipped classifier, separate from the timed recipe."""
import argparse
import re
from pathlib import Path

from experiments import asr4_cascade_common as common, asr4_cascade_decode as decode
from experiments import asr4_cascade_probe as probe, asr4_cascade_eval as scoring
from experiments import asr4_route_eval as bench
from experiments.asr4_challenger_score import IDENTITY, require
from experiments.asr4_short_metrics import evaluate
from experiments.asr4_short_parse import parse_short
from experiments.asr4_team import unsafe, visible_locations
from experiments.blind_pages import read_lines
from experiments.compare_models import normalize
from experiments.prepare_asr4 import sha256


def proposal(text, ms, models):
    """Require agreement on the floor and keep the entire free transcription, with no count."""
    if not 0 < ms < 1000 or unsafe(text) or parse_short(text) or visible_locations(text):
        return
    task = probe.template(text, ms)
    if not task or task[:2] != ("quantity", 1) or set(models) != {"q17", "q06"}:
        return
    winner = None
    sources = []
    for key, signals in models.items():
        if len(signals["free"]) != 2:
            return
        wide = True
        for spelling in probe.MODES:
            votes = probe.compare(signals["scores"][spelling], signals["prior"][spelling])
            if not votes["two"] or (winner and winner != votes["two"]):
                return
            winner = votes["two"]
            wide = wide and votes["ten"] == winner
        # Both decoding orders must supply the unmodified Arabic numeral.
        # An isolated site, B + a spoken classifier or a question never suffices.
        if wide and all(not unsafe(t) and not re.search("[?？]", t) and normalize(t) == winner + "个"
                        for t in signals["free"]):
            sources.append((key, signals["free"][0]))
    if sources:
        key, caption = sources[0]
        return key, caption, [{"location": winner, "count": None}]


def apply(rows, primary, records):
    outputs = []
    streams = {k: iter(v) for k, v in records.items()}
    for row, guarded in zip(rows, primary, strict=True):
        require(all(row[k] == guarded[k] for k in IDENTITY), "Unpaired input")
        task = probe.template(guarded["text"], guarded["duration_ms"])
        if not task:
            outputs.append(row)
            continue
        signals = {}
        for checkpoint, stream in streams.items():
            item = next(stream, None)
            require(item and all(row[k] == item[k] for k in IDENTITY) and list(task) == item["task"],
                    "Changed probe order")
            signals[checkpoint] = {k: item[k] for k in ("free", "scores", "prior")}
        result = proposal(row["text"], row["duration_ms"], signals) if not row["calls"] else None
        if result:
            key, text, calls = result
            outputs.append(dict(**{k: row[k] for k in IDENTITY}, selected=key+"-free", text=text, calls=calls,
                                reason="quantity-contrast"))
        else:
            outputs.append(row)
    require(all(next(s, None) is None for s in streams.values()), "Unexpected additional records")
    return outputs


def run(name, verify):
    folder = common.root(name)
    dest = folder / "quantity"
    if not verify and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(dest)
    primary = decode.primary(name)
    paths = {k: folder / ("probe-" + k) / "private/raw.jsonl" for k in ("q17", "q06")}
    inputs = {k: read_lines(p) for k, p in paths.items()}
    predictions, controls = {}, {}
    for mode in ("serial", "restored"):
        for suffix in ("", "-conditional"):
            label = mode + suffix
            base = read_lines(folder / "batch-results/private" / (label + ".jsonl"))
            predictions[label] = apply(base, primary, inputs)
            controls[label] = base
    bench.verify_prior()
    refs = read_lines(common.live.ROOT / "runs/dev-v5/labels/references.jsonl")
    scores = {k: evaluate(refs, controls[k], v) for k, v in predictions.items()}
    parent = read_lines(common.verified("demand-routed/private/all-words.jsonl"))
    data = dict(split="dev", batches=["01", "02", "04"], code_sha256=sha256(Path(__file__)),
                source_sha256={k: sha256(v) for k, v in paths.items()}, scores=scores,
                against_prior={k: evaluate(refs, parent, v) for k, v in predictions.items()})
    scoring.emit(dest, data, predictions, verify)
    for k, v in scores.items():
        print(k, v["overall"]["tp"], v["overall"]["fp"], v["overall"]["edits"], v["short"]["tp"], v["floors"]["tp"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--name", default=common.NAME)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
