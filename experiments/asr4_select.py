"""Development-only comparison of whole-caption choices across recognizers."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments.asr4_candidates import parse_candidate
from experiments.asr4_challenger import QWEN, SENSE, echo
from experiments.asr4_challenger_score import (IDENTITY, _analysis, _baselines, _groups,
                                              _paired, _validate, require)
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json
from src.correction import Corrector
from src.nlu.parser import _normalize, _QUESTION

# Do not override a question, negation or explicit friendly cue from the primary caption.
VETO = re.compile(r"\?|我们|我去|我在|咱|你|队友|自己|没有|没人|没见|不是|别去|不要|不在|别打")


def choose(alternatives, duration_ms, engine):
    """Prefer a coherent positive report, using the first caption as the default.

    Every choice retains one complete transcript. Never mix a count and location
    from different recognizers. Only text and duration are available here.
    """
    if not alternatives:
        raise ValueError("No predictions")
    options = []
    for i, raw in enumerate(alternatives):
        if echo(raw, duration_ms):
            continue
        text, _ = engine.correct(raw)
        calls = parse_candidate(text)
        folded = _normalize(text)
        blocked = VETO.search(folded) or _QUESTION.search(folded)
        options.append((i, text, calls, bool(blocked)))
    if not options:
        return -1, "", []
    primary = options[0]
    if primary[3]:
        return primary[:3]
    eligible = [r for r in options if r[2] and not r[3]]
    if not eligible:
        return primary[:3]
    support = Counter(loc for _, _, calls, _ in eligible for loc in {c["location"] for c in calls})

    def rank(option):
        locations = {c["location"] for c in option[2]}
        return sum(support[x] for x in locations), len(locations), -option[0]

    return max(eligible, key=rank)[:3]


def select_clips(sources, names, engine):
    """Keep the original clip identity and the source of the displayed text."""
    require(len(sources) == len(names) > 0, "Missing source names")
    for source in zip(*sources, strict=True):
        first = source[0]
        require(all(c[k] == first[k] for c in source for k in IDENTITY), "Unpaired clip")
        index, text, calls = choose([c["raw_text"] for c in source], first["duration_ms"], engine)
        yield dict(**{k: first[k] for k in IDENTITY}, text=text, calls=calls,
                   raw_text=source[index]["raw_text"] if index >= 0 else "",
                   selected=names[index] if index >= 0 else "abstain")


def compare_selection(dev, cache, order, predictions_file=None):
    """Measure reranking separately. No claim of joint inference speed."""
    engine = Corrector()
    snapshot, refs, previous, _ = _baselines(dev, engine)
    groups = _groups(refs, snapshot)
    base = previous["small", "E"]
    plain = _analysis(refs, previous["small", "A"], groups)
    standard = _analysis(refs, base, groups)
    selected, rows, inputs = [], [], {}
    require(order and len(set(order)) == len(order), "Expected distinct sources")
    if predictions_file and (predictions_file.exists() or predictions_file.is_symlink()):
        raise FileExistsError(predictions_file)
    for name in order:
        if name == "Whisper-small-E":
            clips = base
            path = dev / "verified/small-E.jsonl"
        else:
            require(re.fullmatch(r"[A-Za-z0-9_.-]+", name), "Invalid cache name")
            path = cache / (name + ".json")
            data = read_json(path)
            _validate(data, snapshot, previous["small", "A"])
            info, clips = data["summary"], data["clips"]
            require(info["model"] in (*QWEN, SENSE) and name == info["model"] + "-" + info["variant"],
                    "Model or context mismatch")
        inputs[name] = sha256(path)
        selected.append(clips)
        start = perf_counter()
        predictions = list(select_clips(selected, order[:len(selected)], engine))
        elapsed = perf_counter() - start
        counts = Counter(p["selected"] for p in predictions)
        stats = _paired(_analysis(refs, predictions, groups), plain, standard)
        rows.append(dict(added=name, sources=len(selected), picks=dict(counts), selection_s=elapsed, **stats))
    if predictions_file:
        predictions_file.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(predictions_file, predictions)
    return dict(split="dev", inputs=inputs, rows=rows)


def write_selection(data, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    lines = ["# Development only | Whole-caption selection", "",
             "Each row adds one source to the preceding row. The first source supplies the default "
             "caption. A complete enemy report can take precedence after question, friendly and "
             "negation checks. The selector never combines words from different captions. "
             "All inputs use the original clips. Timing is omitted because recognition was cached.", "",
             "| Added source | TP / FP / FN | F1 | False alarms | Joint | Edits / chars | CER |",
             "|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        lines.append(f"| {r['added']} | {r['tp']} / {r['fp']} / {r['fn']} | {r['f1']:.2%} | "
                     f"{r['false_alarms']} / {r['negatives']} | {r['joint_correct']} / {r['joint_total']} | "
                     f"{r['edits']} / {r['chars']} | {r['cer']:.2%} |")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--order", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", type=Path, help="Separate private JSONL for the development viewer")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or (
            args.predictions and args.predictions.resolve().is_relative_to(args.output.resolve())):
        parser.error("Use fresh aggregate output and a separate predictions path")
    write_selection(compare_selection(args.dev, args.cache, args.order, args.predictions), args.output)
    print(args.output / "results.md")
