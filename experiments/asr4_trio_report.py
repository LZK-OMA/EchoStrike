"""Publish aggregate results from the fixed one-, two- and three-source selectors."""
import csv
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

from experiments.asr4_metrics import score
from experiments.asr4_results import METRICS, _pct, _require, aggregate
from experiments.asr4_trio import KEYS, ORDER as SOURCES, ROWS as STAGES
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


DECODERS = (*KEYS, "whisper")
LABELS = {"small-E": "Whisper Small E", "q17": "Qwen 1.7B", "qwen": "Both Qwen", "trio": "Trio"}


def _validate_timing(info, base, clips):
    decode, select = info["decode_s"], info["selection_s"]
    _require(set(decode) == set(DECODERS) and set(select) == set(STAGES), "Incomplete timing matrix")
    values = [info["audio_s"], *decode.values(), *select.values(), base["decode_s"], base["audio_s"]]
    _require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
             "Expected positive measured times")
    duration = sum(c["duration_ms"] for c in clips) / 1000
    _require(abs(duration - info["audio_s"]) <= len(clips) / 16000
             and math.isclose(decode["whisper"], base["decode_s"]),
             "Audio duration or Whisper timing mismatch")


def _validate_source(clips, baseline, available, captions):
    picks = Counter()
    for i, (p, b) in enumerate(zip(clips, baseline, strict=True)):
        _require(all(p[k] == b[k] for k in ("match", "id", "sha256", "duration_ms"))
                 and type(p["duration_ms"]) is int and p.get("split", "test") == "test",
                 "Unpaired selection or clip order")
        src = p["selected"]
        _require(src in (*available, "abstain") and isinstance(p["text"], str)
                 and isinstance(p["raw_text"], str) and isinstance(p["calls"], list), "Invalid selection")
        if src == "abstain":
            _require(p["raw_text"] == p["text"] == "" and not p["calls"], "Nonempty abstention")
        else:
            _require(captions[i, src] == p["raw_text"], "Caption differs from the selected recognizer")
        picks[src] += 1
    return picks


def _details(refs, baseline, clips):
    metrics = score(refs, clips)
    row = {k: metrics[k] for k in METRICS}
    gained = lost = numbered_hits = 0
    short_refs, short_preds = [], []
    for ref, old, pred in zip(refs, baseline, clips, strict=True):
        if ref["status"] != "ok":
            continue
        if pred["duration_ms"] < 1000:
            short_refs.append(ref)
            short_preds.append(pred)
        expected = Counter(c["location"] for c in ref["calls"])
        numbered = Counter(c["location"] for c in ref["calls"] if c["count"] is not None)
        before = expected & Counter(c["location"] for c in old["calls"])
        after = expected & Counter(c["location"] for c in pred["calls"])
        gained += (after - before).total()
        lost += (before - after).total()
        # If one location occurs in both strata, use a hit only once.
        numbered_hits += (after & numbered).total()

    short = score(short_refs, short_preds)
    row.update({f"short_{k}": short[k] for k in METRICS})
    for subset in ("location", "other"):
        row.update({f"{subset}_{k}": v for k, v in metrics[subset].items()})
    row.update(gained=gained, lost=lost, numbered_hits=numbered_hits,
               numbered_total=row["joint_total"], presence_hits=row["tp"] - numbered_hits,
               presence_total=row["tp"] + row["fn"] - row["joint_total"])
    for group in ("presence", "numbered"):
        total = row[f"{group}_total"]
        row[f"{group}_recall"] = row[f"{group}_hits"] / total if total else None
    return row


def _collect(run):
    original = aggregate(run, "test")
    _require(original["primary"] == "small E", "Unexpected original primary")
    base = next(r for r in original["rows"] if (r["condition"], r["model"], r["group"]) == ("clip", "small", "E"))
    snapshot = read_json(run / "labels/snapshot.json")
    source = run / "labels/references.jsonl"
    _require(snapshot["split"] == "test" and sha256(source) == snapshot["references_sha256"],
             "Mismatched test snapshot")
    refs = read_lines(source)
    baseline = read_lines(run / "verified/small-E.jsonl")
    for ref, b in zip(refs, baseline, strict=True):
        _require(ref["split"] == "test" and b.get("split", "test") == "test"
                 and ref["match"] == b["match"] and ref["id"] == b["id"]
                 and re.fullmatch(r"[0-9a-f]{64}", b["sha256"])
                 and type(b["duration_ms"]) is int and b["duration_ms"] > 0,
                 "Invalid Whisper reference alignment")
    captions = {(i, SOURCES[-1]): b["raw_text"] for i, b in enumerate(baseline)}
    times = read_json(run / "trio/timing.json")
    _validate_timing(times, base, baseline)
    for key, name in zip(KEYS, SOURCES[:2], strict=True):
        cache = read_json(run / "qwen" / f"{key}.json")
        info = cache["summary"]
        _require(info["split"] == "test" and info["manifest_sha256"] == snapshot["manifest_sha256"]
                 and f"{info['model']}-{info['variant']}" == name
                 and info["median_s"] == times["decode_s"][key] and info["audio_s"] == times["audio_s"],
                 "Qwen source or timing mismatch")
        for i, (clip, b) in enumerate(zip(cache["clips"], baseline, strict=True)):
            _require(all(clip[k] == b[k] for k in ("match", "id", "sha256", "duration_ms")),
                     "Qwen cache out of order")
            captions[i, name] = clip["raw_text"]
    rows = []
    for n, condition in enumerate(("small-E", *STAGES)):
        if n:
            clips = read_lines(run / "trio" / f"{condition}.jsonl")
            picks = _validate_source(clips, baseline, SOURCES[:n], captions)
            audio = times["audio_s"]
            active = DECODERS[:n]
            decode = sum(times["decode_s"][k] for k in active)
            post = times["selection_s"][condition]
        else:
            clips, picks = baseline, None
            audio, decode, post = base["audio_s"], base["decode_s"], base["post_s"]
            active = ("whisper",)
        row = dict(condition=condition, **_details(refs, baseline, clips))
        if not n:
            _require(all(row[k] == base[k] for k in METRICS), "Inconsistent Small E metrics")
        _require(row["tp"] == base["tp"] + row["gained"] - row["lost"], "Unpaired location counts")
        row.update(audio_s=audio, decode_s=decode, post_s=post, processing_s=decode + post,
                   selection_s=post if n else None, rtf=(decode + post) / audio)
        for key, name in zip(DECODERS, SOURCES, strict=True):
            row[f"decode_{key}_s"] = times["decode_s"][key] if key in active else None
            row[f"picked_{key}"] = picks[name] if picks is not None else None
        row["abstain"] = picks["abstain"] if picks is not None else None
        for k in ("f1", "cer", "false_alarm_rate", "joint_accuracy", "rtf"):
            row[f"delta_{k}"] = None if None in (row[k], base[k]) else row[k] - base[k]
        _require(all(v is None or (type(v) in (int, float) and math.isfinite(v))
                     for k, v in row.items() if k != "condition"), "Invalid aggregate field")
        rows.append(row)
    return dict(split="test", primary="trio", baseline="small-E", status=original["status"], rows=rows)


def _markdown(data):
    status, rows = data["status"], data["rows"]
    primary = rows[-1]
    lines = ["# EchoStrike | Held-out caption selection", "",
             f"**Trio** is the primary candidate. It recovered {primary['tp']} of "
             f"{primary['tp'] + primary['fn']} reported locations (F1 {_pct(primary['f1'])}). "
             f"Relative to Whisper Small E, it gained {primary['gained']} matches and lost "
             f"{primary['lost']} in paired clips. Character error rate was {_pct(primary['cer'])}.", "",
             f"Quality metrics cover {status['ok']} accepted clips. We left out {status['review']} pending "
             f"and {status['exclude']} excluded clips. Timing and selection counts cover all {sum(status.values())} clips. "
             "N/A denotes an undefined rate. The original comparison remains in the separate report.", "",
             "Each selection stage adds one source in order. Qwen3-ASR 1.7B uses guard-team, "
             "Qwen3-ASR 0.6B uses guard-terms and Whisper Small E supplies the third option. "
             "Each choice retains a single caption. The first row is the original Whisper pipeline.", "",
             "## Recognition and reports", "",
             "| System | TP / FP / FN | Precision | Recall | F1 | Alarms / negatives | Joint / numbered | Edits / chars | CER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {LABELS[r['condition']]} | {r['tp']} / {r['fp']} / {r['fn']} | "
                     f"{_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | "
                     f"{r['false_alarms']} / {r['negatives']} | {r['joint_correct']} / {r['joint_total']} | "
                     f"{r['edits']} / {r['chars']} | {_pct(r['cer'])} |")
    lines += ["", "## Paired location matches", "",
              "Gains and losses use Small E in the same clip. Presence and numbered hits require the location. "
              "If a location repeats, numbered references take priority. Joint hits also require the exact count. "
              "Short clips last under one second.", "",
              "| System | Gained | Lost | Presence / total | Numbered / total | Short TP / FP / FN | Short F1 | Short edits / chars | Short CER |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {LABELS[r['condition']]} | {r['gained']} | {r['lost']} | "
                     f"{r['presence_hits']} / {r['presence_total']} | {r['numbered_hits']} / {r['numbered_total']} | "
                     f"{r['short_tp']} / {r['short_fp']} / {r['short_fn']} | {_pct(r['short_f1'])} | "
                     f"{r['short_edits']} / {r['short_chars']} | {_pct(r['short_cer'])} |")
    lines += ["", "## Measured processing costs", "",
              "Serial RTF divides summed decoder and post-processing times by the input duration counted once. "
              "It includes retries, excludes model loading, warm-up and file I/O, and does not measure "
              "online latency. Each candidate includes only its own selection step.", "",
              "| System | Decode (s) | Post (s) | Total (s) | Audio (s) | Serial RTF |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {LABELS[r['condition']]} | {r['decode_s']:.3f} | {r['post_s']:.3f} | "
                     f"{r['processing_s']:.3f} | {r['audio_s']:.3f} | {r['rtf']:.3f} |")
    lines += ["", "| Selection stage | Picked 1.7B | Picked 0.6B | Picked Whisper | Abstained |",
              "|---|---|---|---|---|"]
    for r in rows[1:]:
        lines.append(f"| {LABELS[r['condition']]} | {r['picked_q17']} | {r['picked_q06']} | "
                     f"{r['picked_whisper']} | {r['abstain']} |")
    lines += ["", "CSV and JSON rates and differences use fractions. Differences are relative to Small E.", ""]
    return "\n".join(lines)


def publish_trio(run: Path):
    """Verify the original comparison and stage only aggregate files in a new folder."""
    run = Path(run)
    data = _collect(run)
    target = run / "trio-report"
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp) / "results"
        staged.mkdir()
        (staged / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (staged / "results.md").write_text(_markdown(data), encoding="utf8")
        with (staged / "conditions.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data["rows"][0]))
            writer.writeheader()
            writer.writerows(data["rows"])
        if target.exists() or target.is_symlink():
            if (target.is_symlink() or not target.is_dir()
                    or {p.name for p in target.iterdir()} != {p.name for p in staged.iterdir()}
                    or any(p.is_symlink() or not p.is_file() or sha256(p) != sha256(staged / p.name)
                           for p in target.iterdir())):
                raise FileExistsError(f"Preserving existing output at {target}")
        else:
            staged.rename(target)
    return target
