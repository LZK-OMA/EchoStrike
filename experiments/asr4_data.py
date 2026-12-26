"""Join a single split's solo exports and seal a versioned reference snapshot."""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from experiments.blind_pages import fingerprint, read_lines
from experiments.collect_blind import collect
from experiments.prepare_asr4 import sha256, split_rounds, summarize, write_jsonl
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY

BATCHES = {"dev": ("01", "02", "04"), "test": ("03", "05")}


def split_rows(dataset, split):
    path = dataset / f"{split}.jsonl"
    match = read_json(dataset / "match.json")
    plan = split_rounds(match)
    if sha256(path) != read_json(dataset / "summary.json")[split]["sha256"]:
        raise ValueError("Split manifest has changed")
    rows = []
    seen = set()
    for row in read_lines(path):
        uid = row["id"]
        if (uid in seen or row["split"] != split or plan[row["round"]] != split
                or row["pilot"] != (row["round"] == 1) or row["source"] != "demo"
                or row["match"] != match["match"] or row["audio"] != f"audio/{uid}.wav"
                or Path(uid).name != uid):
            raise ValueError(f"Invalid split entry {uid}")
        seen.add(uid)
        if not row["pilot"]:
            rows.append(row)
    if not rows:
        raise ValueError("No non-pilot clips")
    return rows


def seal(dataset, pages, split, inputs, output):
    if output.exists():
        raise FileExistsError(output)
    rows = split_rows(dataset, split)
    places = read_json(pages / "locations.json")
    if places != {p["id"]: p["name"] for p in read_json(DICTIONARY)["locations"]}:
        raise ValueError("Page and project location IDs differ")
    key = {k["token"]: k for k in read_lines(pages / "key.jsonl") if k["split"] == split}
    for r in rows:
        token = fingerprint(f"{r['match']}/{r['id']}/{r['sha256']}")
        if (not all(key[token][f] == r[f] for f in ("id", "match", "source", "round", "sha256"))
                or sha256(dataset / r["audio"]) != r["sha256"]):
            raise ValueError(f"Clip or assignment mismatch: {r['id']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dst = Path(temp) / "snapshot"
        refs, files = {}, {}
        for batch, src in zip(BATCHES[split], inputs, strict=True):
            digest = sha256(src)
            collect(pages, batch, [src], dst / batch)
            items = read_lines(dst / batch / "references.jsonl")
            if sha256(src) != digest:
                raise ValueError("Export changed during collection")
            files[batch] = dict(file=src.name, sha256=digest, n=len(items))
            for item in items:
                if (item["id"] in refs or item["split"] != split
                        or item.get("annotation_mode") != "solo" or item["source"] != "demo"):
                    raise ValueError("Duplicate or incompatible references")
                refs[item["id"]] = item
        if {(x["match"], x["id"]) for x in rows} != {(x["match"], x["id"]) for x in refs.values()}:
            raise ValueError("Incomplete references")
        ordered = [refs[r["id"]] for r in rows]
        path = dst / "references.jsonl"
        write_jsonl(path, ordered)
        usable = [r for r in rows if refs[r["id"]]["status"] == "ok"]
        ok = [refs[r["id"]] for r in usable]
        calls = [c for r in ok for c in r["calls"]]
        report = dict(split=split, mode="solo", files=files, manifest_sha256=sha256(dataset / f"{split}.jsonl"),
                      dictionary_sha256=sha256(DICTIONARY), references_sha256=sha256(path),
                      status=Counter(r["status"] for r in ordered), rounds=sorted({r["round"] for r in rows}),
                      all=summarize(rows), usable=summarize(usable), calls=len(calls),
                      with_count=sum(c["count"] is not None for c in calls),
                      without_calls=sum(not r["calls"] for r in ok),
                      with_location=sum(r["has_location"] for r in ok))
        (dst / "snapshot.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        dst.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--split", choices=BATCHES, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="01 02 04 for dev, 03 05 for test")
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(seal(**vars(parser.parse_args())), indent=2))
