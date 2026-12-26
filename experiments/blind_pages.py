"""Build offline, individually assigned pages from the frozen ASR-4 dataset."""
import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import soundfile as sf

from experiments.prepare_asr4 import sha256, split_rounds, write_jsonl
from src.audio.extract import read_json
from src.nlu.parser import DICTIONARY


RATERS = ("LZK-OMA", "0Oqg")
SHARED = 20
CORE_END = 7
TEMPLATE = Path(__file__).with_name("blind.html")


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def load_dataset(root):
    summary = read_json(root / "summary.json")
    match = read_json(root / "match.json")
    plan = split_rounds(match)
    rows = []
    ids, digests = set(), {}
    for split in ("dev", "test"):
        path = root / f"{split}.jsonl"
        if sha256(path) != summary[split]["sha256"]:
            raise ValueError("划分清单已改变")
        for row in read_lines(path):
            uid = row["id"]
            if (uid in ids or row["match"] != match["match"] or row["split"] != split
                    or plan[row["round"]] != split or row["pilot"] != (row["round"] == 1)
                    or digests.setdefault(row["sha256"], split) != split):
                raise ValueError("片段编号、比赛或划分不一致")
            ids.add(uid)
            if row["pilot"]:
                continue
            if (row["audio"] != f"audio/{uid}.wav" or Path(uid).name != uid
                    or sha256(root / row["audio"]) != row["sha256"]):
                raise ValueError(f"音频与冻结清单不符 {uid}")
            row["token"] = fingerprint(f"{row['match']}/{uid}/{row['sha256']}")
            rows.append(row)
    return rows


def assign(rows, solo=None):
    """Use only opaque clip keys for ordering. Alternate odd-sized batches fairly."""
    if solo is not None and solo not in RATERS:
        raise ValueError("未知标注人")
    groups = {name: [] for name in ("02", "03", "04", "05")}
    for row in sorted(rows, key=lambda r: r["token"]):
        if row["pilot"] or row["round"] == 1:
            raise ValueError("已曝光的首回合不能进入盲标")
        if row["round"] <= CORE_END:
            batch = "02" if row["split"] == "dev" else "03"
        else:
            batch = "04" if row["split"] == "dev" else "05"
        groups[batch].append(row)
    if len(groups["02"]) < SHARED or not groups["03"]:
        raise ValueError("首批须有至少 20 条新增开发片段及独立测试片段")
    shared, groups["02"] = groups["02"][:SHARED], groups["02"][SHARED:]
    tasks = []
    turn = 0
    for batch, group in [("01", shared), *groups.items()]:
        for i, rater in enumerate((solo,) if solo else RATERS):
            clips = group if solo or batch == "01" else group[(i + turn) % 2::2]
            if not clips:
                continue
            keys = [row["token"] for row in clips]
            task = fingerprint("/".join([rater, batch, *keys]))
            record = dict(task=task, batch=batch, rater=rater, tokens=keys)
            if solo:
                record["solo"] = True
            tasks.append(record)
        turn = (turn + len(group)) % 2
    return tasks


def audio_data(path, token):
    samples, rate = sf.read(path, dtype="float32")
    if samples.ndim != 1 or rate != 16000 or not len(samples):
        raise ValueError("需要非空的 16 kHz 单声道切片")
    peaks = [round(100 * float(np.sqrt(np.abs(b).max()))) for b in np.array_split(samples, 144)]
    return dict(token=token, peaks=peaks, ms=round(len(samples) / 16),
                wav=base64.b64encode(path.read_bytes()).decode("ascii"))


def location_choices():
    """Keep one selectable ID per location, with spoken alternatives for display."""
    locations, aliases = {}, {}
    for entry in read_json(DICTIONARY)["locations"]:
        key, name = entry["id"], entry["name"]
        locations[key] = name
        seen = {name.casefold()}
        for alias in entry["aliases"]:
            folded = "".join(alias.split()).casefold()
            if folded not in seen:
                aliases.setdefault(key, []).append(alias)
                seen.add(folded)
    return locations, aliases


def _page(payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD__", data)


def render(task, clips, locations, aliases):
    public = {key: task[key] for key in ("batch", "rater", "task")}
    if task.get("solo"):
        public["solo"] = True
    public.update(clips=clips, locations=locations, aliases=aliases)
    return _page(public)


def render_review(page_path, export_path, notes_path, output_path):
    """Build a separate private review page from one complete solo assignment."""
    # Import here because the collector also uses this module's assignment helpers.
    from experiments.collect_blind import label

    page_path, export_path, notes_path, output_path = map(
        Path, (page_path, export_path, notes_path, output_path))
    if output_path.exists():
        raise FileExistsError("请选择新的复核页文件名")
    text = page_path.read_text(encoding="utf-8-sig")
    _, marker, tail = text.partition('<script id="payload" type="application/json">')
    if not marker or "</script>" not in tail:
        raise ValueError("未找到盲标数据")
    page = json.loads(tail.split("</script>", 1)[0])
    if page.get("solo") is not True or "review" in page:
        raise ValueError("复核须使用原单人盲标页")
    clips = page["clips"]
    labels = read_lines(export_path)
    if not clips or len(clips) != len(labels) or len({c["token"] for c in clips}) != len(clips):
        raise ValueError("原页面片段重复或导出不完整")

    notes = read_json(notes_path)
    if not isinstance(notes, list):
        raise ValueError("复核提示须为数组")
    hints = [None] * len(clips)
    for item in notes:
        n = item.get("n") if isinstance(item, dict) else None
        if (type(n) is not int or not 1 <= n <= len(clips) or hints[n-1] is not None
                or type(item.get("priority")) is not bool
                or any(not isinstance(item.get(k), str) or not item[k].strip()
                       for k in ("topic", "why"))):
            raise ValueError("复核提示序号重复、越界或字段有误")
        hints[n-1] = {k: item[k] for k in ("topic", "why", "priority")}

    rows = []
    for i, (clip, row) in enumerate(zip(clips, labels)):
        if (row.get("token") != clip["token"]
                or any(row.get(k) != page[k] for k in ("task", "batch", "rater"))):
            raise ValueError(f"第 {i+1} 段任务、标注人或顺序不符")
        data = label(row, page["locations"])
        kind = "call" if data["calls"] else {True: "mention", False: "none", None: ""}[data["has_location"]]
        rows.append(dict(transcript=data["transcript"], kind=kind, status=data["status"],
                         calls=data["calls"], mentions=data["mentioned_locations"], note=data["note"],
                         confirmed=not (hints[i] and hints[i]["priority"])))
    first = next((i for i, r in enumerate(rows) if not r["confirmed"]), 0)
    page["review"] = dict(source=sha256(export_path), notesHash=sha256(notes_path),
                          rows=rows, notes=hints, index=first)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(_page(page))


def build(dataset, output, solo=None):
    if output.exists():
        raise FileExistsError("请选择新的输出目录")
    rows = load_dataset(dataset)
    tasks = assign(rows, solo)
    by_key = {r["token"]: r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("盲标编号冲突")
    locations, aliases = location_choices()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "pages"
        root.mkdir()
        write_jsonl(root / "tasks.jsonl", tasks)
        write_jsonl(root / "key.jsonl", [
            {k: r[k] for k in ("token", "match", "id", "round", "source", "split", "sha256")}
            for r in rows])
        (root / "locations.json").write_text(json.dumps(locations, ensure_ascii=False), "utf-8")
        for rater in (solo,) if solo else RATERS:
            folder = root / rater
            folder.mkdir()
            with ZipFile(root / f"{rater}.zip", "x", compression=ZIP_DEFLATED) as archive:
                for task in tasks:
                    if task["rater"] != rater:
                        continue
                    clips = [audio_data(dataset / by_key[k]["audio"], k) for k in task["tokens"]]
                    path = folder / f"{task['batch']}-{rater}.html"
                    path.write_text(render(task, clips, locations, aliases), encoding="utf-8")
                    archive.write(path, path.name)
                    print(path.name, len(clips))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成仅含原声和空白表单的离线盲标包")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solo", choices=RATERS, help="由指定成员独立完成所有新增片段")
    args = parser.parse_args()
    build(args.dataset, args.output, args.solo)
