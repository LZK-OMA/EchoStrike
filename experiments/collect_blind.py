"""Validate solo or paired exports. Unresolved disagreements never become gold labels."""
import argparse
from pathlib import Path

from experiments.blind_pages import RATERS, read_lines
from experiments.prepare_asr4 import write_jsonl
from src.audio.extract import read_json


def label(row, locations):
    status, text, note = row["status"], row["transcript"], row["note"]
    mention, calls = row["has_location"], row["calls"]
    if (status not in ("ok", "review", "exclude") or not isinstance(text, str)
            or not isinstance(note, str) or not isinstance(calls, list)
            or (mention is not None and type(mention) is not bool)):
        raise ValueError("无效的标注字段")
    if status == "ok" and (not text.strip() or mention is None):
        raise ValueError("可用项缺少原话或点位标记")
    if status != "ok" and not note.strip():
        raise ValueError("待复核或排除项缺少原因")
    # Legacy review pages could leave one unused selector after switching to "none".
    # No location or count is recoverable. Keep rejecting any nonempty conflict.
    if mention is False and calls == [{"location": "", "count": None}]:
        calls = []
    mentions = row.get("mentioned_locations", [])
    if (not isinstance(mentions, list)
            or any(not isinstance(k, str) or k not in locations for k in mentions)
            or len(set(mentions)) != len(mentions)
            or (mentions and (mention is not True or calls))):
        raise ValueError("非敌情点位须为不重复的有效点位，且不能与敌情混填")
    reports = []
    for call in calls:
        location, count = call["location"], call["count"]
        item = dict(location=location, count=count)
        if (mention is not True or location not in locations or item in reports
                or (count is not None and (type(count) is not int or count <= 0))):
            raise ValueError("点位、人数或报点去重不符合约定")
        reports.append(item)
    return dict(status=status, transcript=text.strip(), has_location=mention, calls=reports,
                mentioned_locations=mentions, note=note.strip())


def collect(pages, batch, inputs, output):
    locations = read_json(pages / "locations.json")
    key = {r["token"]: r for r in read_lines(pages / "key.jsonl")}
    tasks = {t["task"]: t for t in read_lines(pages / "tasks.jsonl") if t["batch"] == batch}
    if not tasks:
        raise ValueError("未知批次")
    solo = len(tasks) == 1 and next(iter(tasks.values())).get("solo") is True
    expected_votes = len(RATERS) if batch == "01" and not solo else 1
    answers = {}
    for path in inputs:
        rows = read_lines(path)
        if not rows or rows[0].get("task") not in tasks:
            raise ValueError("批次错误、重复导入或文件为空")
        task = tasks.pop(rows[0]["task"])
        if [r.get("token") for r in rows] != task["tokens"]:
            raise ValueError("片段缺失、重复或顺序错误")
        for index, row in enumerate(rows, 1):
            if any(row.get(k) != task[k] for k in ("task", "batch", "rater")):
                raise ValueError("任务或标注人不一致")
            data = label(row, locations)
            answers.setdefault(row["token"], {})[task["rater"]] = dict(index=index, **data)
    if tasks:
        raise ValueError("尚未收齐本批导出文件")
    refs, conflicts = [], []
    for token, votes in answers.items():
        meta = key[token]
        identity = {k: meta[k] for k in ("match", "id", "split", "source")}
        if (len(votes) != expected_votes
                or meta["round"] == 1 or meta["split"] != ("test" if batch in ("03", "05") else "dev")):
            raise ValueError("任务分工与划分不一致")
        first = next(iter(votes.values()))
        fields = ("status", "transcript", "has_location", "calls")
        differing = [f for f in fields if any(v[f] != first[f] for v in votes.values())]
        if differing:
            conflicts.append(dict(**identity, token=token, fields=differing, annotations=votes))
            refs.append(dict(**identity, status="review", transcript="", calls=[],
                             has_location=None, reason="双人标注不一致，待裁决"))
        else:
            ref = dict(**identity, **{f: first[f] for f in fields})
            # Optional location tags never become enemy calls or affect scoring eligibility.
            tags = {name: v["mentioned_locations"] for name, v in votes.items()}
            if any(tags.values()):
                if all(set(ids) == set(first["mentioned_locations"]) for ids in tags.values()):
                    ref["mentioned_locations"] = first["mentioned_locations"]
                else:
                    ref["mentioned_locations_by_rater"] = tags
            if solo:
                ref.update(annotation_mode="solo", annotator=next(iter(votes)))
            notes = {rater: v["note"] for rater, v in votes.items() if v["note"]}
            if notes:
                ref["reason" if ref["status"] != "ok" else "note"] = " / ".join(
                    f"{name} {note}" for name, note in notes.items())
            refs.append(ref)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "references.jsonl", sorted(refs, key=lambda r: r["id"]))
    write_jsonl(output / "disagreements.jsonl", conflicts)
    comparison = "单人标注，未做一致性检验" if solo else f"分歧 {len(conflicts)} 段"
    print(f"共 {len(refs)} 段，{comparison}，"
          f"待复核 {sum(r['status'] == 'review' for r in refs)} 段（含分歧）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核验同一批的独立 JSONL，保留全部标注分歧")
    parser.add_argument("--pages", required=True, type=Path)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    collect(args.pages, args.batch, args.inputs, args.output)
