"""Recompute calls from cached text without re-decoding or copying audio."""
import argparse
import json
from pathlib import Path

from .parser import CallParser


def annotate(source, output):
    parser = CallParser()
    rows = []
    seen = set()
    with source.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"第 {number} 行缺少字符串 text")
            key = row.get("match"), row.get("id")
            if not all(isinstance(item, str) and item for item in key) or key in seen:
                raise ValueError(f"第 {number} 行缺少或重复 (match, id)")
            seen.add(key)
            row["calls"] = parser.parse(row["text"])
            rows.append(row)
    # Validate the entire input before creating a new, non-overwriting file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(rows), sum(len(row["calls"]) for row in rows)


def main():
    cli = argparse.ArgumentParser(description="从已有沙二字幕的 text 字段重新解析 calls")
    cli.add_argument("source", type=Path, help="输入 utterances.jsonl")
    cli.add_argument("--output", type=Path, required=True, help="新的 JSONL 文件，建议与输入同目录")
    args = cli.parse_args()
    try:
        rows, calls = annotate(args.source, args.output)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(f"字幕 {rows} 条，报点 {calls} 条")


if __name__ == "__main__":
    main()
