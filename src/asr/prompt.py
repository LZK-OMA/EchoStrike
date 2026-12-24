"""Build one fixed map prompt, without access to audio, references or game state."""
import json
from pathlib import Path


def map_prompt(dictionary: Path) -> str:
    data = json.loads(dictionary.read_text(encoding="utf-8-sig"))
    if data["map"] != "de_dust2":
        raise ValueError("Expected the Dust II dictionary")
    names = [entry["name"].strip() for entry in data["locations"]]
    if not names or not all(names) or len(names) != len(set(names)):
        raise ValueError("Expected unique, nonempty location names")
    return "这是CS2沙二的中文队内语音。常用点位有" + "、".join(names) + "。"
