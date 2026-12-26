"""Create a fictional round for the viewer without downloading any match data."""

import argparse
import json
from pathlib import Path


# Hand-picked world positions. Each leg lasts four seconds.
ROUTES = [
    [(270, 2220, -120), (-400, 2250, -120), (-530, 1870, -115), (-510, 1440, -110)],
    [(410, 2200, -120), (930, 2160, -60), (1360, 1820, 0), (1390, 1360, 0)],
    [(170, 2160, -120), (-640, 2220, -100), (-1040, 2330, 0), (-1670, 2300, 10)],
    [(340, 2370, -115), (790, 2140, -65), (1400, 2380, 35), (1110, 2550, 100)],
    [(95, 2140, -120), (-410, 2020, -110), (-400, 1510, -110), (-875, 1420, -110)],
    [(-490, -820, 115), (-490, -160, 60), (-385, 450, 0), (-385, 1180, -90)],
    [(-210, -760, 105), (245, -235, 20), (635, 490, 0), (1030, 980, 5)],
    [(-60, -770, 100), (351, -40, 10), (590, 710, 0), (1380, 1060, 0)],
    [(-1030, -730, 120), (-1460, -210, 55), (-1690, 580, 30), (-1765, 1140, 35)],
    [(-885, -780, 115), (-1520, -340, 80), (-1660, 470, 35), (-1460, 1170, 35)],
]


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    ids = [f"p{i:02d}" for i in range(1, 11)]
    match = dict(
        match="sample01",
        map="de_dust2",
        teams={"alpha": ids[:5], "bravo": ids[5:]},
        rounds=[dict(round=1, start_ms=0, end_ms=16000, freeze_end_tick=128)],
        sample_ms=125,
        sync={"verified": False, "offset_ms": 0},
    )
    (folder / "match.json").write_text(json.dumps(match, indent=2), encoding="utf-8")
    utterances = [
        dict(
            match="sample01", round=1, id="u01", speaker="p01", source="staged",
            audio="audio/u01.wav", start_ms=6000, onset_ms=6200, end_ms=7000,
            raw_text="A大两名", text="A大两名",
            calls=[dict(location="long_a", count=2)],
        ),
        dict(
            match="sample01", round=1, id="u02", speaker="p01", source="staged",
            audio="audio/u02.wav", start_ms=9000, onset_ms=9200, end_ms=10000,
            raw_text="中门有人", text="中门有人",
            calls=[dict(location="mid_doors", count=None)],
        ),
    ]
    with (folder / "utterances.jsonl").open("x", encoding="utf-8") as handle:
        for row in utterances:
            handle.write(json.dumps(row, ensure_ascii=False) + chr(10))
    with (folder / "states.jsonl").open("x", encoding="utf-8") as handle:
        for ms in range(0, 16001, 125):
            elapsed = min(12000, max(0, ms - 2000))
            leg = min(2, elapsed // 4000)
            fraction = elapsed / 4000 - leg
            for player, route in zip(ids, ROUTES):
                if player == "p03" and 3000 <= ms < 4000:
                    continue
                a, b = route[leg : leg + 2]
                x, y, z = [u + (v - u) * fraction for u, v in zip(a, b)]
                hp = (
                    0
                    if player == "p08" and ms >= 14500
                    else 42 if player == "p02" and ms >= 13000 else 100
                )
                state = dict(
                    match=match["match"],
                    round=1,
                    time_ms=ms,
                    tick=ms * 64 // 1000,
                    player=player,
                    side="CT" if player in ids[:5] else "T",
                    alive=hp > 0,
                    health=hp,
                    x=x,
                    y=y,
                    z=z,
                    location=None,
                )
                handle.write(json.dumps(state) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成用于二维回放的虚构沙二回合")
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
