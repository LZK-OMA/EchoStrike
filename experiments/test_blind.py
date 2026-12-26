"""ASR-4 fixtures use synthetic arrays and invented labels only."""
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from experiments.blind_pages import RATERS, assign, build, load_dataset, read_lines
from experiments.collect_blind import collect, label
from experiments.prepare_asr4 import extract, split_rounds, write_jsonl


class BlindTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.pages = self.root / "pages"
        self.match = dict(match="m01", map="de_dust2", teams={"alpha":["p01"], "bravo":["p02"]},
                          sync={"offset_ms":0, "verified":False},
                          rounds=[dict(round=i+1, start_ms=i*15000, end_ms=(i+1)*15000)
                                  for i in range(9)])

    def fixture(self):
        self.data.mkdir()
        samples = np.zeros(135*16000, dtype=np.float32)
        rng = np.random.default_rng(8)
        for i in range(135):
            samples[i*16000+4000:i*16000+8000] = rng.normal(0, 0.2, 4000)
        sf.write(self.root / "p01.wav", samples, 16000)
        summary = extract(self.match, {"p01":self.root / "p01.wav"}, self.data)
        for name, data in [("match", self.match), ("summary", summary)]:
            (self.data / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    def test_whole_rounds_and_bad_boundaries(self):
        plan = split_rounds(self.match)
        self.assertEqual([n for n,s in plan.items() if s == "test"], [3,6,9])
        self.match["rounds"][2]["start_ms"] -= 1
        with self.assertRaises(ValueError):
            split_rounds(self.match)

    def test_split_rejects_duplicate_audio(self):
        self.data.mkdir()
        path = self.root / "track.wav"
        data = np.zeros(45*16000)
        data[4000:8000] = data[30*16000+4000:30*16000+8000] = 0.2
        sf.write(path, data, 16000)
        with self.assertRaisesRegex(ValueError, "跨集合"):
            extract(self.match, {"p01":path}, self.data)

    def test_assignment_is_reproducible_and_complete(self):
        self.fixture()
        rows = load_dataset(self.data)
        tasks = assign(rows)
        self.assertEqual(tasks, assign(list(reversed(rows))))
        groups = [{k for t in tasks if t["rater"] == r for k in t["tokens"]} for r in RATERS]
        self.assertEqual(groups[0] | groups[1], {r["token"] for r in rows})
        shared = groups[0] & groups[1]
        self.assertEqual(len(shared), 20)
        self.assertTrue(all(not r["pilot"] and r["round"] != 1 for r in rows))
        self.assertTrue(all(r["split"] == "dev" for r in rows if r["token"] in shared))
        (self.data / rows[0]["audio"]).write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "冻结清单"):
            load_dataset(self.data)

    def test_blind_packages_and_conflict_recovery(self):
        self.fixture()
        build(self.data, self.pages)
        files = []
        for rater in RATERS:
            with ZipFile(self.pages / f"{rater}.zip") as archive:
                self.assertTrue(all(n.endswith(".html") for n in archive.namelist()))
                html = archive.read(f"01-{rater}.html").decode()
            data = json.loads(html.split('id="payload" type="application/json">')[1].split("</script>")[0])
            self.assertEqual(set(data), {"task","batch","rater","clips","locations","aliases"})
            self.assertEqual(data["locations"], json.loads(
                (self.pages / "locations.json").read_text(encoding="utf-8")))
            self.assertTrue({"油桶","沙地","B通","B门"}.issubset(data["locations"].values()))
            self.assertTrue({"X箱", "狗洞", "台下", "A斜坡", "暗道", "后花园"}
                            .issubset(data["locations"].values()))
            self.assertIn("B洞", data["aliases"]["b_tunnels"])
            self.assertIn("小道", data["aliases"]["short_a"])
            self.assertIn("A斜", data["aliases"]["a_ramp"])
            self.assertIn("后花", data["aliases"]["backyard"])
            self.assertIn("Xbox", data["aliases"]["x_box"])
            self.assertNotIn("X 箱", data["aliases"]["x_box"])
            self.assertEqual(len(data["clips"]), 20)
            self.assertTrue(all(set(c) == {"token","ms","peaks","wav"} for c in data["clips"]))
            rows = [dict(task=data["task"], rater=rater, batch="01", token=c["token"],
                         transcript="原话", status="ok", has_location=False, calls=[], note="")
                    for c in data["clips"]]
            rows[0]["transcript"] = rater
            files.append(self.root / f"{rater}.jsonl")
            write_jsonl(files[-1], rows)
        out = self.root / "collected"
        for wrong in (files[:1], files[:1]*2):
            with self.assertRaises(ValueError):
                collect(self.pages, "01", wrong, out)
        collect(self.pages, "01", files, out)
        conflict, = read_lines(out / "disagreements.jsonl")
        refs = read_lines(out / "references.jsonl")
        self.assertEqual(len(refs), 20)
        self.assertEqual(conflict["fields"], ["transcript"])
        self.assertEqual({r["id"] for r in refs if r["status"]=="review"}, {conflict["id"]})
        self.assertEqual(set(conflict["annotations"]), set(RATERS))

    def test_solo_reuses_existing_first_export_without_a_second_vote(self):
        self.fixture()
        build(self.data, self.pages, solo=RATERS[0])
        rows = load_dataset(self.data)
        tasks = read_lines(self.pages / "tasks.jsonl")
        tokens = [token for task in tasks for token in task["tokens"]]
        self.assertCountEqual(tokens, [r["token"] for r in rows])
        self.assertTrue(all(t["solo"] and t["rater"] == RATERS[0] for t in tasks))
        original = assign(rows)[0]
        self.assertEqual(tasks[0]["task"], original["task"])
        self.assertEqual(tasks[0]["tokens"], original["tokens"])
        path = self.root / "old-01.jsonl"
        write_jsonl(path, [
            dict(task=original["task"], rater=RATERS[0], batch="01", token=k,
                 transcript="B通" if i == 0 else "原话", status="ok", has_location=i == 0,
                 calls=[], note="", **({"mentioned_locations":["b_tunnels"]} if i == 0 else {}))
            for i,k in enumerate(original["tokens"])])
        out = self.root / "collected"
        collect(self.pages, "01", [path], out)
        refs = read_lines(out / "references.jsonl")
        self.assertEqual(len(refs), 20)
        mention, = [r for r in refs if r["has_location"]]
        self.assertEqual(mention["mentioned_locations"], ["b_tunnels"])
        self.assertEqual(mention["calls"], [])
        self.assertTrue(all(r["annotation_mode"] == "solo" and r["annotator"] == RATERS[0]
                            for r in refs))

    def test_solo_batch_two_new_locations_round_trip(self):
        self.fixture()
        build(self.data, self.pages, solo=RATERS[0])
        task, = [t for t in read_lines(self.pages / "tasks.jsonl") if t["batch"] == "02"]
        rows = [dict(task=task["task"], rater=task["rater"], batch="02", token=k,
                     transcript="去B洞吧", status="ok", has_location=True,
                     calls=[], mentioned_locations=["b_tunnels"], note="") for k in task["tokens"]]
        rows[0].pop("mentioned_locations")
        rows[0].update(transcript="X箱一个", calls=[dict(location="x_box", count=1)])
        path = self.root / "labels.jsonl"
        write_jsonl(path, rows)
        out = self.root / "collected"
        collect(self.pages, "02", [path], out)
        refs = read_lines(out / "references.jsonl")
        report, = [r for r in refs if r["calls"]]
        self.assertEqual(report["calls"], [{"location": "x_box", "count": 1}])
        self.assertTrue(any(r.get("mentioned_locations") == ["b_tunnels"] and
                            r["transcript"] == "去B洞吧" and not r["calls"]
                            for r in refs))

    def test_review_empty_selector_does_not_become_an_enemy_call(self):
        row = dict(status="ok", transcript="两个外面", has_location=False, note="",
                   calls=[dict(location="", count=None)])
        self.assertEqual(label(row, {"mid"})["calls"], [])
        self.assertEqual(row["calls"], [dict(location="", count=None)])
        for change in (dict(has_location=True), dict(calls=[dict(location="", count=2)]),
                       dict(calls=[dict(location="mid", count=None)]), dict(calls=row["calls"] * 2)):
            with self.assertRaises(ValueError):
                label(row | change, {"mid"})

    def test_reference_rules(self):
        call = dict(location="mid", count=None)
        row = dict(status="ok", transcript="中路有人", has_location=True, calls=[call], note="")
        self.assertEqual(label(row, {"mid"})["calls"], [call])
        for tags in (["mid","mid"], ["unknown"], "mid"):
            with self.assertRaises(ValueError):
                label(row | dict(mentioned_locations=tags, calls=[]), {"mid"})
        with self.assertRaises(ValueError):
            label(row | dict(mentioned_locations=["mid"]), {"mid"})
        for change in (dict(calls=[call,call]), dict(has_location=False), dict(transcript=" "),
                       dict(status="exclude"), dict(calls=[dict(location="mid",count=True)]),
                       dict(status="review"), dict(calls=[dict(location="unknown",count=2)])):
            with self.assertRaises(ValueError):
                label(row | change, {"mid"})
