"""Publish an entirely synthetic run. No real plans, clips, models or labels."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.asr4_metrics import score
from experiments.asr4_results import aggregate, publish
from experiments.prepare_asr4 import sha256, write_jsonl
from src.audio.extract import read_json


PRIVATE = "PRIVATE_FIXTURE_ONLY"


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
    return path


def fixture(run, split="test"):
    """Four made-up fragments, two accepted. Only one call, with no known count."""
    labels = run / "labels"
    verified = run / "verified"
    labels.mkdir(parents=True)
    verified.mkdir()
    refs = []
    for i, status in enumerate(("ok", "ok", "review", "exclude")):
        refs.append(dict(match=PRIVATE, id=f"{PRIVATE}-{i}", split=split, status=status,
                         transcript="中门有人" if i == 0 else PRIVATE, annotator=PRIVATE,
                         has_location=i == 0, calls=[dict(location="mid_doors", count=None)] if i == 0 else []))
    source = labels / "references.jsonl"
    write_jsonl(source, refs)
    config = dict(checkpoints=dict(small="a" * 64), correction=dict(dictionary_sha256="b" * 64),
                  environment=["mock", "mock", PRIVATE, "fp16", 1])
    snapshot = dict(split=split, mode="solo", references_sha256=sha256(source),
                    dictionary_sha256="b" * 64, manifest_sha256="c" * 64, rounds=[3, 9],
                    files={"03": dict(n=2, file=PRIVATE), "05": dict(n=2, file=PRIVATE)},
                    status=dict(ok=2, review=1, exclude=1), all=dict(clips=4), usable=dict(clips=2),
                    calls=1, with_count=0, without_calls=1)
    save(labels / "snapshot.json", snapshot)
    inputs = save(run / "windows/inputs.json", dict(source=PRIVATE))
    plan = dict(**config, independent=dict(small=list("ABCDE")), merged=dict(small=list("ABCD")),
                primary_model="small", primary_group="E", primary_merge=False,
                test_manifest_sha256=snapshot["manifest_sha256"], test_rounds=snapshot["rounds"],
                test_batches={"03": 2, "05": 2})

    results, metrics = [], {}
    for group in "ABCDE":
        preds = [dict(match=r["match"], id=r["id"], text=r["transcript"], raw_text=PRIVATE,
                      calls=r["calls"], duration_ms=500, speaker=PRIVATE) for r in refs]
        if group == "A":
            preds[0].update(text="钟门有人", calls=[])
        write_jsonl(verified / f"small-{group}.jsonl", preds)
        raw = {"C": "A", "D": "B"}.get(group, group)
        cache = run / raw / "small.json"
        if raw == group:
            save(cache, dict(summary=dict(model="small", condition=raw, gpu=PRIVATE), clips=preds))
        metrics[group] = score(refs, preds)
        results.append(dict(model="small", group=group, **metrics[group], cache_sha256=sha256(cache),
                            audio_s=2, load_s=1, decode_s=0.4, post_s=0.1, rtf=0.25, peak_mib=1024,
                            changed=int(group == "C"), retries=int(group == "E"), note=PRIVATE))
    report = dict(**config, snapshot=snapshot, results=results)
    summary = save(verified / "summary.json", report)

    def arm(raw, corrected):
        out = dict(playback=dict(raw=metrics[raw], corrected=metrics[corrected]))
        for key, group in (("raw", raw), ("corrected", corrected)):
            m = metrics[group]
            out[key] = dict(merged_only=dict(n=1, chars=m["chars"], edits=m["edits"], cer=m["cer"]))
        return out

    windows = []
    for group, corrected, folder in (("A", "C", "merge"), ("B", "D", "merge-B")):
        cache = run / group / "small.json"
        paired = dict(clips=4, merged_windows=1, unassigned_windows=0, unassigned_clips=0,
                      independent=arm(group, corrected), merged=arm(corrected, corrected))
        windows.append(dict(model="small", group=group, summary=paired))
        save(run / folder / "small.json", dict(
            references_sha256=sha256(source), inputs_sha256=sha256(inputs), baseline_sha256=sha256(cache),
            baseline=read_json(cache)["summary"], correction=config["correction"],
            joint_word_timestamps=True, summary=paired, predictions=PRIVATE))
    if split == "dev":
        bundle = save(run / "paired-windows.json", dict(references_sha256=sha256(source), results=windows))
        plan.update(development_scores_sha256=sha256(summary), dev_reference_sha256=sha256(source),
                    development_windows_sha256=sha256(bundle))
    save(run / "test-plan.json", plan)
    return run


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = fixture(Path(temp.name) / "invented")
        self.target = self.run_dir / "report"
        self.summary = self.run_dir / "verified/summary.json"

    def reject(self):
        with self.assertRaises(ValueError):
            publish(self.run_dir)
        self.assertFalse(self.target.exists())

    def test_publication_is_aggregate_only_and_preserves_undefined_metrics(self):
        self.assertEqual(publish(self.run_dir), self.target)
        self.assertEqual({p.name for p in self.target.iterdir()}, {"summary.json", "results.md", "conditions.csv"})
        for path in self.target.iterdir():
            text = path.read_text("utf8")
            for secret in (PRIVATE, "中门有人", "钟门有人", "a" * 64, "cache_sha256", "annotator", "raw_text"):
                self.assertNotIn(secret, text)
        data = read_json(self.target / "summary.json")
        self.assertEqual(data["status"], dict(ok=2, review=1, exclude=1))
        self.assertEqual((data["split"], data["primary"]), ("test", "small E"))
        rows = {(r["condition"], r["group"]): r for r in data["rows"]}
        self.assertEqual(len(rows), 9)
        self.assertIsNone(rows["clip", "A"]["precision"])
        self.assertEqual(rows["clip", "C"]["delta_f1"], 1)
        self.assertEqual(rows["merged", "A"]["delta_f1"], 1)
        self.assertEqual(rows["merged", "C"]["delta_f1"], 0)
        self.assertEqual(rows["merged", "A"]["independent_multi_edits"], 1)
        self.assertEqual(rows["merged", "A"]["merged_multi_edits"], 0)
        self.assertIsNone(rows["merged", "A"]["rtf"])
        self.assertEqual(rows["clip", "E"]["retries"], 1)
        for row in data["rows"]:
            self.assertIsNone(row["joint_accuracy"])
            self.assertIsNone(row["delta_joint_accuracy"])
        with (self.target / "conditions.csv").open(encoding="utf8", newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 9)
        self.assertTrue(all(row["joint_accuracy"] == "" for row in table))
        markdown = (self.target / "results.md").read_text("utf8")
        self.assertIn("Held-out test", markdown)
        self.assertIn("0.500 seconds for 2.000 seconds", markdown)
        self.assertIn("N/A", markdown)

    def test_timing_requires_all_clips_and_matching_rtf(self):
        original = self.summary.read_bytes()
        for change in (dict(audio_s=1, rtf=0.5), dict(post_s=0), dict(rtf=0.26)):
            with self.subTest(change=change):
                report = json.loads(original)
                report["results"][0].update(change)
                save(self.summary, report)
                self.reject()

    def test_identical_retry_is_safe_but_different_report_is_preserved(self):
        path = publish(self.run_dir) / "results.md"
        self.assertEqual(publish(self.run_dir), self.target)
        path.write_text("Existing work", encoding="utf8")
        with self.assertRaises(FileExistsError):
            publish(self.run_dir)
        self.assertEqual(path.read_text("utf8"), "Existing work")

    def test_extra_file_rejects_republication_without_deleting_it(self):
        path = publish(self.run_dir) / "private.json"
        save(path, PRIVATE)
        with self.assertRaises(FileExistsError):
            publish(self.run_dir)
        self.assertEqual(read_json(path), PRIVATE)

    def test_development_rehearsal_cannot_publish_as_test(self):
        dev = fixture(self.run_dir.parent / "rehearsal", "dev")
        self.assertEqual(aggregate(dev, "dev")["split"], "dev")
        with self.assertRaises(ValueError):
            publish(dev)
        self.assertFalse((dev / "report").exists())

    def test_status_totals_must_match_actual_references(self):
        report = read_json(self.summary)
        report["snapshot"]["status"].update(review=0, exclude=2)
        save(self.summary, report)
        save(self.run_dir / "labels/snapshot.json", report["snapshot"])
        self.reject()

    def test_only_single_allowed_group_letters_are_valid(self):
        path = self.run_dir / "test-plan.json"
        plan = read_json(path)
        for invalid in ("", "AB", PRIVATE):
            with self.subTest(group=invalid):
                plan["independent"]["small"] = ["A", invalid]
                save(path, plan)
                with self.assertRaisesRegex(ValueError, "Invalid plan matrix"):
                    publish(self.run_dir)
                self.assertFalse(self.target.exists())

    def test_all_measured_groups_require_matching_cache_digests(self):
        original = self.summary.read_bytes()
        for i, group in enumerate("ABCDE"):
            for digest in (None, "d" * 64):
                with self.subTest(group=group, digest=digest):
                    report = json.loads(original)
                    report["results"][i]["cache_sha256"] = digest
                    save(self.summary, report)
                    self.reject()

    def test_inconsistent_inputs_or_private_metric_abort_publication(self):
        original = self.summary.read_bytes()
        for change in (dict(tp=2), dict(load_s=PRIVATE), dict(group="C")):
            with self.subTest(change=change):
                report = json.loads(original)
                report["results"][0].update(change)
                save(self.summary, report)
                self.reject()
        save(self.summary, dict(json.loads(original), parser_on_transcripts={}))
        self.reject()
        self.summary.write_bytes(original)
        (self.run_dir / "labels/references.jsonl").write_bytes(b"")
        self.reject()

    def test_rejects_stale_window_inputs_and_unpaired_playback(self):
        path = self.run_dir / "merge/small.json"
        record = read_json(path)
        save(path, dict(record, inputs_sha256="wrong"))
        self.reject()
        record["summary"]["merged"]["playback"]["raw"]["n"] += 1
        save(path, record)
        self.reject()


if __name__ == "__main__":
    unittest.main()
