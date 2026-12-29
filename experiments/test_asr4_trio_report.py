"""Aggregate wholly invented recognizer outputs in a temporary run directory."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.asr4_results import publish
from experiments.asr4_select import select_clips
from experiments.asr4_trio_report import SOURCES, STAGES, _details, publish_trio
from experiments.blind_pages import read_lines
from experiments.test_asr4_results import PRIVATE, fixture, save
from src.audio.extract import read_json
from src.correction import Corrector


def lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


class TrioReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Corrector()

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = fixture(folder / "mock")
        self.target = self.run / "trio-report"
        self.inputs = self.run / "trio"
        self.inputs.mkdir()
        self.time = save(self.inputs / "timing.json", dict(
            audio_s=2, decode_s=dict(q17=0.8, q06=0.3, whisper=0.4),
            selection_s=dict(q17=0.1, qwen=0.2, trio=0.25), private=PRIVATE))
        self.base = self.run / "verified/small-E.jsonl"
        baseline = read_lines(self.base)
        for i, row in enumerate(baseline):
            row["sha256"] = f"{i:064x}"
        lines(self.base, baseline)
        echo = "A大 A小 B门 警家 B1"
        sources = [[dict(b, raw_text=t) for b, t in zip(baseline, texts, strict=True)]
                   for texts in (["中门", echo, echo, "好"], ["中门有人", echo, echo, "好"])]
        sources.append(baseline)
        for key, name, source in zip(("q17", "q06"), SOURCES[:2], sources[:2], strict=True):
            model, variant = name.split("-guard-")
            info = dict(model=model, variant="guard-" + variant, audio_s=2, split="test",
                        manifest_sha256="c" * 64, median_s=read_json(self.time)["decode_s"][key])
            save(self.run / "qwen" / f"{key}.json", dict(summary=info, clips=source))
        for n, key in enumerate(STAGES, 1):
            selected = select_clips(sources[:n], SOURCES[:n], self.engine)
            lines(self.inputs / f"{key}.jsonl", selected)

    def reject(self):
        with self.assertRaises(ValueError):
            publish_trio(self.run)
        self.assertFalse(self.target.exists())

    def test_three_prefixes_preserve_original_and_report_only_aggregates(self):
        original = publish(self.run)
        before = {f.name: f.read_bytes() for f in original.iterdir()}
        self.assertEqual(publish_trio(self.run), self.target)
        self.assertEqual(publish_trio(self.run), self.target)
        self.assertEqual(before, {f.name: f.read_bytes() for f in original.iterdir()})
        self.assertEqual({f.name for f in self.target.iterdir()}, {"results.md", "summary.json", "conditions.csv"})
        for f in self.target.iterdir():
            text = f.read_text(encoding="utf8")
            for secret in (PRIVATE, "中门", "raw_text", "sha256", "annotator", "speaker", "0" * 64):
                self.assertNotIn(secret, text)
        result = read_json(self.target / "summary.json")
        self.assertEqual((result["split"], result["primary"]), ("test", "trio"))
        self.assertEqual([r["condition"] for r in result["rows"]], ["small-E", *STAGES])
        base, q17, qwen, trio = result["rows"]
        self.assertAlmostEqual(base["rtf"], 0.25)
        self.assertAlmostEqual(q17["rtf"], 0.45)
        self.assertAlmostEqual(qwen["rtf"], 0.65)
        self.assertAlmostEqual(trio["rtf"], 0.875)
        self.assertEqual((trio["decode_s"], trio["post_s"]), (1.5, 0.25))
        self.assertEqual((q17["lost"], q17["gained"], q17["abstain"]), (1, 0, 2))
        self.assertEqual((qwen["tp"], qwen["picked_q06"], qwen["picked_whisper"]), (1, 1, 0))
        self.assertEqual((trio["n"], trio["short_n"], trio["picked_whisper"]), (2, 2, 2))
        self.assertEqual((trio["presence_hits"], trio["presence_total"]), (1, 1))
        self.assertIsNone(trio["joint_accuracy"])
        self.assertIsNone(trio["numbered_recall"])
        self.assertIn("N/A", (self.target / "results.md").read_text(encoding="utf8"))
        with (self.target / "conditions.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["joint_accuracy"] == "" for r in rows))
        path = self.target / "results.md"
        path.write_text("preserve", encoding="utf8")
        with self.assertRaises(FileExistsError):
            publish_trio(self.run)
        self.assertEqual(path.read_text(encoding="utf8"), "preserve")

    def test_paired_location_multisets_numbered_and_short(self):
        one = dict(location="mid", count=1)
        unknown = dict(location="mid", count=None)
        second = dict(location="sand", count=None)
        ref = dict(match="fiction", id="x", status="ok", transcript="中路", has_location=True,
                   calls=[one, unknown, second])
        before = dict(match="fiction", id="x", text="沙地", duration_ms=1000, calls=[second])
        after = dict(before, text="中路", calls=[dict(one, count=2)])
        result = _details([ref], [before], [after])
        self.assertEqual((result["gained"], result["lost"]), (1, 1))
        self.assertEqual((result["numbered_hits"], result["joint_correct"]), (1, 0))
        self.assertEqual((result["presence_hits"], result["presence_total"]), (0, 2))
        self.assertEqual(result["short_n"], 0)
        self.assertIsNone(result["short_cer"])

    def test_mismatched_alignment_or_missing_excluded_row(self):
        path = self.inputs / "trio.jsonl"
        original = read_lines(path)
        for key, value in [("match", "other"), ("id", "wrong"), ("duration_ms", 499),
                           ("split", "dev"), ("sha256", "a" * 64)]:
            with self.subTest(key=key):
                lines(path, [*original[:-1], dict(original[-1], **{key: value})])
                self.reject()
        for invalid in [original[:-1], original[::-1], original + original[-1:]]:
            lines(path, invalid)
            self.reject()

    def test_invalid_source_abstention_and_inconsistent_caption(self):
        path = self.inputs / "q17.jsonl"
        rows = read_lines(path)
        for change in [dict(selected=SOURCES[1]), dict(selected=PRIVATE),
                       dict(selected="abstain"), dict(raw_text="changed")]:
            with self.subTest(change=change):
                lines(path, [*rows[:-1], dict(rows[-1], **change)])
                self.reject()

    def test_wrong_times_or_bogus_whisper_cost(self):
        original = read_json(self.time)
        for change in [
            dict(audio_s=1), dict(decode_s=dict(original["decode_s"], whisper=0.5)),
            dict(decode_s=dict(original["decode_s"], q06=0.5)),
            dict(decode_s=dict(original["decode_s"], q17=float("inf"))),
            dict(selection_s=dict(original["selection_s"], qwen=True)),
            dict(selection_s=dict(original["selection_s"], trio=-1)), dict(decode_s={}),
        ]:
            with self.subTest(change=change):
                save(self.time, dict(original, **change))
                self.reject()

    def test_changed_underlying_qwen_captions(self):
        path = self.run / "qwen/q06.json"
        cache = read_json(path)
        cache["clips"][0]["raw_text"] = "changed"
        save(path, cache)
        self.reject()

    def test_original_split_and_baseline_order_must_match(self):
        labels = self.run / "labels/snapshot.json"
        snapshot = read_json(labels)
        save(labels, dict(snapshot, split="dev"))
        self.reject()
        save(labels, snapshot)
        lines(self.base, read_lines(self.base)[::-1])
        self.reject()


if __name__ == "__main__":
    unittest.main()
