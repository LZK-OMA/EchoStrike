"""Synthetic exports only. No recordings, predictions or live assignments."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.blind_pages import render, render_review


def payload(path):
    text = path.read_text(encoding="utf-8")
    return json.loads(text.split('id="payload" type="application/json">')[1].split("</script>")[0])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.page = root / "solo.html"
        self.export = root / "labels.jsonl"
        self.notes = root / "notes.json"
        self.out = root / "private.html"
        task = dict(task="task04", batch="04", rater="one")
        clips = [dict(token=t, peaks=[3], wav="AAA=", ms=50) for t in ("a", "b", "c")]
        html = render(dict(task, solo=True, review="private-only"), clips,
                      {"xx": "试验点"}, {"xx": ["别名"]})
        self.page.write_text(html, encoding="utf-8")
        self.rows = [
            dict(task, token="a", transcript="别名", has_location=True, status="ok",
                 calls=[], mentioned_locations=["xx"], note=""),
            dict(task, token="b", transcript="试验点有人", has_location=True, status="ok",
                 calls=[dict(location="xx", count=None)], note=""),
            dict(task, token="c", transcript="", has_location=None, status="review",
                 calls=[], note="尾音不清"),
        ]
        self.hints = [dict(n=2, priority=True, topic="核对", why="private-only </script>"),
                      dict(n=1, priority=False, topic="别名", why="再听一次")]

    def build(self):
        self.export.write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")
        self.notes.write_text(json.dumps(self.hints), encoding="utf-8")
        render_review(self.page, self.export, self.notes, self.out)

    def test_private_page_inherits_only_this_assignment(self):
        self.build()
        public, private = payload(self.page), payload(self.out)
        review = private.pop("review")
        self.assertEqual(public, private)
        self.assertNotIn("private-only", self.page.read_text(encoding="utf-8"))
        self.assertNotIn("private-only </script>", self.out.read_text(encoding="utf-8"))
        self.assertEqual(review["source"], hashlib.sha256(self.export.read_bytes()).hexdigest())
        self.assertEqual(review["index"], 1)
        self.assertEqual(review["notes"][1]["why"], self.hints[0]["why"])
        a, b, c = review["rows"]
        self.assertEqual([r["confirmed"] for r in (a, b, c)], [True, False, True])
        self.assertEqual((a["kind"], a["mentions"]), ("mention", ["xx"]))
        self.assertEqual((b["kind"], b["calls"]), ("call", self.rows[1]["calls"]))
        self.assertEqual((c["kind"], c["status"], c["note"]), ("", "review", "尾音不清"))
        with self.assertRaises(FileExistsError):
            render_review(self.page, self.export, self.notes, self.out)

    def test_reject_inconsistent_exports(self):
        original = self.rows[0]
        for field in ("task", "batch", "rater", "token", "mentioned_locations"):
            value = ["unknown"] if field == "mentioned_locations" else "wrong"
            self.rows[0] = original | {field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.build()
            self.assertFalse(self.out.exists())
        self.rows[0] = original
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.build()

    def test_reject_invalid_notes(self):
        item = self.hints[0]
        for hints in ([item, item], [dict(item, n=0)], [dict(item, n=4)],
                      [dict(item, priority=1)], [dict(item, why="")]):
            self.hints = hints
            with self.subTest(hints=hints), self.assertRaises(ValueError):
                self.build()
            self.assertFalse(self.out.exists())

    def test_no_priority_starts_at_first_clip(self):
        self.hints = []
        self.rows[0].update(has_location=False, mentioned_locations=[])
        self.build()
        review = payload(self.out)["review"]
        self.assertEqual(review["index"], 0)
        self.assertEqual(review["rows"][0]["kind"], "none")
        self.assertTrue(all(r["confirmed"] for r in review["rows"]))
