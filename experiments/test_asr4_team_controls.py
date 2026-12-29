"""Synthetic guard and paired-score checks. No local ASR-4 data required."""
import tempfile
import unittest
from pathlib import Path

from experiments.asr4_metrics import score
from experiments.asr4_team_controls import _aligned, _check_revision, _manifest, _row
from experiments.prepare_asr4 import sha256, write_jsonl


class ControlTests(unittest.TestCase):
    def test_manifest_drops_pilot_and_rejects_other_batches_or_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dataset/dev.jsonl"
            path.parent.mkdir()
            clip = dict(split="dev", pilot=False, id="sample")
            write_jsonl(path, [dict(clip, pilot=True, id="pilot"), clip])
            snapshot = dict(split="dev", files=["01", "02", "04"],
                            all=dict(clips=1), manifest_sha256=sha256(path))
            self.assertEqual(_manifest(root, snapshot), [clip])
            for change in (dict(split="test"), dict(files=["01", "02", "05"]), dict(all=dict(clips=2))):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    _manifest(root, dict(snapshot, **change))
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Changed development input"):
                _manifest(root, snapshot)

    def test_cache_pairing_checks_the_whole_identity(self):
        identity = dict(match="fixture", id="clip", sha256="a" * 64)
        rows = [dict(identity, start_ms=100, end_ms=400)]
        clip = dict(identity, duration_ms=300)
        _aligned(rows, [clip])
        for bad in ([], [clip, clip], *([dict(clip, **{key: None})] for key in clip)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _aligned(rows, bad)

    def test_only_additive_presence_changes_preserve_the_paired_interpretation(self):
        old = dict(match="fixture", id="clip", split="dev", status="ok",
                   transcript="B1 B2", has_location=True, calls=[])
        new = dict(old, calls=[dict(location=place, count=None) for place in ("B1", "B2")])
        _check_revision([old], [new])
        for change in (dict(split="test"), dict(status="review"), dict(id="other"),
                       dict(transcript="B"), dict(calls=[dict(location="B1", count=1)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _check_revision([old], [dict(new, **change)])
        with self.assertRaises(ValueError):
            _check_revision([new], [old])

        prediction = [dict(match="fixture", id="clip", duration_ms=800, text="B1", calls=new["calls"][:1])]
        before, after = score([old], prediction), score([new], prediction)
        row = _row("selection/trio", before, after, before)
        self.assertEqual((row["added_hits"], row["added_targets"]), (1, 2))
        self.assertEqual((row["v4_false_alarms"], row["false_alarms"]), (1, 0))
        self.assertEqual(row["cer"], row["v4_cer"])
        self.assertIsNone(row["joint_accuracy"])
        with self.assertRaisesRegex(ValueError, "Cannot reproduce v4"):
            _row("selection/trio", before, after, dict(before, tp=1))


if __name__ == "__main__":
    unittest.main()
