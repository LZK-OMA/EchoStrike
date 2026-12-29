"""离线整段批处理的合成测试。无需读取任何实际比赛。"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments.callout_batch import align_clip, caller_context, clips, exclude_known, main, recording_clock, waveform
from src.multiasr.review import ReviewRegions


def metadata():
    return dict(match="demo", id="piece", source="demo", round=1, speaker="p",
                start_ms=100, onset_ms=300, end_ms=900, sha256="hash",
                duration_ms=800, audio="audio/piece.wav")


def view():
    match = dict(match="demo", sample_ms=125, teams={"alpha": ["p"], "bravo": ["q"]},
                 rounds=[dict(round=1, start_ms=0, end_ms=4000)], sync=dict(verified=False, offset_ms=0))
    return SimpleNamespace(match=match, regions=ReviewRegions.load())


class BatchTests(unittest.TestCase):
    def test_a_match_label_alone_cannot_join_another_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            replay = view()
            data = replay.match
            for name in ("match", "summary"):
                (root / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(recording_clock(root, replay, None), (data["sync"], 0))
            for change in (dict(teams={"other": ["a"]}), dict(sample_ms=200), dict(rounds=[])):
                other = SimpleNamespace(match=dict(data, **change))
                with self.assertRaises(ValueError):
                    recording_clock(root, other, None)

    def test_cli_accepts_private_models_and_optional_profile_together(self):
        argv = ["batch", "--root", "local", "--output", "new", "--split", "dev",
                "--whisper-dir", "weights", "--domain-profile", "speech"]
        with patch("sys.argv", argv), patch("experiments.callout_batch.run", return_value={"clips": 1}) as run:
            main()
        self.assertEqual(run.call_args.kwargs["whisper_dir"], Path("weights"))
        self.assertEqual(run.call_args.kwargs["domain_profile"], Path("speech"))

    def test_scene_smokes_can_anchor_a_warning_without_any_enemy_positions(self):
        replay, row = view(), metadata()
        smoke = dict(xyz=[20, 40, 3], pos=[530, 325], owner="not_needed")
        caller = dict(alive=True, side="T", xyz=[0, 0, 0])
        frame = dict(time=250, players={"p": caller}, smokes=[smoke])
        replay.frames = lambda n: [frame]
        raw = dict(id="piece", match="demo", duration_ms=800, sha256="hash", text="烟后有一个", calls=[],
                   raw_text="烟后有一个", raw_status="original", selected="mock")

        def warning():
            out = caller_context([row], [raw], replay, dict(verified=True), 0)[1][0]
            self.assertEqual(out["calls"], [])
            return out["smoke_hint"]

        self.assertEqual(warning()["pos"], smoke["pos"])
        self.assertNotIn("owner", warning())
        frame["smokes"].append(dict(xyz=[10, 35, 4], pos=[540, 322]))
        self.assertNotIn("pos", warning())

    def test_exclude_development_recordings_before_loading_audio(self):
        rows = [dict(metadata(), sha256=c*64) for c in "abcba"]
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder)/"exclude.txt"
            manifest.write_text("b"*64+"\n", encoding="utf8")
            self.assertEqual(exclude_known(rows, manifest), [rows[i] for i in (0, 2, 4)])
            for bad in ("", "A"*64, "c", "123\n", "d"*64, "a"*64+"\n"+"a"*64, "\n".join(c*64 for c in "abc")):
                manifest.write_text(bad, encoding="utf8")
                with self.assertRaises(ValueError):
                    exclude_known(rows, manifest)

    def test_clock_is_applied_once_and_belongs_to_this_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            replay = view()
            clock = root / "clock.json"
            summary = dict(match="demo", sync=replay.match["sync"], input_sha256="digest")
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            points = [dict(audio_ms=t, replay_ms=t-60) for t in (100, 1400, 2700, 1800)]
            write = lambda key: clock.write_text(
                json.dumps(dict(match="demo", demo_sha256=key, anchors=points)), encoding="utf8")
            write("unrelated")
            with self.assertRaises(ValueError):
                recording_clock(root, replay, clock)
            write("digest")
            sync, offset = recording_clock(root, replay, clock)
            self.assertEqual(offset, -60)
            self.assertTrue(sync["verified"])
            summary["sync"] = replay.match["sync"] = sync
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            self.assertEqual(recording_clock(root, replay, None), (sync, 0))
            with self.assertRaises(ValueError):
                recording_clock(root, replay, clock)

    def test_predictions_and_metadata_are_isolated_from_reference_and_enemy_fields(self):
        row = metadata()
        with patch("experiments.callout_batch.split_rows", return_value=[
                dict(row, transcript="hidden", calls=[{"location": "site_b", "count": 3}], status="ok")]):
            self.assertEqual(clips(None, "dev"), [row])
        replay = view()
        replay.frames = lambda n: [dict(time=t, players={"p": dict(side="CT" if t == 125 else "T"),
                                                        "q": dict(side="T", alive=True)}) for t in (125, 250)]
        raw = dict(id="piece", match="demo", duration_ms=800, sha256="hash", text="去B了", calls=[],
                   raw_text="去B了", raw_status="original", selected="mock", derived_from_enemies=True,
                   side_reports=[dict(location="site_b", count=None, kind="site")])
        linked, final = caller_context([row], [raw], replay, dict(verified=True), -60)
        self.assertEqual((row["onset_ms"], linked[0]["onset_ms"], final[0]["onset_ms"]), (300, 240, 240))
        self.assertEqual((raw["calls"], linked[0]["calls"]), ([], []))
        self.assertNotIn("derived_from_enemies", linked[0])
        self.assertEqual(final[0]["calls"], [dict(location="site_b", count=None)])
        self.assertEqual(caller_context([row], [raw], replay, dict(verified=True), 0)[1][0]["calls"], [])
        for invalid in ([], [raw, raw], [dict(raw, sha256="different")], [dict(raw, speaker="other")]):
            with self.assertRaises(ValueError):
                caller_context([row], invalid, replay, dict(verified=True), 0)

    def test_outside_onset_cannot_borrow_a_frame_from_this_round(self):
        row = metadata()
        replay = view()
        rd = replay.match["rounds"][0]
        begin = align_clip(row, -300, rd)
        self.assertEqual((begin["start_ms"], begin["onset_ms"], begin["end_ms"]), (-200, 0, 600))
        self.assertNotIn("outside_onset_ms", begin)
        self.assertNotIn("outside_onset_ms", align_clip(dict(row, onset_ms=None), -1, rd))
        with self.assertRaises(ValueError):
            align_clip(row, 0, dict(rd, round=2))
        replay.frames = lambda n: [dict(time=t, players={"p": dict(side="CT")}) for t in (0, 3990)]
        raw = dict(id="piece", match="demo", duration_ms=800, sha256="hash", text="全B", calls=[],
                   raw_text="全B", raw_status="original", selected="mock",
                   side_reports=[dict(location="site_b", count=None, kind="site")])
        for offset in (-301, 3700):
            linked, final = caller_context([row], [raw], replay, dict(verified=True), offset)
            self.assertIsNone(linked[0]["onset_ms"])
            self.assertEqual(linked[0]["outside_onset_ms"], 300 + offset)
            self.assertEqual(final[0]["calls"], [])
            self.assertEqual(final[0]["text"], raw["text"])
            self.assertEqual(final[0]["end_ms"] - final[0]["start_ms"], 800)
        self.assertEqual(metadata(), row)

    def test_audio_input_identity_and_length(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "audio").mkdir()
            row = metadata()
            path = root / row["audio"]
            sf.write(path, np.zeros(12800, dtype=np.float32), 16000)
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(len(waveform(root, row)), 12800)
            for values in (dict(sha256="other"), dict(audio="audio/../file.wav"), dict(duration_ms=799)):
                with self.assertRaises(ValueError):
                    waveform(root, {**row, **values})
