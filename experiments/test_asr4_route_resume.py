"""Synthetic checkpoint recovery and panel comparisons, without audio or GPU access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from experiments import asr4_route_decode as live
from experiments import asr4_route_resume as resume
from experiments import asr4_route_subset as subset
from experiments import asr4_route_whisper as whisper
from src.audio.extract import read_json


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(live, "ROOT", self.root))
        self.enterContext(patch("builtins.print"))
        self.name = "dev-route-fake"
        self.run_dir = live.root_for(self.name)
        self.folder = self.run_dir / "live"
        self.folder.mkdir(parents=True)
        self.base = [dict(match="fake", id=str(i), duration_ms=900, sha256=f"{i:064x}", text="mock")
                     for i in range(3)]
        self.manifest = [dict(row, start_ms=100, end_ms=1000) for row in self.base]
        self.keys = [k for group in live.SOURCES.values() for k in group if k not in live.COMMON]
        self.recipe = dict(sources=self.keys, recurring_only=["turbo-floor", "small-floor"])
        self.jobs = dict(common={k: [0, 1, 2] for k in live.COMMON}, full={k: [0, 1, 2] for k in self.keys},
                         routed={k: [1] if k.endswith("-floor") else [0, 1] for k in self.keys})
        self.enterContext(patch.object(live, "routing_inputs", return_value=(self.base, self.recipe)))
        self.enterContext(patch.object(live, "requests", return_value=(self.jobs, .05)))
        self.verify = self.enterContext(patch.object(resume.bench, "blocks"))
        self.launch = self.enterContext(patch.object(live, "run"))
        self.audio = self.enterContext(patch.object(live.cn, "load_dev", return_value=(self.manifest, ["a", "b", "c"])))
        self.backend = self.enterContext(patch.object(live.cn, "backend"))
        self.whisper = self.enterContext(patch.object(whisper, "measure"))

    def _saved(self, stem):
        path = self.folder / (stem + ".json")
        path.write_bytes(b"existing")
        return path

    def test_unstarted_checkpoint_uses_standard_runner_even_if_other_sources_exist(self):
        old = self._saved("full-turbo")
        resume.run(self.name, "q06")
        self.launch.assert_called_once_with(self.name, "q06")
        self.verify.assert_not_called()
        self.audio.assert_not_called()
        self.assertEqual(old.read_bytes(), b"existing")

    def test_completed_small_verifies_common_and_both_arms_without_loading(self):
        old = [self._saved(name) for name in ("common-small-E", "full-small-floor", "routed-small-floor")]
        resume.run(self.name, "small")
        expected = {"common": {"small-E": [0, 1, 2]}, "full": {"small-floor": [0, 1, 2]},
                    "routed": {"small-floor": [1]}}
        self.verify.assert_called_once_with(self.folder, self.base, expected)
        self.launch.assert_not_called()
        self.audio.assert_not_called()
        self.whisper.assert_not_called()
        self.assertTrue(all(p.read_bytes() == b"existing" for p in old))

    def test_partial_turbo_pair_is_atomic_and_sources_keep_their_own_order(self):
        old = [self._saved("full-turbo-pair"), self._saved("routed-turbo")]

        def decode(checkpoint, waves, pending, emit):
            self.assertEqual(checkpoint, "turbo")
            self.assertEqual(pending, {"full": {"turbo": [0, 1, 2]},
                                       "routed": {"turbo-map": [0, 1], "turbo-floor": [1]}})
            emit("full", "turbo", {"turbo": waves}, {"elapsed_s": 3})
            emit("routed", "turbo-pair", {"turbo-map": ["m0", "m1"], "turbo-floor": ["f1"]}, {"elapsed_s": 2})

        self.whisper.side_effect = decode
        resume.run(self.name, "turbo")
        self.verify.assert_called_once_with(self.folder, self.base, {
            "full": {"turbo-map": [0, 1, 2], "turbo-floor": [0, 1, 2]}, "routed": {"turbo": [0, 1]}})
        self.assertTrue(all(p.read_bytes() == b"existing" for p in old))
        pair = read_json(self.folder / "routed-turbo-pair.json")
        self.assertIn("resume_sha256", pair["summary"])
        self.assertEqual([c["id"] for c in pair["clips"]["turbo-map"]], ["0", "1"])
        self.assertEqual([c["id"] for c in pair["clips"]["turbo-floor"]], ["1"])
        self.assertEqual(len(list(self.folder.glob("*.json"))), 4)

    def test_partial_qwen_only_decodes_gaps_in_alternating_order(self):
        old = [self._saved(name) for name in ("common-q17-team", "full-q17-terms", "routed-q17-terms-pad")]
        self.backend.return_value = (Mock(), {"weights": {"model": "mock"}}, None)
        lock = {"models": {"q17": {"weights": {"model": "mock"}}}}
        with patch.object(resume, "read_json", return_value=lock), \
                patch.object(live.cn, "context", side_effect=lambda name: name), \
                patch.object(live.short, "transform", side_effect=lambda wave, mode: f"{mode}-{wave}"), \
                patch.object(live.cn, "measure", side_effect=lambda waves, *a, **kw: (waves, {"median_s": 2})), \
                patch.object(live, "save_block", wraps=live.save_block) as save:
            resume.run(self.name, "q17")
        self.assertEqual([c.args[0].stem for c in save.call_args_list],
                         ["routed-q17-terms", "routed-q17-compact", "full-q17-compact", "full-q17-terms-pad"])
        last = read_json(self.folder / "full-q17-terms-pad.json")
        self.assertEqual([c["raw_text"] for c in last["clips"]["q17-terms-pad"]], ["pad-a", "pad-b", "pad-c"])
        self.assertTrue(all(p.read_bytes() == b"existing" for p in old))
        self.whisper.assert_not_called()

    def test_corrupted_completed_block_or_input_stops_before_new_decodes(self):
        old = self._saved("full-turbo")
        self.verify.side_effect = ValueError("bad existing block")
        with self.assertRaisesRegex(ValueError, "bad existing"):
            resume.run(self.name, "turbo")
        self.audio.assert_not_called()
        self.verify.side_effect = None
        self.manifest[1]["end_ms"] += 1
        with self.assertRaisesRegex(ValueError, "Changed audio"):
            resume.run(self.name, "turbo")
        self.whisper.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [old])

    def test_reject_link_and_block_created_during_resume(self):
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "link"):
            resume.split_jobs(self.folder, "small", self.jobs)
        self._saved("common-small-E")

        def conflict(checkpoint, waves, pending, emit):
            self._saved("routed-small-floor")
            emit("routed", "small-floor", {"small-floor": ["new"]}, {"elapsed_s": 1})

        self.whisper.side_effect = conflict
        with self.assertRaises(FileExistsError):
            resume.run(self.name, "small")
        self.assertEqual((self.folder / "routed-small-floor.json").read_bytes(), b"existing")

    def test_panel_uses_only_selected_live_sources_and_keeps_hybrid_separate(self):
        raw = {k: [dict(raw_text="historical") for _ in self.base] for k in self.keys}
        batches = ["01", "02", "04"]
        self.enterContext(patch.object(subset.bench, "verify_prior", return_value=dict(batches=batches, cache_sha256={})))
        self.enterContext(patch.object(subset.cache, "load", return_value=(raw, {}, {})))
        self.enterContext(patch.object(subset, "read_lines", return_value=self.base))
        for panel, count in (("four", 4), ("six", 6), ("qwen", 8)):
            keys = [k for k in self.keys if k in subset.PANELS[panel]]
            self.assertEqual(len(keys), count)
            self.assertTrue(all(k.startswith("q") for k in keys))
            schedule = {arm: {key: self.jobs[arm][key] for key in keys} for arm in ("full", "routed")}
            fresh = {a: {k: [dict(raw_text=a if i in schedule[a][k] else "") for i in range(3)] for k in keys}
                     for a in schedule}
            timing = {(a, k): dict(arm=a, requested=len(ids), seconds=len(ids) + .25, retries=1)
                      for a, values in schedule.items() for k, ids in values.items()}
            self.verify.return_value = (fresh, timing, {})
            with self.subTest(panel=panel), patch.object(subset.bench, "select", return_value=self.base) as select, \
                    patch.object(subset.bench, "differences", return_value={}), patch.object(subset, "evaluate"):
                report, _ = subset.compare(self.run_dir, panel)
                self.assertEqual(self.verify.call_args.args[2], schedule)
                self.assertEqual(report["measured_sources"], keys)
                self.assertEqual(select.call_count, 4)
                for index, arm in enumerate(("full", "routed")):
                    live_call, hybrid_call = select.call_args_list[2 * index:2 * index + 2]
                    self.assertEqual(live_call.args[1:], (fresh[arm], dict(sources=keys, recurring_only=[]), schedule[arm]))
                    self.assertEqual(hybrid_call.args[1:], ({**raw, **fresh[arm]}, self.recipe, self.jobs[arm]))
                    n = 3 if arm == "full" else 2
                    self.assertEqual(report["totals"][arm],
                                     dict(seconds=(n + .25) * count, requests=n * count, retries=count))
                self.assertTrue(all(c == dict(among_requested=2, full_vs_saved=3)
                                    for c in report["changed_inputs"].values()))

    def test_panel_rejects_missing_sources_and_existing_destination(self):
        self.recipe["sources"] = [k for k in self.keys if k != "q17-terms"]
        with patch.object(subset.bench, "verify_prior", return_value={}), self.assertRaisesRegex(ValueError, "sources"):
            subset.compare(self.run_dir, "four")
        self.verify.assert_not_called()
        (self.run_dir / "subset-four").mkdir()
        with patch.object(subset, "compare") as compare, self.assertRaises(FileExistsError):
            subset.run(self.name, "four", False)
        compare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
