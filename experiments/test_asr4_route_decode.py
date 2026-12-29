"""Exercise the live routing orchestrator with synthetic data and mock decoders."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from experiments import asr4_route_decode as trial
from experiments import asr4_route_whisper
from src.audio.extract import read_json


class RouteDecodeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(trial, "ROOT", self.root))
        self.enterContext(patch("builtins.print"))
        self.name = "dev-route-synthetic"
        self.live = self.root / "runs" / self.name / "live"
        self.base = [dict(match="demo", id=f"clip-{i}", sha256=f"{i:064x}", duration_ms=ms,
                          text=f"caption-{i}", calls=[], transcript="hidden", speaker="hidden")
                     for i, ms in enumerate((710, 1000, 1380))]
        self.rows = [dict(r, start_ms=20, end_ms=20 + r["duration_ms"]) for r in self.base]
        self.waves = ["wave-0", "wave-1", "wave-2"]
        self.keys = [key for group in trial.SOURCES.values() for key in group if key not in trial.COMMON]
        self.loader = self.enterContext(patch.object(trial.cn, "load_dev", return_value=(self.rows, self.waves)))
        self.backend = self.enterContext(patch.object(trial.cn, "backend"))
        self.whisper = self.enterContext(patch.object(asr4_route_whisper, "measure"))

    def _mock_schedule(self):
        self.enterContext(patch.object(trial, "routing_inputs", return_value=(self.base, {"sources": self.keys})))
        return self.enterContext(patch.object(trial, "routes", side_effect=[
            self.keys, (), tuple(k for k in self.keys if not k.endswith("-floor"))]))

    def test_requests_separate_common_full_and_sparse_routes(self):
        router = self._mock_schedule()
        with patch.object(trial, "perf_counter", side_effect=[10, 10.25]):
            schedule, seconds = trial.requests(self.base, self.keys)
        self.assertEqual(router.call_args_list, [call(r["text"], r["duration_ms"], self.keys) for r in self.base])
        self.assertEqual(seconds, .25)
        self.assertEqual(schedule["common"], {k: [0, 1, 2] for k in ("q17-team", "q06-terms", "small-E")})
        self.assertEqual(schedule["full"], {k: [0, 1, 2] for k in self.keys})
        self.assertEqual(schedule["routed"], {k: [0] if k.endswith("-floor") else [0, 2] for k in self.keys})
        self.assertEqual(len(schedule["full"]), 12)

    def test_source_prompts_transforms_batch_sizes_and_guards(self):
        prompts = trial.short.CONTEXTS
        expected = {
            "q06-map": ("map", "original", 12, False),
            "q06-terms": ("terms", "original", 12, True),
            "q06-compact": (prompts["compact"], "original", 24, True),
            "q06-spoken": (prompts["spoken"], "original", 24, True),
            "q06-slow": (prompts["compact"], "slow", 24, True),
            "q06-pad": (prompts["compact"], "pad", 24, True),
            "q17-team": ("team", "original", 12, True),
            "q17-terms": ("terms", "original", 12, True),
            "q17-compact": (prompts["compact"], "original", 12, True),
            "q17-terms-pad": (prompts["terms"], "pad", 12, True),
        }
        with patch.object(trial.cn, "context", side_effect=lambda name: name):
            self.assertEqual({k: trial.settings(k) for model in ("q06", "q17") for k in trial.SOURCES[model]},
                             expected)

    def test_qwen_runs_common_once_alternates_arms_and_preserves_request_order(self):
        weights = {"fake": "digest"}
        self.backend.return_value = (Mock(), {"weights": weights}, None)
        lock = {"models": {"q17": {"weights": weights}}}
        groups = trial.SOURCES["q17"][1:]
        requested = dict(common={"q17-team": [0, 1, 2]}, full={key: [0, 1, 2] for key in groups},
                         routed={key: [2, 0] for key in groups})
        emit = Mock()
        with patch.object(trial, "read_json", return_value=lock), \
                patch.object(trial.short, "transform", side_effect=lambda w, mode: f"{mode}-{w}"), \
                patch.object(trial.cn, "context", side_effect=lambda name: name), \
                patch.object(trial.cn, "measure", side_effect=lambda waves, *a, **kw: (waves, {"median_s": 3})), \
                patch.object(trial, "perf_counter", side_effect=range(14)):
            trial.measure_qwen("q17", self.waves, requested, emit)
        self.assertEqual([c.args[:2] for c in emit.call_args_list], [
            ("common", "q17-team"), ("full", "q17-terms"), ("routed", "q17-terms"),
            ("routed", "q17-compact"), ("full", "q17-compact"), ("full", "q17-terms-pad"),
            ("routed", "q17-terms-pad")])
        self.assertEqual(emit.call_args.args[2], {"q17-terms-pad": ["pad-wave-2", "pad-wave-0"]})
        self.assertTrue(all(c.args[3]["elapsed_s"] == 4 for c in emit.call_args_list))
        self.backend.assert_called_once()

    def test_whisper_filter_and_grouped_output_identity(self):
        self._mock_schedule()

        def measure(checkpoint, waves, requested, emit):
            self.assertEqual(checkpoint, "turbo")
            self.assertEqual(waves, self.waves)
            self.assertEqual(requested, {
                "full": {k: [0, 1, 2] for k in ("turbo", "turbo-map", "turbo-floor")},
                "routed": {"turbo": [0, 2], "turbo-map": [0, 2], "turbo-floor": [0]}})
            emit("routed", "turbo-pair", {"turbo-map": ["x", "y"], "turbo-floor": ["z"]}, {"elapsed_s": 1})

        self.whisper.side_effect = measure
        trial.run(self.name, "turbo")
        record = read_json(self.live / "routed-turbo-pair.json")
        self.assertEqual(record["split"], "dev")
        self.assertEqual(record["router_sha256"], trial.ROUTER)
        self.assertIn("whisper_sha256", record)
        for source, pairs in (("turbo-map", [(0, "x"), (2, "y")]), ("turbo-floor", [(0, "z")])):
            self.assertEqual(record["clips"][source], [
                dict(**{k: self.base[i][k] for k in ("match", "id", "sha256", "duration_ms")}, raw_text=value)
                for i, value in pairs])
        self.backend.assert_not_called()

    def test_save_rejects_cardinality_type_path_and_duration_errors_without_publication(self):
        path = self.root / "routed-turbo-pair.json"
        schedule = {"routed": {"turbo-map": [0, 1], "turbo-floor": [2]}}
        for texts, seconds, dest in (([], 1, path), (["a", "b"], 1, path), ([None], 1, path),
                                      (["a"], 0, path), (["a"], 1, self.root / "wrong.json")):
            with self.subTest(texts=texts, seconds=seconds, dest=dest), self.assertRaises(ValueError):
                trial.save_block(dest, self.base, schedule, "routed", "turbo-pair",
                                 {"turbo-map": ["x", "y"], "turbo-floor": texts}, {"elapsed_s": seconds}, .1)
            self.assertEqual(list(self.root.iterdir()), [])
        path.write_bytes(b"previous")
        with self.assertRaises(FileExistsError):
            trial.save_block(path, self.base, schedule, "routed", "turbo-pair",
                             {"turbo-map": ["x", "y"], "turbo-floor": ["a"]}, {"elapsed_s": 1}, .1)
        self.assertEqual(path.read_bytes(), b"previous")

    def test_invalid_names_fail_before_any_read(self):
        with patch.object(trial, "routing_inputs") as inputs:
            for name in ("test-v1", "dev-route-", "dev-route-../x", "dev-route-a/../b", r"dev-route-a\b"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    trial.run(name, "q06")
            inputs.assert_not_called()
        self.loader.assert_not_called()
        self.assertFalse(self.live.exists())

    def test_conflicting_late_block_stops_all_measurement(self):
        self._mock_schedule()
        self.live.mkdir(parents=True)
        existing = self.live / "routed-turbo-pair.json"
        existing.write_bytes(b"untouched")
        with self.assertRaises(FileExistsError):
            trial.run(self.name, "turbo")
        self.assertEqual(list(self.live.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"untouched")
        self.whisper.assert_not_called()
        self.backend.assert_not_called()

    def test_alignment_failure_precedes_schedule_and_inference(self):
        router = self._mock_schedule()
        self.rows[0]["end_ms"] += 1
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            trial.run(self.name, "q17")
        router.assert_not_called()
        self.backend.assert_not_called()
        self.assertFalse(self.live.exists())

    def test_changed_baseline_stops_before_data_and_routing(self):
        with patch.object(trial, "_plan", return_value={}), patch.object(trial, "sha256", return_value="wrong"), \
                patch.object(trial, "read_lines") as captions, self.assertRaisesRegex(ValueError, "baseline"):
            trial.run(self.name, "small")
        captions.assert_not_called()
        self.loader.assert_not_called()
        self.whisper.assert_not_called()


if __name__ == "__main__":
    unittest.main()
