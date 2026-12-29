"""Synthetic validation of the paired live benchmark. No model calls or saved runs."""
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_route_eval as trial


def row(index):
    return dict(match="mock", id=str(index), sha256=f"{index:064x}", duration_ms=700 + 10 * index,
                raw_text=f"raw-{index}", text=f"caption-{index}", calls=[], selected="base")


class RouteEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.base = [row(i) for i in range(3)]

    def test_sparse_alignment_checks_every_requested_identity(self):
        clips = [row(0), row(2)]
        aligned = trial.align(self.base, [0, 2], clips)
        self.assertEqual([r["raw_text"] for r in aligned], ["raw-0", "", "raw-2"])
        self.assertEqual(aligned[1]["sha256"], self.base[1]["sha256"])
        for indices in ([2, 0], [0, 0], [0, 3], [False, 2], [-1, 2], [0], [0, 1, 2]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                trial.align(self.base, indices, clips)
        for field, value in (("id", "x"), ("sha256", "wrong"), ("duration_ms", 701),
                             ("split", "other"), ("raw_text", None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trial.align(self.base, [0, 2], [dict(row(0), **{field: value}), row(2)])

    def test_pairing_never_drops_an_unmatched_row(self):
        changed = [row(0), dict(row(1), raw_text="new", selected="alt"), row(2)]
        self.assertEqual(trial.differences(self.base, changed),
                         dict(raw_text=1, text=0, calls=0, selected=1))
        for invalid in (changed[:2], changed[::-1]):
            with self.assertRaises(ValueError):
                trial.differences(self.base, invalid)

    def test_replay_retimes_cpu_but_checks_recorded_composition_and_requests(self):
        def summary(post):
            totals = {}
            for arm, calls, decode, planning in (("common", 6, 3, 0), ("full", 10, 8, 0), ("routed", 5, 4, .5)):
                shared = 0 if arm == "common" else totals["common"]["combined_s"]
                elapsed = decode + planning + post + shared
                totals[arm] = dict(requests=calls, retries=1, decode_s=decode, planning_s=planning,
                                   post_s=post, combined_s=elapsed, rtf=elapsed / 10)
            return dict(audio_s=10, totals=totals)

        saved, replay = summary(.25), summary(.125)
        trial._verify_totals(saved, replay)
        for arm, change in (("full", {"requests": 9}), ("routed", {"retries": 2}),
                            ("common", {"decode_s": 2}), ("full", {"planning_s": .125, "post_s": .125}),
                            ("common", {"post_s": float("nan")}), ("routed", {"planning_s": -.5, "post_s": 1.25}),
                            ("full", {"combined_s": 8.25, "rtf": .825}), ("routed", {"rtf": .99})):
            with self.subTest(arm=arm, change=change), patch.dict(saved["totals"][arm], change), \
                    self.assertRaises(ValueError):
                trial._verify_totals(saved, replay)

    def test_select_exposes_only_decoded_slots_to_correction(self):
        recipe = dict(sources=["source"], recurring_only=[])
        with patch.object(trial, "Corrector"), patch.object(trial.previous, "_correct") as correct, \
                patch.object(trial.previous, "_select", return_value=self.base) as select:
            corrected = []

            def capture(key, clips, engine):
                corrected.extend(c["id"] for c in clips)
                return [row(1)]

            correct.side_effect = capture
            trial.select(self.base, {"source": self.base}, recipe, {"source": [1]})
            self.assertEqual(corrected, ["1"])
            supplied = select.call_args.args[1][0]
            self.assertEqual([r["text"] for r in supplied], ["", "caption-1", ""])
            self.assertEqual([r["raw_text"] for r in supplied], ["", "raw-1", ""])

    def test_qwen_elapsed_includes_preprocessing_and_rejects_setting_drift(self):
        weights = {"q06": dict(model="mock", weights={"model": "digest"})}
        info = dict(model="mock", weights=weights["q06"]["weights"], precision="bf16",
                    max_new_tokens=96, attention="sdpa", batch_size=12, context="fixed",
                    guard=None, transform="original", median_s=4.0, preprocess_s=.25,
                    elapsed_s=4.25, load_s=1, peak_allocated_mib=100, retries=0, repeats=1)
        with patch.object(trial.live, "settings", return_value=("fixed", "original", 12, False)):
            trial._validate_settings("q06-map", info, weights, {})
            for field, wrong in (("elapsed_s", 4), ("load_s", float("inf")), ("batch_size", 24),
                                 ("guard", "length-or-list-v1"), ("precision", "fp16")):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    trial._validate_settings("q06-map", dict(info, **{field: wrong}), weights, {})
            with self.assertRaises(ValueError):
                trial._validate_settings("q06-map", dict(info, median_s=5, preprocess_s=-.75), weights, {})

    def test_turbo_pair_has_one_elapsed_time_and_requires_both_sources(self):
        keys = ("turbo-map", "turbo-floor")
        jobs = {"routed": {keys[0]: [0, 1, 2], keys[1]: [1]}}
        path = Path("mock")
        model = trial.wh.CHECKPOINTS["turbo"]
        info = dict(language="zh", model=model.stem, weights={model.name: "digest"}, precision="fp16",
                    batch_size=8, temperature=0, without_timestamps=True, sample_len=48,
                    prompt_guard="length-or-list-v1", prompts={"turbo-" + k: p for k, p in trial.wh.PROMPTS.items()},
                    calls=4, requests_by_source=dict(zip(keys, [3, 1])), retries_by_source=dict.fromkeys(keys, 0),
                    encoded_clips=3, retries=0, device="mock", shared_encoder_s=2,
                    decoder_s=dict.fromkeys(keys, 1), elapsed_s=4.2, load_s=1, peak_allocated_mib=200)
        record = dict(split="dev", arm="routed", group="turbo-pair", manifest_sha256=trial.live.cn.DEV_SHA,
                      guarded_sha256=trial.cache.GUARDED, router_sha256=trial.live.ROUTER, runner_sha256="code",
                      whisper_sha256="code", request_planning_s=.01, summary=info,
                      clips={keys[0]: self.base, keys[1]: [row(1)]})
        frozen = {"checkpoints": {model.stem: "digest"}}
        with patch.object(trial, "_frozen", return_value=frozen), patch.object(trial, "sha256", return_value="code"), \
                patch.object(trial, "read_json", side_effect=lambda p: {"models": {}} if p == trial.trio.LOCK else record):
            ordered, times, _ = trial.blocks(path, self.base, jobs)
            self.assertEqual(list(times), ["routed-turbo-pair"])
            self.assertEqual(times["routed-turbo-pair"]["seconds"], 4.2)
            self.assertEqual(times["routed-turbo-pair"]["requested"], 4)
            self.assertEqual([r["raw_text"] for r in ordered["routed"][keys[1]]], ["", "raw-1", ""])
            for mutation in ({"arm": "full"}, {"clips": {keys[0]: self.base}},
                             {"summary": dict(info, calls=3)}, {"summary": dict(info, retries=5)},
                             {"summary": dict(info, encoded_clips=4)}, {"summary": dict(info, retries=1)},
                             {"summary": dict(info, requests_by_source=dict.fromkeys(keys, 2))}):
                with patch.dict(record, mutation), self.assertRaises(ValueError):
                    trial.blocks(path, self.base, jobs)


if __name__ == "__main__":
    unittest.main()
