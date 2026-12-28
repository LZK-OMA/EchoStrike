"""Synthetic regression for the selective third recognizer and sparse follow-up."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_cascade_common as common, asr4_cascade_decode as cascade
from experiments import asr4_route_decode as live
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


KEYS = ("q17-terms", "q06-map", "turbo", "q06-compact", "q06-pad", "q06-slow",
        "q06-spoken", "q17-compact", "q17-terms-pad", "turbo-map", "turbo-floor", "small-floor")


def clip(i, text, ms=850):
    return dict(id=str(i), match="synthetic", duration_ms=ms, sha256=f"{i:064x}", raw_text=text, text=text)


class RoutingTests(unittest.TestCase):
    def test_disagreement_triggers_need_evidence(self):
        for a, b in (("A大？A大？", "a大a大"), ("B", "b！"), ("今天", "明天"), ("", "")):
            self.assertFalse(common.need_small(a, b), (a, b))
        for a, b in (("今天", ""), ("问问", "问"), ("好啊", "两个人"), ("B1", "B2"), ("中路", "收到")):
            self.assertTrue(common.need_small(a, b), (a, b))
            self.assertTrue(common.need_small(b, a), (b, a))
        with self.assertRaises(ValueError):
            common.requests([[clip(0, "x")], []])

    def test_original_duration_and_policy_changes(self):
        initial = live.routes("今天", 999, KEYS)
        self.assertEqual(cascade.route("今天", 999, KEYS, "original"), initial)
        self.assertEqual(cascade.route("今天", 1000, KEYS), ())
        lean = cascade.route("今天", 999, KEYS)
        self.assertEqual(lean, ("q06-compact", "q06-slow", "q06-spoken", "q17-terms-pad"))
        self.assertEqual(cascade.route("今天", 999, KEYS, "no-padding"), lean[:-1])
        self.assertIn("q06-pad", cascade.route("今天", 999, KEYS, "balanced"))
        self.assertIn("q17-compact", cascade.route("今天", 999, KEYS, "no-map"))
        for policy in cascade.POLICIES[1:]:
            requests = cascade.route("今天", 999, KEYS[::-1], policy)
            self.assertNotIn("q06-map", requests)
            self.assertEqual(tuple(k for k in initial[::-1] if k in requests), requests)
        with self.assertRaises(ValueError):
            cascade.route("你好", 1000, KEYS, "invalid")
        with self.assertRaises(ValueError):
            cascade.route("你好", 0, KEYS)

    def test_enriched_adds_only_three_checks_for_safe_weak_evidence(self):
        for text in ("小道区", "中路来了中路来了", "哎沙地"):
            self.assertTrue(cascade.needs_confirmation(text, 1400), text)
            lean = set(cascade.route(text, 1400, KEYS, "lean"))
            extra = {"q06-compact", "q17-compact", "turbo-map"}
            self.assertEqual(cascade.route(text, 1400, KEYS[::-1], "enriched"),
                             tuple(k for k in KEYS[::-1] if k in lean | extra))
        for text in ("小道区？", "我去小道区", "守沙地", "两个中路", "给中路烟", "没见小道区",
                     "中路来了？中路来了？", "B"):
            self.assertFalse(cascade.needs_confirmation(text, 1400), text)
            self.assertEqual(cascade.route(text, 1400, KEYS, "enriched"), cascade.route(text, 1400, KEYS, "lean"))

    def test_single_letter_and_existing_floor_are_fixed(self):
        for policy in cascade.POLICIES:
            for text in ("", "B", "Ｂ！", "B2层", "B一和B二"):
                self.assertEqual(cascade.route(text, 750, KEYS, policy), (), (text, policy))

    def test_repeated_questions_and_friendly_cues_block_floor_prompts(self):
        for text in ("B层？B层？", "标有？标有？", "别别？", "我去B门", "没有敌人", "给我烟"):
            for policy in cascade.POLICIES:
                requests = cascade.route(text, 850, KEYS, policy)
                self.assertFalse(set(requests) & {"small-floor", "turbo-floor"}, (text, policy))
            self.assertFalse(set(cascade.route(text, 850, KEYS)) & {"q06-slow", "q17-terms", "q17-compact"})
            self.assertIsNone(cascade.floors.choose(text, 850, [], [], []))

    def test_motion_classifier_and_recurring_views_have_matching_indices(self):
        inputs = [clip(0, "B"), clip(1, "B层B层", 1300), clip(2, "别过去两个", 1200),
                  clip(3, "比三个比三个", 1100), clip(4, "标有标有", 1200)]
        jobs = cascade.schedule(inputs, {"sources": KEYS}, "lean")
        self.assertEqual(jobs["turbo-floor"], [1, 4])
        self.assertEqual(jobs["small-floor"], [1, 4])
        self.assertEqual(jobs["turbo-map"], [1, 2, 3, 4])
        self.assertEqual(jobs["turbo"], [2, 3])
        self.assertNotIn("q06-map", jobs)
        self.assertTrue(all(0 not in indices for indices in jobs.values()))


class CascadeFilesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(live, "ROOT", self.root))
        self.enterContext(patch("builtins.print"))
        self.name = "dev-cascade-mock"
        self.folder = common.root(self.name)
        self.folder.parent.mkdir(parents=True)
        self.anchor = [clip(0, "B"), clip(1, "B层B层"), clip(2, "标有标有")]
        self.pair = [self.anchor, [clip(0, "B"), clip(1, "B2"), clip(2, "收到")]]
        self.streams = self.enterContext(patch.object(common, "streams", return_value=(self.anchor, self.pair, {})))
        self.rows = [dict(r, start_ms=100, end_ms=950) for r in self.anchor]
        self.audio = self.enterContext(patch.object(live.cn, "load_dev", return_value=(self.rows, ["a", "b", "c"])))
        self.whisper = self.enterContext(patch.object(common.wh, "measure"))
        self.enterContext(patch.object(common.bench, "publish", side_effect=self.fake_publish))
        self.enterContext(patch.object(live.cn, "backend", side_effect=AssertionError("Unexpected model load")))
        self.plan = {"checkpoints": {"small": "mock"}, "prompt": "synthetic"}
        self.enterContext(patch.object(common.wh, "_frozen", return_value=self.plan))

    def fake_publish(self, out, data, predictions):
        # Isolate the Small cache contract from directory renames in the benchmark publisher.
        (out / "private").mkdir(parents=True)
        (out / "summary.json").write_text(json.dumps(data), encoding="utf8")
        (out / "private/small.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in predictions["small"]), encoding="utf8")

    def fake_small(self, checkpoint, waves, jobs, emit):
        self.assertEqual(checkpoint, "small")
        ids = jobs["common"]["small-E"]
        n = len(ids)
        stats = dict(calls=n, encoded_clips=n, requests_by_source={"small-E": n}, retries_by_source={"small-E": 0},
                     retries=0, language="zh", model="small", weights={"small.pt": "mock"}, precision="fp16",
                     batch_size=1, temperature=0, prompt_guard="length-v1", history=False, initial_prompt="synthetic",
                     elapsed_s=2.5, load_s=1, peak_allocated_mib=5)
        emit("common", "small-E", {"small-E": [waves[i] for i in ids]}, stats)

    def test_invalid_or_used_destination_precedes_reads(self):
        for name in ("test-v1", "dev-cascade-", "dev-cascade-a/../x", r"dev-cascade-a\b"):
            with self.assertRaises(ValueError):
                common.decode(name, "full")
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ValueError):
            common.root(self.name)
        out = self.folder / "small-full"
        out.mkdir(parents=True)
        (out / "keep").write_text("previous")
        with self.assertRaises(FileExistsError):
            common.decode(self.name, "full")
        self.assertEqual((out / "keep").read_text(), "previous")
        self.streams.assert_not_called()
        self.audio.assert_not_called()
        self.whisper.assert_not_called()

    def test_audio_mismatch_prevents_decoding(self):
        for field, wrong in (("sha256", "bad"), ("end_ms", 999), ("id", "different")):
            with patch.dict(self.rows[1], {field: wrong}), self.assertRaisesRegex(ValueError, "audio"):
                common.decode(self.name, "gated")
        self.whisper.assert_not_called()

    def test_sparse_and_full_round_trip_restore_identity_without_filling_skips(self):
        self.whisper.side_effect = self.fake_small
        for arm, expected, values in (("gated", [1, 2], ["", "b", "c"]), ("full", [0, 1, 2], ["a", "b", "c"])):
            with self.subTest(arm=arm), patch.object(common, "perf_counter", side_effect=[5, 5.25]):
                common.decode(self.name, arm)
                self.assertEqual(self.whisper.call_args.args[2], {"common": {"small-E": expected}})
                aligned, summary = common.load(self.name, arm, self.anchor, self.pair)
                self.assertEqual([r["id"] for r in aligned], ["0", "1", "2"])
                self.assertEqual([r["raw_text"] for r in aligned], values)
                self.assertEqual(summary["planning_s"], 0 if arm == "full" else .25)

    def test_reject_invalid_saved_counts_timing_code_and_row_order(self):
        self.whisper.side_effect = self.fake_small
        common.decode(self.name, "gated")
        data = read_json(self.folder / "small-gated/summary.json")
        for bad in ({"arm": "full"}, {"code_sha256": "other"}, {"planning_s": float("inf")},
                    {"stats": dict(data["stats"], requests_by_source={"small-E": 3})},
                    {"stats": dict(data["stats"], retries=3, retries_by_source={"small-E": 3})}):
            with patch.object(common, "read_json", return_value=dict(data, **bad)), self.assertRaises(ValueError):
                common.load(self.name, "gated", self.anchor, self.pair)
        with patch.object(common, "read_lines", return_value=self.anchor[:2]), self.assertRaises(ValueError):
            common.load(self.name, "gated", self.anchor, self.pair)

    def test_new_primary_must_reproduce_previous_choices(self):
        with patch.object(common, "load", return_value=(self.anchor, {})), \
                patch.object(common, "reconstruct", return_value=self.anchor[::-1]), \
                patch.object(common, "verified", return_value=self.root / "unused"), \
                patch.object(cascade, "read_lines", return_value=self.anchor), self.assertRaisesRegex(ValueError, "primary"):
            cascade.primary(self.name)

    def test_pair_emission_verification_and_resuming_without_model(self):
        self.folder.mkdir()
        self.anchor[0] = clip(0, "小道区")
        self.enterContext(patch.object(cascade, "primary", return_value=self.anchor))
        self.enterContext(patch.object(live, "routing_inputs", return_value=(self.anchor, {"sources": KEYS})))

        def measure(checkpoint, waves, requests, emit):
            self.assertEqual(checkpoint, "turbo")
            self.assertEqual(requests, {"routed": {"turbo-map": [0, 1, 2], "turbo-floor": [1, 2]}})
            emit("routed", "turbo-pair", {"turbo-map": ["v", "x", "y"], "turbo-floor": ["z", "w"]}, {"elapsed_s": 1})

        self.whisper.side_effect = measure
        cascade.run(self.name, "turbo")
        folder = self.folder / "live"
        path = folder / "routed-turbo-pair.json"
        before = path.read_bytes()
        doc = read_json(path)
        self.assertEqual(doc["summary"]["cascade_sha256"], sha256(Path(cascade.__file__)))
        self.assertEqual(doc["summary"]["primary_sha256"], sha256(Path(common.__file__)))
        self.assertEqual([r["id"] for r in doc["clips"]["turbo-map"]], ["0", "1", "2"])
        self.assertEqual([r["id"] for r in doc["clips"]["turbo-floor"]], ["1", "2"])
        result = ({"routed": doc["clips"]}, {}, {path.name: sha256(path)})
        with patch.object(cascade.bench, "blocks", return_value=result):
            cascade.run(self.name, "turbo")
            with patch.object(cascade, "read_json", return_value={"summary": dict(doc["summary"], primary_sha256="bad")}), \
                    self.assertRaisesRegex(ValueError, "routing code"):
                cascade.run(self.name, "turbo")
        self.assertEqual(path.read_bytes(), before)
        self.whisper.assert_called_once()
        self.audio.assert_called_once()


if __name__ == "__main__":
    unittest.main()
