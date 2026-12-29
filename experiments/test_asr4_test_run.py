"""End-to-end rehearsal on generated speech-like noise and invented solo labels."""
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments import asr4_results, asr4_trio as trio, asr4_windows, asr4_test_run as runner
from experiments.blind_pages import read_lines
from experiments.prepare_asr4 import sha256
from src.audio.extract import read_json


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")
    return path


class TestRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.test_asr4_data import DataTests

        class Synthetic(DataTests):
            pass

        cls.addClassCleanup(Synthetic.doClassCleanups)
        Synthetic.setUpClass()
        cls.fixture = Synthetic

    def setUp(self):
        self.log = self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(runner.gc, "collect"))
        self.environment = runner._environment
        self.gpu = self.enterContext(patch.object(runner, "_environment", autospec=True))
        self.prepare = self.enterContext(patch.object(runner, "prepare", autospec=True,
            side_effect=lambda **kw: write(kw["output"] / "inputs.json", {"split": kw["split"]})))
        self.compare = self.enterContext(patch.object(runner, "compare", autospec=True,
            side_effect=lambda **kw: write(kw["output"], {"cache": str(kw["cache"])})))
        self.real_publish = asr4_results.publish
        self.publish = self.enterContext(patch.object(asr4_results, "publish", autospec=True,
            side_effect=lambda run_dir: write(run_dir / "report/summary.json", {})))
        self.real_trio_publish = runner._publish_trio
        self.trio_pub = self.enterContext(patch.object(runner, "_publish_trio", autospec=True,
            side_effect=lambda run: write(run / "trio-report/summary.json", {})))
        self.bench = self.enterContext(patch("experiments.asr4_decode.benchmark", autospec=True,
                                             side_effect=self.simulate))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dev, self.run_dir = self.root / "runs/dev-v4", self.root / "runs/test-v1"
        self.demo = write(self.root / "mock.dem", "demo")
        self.exe = write(self.root / "mock.exe", "exe")
        self.models = self.root / "models"
        self.argv = ["--root", str(self.root), "--models", str(self.models), "--demo", str(self.demo),
                     "--extractor", str(self.exe)]
        self.exports = runner._inputs(self.root, None)
        data = self.root / "dataset"
        shutil.copytree(self.fixture.data, data)
        pages = self.root / "solo"
        pages.mkdir()
        for name in ("locations.json", "tasks.jsonl", "key.jsonl"):
            shutil.copyfile(self.fixture.pages / name, pages / name)
        (self.root / "quality").mkdir()
        for batch, path in self.exports.items():
            shutil.copyfile(self.fixture.exports[batch], path)
        self.manifest = data / "test.jsonl"
        write(data / "summary.json", dict(read_json(data / "summary.json"),
                                          input_sha256=sha256(self.demo), extractor_sha256=sha256(self.exe)))
        for name in ("labels/references.jsonl", "verified/summary.json", "paired-windows.json", "changes.jsonl"):
            digest = sha256(write(self.dev / name, {}))
        shutil.copyfile(runner.DICTIONARY, self.dev / "locations.json")
        self.plan = dict(
            mode="solo", primary_model="small", primary_group="E", primary_merge=False,
            test_rounds=[3, 6, 9], test_manifest_sha256=sha256(self.manifest),
            test_batches={b: len(read_lines(p)) for b, p in self.exports.items()},
            source_sha256={runner.DICTIONARY.relative_to(runner.PROJECT).as_posix(): sha256(runner.DICTIONARY)},
            correction=runner.Corrector().config, prompt=runner.map_prompt(runner.DICTIONARY),
            merge_policy=asdict(runner.MergePolicy()), dev_reference_sha256=digest,
            development_scores_sha256=digest, development_windows_sha256=digest,
            source_adjustments_sha256=digest, environment=["t", "w", "gpu", "fp16", 1],
            checkpoints={m: sha256(write(self.models / f"{m}.pt", m)) for m in runner.MODELS},
            independent={"small": "ABCDE", "medium": "AC", "large-v3-turbo": "ABCDE"},
            merged={"small": "ABCD", "medium": "AC", "large-v3-turbo": "ABCD"},
            decoding=dict(repeats=1, guard="length-v1"))
        plan_path = write(self.dev / "test-plan.json", self.plan)
        self.enterContext(patch.object(runner, "PLAN_SHA256", sha256(plan_path)))
        models = {}
        for key, model, hint in zip(trio.KEYS, reversed(trio.chinese.QWEN), ("team", "terms"), strict=True):
            weights = {name: sha256(write(self.models / model / name, model))
                       for name in ("model.safetensors", "config.json")}
            self.enterContext(patch.dict(trio.chinese.WEIGHTS, {model: {"model.safetensors": weights["model.safetensors"]}}))
            models[key] = dict(model=model, variant="guard-" + hint, context=trio.chinese.context(hint),
                               language="zh", precision="bf16", guard="length-or-list-v1", batch_size=12,
                               dictionary_sha256=trio.chinese.DICTIONARY_SHA, repeats=1, weights=weights)
        self.addon = dict(primary="trio", order=trio.ORDER, models=models, whisper_plan_sha256=runner.PLAN_SHA256,
                          packages={}, source_sha256={}, development_sha256={})
        self.public = write(self.root / "public.json", self.addon)
        self.private = write(self.root / "runs/dev-cn1/trio-plan.json", self.addon)
        self.enterContext(patch.object(trio, "LOCK", self.public))
        self.qenv = self.enterContext(patch.object(trio, "environment"))
        self.enterContext(patch.object(trio, "_release"))
        self.qbackend = self.enterContext(patch.object(trio.chinese, "backend", autospec=True,
                                                      side_effect=self.mock_backend))
        self.bad_guard = False

    def mock_backend(self, model, directory, batch_size):
        self.assertEqual(directory, self.models / model)
        self.assertEqual(batch_size, 12)
        config = next(v for v in self.addon["models"].values() if v["model"] == model)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1024**2

        def recognize(batch, hint):
            self.assertEqual(hint, config["context"])
            return ["中门有人"] * len(batch)

        return recognize, dict(precision="bf16", load_s=0.1, weights=config["weights"]), cuda

    def simulate(self, model, waves, repeats, hint, guard_prompt=False, progress=None):
        texts = ["好"] * len(waves)
        if hint and not guard_prompt:
            texts[0] = "啊" * 100
        elif guard_prompt and self.bad_guard:
            texts[0] = "错"
        return texts, dict(model=model.stem, sha256=sha256(model), initial_prompt=hint,
                           gpu="gpu", torch="t", whisper="w", load_s=0.1,
                           audio_s=sum(map(len, waves)) / 16000, peak_allocated_mib=1.,
                           passes_s=[1.], median_s=1., prompt_guard="length-v1" if guard_prompt else None,
                           retry_counts=[int(guard_prompt)])

    def execute(self, *args):
        return runner.main([*self.argv, "--execute", *args])

    def test_dry_run_and_missing_export_never_read_test_content(self):
        def allowed(path):
            self.assertNotIn(path, self.exports.values())
            self.assertFalse(path.is_relative_to(self.root / "dataset"))
            return sha256(path)

        with patch.object(runner, "sha256", side_effect=allowed), patch.object(trio, "sha256", side_effect=allowed):
            self.assertTrue(all(runner.main(self.argv).values()))
            preflight = json.loads(self.log.call_args.args[0])
            self.assertEqual(preflight["order"], trio.ORDER)
            self.assertEqual(preflight["primary"], "trio")
            self.assertEqual(preflight["selected_exports"], {k: str(p) for k, p in self.exports.items()})
            self.exports["05"].unlink()
            write(self.models / "medium.pt", "changed")
            checks = runner.main(self.argv)
            self.assertTrue(checks["03"] and checks["small"] and checks["frozen"])
            self.assertFalse(checks["05"] or checks["medium"])
            with self.assertRaisesRegex(ValueError, "05, medium"):
                self.execute()
        self.gpu.assert_not_called()
        self.qenv.assert_not_called()
        self.qbackend.assert_not_called()
        self.bench.assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_trio_preflight_blocks_changed_weights_runtime_and_freeze(self):
        model = trio.chinese.QWEN[0]
        write(self.models / model / "config.json", "changed")
        self.addon["packages"] = {"fake-trio-runtime": "1.2.3"}
        for path in (self.public, self.private):
            write(path, self.addon)
        with self.assertRaisesRegex(ValueError, "trio_runtime, " + model):
            self.execute()
        check = json.loads(self.log.call_args.args[0])
        self.assertEqual(check["missing_or_mismatched_packages"], ["fake-trio-runtime==1.2.3"])
        write(self.private, {})
        with self.assertRaisesRegex(ValueError, "Trio plan changed"):
            self.execute()
        self.gpu.assert_not_called()
        self.qenv.assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_frozen_file_manifest_and_reversed_inputs(self):
        with self.assertRaises(ValueError):
            self.execute("--inputs", str(self.exports["05"]), str(self.exports["03"]))
        write(self.manifest, {})
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.execute()
        write(self.dev / "locations.json", {})
        with self.assertRaisesRegex(ValueError, "dependency"):
            self.execute()
        write(self.dev / "test-plan.json", {})
        with self.assertRaisesRegex(ValueError, "plan"):
            self.execute()
        self.bench.assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_full_matrix_and_no_rerun(self):
        # Send the synthetic source waveform through the actual pause recovery,
        # paired playback scoring and publication code, including checkpoint checks.
        write(self.root / "replay/match.json", read_json(self.root / "dataset/match.json"))
        write(self.root / "replay/private/roster.json", {})
        tracks = nullcontext({"p01": self.fixture.data.parent / "p01.wav"})
        self.enterContext(patch.object(asr4_windows, "demo_tracks", return_value=tracks))
        decoder = self.enterContext(patch.object(asr4_windows, "WhisperBaseline"))
        decoder.return_value.timed.return_value = ("好", [])
        cuda = Mock()
        cuda.get_device_name.return_value = "gpu"
        deps = dict(torch=SimpleNamespace(__version__="t", cuda=cuda),
                    whisper=SimpleNamespace(__version__="w", _MODELS={
                        m: f"mock/{d}/{m}.pt" for m, d in self.plan["checkpoints"].items()}))
        self.enterContext(patch.dict(sys.modules, deps))
        self.gpu.side_effect = self.environment
        self.prepare.side_effect = asr4_windows.prepare
        self.compare.side_effect = asr4_windows.compare
        self.publish.side_effect = self.real_publish
        self.trio_pub.side_effect = self.real_trio_publish
        result = self.execute()
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result, read_json(self.run_dir / "status.json"))
        scores = read_json(self.run_dir / "verified/summary.json")["results"]
        self.assertEqual(len(scores), 12)
        timed = {r["model"]: r["rtf"] for r in scores if r["group"] == "E"}
        self.assertGreater(timed["small"], 0)
        self.assertIsNone(timed["large-v3-turbo"])
        self.assertEqual(self.prepare.call_args.kwargs["split"], "test")
        self.assertEqual(read_json(self.run_dir / "test-plan.json"), self.plan)
        self.assertEqual(self.compare.call_count, 5)
        for call in self.compare.call_args_list:
            kw = call.kwargs
            group, folder = ("B", "merge-B") if kw["prompt"] else ("A", "merge")
            name = kw["model"].stem
            self.assertIn(group, self.plan["merged"][name])
            self.assertEqual(kw["cache"], self.run_dir / group / f"{name}.json")
            self.assertEqual(kw["output"], self.run_dir / folder / f"{name}.json")
        for args in [(), ("--resume",)]:
            with self.assertRaises(ValueError):
                self.execute(*args)
        self.assertEqual(self.bench.call_count, 6)
        self.publish.assert_called_once_with(self.run_dir)
        self.assertEqual(len(read_json(self.run_dir / "report/summary.json")["rows"]), 22)
        self.assertEqual(self.qbackend.call_count, 2)
        self.assertEqual(result["trio_plan_sha256"], sha256(self.public))
        self.assertEqual(read_json(self.run_dir / "trio-plan.json"), self.addon)
        summary = read_json(self.run_dir / "trio-report/summary.json")
        self.assertEqual(summary["primary"], result["primary"])
        self.assertEqual([r["condition"] for r in summary["rows"]], ["small-E", "q17", "qwen", "trio"])
        self.assertEqual(summary["rows"][-1]["picked_q17"], sum(self.plan["test_batches"].values()))

    def test_resume_second_qwen_reuses_completed_sources(self):
        def interrupt(model, directory, batch_size):
            if model == trio.chinese.QWEN[0]:
                raise KeyboardInterrupt()
            return self.mock_backend(model, directory, batch_size)

        self.qbackend.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.execute()
        self.assertEqual(read_json(self.run_dir / "status.json")["active"], "qwen/q06.json")
        self.publish.assert_not_called()
        self.trio_pub.assert_not_called()
        plan = self.run_dir / "trio-plan.json"
        write(plan, {})
        with self.assertRaisesRegex(ValueError, "trio plan"):
            self.execute("--resume")
        shutil.copyfile(self.public, plan)
        first = self.run_dir / "qwen/q17.json"
        original = first.read_bytes()
        write(first, {})
        with self.assertRaisesRegex(ValueError, "Completed step"):
            self.execute("--resume")
        first.write_bytes(original)
        self.qbackend.side_effect = self.mock_backend
        self.assertEqual(self.execute("--resume")["state"], "completed")
        self.assertEqual(self.bench.call_count, 6)
        self.assertEqual(self.qbackend.call_count, 3)
        self.assertEqual(first.read_bytes(), original)

    def test_cache_requires_exact_split_and_pairing(self):
        self.execute()
        rows = trio.split_rows(self.root / "dataset", "test")
        cache = read_json(self.run_dir / "qwen/q17.json")
        config = self.addon["models"]["q17"]
        cache["summary"]["split"] = "dev"
        with self.assertRaisesRegex(ValueError, "Wrong test cache"):
            trio._validate(cache, rows, sha256(self.manifest), config)
        cache["summary"]["split"] = "test"
        cache["clips"].reverse()
        with self.assertRaisesRegex(ValueError, "Mismatched Qwen"):
            trio._validate(cache, rows, sha256(self.manifest), config)

    def test_bad_real_guard_rejected(self):
        self.bad_guard = True
        with self.assertRaisesRegex(ValueError, "guard predictions"):
            self.execute()
        self.assertFalse((self.run_dir / "verified").exists())
        self.publish.assert_not_called()

    def test_concurrent_or_untracked_run_never_starts(self):
        with runner._exclusive(self.run_dir.parent):
            with self.assertRaises(OSError):
                self.execute()
        unknown = write(self.run_dir / "A/small.json", "do not overwrite")
        with self.assertRaisesRegex(ValueError, "preflight"):
            self.execute()
        with self.assertRaises(FileNotFoundError):
            self.execute("--resume")
        self.assertEqual(read_json(unknown), "do not overwrite")
        self.bench.assert_not_called()

    def test_interrupt_resume_and_changed_cache(self):
        def stop_medium(*args, **kwargs):
            if args[0].stem == "medium":
                raise KeyboardInterrupt()
            return self.simulate(*args, **kwargs)

        self.bench.side_effect = stop_medium
        with self.assertRaises(KeyboardInterrupt):
            self.execute()
        self.assertEqual(read_json(self.run_dir / "status.json")["state"], "failed")
        first = self.run_dir / "A/small.json"
        original = first.read_bytes()
        write(first, {})
        with self.assertRaisesRegex(ValueError, "Completed step"):
            self.execute("--resume")
        first.write_bytes(original)
        self.bench.side_effect = self.simulate
        result = self.execute("--resume")
        self.assertEqual(result["state"], "completed")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(self.bench.call_count, 7)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertEqual(first.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
