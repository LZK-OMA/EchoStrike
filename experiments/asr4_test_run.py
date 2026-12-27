"""One frozen ASR-4 test pass. Without --execute only inspect readiness."""
import argparse
import gc
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from experiments import asr4_trio as trio
from experiments.asr4_data import seal
from experiments.asr4_decode import decode
from experiments.asr4_score import evaluate
from experiments.asr4_windows import prepare, compare
from experiments.prepare_asr4 import sha256
from src.asr.merge import MergePolicy
from src.asr.prompt import map_prompt
from src.audio.extract import read_json
from src.correction import Corrector
from src.nlu.parser import DICTIONARY


PROJECT = Path(__file__).resolve().parents[1]
PLAN_SHA256 = "3fa687d11e1fbdbc9f3e6193cf53e4e89e2545ed6059a1bc60e56d3f5ada248e"
MODELS = ("small", "medium", "large-v3-turbo")
BATCHES = ("03", "05")
DEMO_DIR = Path("C:/csgodemocache")


def _inputs(root, supplied):
    if supplied:
        return dict(zip(BATCHES, supplied, strict=True))
    files = {}
    for batch in BATCHES:
        name = f"dust2-solo-{batch}-LZK-OMA"
        paths = [root / "quality" / f"{name}{suffix}.jsonl" for suffix in ("-checked", "-reviewed", "")]
        paths.append(root / "solo/LZK-OMA" / f"{name}.jsonl")
        files[batch] = next((p for p in paths if p.is_file()), paths[0])
    return files


def _frozen(dev):
    """The exact plan pins only its listed sources, not HEAD or unrelated files."""
    file = dev / "test-plan.json"
    if sha256(file) != PLAN_SHA256:
        raise ValueError("Frozen test plan changed")
    plan = read_json(file)
    checks = [(PROJECT / name, digest) for name, digest in plan["source_sha256"].items()]
    checks.extend([
        (dev / "labels/references.jsonl", plan["dev_reference_sha256"]),
        (dev / "verified/summary.json", plan["development_scores_sha256"]),
        (dev / "paired-windows.json", plan["development_windows_sha256"]),
        (dev / "changes.jsonl", plan["source_adjustments_sha256"]),
        (dev / "locations.json", plan["correction"]["dictionary_sha256"]),
    ])
    for path, digest in checks:
        if sha256(path) != digest:
            raise ValueError(f"Frozen dependency changed: {path.name}")
    if (plan["correction"] != Corrector().config or plan["prompt"] != map_prompt(DICTIONARY)
            or plan["merge_policy"] != asdict(MergePolicy())):
        raise ValueError("Current lexicon, correction, prompt or merge policy differs from plan")
    return plan


def _environment(plan):
    # Even importing the GPU runtime is deferred until explicit execution.
    import torch
    import whisper

    if not torch.cuda.is_available() or [
            torch.__version__, whisper.__version__, torch.cuda.get_device_name(), "fp16", 1
    ] != plan["environment"]:
        raise ValueError("CUDA environment differs from the frozen development run")
    for name, digest in plan["checkpoints"].items():
        if digest != whisper._MODELS[name].split("/")[-2]:
            raise ValueError(f"Unexpected Whisper checkpoint release: {name}")


def _demo(dataset, demo, extractor):
    source = read_json(dataset / "summary.json")
    if sha256(extractor) != source["extractor_sha256"]:
        raise ValueError("Extractor differs from frozen data")
    for path in ([demo] if demo else DEMO_DIR.glob("*.dem")):
        if sha256(path) == source["input_sha256"]:
            return path
    raise ValueError("Matching source DEMO not found. Specify --demo")


@contextmanager
def _exclusive(directory):
    """OS lock is released even if an interrupted process never runs finally."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".test-v1.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _hashes(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"Empty result: {path}")
    return {p.relative_to(path.parent).as_posix(): sha256(p) for p in files}


def _save(run, status):
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=run, delete=False) as f:
        json.dump(status, f, indent=2, allow_nan=False)
    Path(f.name).replace(run / "status.json")


def _verify_outputs(run, status):
    if sha256(run / "test-plan.json") != PLAN_SHA256:
        raise ValueError("Run plan changed")
    if (sha256(run / "trio-plan.json") != status["trio_plan_sha256"]
            or sha256(trio.LOCK) != status["trio_plan_sha256"]):
        raise ValueError("Run trio plan changed")
    for key, hashes in status["completed"].items():
        if _hashes(run / key) != hashes:
            raise ValueError(f"Completed step changed: {key}")


def _begin(root, run, plan, inputs, resume, extra_sha):
    """Only publish a new run after validating both exports in staging."""
    digests = {k: sha256(p) for k, p in inputs.items()}
    if resume:
        status = read_json(run / "status.json")
        if (status["state"] not in ("running", "failed") or status["inputs"] != digests
                or status["plan_sha256"] != PLAN_SHA256 or "labels" not in status["completed"]
                or status.get("trio_plan_sha256") != extra_sha or status.get("primary") != "trio"):
            raise ValueError("Cannot resume a finished run or changed inputs")
        _verify_outputs(run, status)
        return status

    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        target = Path(tmp) / "test-v1"
        labels = target / "labels"
        snapshot = seal(root / "dataset", root / "solo", "test", list(inputs.values()), labels)
        if (snapshot["split"] != "test" or snapshot["mode"] != plan["mode"]
                or snapshot["rounds"] != plan["test_rounds"]
                or snapshot["manifest_sha256"] != plan["test_manifest_sha256"]
                or snapshot["dictionary_sha256"] != plan["correction"]["dictionary_sha256"]
                or {k: f["n"] for k, f in snapshot["files"].items()} != plan["test_batches"]
                or {k: f["sha256"] for k, f in snapshot["files"].items()} != digests):
            raise ValueError("Test reference snapshot differs from plan or exports")
        original = root / "runs/dev-v4/test-plan.json"
        (target / "test-plan.json").write_bytes(original.read_bytes())
        (target / "trio-plan.json").write_bytes(trio.LOCK.read_bytes())
        if sha256(target / "test-plan.json") != PLAN_SHA256 or sha256(target / "trio-plan.json") != extra_sha:
            raise ValueError("Plan changed while sealing")
        status = dict(state="running", inputs=digests, plan_sha256=PLAN_SHA256,
                      primary="trio", trio_plan_sha256=extra_sha,
                      references_sha256=snapshot["references_sha256"],
                      completed={"labels": _hashes(labels)}, attempts=[])
        _save(target, status)
        target.rename(run)
        return status


def _publish(run):
    from experiments.asr4_results import publish
    publish(run)


def _publish_trio(run):
    from experiments.asr4_trio_report import publish_trio
    publish_trio(run)


def _stages(root, run, plan, models, demo, extractor, status, extra, qwen_dir):
    def step(key, fn, **kwargs):
        if key in status["completed"]:
            return
        path = run / key
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Untracked output, refusing to overwrite: {path}")
        print(f"Running {key}", flush=True)
        status["active"] = key
        _save(run, status)
        fn(**kwargs)
        status["completed"][key] = _hashes(path)
        status["active"] = None
        _save(run, status)
        gc.collect()

    data, labels, windows = root / "dataset", run / "labels", run / "windows"
    step("windows", prepare, dataset=data, split="test", demo=demo, extractor=extractor,
         replay=root / "replay", output=windows)
    pairs = [(m, g) for g in ("A", "B") for m in MODELS if g in plan["independent"][m]]
    for model, group in [*pairs, ("small", "E")]:
        key = f"{group}/{model}.json"
        step(key, decode, dataset=data, split="test", model=models[model], output=run / key,
             prompt=group != "A", guard_prompt=group == "E", repeats=plan["decoding"]["repeats"])
        cache = read_json(run / key)["summary"]
        if (cache["model"] != model or cache["sha256"] != plan["checkpoints"][model]
                or cache["initial_prompt"] != (None if group == "A" else plan["prompt"])
                or cache["dictionary_sha256"] != plan["correction"]["dictionary_sha256"]
                or cache["manifest_sha256"] != plan["test_manifest_sha256"]
                or cache.get("prompt_guard") != (plan["decoding"]["guard"] if group == "E" else None)
                or [cache[k] for k in ("torch", "whisper", "gpu", "precision", "batch_size")] != plan["environment"]):
            raise ValueError(f"Unexpected cache configuration: {key}")

    for model, group in pairs:
        if group not in plan["merged"][model]:
            continue
        folder = "merge" if group == "A" else "merge-B"
        key = f"{folder}/{model}.json"
        step(key, compare, dataset=data, split="test", windows=windows, cache=run / group / f"{model}.json",
             references=labels / "references.jsonl", model=models[model], prompt=group == "B", output=run / key)

    step("verified", evaluate, dataset=data, labels=labels, output=run / "verified",
         caches=[run / g / f"{m}.json" for m, g in pairs], guard_prompt=True,
         guard_caches=[run / "E/small.json"])
    summary = read_json(run / "verified/summary.json")
    expected = {(m, g) for m, groups in plan["independent"].items() for g in groups}
    if (summary["checkpoints"] != plan["checkpoints"] or summary["correction"] != plan["correction"]
            or summary["snapshot"]["references_sha256"] != status["references_sha256"]
            or len(summary["results"]) != len(expected)
            or {(r["model"], r["group"]) for r in summary["results"]} != expected):
        raise ValueError("Inconsistent independent scores")
    trio.stages(step, data, run, plan, extra, qwen_dir)
    _frozen(root / "runs/dev-v4")
    if trio.frozen(root, PLAN_SHA256)[1] != status["trio_plan_sha256"]:
        raise ValueError("Trio plan changed during the run")
    _verify_outputs(run, status)
    step("report", _publish, run=run)
    step("trio-report", _publish_trio, run=run)
    _verify_outputs(run, status)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=PROJECT / "outputs/ASR4-Dust2")
    cli.add_argument("--inputs", nargs=2, type=Path, metavar=("BATCH03", "BATCH05"))
    cli.add_argument("--models", type=Path, help="Directory containing the three Whisper checkpoints")
    cli.add_argument("--qwen-models", type=Path, help="Parent of both local Qwen3-ASR directories")
    cli.add_argument("--small", type=Path, help="Override only the small checkpoint")
    cli.add_argument("--demo", type=Path, help="Original DEMO or ZIP, matched by SHA-256 on execution")
    cli.add_argument("--extractor", type=Path,
                     default=PROJECT.parent / "local-data/dust2-pilot/extractor/win32-x64/csgove.exe")
    cli.add_argument("--execute", action="store_true", help="Explicitly start the official test")
    cli.add_argument("--resume", action="store_true", help="Continue an interrupted --execute run")
    args = cli.parse_args(argv)
    if args.resume and not args.execute:
        cli.error("--resume requires --execute")
    root = args.root.resolve()
    run = root / "runs/test-v1"
    inputs = _inputs(root, args.inputs)
    models = args.models or Path.home() / "AppData/Local/EchoStrike/models"
    checkpoints = {m: models / f"{m}.pt" for m in MODELS}
    if args.small or not args.models:
        checkpoints["small"] = args.small or PROJECT.parent.parent / "hw3/models/small.pt"

    # Stat the exports only. No manifest, labels, audio or CUDA on this branch.
    checks = {batch: p.is_file() and p.stat().st_size > 0 for batch, p in inputs.items()}
    checks["extractor"] = args.extractor.is_file()
    checks["demo"] = args.demo.is_file() if args.demo else any(DEMO_DIR.glob("*.dem"))
    checks["run"] = (run.is_dir() == args.resume and not run.is_symlink()
                     and (args.resume or not run.exists()))
    plan = _frozen(root / "runs/dev-v4")
    checks["frozen"] = True
    for model, path in checkpoints.items():
        checks[model] = path.is_file() and path.stem == model and sha256(path) == plan["checkpoints"][model]
    extra, extra_sha = trio.frozen(root, PLAN_SHA256)
    qwen_dir = (args.qwen_models or root / "models").resolve()
    additional, missing_packages = trio.readiness(extra, qwen_dir)
    checks["trio_frozen"] = True
    checks.update(additional)
    missing = {b: str(inputs[b]) for b in BATCHES if not checks[b]}
    selected = {b: str(inputs[b].absolute()) for b in BATCHES if checks[b]}
    print(json.dumps(dict(checks=checks, selected_exports=selected, missing_exports=missing,
                          primary=extra["primary"], order=extra["order"], trio_plan_sha256=extra_sha,
                          missing_or_mismatched_packages=missing_packages,
                          output=str(run), execute=args.execute),
                     indent=2), flush=True)
    if not args.execute:
        return checks
    if not all(checks.values()):
        raise ValueError("Failed preflight: " + ", ".join(k for k, ok in checks.items() if not ok))

    with _exclusive(run.parent):
        if run.is_symlink() or run.exists() != args.resume:
            raise FileExistsError("Unexpected run directory")
        dataset = root / "dataset"
        if sha256(dataset / "test.jsonl") != plan["test_manifest_sha256"]:
            raise ValueError("Test manifest differs from frozen plan")
        demo = _demo(dataset, args.demo, args.extractor)
        _environment(plan)
        trio.environment()
        status = _begin(root, run, plan, inputs, args.resume, extra_sha)
        status.update(state="running", active=None)
        status.pop("error", None)
        status["attempts"].append(dict(started_utc=datetime.now(timezone.utc).isoformat(),
                                      runner_sha256=sha256(Path(__file__)), resume=args.resume))
        _save(run, status)
        try:
            _stages(root, run, plan, checkpoints, demo, args.extractor, status, extra, qwen_dir)
        except BaseException as exc:
            status.update(state="failed", error=type(exc).__name__)
            _save(run, status)
            raise
        status.update(state="completed")
        _save(run, status)
        print(f"Primary report: {run / 'trio-report'}", flush=True)
        print(f"Whisper report: {run / 'report'}", flush=True)
    return status


if __name__ == "__main__":
    main()
