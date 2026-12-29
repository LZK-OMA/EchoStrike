"""Turn one selected Dust II round into an anonymous, self-contained viewer folder."""
import json
import tempfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from experiments.asr4_replay import _states
from experiments.prepare_asr4 import sha256, write_jsonl
from src.asr.pipeline import cut_round
from src.audio.extract import demo_tracks, read_json, select_round
from src.demo_parser.__main__ import demo_file, run as parse_demo
from .review import ReviewReplay
from .count_links import link_counts
from .radio import link_cover_hints
from .accent_terms import link_boosts
from .rapid_calls import link_radio
from .smoke import extract as extract_smokes
from src.replay.verification import calibrate_sync


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


def _segments(rows, folder):
    """Bound long uninterrupted speech without inventing another speech onset."""
    for row in rows:
        path = folder / row["audio"]
        wave, rate = sf.read(path, dtype="float32")
        duration = row["end_ms"] - row["start_ms"]
        if (rate != 16000 or wave.ndim != 1 or not np.isfinite(wave).all()
                or duration <= 0 or abs(len(wave) - 16 * duration) > 1):
            raise ValueError("Invalid waveform or clip clock")
        if duration < 30000:
            yield dict(row, duration_ms=duration, sha256=sha256(path)), wave
            continue
        # Balanced parts leave room for waveform padding and slowed views.
        count = (duration + 23999) // 24000
        for j in range(count):
            a, b = duration * j // count, duration * (j + 1) // count
            part = wave[16 * a:16 * b if j + 1 < count else None]
            uid = f"{row['id']}-part{j + 1}"
            audio = f"audio/{uid}.wav"
            sf.write(folder / audio, part, 16000, subtype="PCM_16")
            yield dict(row, id=uid, audio=audio, start_ms=row["start_ms"] + a,
                       onset_ms=None if j else row["onset_ms"], end_ms=row["start_ms"] + b,
                       duration_ms=b - a, sha256=sha256(folder / audio)), part
        path.unlink()  # Only the temporary unsplit file created by cut_round.


def _infer(rows, waves, whisper_dir, domain_profile=None):
    from .models import LocalModels
    from .recognize import recognize
    models = LocalModels(whisper_dir, domain_profile=domain_profile)
    predictions, requests = recognize(rows, waves, models)
    return predictions, requests, models.retries


def _demo_sync(demo, match, viewer, anchors):
    """Bind measurements to the unpacked recording, independent of its filename."""
    identity = {"match": match["match"], "demo_sha256": sha256(demo)}
    if anchors is None:
        blank = [dict(audio_ms=None, replay_ms=None) for _ in range(4)]
        _write(viewer / "sync-template.json", dict(identity, anchors=blank))
        return
    match["sync"] = validated_sync(match, identity["demo_sha256"], read_json(anchors))


def validated_sync(match, demo_sha256, payload):
    """Validate the same four measurements for a fresh DEMO or a hashed voice manifest."""
    identity = {"match": match["match"], "demo_sha256": demo_sha256}
    if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in identity.items()):
        raise ValueError("Calibration belongs to a different match or DEMO")
    points = payload.get("anchors")
    if not isinstance(points, list):
        raise ValueError("Expected four calibration points")
    # Only retain the two measured clocks, never additional private notes.
    keys = ("audio_ms", "replay_ms")
    if any(not isinstance(p, dict) for p in points):
        raise ValueError("Invalid calibration point")
    sync = calibrate_sync([{k: p.get(k) for k in keys} for p in points])
    for key in keys:
        times = [p[key] for p in points]
        if min(times) < 0 or len(set(times)) != 4 or not times[0] < times[1] < times[2]:
            raise ValueError("Expected distinct early, middle, late and independent measurements")
    if max(p["replay_ms"] for p in points) > match["rounds"][-1]["end_ms"]:
        raise ValueError("Calibration exceeds the match timeline")
    if not sync["verified"]:
        raise ValueError(f"Calibration failed, residuals in ms: {sync['errors_ms']}")
    if payload.get("method") == "demo-opus-v1":
        sync["method"] = "demo-opus-v1"
    return sync


def attach_prediction(clip, pred):
    """Carry the same recognition fields into offline scoring and live playback."""
    if (any(pred.get(k) != clip[k] for k in ("match", "id", "sha256", "duration_ms"))
            or any(k in pred and pred[k] != clip.get(k)
                   for k in ("speaker", "round", "source", "start_ms", "onset_ms", "end_ms"))):
        raise ValueError("Wrong prediction identity")
    out = dict(clip)
    out.update({k: pred[k] for k in ("text", "calls", "selected", "raw_status", "raw_text")})
    if "refinement" in pred:
        out.update({k: pred[k] for k in ("refinement", "before_text", "before_calls")})
    for key in ("reason", "hint_location", "floor_candidate", "movement", "damage_hint", "enemy_down",
                "acoustic", "side_reports", "sound_warning", "sound_locations", "comparison",
                "prefix_candidates", "fused_candidate",
                "domain", "previous_refinement", "weapon_candidate", "repeat_evidence", "segment_evidence",
                "phonetic_support"):
        if key in pred:
            out[key] = pred[key]
    return out


def link_round(clips, teams):
    """Use the same timeline context for the live export and offline evaluation."""
    from .team_phrases import resolve_phrase
    from .turn_terms import resolve_turn

    clips = link_radio(link_boosts(clips, teams), teams)
    return [resolve_phrase(resolve_turn(row)) for row in link_counts(link_cover_hints(clips))]


def build(source, output, team, number, *, extractor=None, tracks=None, match_id="m01",
          whisper_dir=None, anchors=None, domain_profile=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if number < 1 or team not in ("alpha", "bravo", "both"):
        raise ValueError("Choose a valid team and round")
    if tracks is not None and not tracks.is_dir():
        raise ValueError("Missing track directory")
    if tracks is not None and anchors is not None:
        raise ValueError("DEMO calibration cannot be applied to external tracks")
    if tracks is None and (extractor is None or not extractor.is_file()):
        raise ValueError("Specify the local csgove executable with --extractor")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        parsed, viewer = Path(tmp) / "parsed", Path(tmp) / "viewer"
        (viewer / "audio").mkdir(parents=True)
        teams = ["alpha", "bravo"] if team == "both" else [team]
        with demo_file(source) as demo:
            print("Parsing DEMO", flush=True)
            parse_demo(demo, parsed, match_id)
            match = read_json(parsed / "match.json")
            members = [p for t in teams for p in select_round(match, t, number)[0]]
            if tracks is None:
                _demo_sync(demo, match, viewer, anchors)
            match["rounds"] = [r for r in match["rounds"] if r["round"] == number]
            rd = match["rounds"][0]
            if "start_tick" in rd and "end_tick" in rd:
                try:
                    rd["smokes"] = extract_smokes(demo, rd)
                except (KeyError, ValueError, RuntimeError, TypeError, OSError):
                    print("Smoke events unavailable. Continuing without smoke markers.", flush=True)
            print("Extracting voice tracks", team, number, flush=True)
            inputs = (nullcontext({p: tracks / f"{p}.wav" for p in members}) if tracks is not None
                      else demo_tracks(demo, extractor, read_json(parsed / "private/roster.json"), members))
            rows, reports = [], []
            with inputs as paths:
                for t in teams:
                    clips, status = cut_round(match, t, number, paths, viewer, save_tracks=False)
                    rows.extend(clips)
                    reports.extend(status)
        pieces = sorted(_segments(rows, viewer), key=lambda x: (x[0]["start_ms"], x[0]["id"]))
        clips = [clip for clip, _ in pieces]
        print("Fresh clips", len(clips), flush=True)
        ready = perf_counter()
        predictions, requests, retries = (_infer(clips, [w for _, w in pieces], whisper_dir, domain_profile)
                                           if clips else ([], {}, {}))
        decoded = perf_counter()
        clips = [attach_prediction(c, p) for c, p in zip(clips, predictions, strict=True)]
        clips = link_round(clips, match["teams"])
        # Expose only counts for the selected team(s), even for an empty round.
        match["rounds"][0]["track_status"] = dict(Counter(r["status"] for r in reports))
        _write(viewer / "match.json", match)
        write_jsonl(viewer / "utterances.jsonl", clips)
        write_jsonl(viewer / "states.jsonl", _states(parsed / "states.jsonl", match))
        replay = ReviewReplay(viewer)
        frames = replay.frames(number)
        verification = replay.verification(number)
        if not frames or len(replay.audio_files) != len(clips) or len(verification) != len(clips):
            raise ValueError("Incomplete round export")
        report = dict(match=match_id, team=team, round=number, sync=match["sync"], frames=len(frames),
                      recipe="fast-both", input="tracks" if tracks else "demo", tracks=reports,
                      clips=len(clips), calls=sum(len(r["calls"]) for r in verification),
                      transcript_calls=sum(len(r["calls"]) for r in clips),
                      refined=sum("refinement" in r for r in clips),
                      movements=sum("movement" in r for r in clips),
                      linked_counts=sum(r.get("count_link", {}).get("status") == "linked"
                                        and r["count_link"]["role"] == "place" for r in clips),
                      empty=sum(not r["text"].strip() for r in clips), requests=requests, retries=retries,
                      audio_s=sum(r["duration_ms"] for r in clips) / 1000,
                      extract_s=ready - start, recognition_s=decoded - ready, total_s=perf_counter() - start)
        if domain_profile is not None:
            report.update(recipe="fast-both-domain", profile_sha256=sha256(Path(domain_profile) / "profile.json"))
        _write(viewer / "run.json", report)
        viewer.rename(output)
    return report
