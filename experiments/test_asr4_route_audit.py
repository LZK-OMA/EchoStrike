"""Synthetic integrity checks for the combined development report."""
import tempfile
import unittest
from pathlib import Path

from experiments.asr4_route_audit import power, slices, timing


class AuditTests(unittest.TestCase):
    def test_summed_stages_use_one_common_pass_and_one_gate(self):
        totals = {"common": dict(combined_s=3., requests=15, retries=1)}
        for arm, decode, planning in (("full", 10., 0.), ("routed", 4., 1.)):
            t = 3 + decode + planning + 1
            totals[arm] = dict(requests=int(decode), decode_s=decode, planning_s=planning, post_s=1.,
                               retries=2, combined_s=t, rtf=t / 20)
        cpu = dict(planning_s=.5, recognition_s=1., combined_selection_s=.5,
                   load_s=100., setup_s=80., **{"all-words_selection_s": 1.})
        probes = {arm: dict(timing=cpu) for arm in ("full", "routed")}
        experiment = dict(totals=totals, audio_s=20.)
        out = timing(experiment, probes)
        self.assertEqual(out["routed"]["total_requests"], 19)
        self.assertEqual(out["routed"]["total_retries"], 3)
        self.assertEqual(out["full"]["combined"]["seconds"], 16.)
        self.assertEqual(out["routed"]["all-words"]["seconds"], 11.5)
        self.assertEqual(out["comparisons"]["focused_s"]["saved"], 5.)
        totals["routed"]["combined_s"] = 7.
        with self.assertRaises(ValueError):
            timing(experiment, probes)

    def test_power_trace_includes_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            a = 'utc,power,charge,blocks,gpu' + "\n"
            b = '01,Offline,0.21,0,"250, 20, 5, 53"' + "\n"
            c = '02,Online,0.22,1,"2100, 60, 35, 61"' + "\n"
            path.write_text(a+b+c, encoding="utf-8-sig")
            info = power(path)
            self.assertEqual(info["status"], {"Online": 1, "Offline": 1})
            self.assertEqual(info["clock_mhz"], [250, 2100])
            path.write_text(a+c+b, encoding="utf8")
            with self.assertRaises(ValueError):
                power(path)

    def test_only_accepted_rounds_and_real_new_hits(self):
        refs, before, after, manifest = [], [], [], []
        for i, labels in enumerate((["b1"], ["b1", "b2"], [], ["b2"])):
            key = dict(match="m", id=str(i))
            calls = [dict(location=k, count=None) for k in labels]
            refs.append(dict(**key, split="dev", status="ok" if i < 3 else "exclude", calls=calls,
                             has_location=bool(calls), transcript="a"))
            manifest.append(dict(**key, sha256="c"*64, start_ms=1000, end_ms=2000, round=2+i, pilot=False, split="dev"))
            before.append(dict(**key, sha256="c"*64, text="a", duration_ms=1000, calls=calls[:1]))
            after.append(dict(before[-1], calls=calls))
        out = slices(refs, before, after, manifest)
        self.assertEqual((out["rounds"], out["gaining_rounds"]), (3, 1))
        self.assertEqual(out["multi"]["tp"], 2)
        self.assertEqual(out["net_hits_without_one_round"], [0, 1])
        manifest[0]["pilot"] = True
        with self.assertRaises(ValueError):
            slices(refs, before, after, manifest)
