"""Synthetic paired development audits, subset denominators and output isolation."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_team_eval as team
from experiments.test_asr4_metrics import call, pred, ref


class TeamEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.refs = [
            ref("r1-1", "B1", call("b1")),
            ref("r1-2", "中门两人，小道", call("mid_doors", 2), call("short_a")),
            ref("r2-1", "我去中路", mention=True),
            ref("r2-2", "警家", call("ct_spawn")),
            ref("r2-3", "中门", status="review"),
            ref("r2-4", "B2", status="exclude"),
        ]
        baseline = [pred("r1-1", "B1", ms=999), pred("r1-2", "中门两人", call("mid_doors", 2)),
                    pred("r2-1", "我去中路"), pred("r2-2", "听家"),
                    pred("r2-3", "B2", call("b2")), pred("r2-4", "B1", call("b1"))]
        frozen = [dict(x, sha256="0" * 64) for x in baseline]
        fixed = [dict(x) for x in frozen]
        fixed[0]["calls"] = [call("b1")]
        guarded = [dict(x) for x in fixed]
        guarded[3].update(text="警家", calls=[call("ct_spawn")])
        self.predictions = dict(frozen=frozen, fixed=fixed, guarded=guarded)
        self.available = [{"b1"}, {"mid_doors", "short_a"}, {"mid"}, set(), set(), set()]

    def evaluate(self):
        return team._evaluate(self.refs, self.predictions, self.available, {"rounds": [1, 2]}, [{"id": "r1-1"}])

    def test_denominators_recovery_and_two_independent_pairings(self):
        rows, subsets, audits = self.evaluate()
        old, fixed, guarded = rows
        self.assertEqual([r["n"] for r in rows], [4, 4, 4])
        self.assertEqual((old["visible_miss"], old["other_trio_miss"], old["absent_trio_miss"]), (1, 1, 1))
        self.assertEqual((fixed["added_hits"], fixed["added_exact_complete"], fixed["added_targets"]), (1, 1, 1))
        self.assertEqual((guarded["gained"], guarded["gained_vs_fixed"], guarded["lost"]), (2, 1, 0))
        self.assertEqual((guarded["improved"], guarded["worsened"], guarded["changed"]), (1, 0, 1))
        self.assertEqual((guarded["joint_correct"], guarded["joint_total"], guarded["negatives"]), (1, 1, 1))
        self.assertEqual(len(audits["guarded"]), 4)
        self.assertEqual({r["subset"]: r["n"] for r in subsets if r["condition"] == "guarded"},
                         dict(short=1, negative=1, single=2, multi=1, added=1))
        locations = [x for x in team._per_location(self.refs, audits) if x["condition"] == "guarded"]
        self.assertEqual(sum(x["targets"] for x in locations), 4)
        self.assertEqual(sum(x["tp"] for x in locations), 3)
        self.assertEqual(sum(x["other_trio_miss"] for x in locations), 1)

    def test_losses_and_false_locations_on_positive_and_negative_clips(self):
        rows = self.predictions["guarded"]
        rows[1]["calls"] = [call("sand", 2)]
        rows[2]["calls"] = [call("mid"), call("b1")]
        r = self.evaluate()[0][-1]
        self.assertEqual((r["lost"], r["joint_lost"], r["unsupported_counts"]), (1, 1, 1))
        self.assertEqual((r["fp"], r["false_alarms"], r["negatives"]), (3, 1, 1))

    def test_same_cer_or_skipped_status_cannot_hide_a_changed_caption_or_identity(self):
        self.predictions["fixed"][0]["text"] += "！"
        with self.assertRaisesRegex(ValueError, "Parser-only"):
            self.evaluate()
        self.predictions["fixed"][0]["text"] = "B1"
        self.predictions["guarded"][-1]["sha256"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            self.evaluate()

    def test_cli_is_development_only_and_refuses_existing_results(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(team, "ROOT", Path(directory)), \
                patch.object(team, "_summary") as compute, contextlib.redirect_stderr(io.StringIO()):
            (Path(directory) / "runs/dev-team-v1").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                team.main([])
            for args in (["--name", "test-v1"], ["--name", "dev-team-../x"], ["--split", "test"]):
                with self.assertRaises(SystemExit):
                    team.main(args)
            compute.assert_not_called()

    def test_plan_and_separation_of_private_rows(self):
        self.assertEqual(team._check_plan()["split"], "dev")
        rows, strata, audit = self.evaluate()
        data = dict(rows=rows, controls=rows[:1], subsets=strata, locations=list(team._per_location(self.refs, audit)),
                    plan_sha256=team.sha256(team.PLAN))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "dev-team-example"
            team._publish(target, data, self.predictions, audit)
            self.assertEqual(json.loads((target / "summary.json").read_text(encoding="utf8")), data)
            self.assertTrue((target / "private/guarded.jsonl").is_file())
            for path in target.iterdir():
                if path.is_file():
                    text = path.read_text(encoding="utf8")
                    for item in ("r1-1", "我去中路", "0" * 64):
                        self.assertNotIn(item, text)
            with self.assertRaises(FileExistsError):
                team._publish(target, data, self.predictions, audit)


if __name__ == "__main__":
    unittest.main()
