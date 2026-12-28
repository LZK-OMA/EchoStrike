"""Synthetic checks for attribution of diagnostic floor decisions."""
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_cascade_audit as audit


class Profiles(unittest.TestCase):
    def fixture(self):
        scores = [[-4., -1.] + [-6.] * 8] * 2
        quiet = [[-7.] * 10] * 2
        raw, votes, rows, refs = [], [], [], []
        for i, (text, target, status) in enumerate([("别别", "b2", "ok"), ("不要", None, "ok"),
                                                    ("比比", "b1", "review")]):
            key = dict(id=str(i), match="m", sha256="0"*64, duration_ms=800)
            rows.append(dict(**key, text=text, calls=[]))
            refs.append(dict(**key, status=status, calls=[dict(location=target, count=None)] if target else []))
            raw.append(dict(**key, task=list(audit.probe.template(text, 800)), free=["B2", "B2"],
                            scores=dict.fromkeys(audit.probe.MODES, scores),
                            prior=dict.fromkeys(audit.probe.MODES, quiet)))
            votes.append({k: audit.probe.compare(scores, quiet) for k in audit.probe.MODES})
        return raw, votes, rows, refs

    def test_separate_controls_and_withheld_rows(self):
        raw, votes, rows, refs = self.fixture()
        with patch.object(audit, "read_lines", side_effect=[raw, votes]):
            results = audit.floor_profile(Path("."), rows, refs, rows)
        self.assertEqual(set(results), {"short-b2", "no-floor"})
        self.assertEqual(results["short-b2"]["both_spellings_hit"], 1)
        self.assertEqual(results["no-floor"]["both_spellings_wrong"], 1)
        self.assertEqual(results["short-b2"]["free_match_both"], 1)

    def test_no_changed_vote_or_record(self):
        raw, votes, rows, refs = self.fixture()
        for captures in ([raw, votes[::-1][1:]], [raw[::-1], votes], [raw, [{}, *votes[1:]]]):
            with patch.object(audit, "read_lines", side_effect=captures), self.assertRaises(ValueError):
                audit.floor_profile(Path("."), rows, refs, rows)
