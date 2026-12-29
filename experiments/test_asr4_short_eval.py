"""No inference or stored data required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import asr4_short_cache as cache, asr4_short_eval as ev
from experiments.asr4_team import parse_team


def row(text, **fields):
    return dict(dict(id="x", match="dev", duration_ms=800, sha256="1" * 64, raw_text=text,
                     text=text, calls=parse_team(text), selected="mock"), **fields)


class ShortReplayTests(unittest.TestCase):
    def test_identity_fields_and_order(self):
        for field, value in (("id", "y"), ("sha256", "2" * 64), ("duration_ms", 850), ("match", "other"),
                             ("split", "other"), ("raw_text", None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cache._align([row("x")], [row("x", **{field: value})])
        with self.assertRaises(ValueError):
            cache._align([row("")], [])

    def test_select_only_exposes_text_and_duration(self):
        old, alt = row("比比"), row("B1")
        with patch.object(ev, "choose_index", return_value=0) as choose:
            self.assertIs(list(ev._select([old], [[alt]]))[0], alt)
            choose.assert_called_once_with("比比", ["B1"], 800)
        with self.assertRaises(ValueError):
            list(ev._select([old], [[row("B1", id="y")]]))

    def test_fallback_is_not_a_vote(self):
        first = row("来VD")
        repeated = row("L位的", repeated=False)
        self.assertIs(list(ev._select([first], [[row("L位的")], [repeated]]))[0], first)
        repeated["repeated"] = True
        self.assertEqual(list(ev._select([first], [[row("L位的")], [repeated]]))[0]["text"], "L位的")

    def test_restrict_noisy_glossaries(self):
        first = row("比比")
        self.assertIs(list(ev._select([first], [[row("B1")]], restricted=[0]))[0], first)
        second = row("标有标有")
        self.assertEqual(list(ev._select([second], [[row("B2有B2有")]], restricted=[0]))[0]["text"], "B2有B2有")

    def test_repetition_replay_and_corrupt_metadata(self):
        pair = dict(summary=dict(fallback_sha256="digest", recovered=1),
                    clips=[row("B1，", pair_text="B1，B1", repeated=True)])
        cache._check_repeat(pair, [row("原句")], "digest")
        with self.assertRaises(ValueError):
            cache._check_repeat(pair, [row("原句")], "other")
        pair["clips"][0]["raw_text"] = "B2，"
        with self.assertRaises(ValueError):
            cache._check_repeat(pair, [row("原句")], "digest")

    def test_bad_checkpoint_and_prompt_rejected(self):
        info = {"split": "dev", "context": "unexpected"}
        with self.assertRaises(ValueError):
            cache._check("small-map", dict(summary=info, clips=[row("B1")]),
                         [row("x")], {}, {"small": "bad"})

    def test_misses_accounted_at_all_scopes(self):
        refs = [dict(match="dev", id="x", split="dev", status="ok", has_location=True,
                     transcript="B1 B2", calls=parse_team("B1 B2"))]
        prior = {"guarded": [row("比比")]}
        candidates = dict(prior, probe=[row("B1区")], chosen=[row("B1区")])
        candidates["parser-only"] = ev._reparse(prior["guarded"])
        candidates["chosen-parsed"] = ev._reparse(candidates["chosen"])
        recipe = {"chosen": dict(sources=["probe"], reparse=True)}
        data, _, counts = ev._assess(refs, prior, candidates, recipe)
        self.assertEqual(counts["chosen"]["short_floors"], dict(visible=1, alternative=0, absent=1))
        self.assertEqual(counts["chosen-parsed"]["floors"], dict(visible=0, alternative=0, absent=1))
        self.assertEqual(data["chosen-parsed"]["overall"]["changed"], 1)
        candidates["chosen-parsed"][0]["text"] = "B2"
        with self.assertRaises(ValueError):
            ev._assess(refs, prior, candidates, recipe)

    def test_no_overwrite_and_reject_other_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                ev._publish(Path(tmp), {}, {}, {})
        with patch.object(ev, "_summary") as replay:
            with self.assertRaises(ValueError):
                ev.main(["--name", "../other"])
            replay.assert_not_called()
