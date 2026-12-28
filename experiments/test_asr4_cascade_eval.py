"""Synthetic checks for speech-only diagnostics, sparse voting and evidence preservation."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments import asr4_cascade_eval as scoring, asr4_cascade_probe as acoustic


def sample(text, ident="1", calls=None):
    return dict(id=ident, match="match", duration_ms=850, sha256="e" * 64, text=text, raw_text=text,
                calls=calls or [], selected="original")


class CascadeTests(unittest.TestCase):
    def test_no_extra_views_on_a_skipped_clip(self):
        base = [sample("出发"), sample("收到", "2")]
        sources = {"turbo": [sample("A小"), sample("B1", "2")]}
        recipe = dict(sources=["turbo"], recurring_only=[])
        _, floor, evidence, _ = scoring.prepare(base, [base, base], base, sources, recipe, {"turbo": [0]})
        self.assertEqual(len(floor[0]), 1)
        self.assertEqual(floor[1], [])
        self.assertIn("turbo", evidence[0])
        self.assertNotIn("turbo", evidence[1])

    def test_preserve_paired_calls_and_intact_transcript(self):
        old = [dict(location="mid", count=2)]
        before = sample("中路两个", calls=old)
        new = old + [dict(location="long_a", count=None)]
        for result in (("test", "primary", "A大", new),
                       ("test", "primary", before["text"], old),
                       ("test", "primary", before["text"], new[1:]),
                       ("test", "other", "A大", new),
                       ("test", "primary", before["text"], old + [dict(location="b1", count=None)]),
                       ("test", "primary", before["text"], old + [dict(location="long_a", count=3)])):
            with patch.object(scoring.evidence, "refine", return_value=result), self.assertRaises(ValueError):
                list(scoring.extend([before], [{"other": "A小"}]))
        self.assertEqual(list(scoring.extend([before], [{}])), [before])

    def test_strict_alignment(self):
        a = sample("中路")
        b = sample("中路", "bad")
        with self.assertRaises(ValueError):
            scoring.compare([a], [b])
        with self.assertRaises(ValueError):
            scoring.compare([a], [])
        with self.assertRaises(ValueError):
            list(scoring.extend([a], []))

    def test_prior_and_independent_prompt_orders(self):
        prior = np.zeros((2, 10)) - 10.
        scores = prior.copy()
        scores[:, 1] += 2.5
        out = acoustic.compare(scores, prior)
        self.assertEqual((out["two"], out["ten"]), ("b2", "b2"))
        scores[:, 4] += 3.
        self.assertEqual(acoustic.compare(scores, prior)["ten"], "")
        scores[1, 0] += 5.
        self.assertEqual(acoustic.compare(scores, prior)["two"], "")
        for bad in ([], scores[0], np.full((2, 10), np.inf)):
            with self.assertRaises(ValueError):
                acoustic.compare(bad, prior)
        with self.assertRaises(ValueError):
            acoustic.compare(scores, prior, float("nan"))

    def test_full_utterance_templates(self):
        task = acoustic.template("B来了，B来了", 1000)
        self.assertEqual(task, ("phrase", 2, "", "来了"))
        self.assertEqual(acoustic.words(task, True)[:3], ["B1来了B1来了", "B2来了B2来了", "B来了B来了"])
        self.assertEqual(acoustic.template("B。", 800)[0], "single-control")
        self.assertEqual(acoustic.template("不要", 900)[0], "single-control")
        self.assertEqual(acoustic.template("比一个", 900)[0], "quantity")
        self.assertEqual(acoustic.template("比比", 900)[0], "repeat")
        for text in ("B1，B1", "B二 B二", "A大", "B来了？", "B压了B压了？"):
            self.assertIsNone(acoustic.template(text, 800))
        self.assertIsNone(acoustic.template("BB", 1801))
        for kind in (task, ("repeat", 2, "", ""), ("quantity", 1, "", ""), ("single-control", 1, "", "")):
            for digits in (True, False):
                self.assertEqual(len(set(acoustic.words(kind, digits))), 10)
