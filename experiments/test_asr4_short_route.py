"""Regression cases for routing before any extra recognition."""
import unittest

from experiments.asr4_short_route import routes


class RoutingTests(unittest.TestCase):
    keys = ("q06-pad", "turbo-map", "turbo-floor", "small-floor")

    def test_long_and_short(self):
        self.assertEqual(routes("你好", 999, self.keys), self.keys[:2])
        self.assertEqual(routes("你好", 1000, self.keys), ())
        self.assertEqual(routes("边上有人", 1200, self.keys), self.keys[:2])

    def test_repeated_only(self):
        self.assertEqual(routes("B层B层", 1000, self.keys), self.keys)
        self.assertEqual(routes("标有，标有", 1400, self.keys), self.keys)
        self.assertEqual(routes("标有，标有？", 800, self.keys), self.keys[:2])
        self.assertEqual(routes("B层", 1000, self.keys), self.keys[:2])

    def test_fixed_primaries(self):
        for text in ("", "B", "B2层", "B1和B2", "B一有一个"):
            self.assertEqual(routes(text, 780, self.keys), ())
        with self.assertRaises(ValueError):
            routes("B", 0, self.keys)
