"""Synthetic timing checks. No model, private recording or Opus dependency."""
import unittest

import numpy as np

from src.multiasr.clock_check import align


class DemoClockTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(216)
        self.audio = rng.normal(0, 0.1, 16000*3)
        self.times = 3000 + np.arange(300)*10
        self.clip = self.audio[16000:32000].copy()

    def test_unknown_delay_gain_and_tick_jitter(self):
        jitter = (np.arange(300) % 3 - 1)*3
        measured, info = align(self.clip*0.4, 3200, self.audio, self.times+jitter)
        self.assertLessEqual(abs(measured-4200), 3)
        self.assertGreater(info["correlation"], 0.999)
        self.assertEqual(info["lead_ms"], 0)

    def test_silence_or_duplicate_phrase_cannot_calibrate(self):
        with self.assertRaisesRegex(ValueError, "Silent"):
            align(np.zeros_like(self.clip), 0, self.audio, self.times)
        self.audio[:16000] = self.clip
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            align(self.clip, 0, self.audio, self.times)

    def test_gap_inside_spoken_word_is_rejected(self):
        self.times[110:] += 5000
        with self.assertRaisesRegex(ValueError, "gap"):
            align(self.clip, 0, self.audio, self.times)

    def test_rms_bin_can_precede_packet_by_at_most_twenty_ms(self):
        self.audio[16000:17600] = 0
        self.clip = self.audio[16000:32000].copy()
        self.times[102:] += 8000
        ms, info = align(self.clip, 0, self.audio, self.times)
        self.assertEqual((ms, info["lead_ms"]), (12000, 20))
        self.times[103:] += 8000
        with self.assertRaisesRegex(ValueError, "gap"):
            align(self.clip, 0, self.audio, self.times)

    def test_invalid_clock_length(self):
        with self.assertRaisesRegex(ValueError, "invalid packet"):
            align(self.clip, 0, self.audio, self.times[:-1])
