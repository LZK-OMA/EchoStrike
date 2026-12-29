"""Synthetic batch controls, including an explicit check of teacher-forced scoring."""
import math
from types import SimpleNamespace
import unittest

from experiments import asr4_cascade_batch as batch, asr4_cascade_probe as probe


class BatchTests(unittest.TestCase):
    def test_restored_positions_contain_every_narrow_request(self):
        rows = [dict(text=t, duration_ms=ms) for t, ms in (("B", 900), ("BB", 880),
                ("我去B", 1400), ("走了", 700), ("A小", 1600), ("B1", 500))]
        recipe = dict(sources=["q17-terms", "turbo-map", "q06-compact"])
        self.assertEqual(batch.positions(rows, recipe, "restored"), [1, 2, 3])
        self.assertEqual(batch.positions(rows, recipe, "serial"), [1])
        with self.assertRaises(ValueError):
            batch.positions(rows, recipe, "full")

    def test_forced_scores_include_stop_but_not_the_prompt_or_padding(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is needed only to exercise the scoring kernel")
        end = 151645

        class Tokens:
            def encode(self, w, add_special_tokens):
                return [2] * len(w)

            def convert_tokens_to_ids(self, symbol):
                return end if symbol == "<|im_end|>" else None

        class Features(dict):
            def to(self, target):
                return self

        class Processor:
            tokenizer = Tokens()

            def __call__(self, **unused):
                return Features(input_ids=torch.tensor([[8, 9, 10]]), attention_mask=torch.ones(1, 3, dtype=torch.long))

        def infer(input_ids, attention_mask, **options):
            self.assertEqual(input_ids.tolist(), [[8, 9, 10, 2, end, end], [8, 9, 10, 2, 2, 2]])
            self.assertEqual(attention_mask.tolist(), [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
            values = torch.zeros((2, 6, end+1))
            # The last input prompt token predicts the first target.
            values[:, 2, 2] = math.log(2.)
            return SimpleNamespace(logits=values)

        fake = SimpleNamespace(processor=Processor(), model=SimpleNamespace(device="cpu", dtype=torch.float,
                                thinker=infer), _build_text_prompt=lambda **kwargs: "prompt")
        results = probe._score(fake, [0.], "context", ["a", "bcd"])
        for n, val in zip((1, 3), results):
            self.assertAlmostEqual(val, math.log(2./(end+2)) - n * math.log(end+1), places=4)
