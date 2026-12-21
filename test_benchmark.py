import unittest

import torch
from torch import nn

import train_demo
from benchmark import bootstrap, score


class Brightness(nn.Module):
    def forward(self, x):
        value = (x.mean((1, 2, 3)) - 0.5) * 12
        return torch.stack((-value, value), dim=1)


def batches():
    for n in (0.3, 0.9):
        yield torch.full((1, 3, 8, 8), n), torch.tensor([0 if n < 0.5 else 1])


class ScoreTests(unittest.TestCase):
    def test_score_accepts_a_single_use_loader(self):
        rows, samples = score({"test": Brightness()}, batches())
        self.assertEqual(len(rows), 10)
        self.assertEqual(samples["test", "clean", 0]["hits"].numel(), 2)

class FitTests(unittest.TestCase):
    def test_zero_epochs_is_refused(self):
        x = torch.full((2, 3, 8, 8), 0.5)
        with self.assertRaises(ValueError):
            train_demo.fit("Standard", (x, torch.tensor([0, 1]), []),
                           (x, torch.tensor([0, 1]), []), ["a", "b"], 0)


if __name__ == "__main__":
    unittest.main()
