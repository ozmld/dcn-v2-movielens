"""Check selected Mix mathematics, capacity budgets and EMA checkpoint selection."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

import dcn_project as current


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        return self.bias.expand(len(inputs))

    def regularization(self):
        return self.bias.new_zeros(())


class MixAndEMA(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        current.seed_all(5)

    def test_mix_formula_and_unequal_expert_gradients(self):
        layer = current.MixCrossLayer(12, ranks=(2, 2, 4, 4))
        with torch.no_grad():
            layer.bias.fill_(0.17)
        x0, x = torch.randn(7, 12), torch.randn(7, 12)
        weights = torch.softmax(x @ layer.gate.weight.T, dim=1)
        mixture = torch.zeros_like(x)
        for index in range(4):
            hidden = torch.tanh(x @ layer.V[index].weight.T)
            hidden = torch.tanh(hidden @ layer.C[index].weight.T)
            mixture = mixture + weights[:, index, None] * (hidden @ layer.U[index].weight.T)
        expected = x + x0 * (mixture + layer.bias)
        actual = layer(x0, x)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in layer.parameters()))
        self.assertTrue(
            all(torch.isfinite(parameter.grad).all() for parameter in layer.parameters())
        )

    def test_real_vocabulary_parameter_budgets(self):
        sizes = [6041, 3630, 3, 8, 22, 3440]
        counts = {}
        for ranks, expected in [
            ((16, 16, 16, 16), 475917),
            ((8, 8, 24, 24), 476429),
            ((8, 8, 16, 32), 476685),
        ]:
            model = current.Recommender(
                sizes, current.Config(model="dcn_mix", mix_ranks=ranks, ema_decay=0.9999)
            )
            counts[ranks] = sum(parameter.numel() for parameter in model.parameters())
            self.assertEqual(counts[ranks], expected)
        self.assertEqual(counts[(8, 8, 24, 24)] - counts[(16, 16, 16, 16)], 512)
        self.assertEqual(counts[(8, 8, 16, 32)] - counts[(16, 16, 16, 16)], 768)

    def test_best_checkpoint_contains_evaluated_ema_weights(self):
        data = {"sizes": [4] * 6, "counts": [], "manifest": {"split_seed": 2026}}
        config = current.Config(name="toy_ema", max_epochs=1, lr=0.1, ema_decay=0.5)
        batches = [
            (torch.ones((2, 6), dtype=torch.int64), torch.ones(2)),
            (torch.ones((2, 6), dtype=torch.int64), torch.ones(2)),
        ]
        evaluated_biases = []

        def capture_prediction(model, loader, device):
            evaluated_biases.append(model.bias.detach().clone())
            probability = float(model.bias.detach().sigmoid().item())
            return np.array([0, 1]), np.array([probability, probability])

        with tempfile.TemporaryDirectory() as output:
            with (
                mock.patch.object(current, "Recommender", side_effect=lambda *args: TinyModel()),
                mock.patch.object(current, "loader", return_value=batches),
                mock.patch.object(current, "predict", side_effect=capture_prediction),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = current.train_run(data, config, output, "cpu")
            run = Path(output) / "toy_ema_seed42"
            selected = torch.load(run / "best.pt", weights_only=True)
            raw = torch.load(run / "best_raw.pt", weights_only=True)
            torch.testing.assert_close(selected["bias"], evaluated_biases[0], rtol=0, atol=0)
            torch.testing.assert_close(raw["bias"], evaluated_biases[1], rtol=0, atol=0)
            self.assertFalse(torch.equal(selected["bias"], raw["bias"]))
            self.assertEqual(summary["epochs"], 1)
            self.assertEqual(json.loads((run / "best_validation.json").read_text())["epoch"], 1)
            self.assertIn("ema_steps", (run / "history.csv").read_text())


if __name__ == "__main__":
    unittest.main()
