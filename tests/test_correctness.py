"""Core numerical checks carried over from the original project."""

import unittest

import numpy as np
import torch

from dcn_project import Config, CrossLayer, Recommender, seed_all


class Correctness(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_all(1)

    def test_v1_v2_formula_and_factorization(self):
        x0, x = torch.randn(4, 6), torch.randn(4, 6)
        v1, v2 = CrossLayer(6, "v1"), CrossLayer(6)
        torch.testing.assert_close(
            v1(x0, x),
            x + x0 * (x @ v1.kernel.weight.T) + v1.bias,
        )
        torch.testing.assert_close(
            v2(x0, x),
            x + x0 * (x @ v2.kernel.weight.T + v2.bias),
        )
        factorized = CrossLayer(6, rank=2)
        with torch.no_grad():
            v2.kernel.weight.copy_(
                factorized.kernel[1].weight @ factorized.kernel[0].weight,
            )
            v2.bias.copy_(factorized.bias)
        torch.testing.assert_close(v2(x0, x), factorized(x0, x))

    def test_rank_budget_and_dropout_inference(self):
        sizes = [8] * 6
        models = [
            Recommender(sizes, Config(ranks=ranks)) for ranks in [(32, 32), (48, 16), (16, 48)]
        ]
        parameter_counts = {
            sum(parameter.numel() for parameter in model.parameters()) for model in models
        }
        self.assertEqual(len(parameter_counts), 1)
        baseline = Recommender(sizes, Config())
        dropout = Recommender(sizes, Config(dropout_kind="field", dropout_p=0.5))
        dropout.load_state_dict(baseline.state_dict())
        x = torch.randint(1, 8, (32, 6))
        baseline.eval()
        dropout.eval()
        torch.testing.assert_close(baseline(x), dropout(x))
        dropout.train()
        self.assertFalse(torch.allclose(dropout(x), baseline(x)))

    def test_all_variants_backward_and_overfit(self):
        sizes = [5] * 6
        x = torch.randint(1, 5, (64, 6))
        y = (x[:, 0] > 2).float()
        for kind in ["linear", "mlp", "dcn_v1", "dcn_v2"]:
            with self.subTest(model=kind):
                model = Recommender(sizes, Config(model=kind, embedding_dim=4, hidden=(16,)))
                optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
                initial = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).item()
                for _ in range(60):
                    optimizer.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
                    loss.backward()
                    optimizer.step()
                self.assertLess(loss.item(), initial * 0.5, kind)

    def test_optional_penalty(self):
        sizes = [5] * 6
        counts = [np.array([0, 1, 4, 9, 16])] * 6
        model = Recommender(sizes, Config(frequency_l2=0.1), counts)
        penalty = model.regularization()
        self.assertTrue(torch.isfinite(penalty))
        self.assertGreater(penalty.item(), 0)
        penalty.backward()
        self.assertIsNotNone(model.embeddings[0].weight.grad)


if __name__ == "__main__":
    unittest.main()
