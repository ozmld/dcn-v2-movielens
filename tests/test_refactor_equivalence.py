"""Preserve selected models, EMA, RNG and preprocessing against frozen source versions."""

import importlib.util
import inspect
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import dcn_project as current


def load_reference(stage):
    path = (
        Path(__file__).resolve().parents[1] / "reproducibility/original" / stage / "dcn_project.py"
    )
    spec = importlib.util.spec_from_file_location(f"dcn_{stage}_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RefactorEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reference = load_reference("unequal")
        cls.main_reference = load_reference("main")

    def assert_tensor_equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_public_signatures_and_default_configs(self):
        self.assertEqual(asdict(current.Config()), asdict(self.reference.Config()))
        for name in [
            "write_json",
            "seed_all",
            "device_auto",
            "prepare_data",
            "CrossLayer",
            "MixCrossLayer",
            "ModelEMA",
            "Recommender",
            "ResidentLoader",
            "loader",
            "metrics",
            "predict",
            "sync",
            "train_run",
            "load_model",
            "evaluate_frozen",
            "validation_table",
        ]:
            with self.subTest(name=name):
                actual = list(inspect.signature(getattr(current, name)).parameters.values())
                expected = list(
                    inspect.signature(getattr(self.reference, name)).parameters.values()
                )
                self.assertEqual(actual[: len(expected)], expected)
                additions = {value.name: value.default for value in actual[len(expected) :]}
                required = {
                    "loader": {"device": None},
                    "train_run": {"historical_epoch_check": False},
                }.get(name, {})
                self.assertEqual(additions, required)
        configs = current.experiments()
        self.assertNotIn("optional_frequency_configs", vars(current))
        self.assertTrue(all(config.frequency_l2 == 0 for config in configs))
        self.assertEqual(
            {config.model for config in configs}, {"mlp", "dcn_v1", "dcn_v2", "dcn_mix"}
        )

    def test_selected_logits_gradients_and_rng(self):
        main_variants = [
            {"model": "linear"},
            {"model": "mlp"},
            {"model": "dcn_v1"},
            {},
            {"ranks": (6, 6)},
            {"ranks": (9, 3)},
            {"ranks": (3, 9)},
        ]
        main_variants += [
            {"dropout_kind": kind, "dropout_p": probability}
            for kind in ["field", "element"]
            for probability in [0.05, 0.1]
        ]
        mix_variants = [
            {"model": kind, "ema_decay": 0.9999} for kind in ["mlp", "dcn_v1", "dcn_v2", "dcn_mix"]
        ]
        mix_variants += [
            {"model": "dcn_mix", "mix_ranks": ranks, "ema_decay": 0.9999}
            for ranks in [(2, 2, 6, 6), (2, 2, 4, 8)]
        ]
        sizes = [8] * 6
        counts = [np.array([0, 1, 4, 9, 16, 25, 36, 49])] * 6
        x = torch.arange(72).reshape(12, 6) % 8
        labels = (torch.arange(12) % 2).float()
        for reference, variants in [
            (self.main_reference, main_variants),
            (self.reference, mix_variants),
        ]:
            for variant in variants:
                with self.subTest(reference=reference.__name__, variant=variant):
                    settings = dict(embedding_dim=4, hidden=(12, 6), **variant)
                    if settings.get("model") == "dcn_mix":
                        settings.setdefault("mix_rank", 4)
                    reference.seed_all(17)
                    expected = reference.Recommender(sizes, reference.Config(**settings), counts)
                    expected_init_rng = torch.get_rng_state()
                    current.seed_all(17)
                    actual = current.Recommender(sizes, current.Config(**settings), counts)
                    self.assert_tensor_equal(torch.get_rng_state(), expected_init_rng)
                    self.assertEqual(list(actual.state_dict()), list(expected.state_dict()))
                    for name, value in actual.state_dict().items():
                        self.assert_tensor_equal(value, expected.state_dict()[name])
                    for training in [False, True]:
                        expected.train(training)
                        actual.train(training)
                        expected.zero_grad(set_to_none=True)
                        actual.zero_grad(set_to_none=True)
                        torch.manual_seed(123)
                        expected_logits = expected(x)
                        expected_rng = torch.get_rng_state()
                        expected_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            expected_logits, labels
                        )
                        expected_loss.backward()
                        torch.manual_seed(123)
                        actual_logits = actual(x)
                        self.assert_tensor_equal(torch.get_rng_state(), expected_rng)
                        actual_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            actual_logits, labels
                        )
                        actual_loss.backward()
                        self.assert_tensor_equal(actual_logits, expected_logits)
                        self.assert_tensor_equal(actual_loss, expected_loss)
                        self.assertEqual(actual.regularization().item(), 0)
                        for name, parameter in actual.named_parameters():
                            gradient = dict(expected.named_parameters())[name].grad
                            if gradient is None:
                                self.assertIsNone(parameter.grad, name)
                            else:
                                self.assert_tensor_equal(parameter.grad, gradient)

    def test_ema_matches_frozen_source_and_copies_buffers(self):
        sizes = [6] * 6
        counts = [np.arange(6)] * 6
        settings = dict(model="dcn_mix", embedding_dim=4, hidden=(8,), mix_ranks=(2, 2, 4, 4))
        self.reference.seed_all(31)
        expected = self.reference.Recommender(sizes, self.reference.Config(**settings), counts)
        current.seed_all(31)
        actual = current.Recommender(sizes, current.Config(**settings), counts)
        expected_ema = self.reference.ModelEMA(expected, 0.9999)
        actual_ema = current.ModelEMA(actual, 0.9999)
        for step in range(3):
            with torch.no_grad():
                for a, b in zip(actual.parameters(), expected.parameters()):
                    a.add_(0.1 * (step + 1))
                    b.add_(0.1 * (step + 1))
                for a, b in zip(actual.buffers(), expected.buffers()):
                    a.add_(step)
                    b.add_(step)
            actual_ema.update(actual)
            expected_ema.update(expected)
            for name, value in actual_ema.model.state_dict().items():
                self.assert_tensor_equal(value, expected_ema.model.state_dict()[name])
            for name, value in actual_ema.model.named_buffers():
                self.assert_tensor_equal(value, dict(actual.named_buffers())[name])
            self.assertEqual(actual_ema.steps, step + 1)
            self.assertFalse(actual_ema.model.training)
            self.assertTrue(
                all(not parameter.requires_grad for parameter in actual_ema.model.parameters())
            )

    def test_resident_loader_matches_reference_and_dataloader(self):
        for size in [16, 17]:
            for batch_size in [4, 5]:
                for shuffle in [False, True]:
                    with self.subTest(size=size, batch_size=batch_size, shuffle=shuffle):
                        x = torch.arange(size * 2).reshape(size, 2)
                        y = torch.arange(size)
                        actual = current.ResidentLoader(x, y, batch_size, 23, shuffle, "cpu")
                        expected = self.reference.ResidentLoader(
                            x,
                            y,
                            batch_size,
                            23,
                            shuffle,
                            "cpu",
                        )
                        generator = torch.Generator().manual_seed(23)
                        original_loader = DataLoader(
                            TensorDataset(x, y),
                            batch_size=batch_size,
                            shuffle=shuffle,
                            generator=generator,
                        )
                        for _ in range(3):
                            actual_batches = list(actual)
                            self.assertEqual(len(actual_batches), len(actual))
                            for comparison in [list(expected), list(original_loader)]:
                                self.assertEqual(len(actual_batches), len(comparison))
                                for batch, other in zip(actual_batches, comparison):
                                    self.assert_tensor_equal(batch[0], other[0])
                                    self.assert_tensor_equal(batch[1], other[1])
                            self.assert_tensor_equal(
                                actual.generator.get_state(),
                                expected.generator.get_state(),
                            )
                            self.assert_tensor_equal(
                                actual.generator.get_state(),
                                generator.get_state(),
                            )

    def test_data_protocol_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive = directory / "fixture.zip"
            ratings = []
            users = []
            for user in range(1, 301):
                ratings.append(f"{user}::{user}::{user % 5 + 1}::{100000 + user}\n")
                gender = "M" if user % 2 else "F"
                users.append(f"{user}::{gender}::{20 + user % 5}::{user % 7}::{user:05d}\n")
            with zipfile.ZipFile(archive, "w") as dataset:
                dataset.writestr("ml-1m/ratings.dat", "".join(ratings))
                dataset.writestr("ml-1m/users.dat", "".join(users))

            for max_rows in [None, 40]:
                with self.subTest(max_rows=max_rows):
                    roots = [directory / f"{name}_{max_rows}" for name in ["original", "readable"]]
                    for root in roots:
                        root.mkdir()
                        shutil.copyfile(archive, root / "ml-1m.zip")
                    with mock.patch(
                        "urllib.request.urlretrieve",
                        side_effect=AssertionError("Network forbidden"),
                    ):
                        expected = self.reference.prepare_data(roots[0], max_rows=max_rows)
                        actual = current.prepare_data(roots[1], max_rows=max_rows)
                    self.assertEqual(actual["manifest"], expected["manifest"])
                    self.assertEqual(actual["sizes"], expected["sizes"])
                    for key in ["X", "y"]:
                        np.testing.assert_array_equal(actual[key], expected[key])
                    for split in ["train", "valid", "test"]:
                        np.testing.assert_array_equal(
                            actual["splits"][split],
                            expected["splits"][split],
                        )
                    for count, other in zip(actual["counts"], expected["counts"]):
                        np.testing.assert_array_equal(count, other)
                    for field in ["user_id", "movie_id"]:
                        self.assertEqual(
                            actual["groups"][field]["cutoff"],
                            expected["groups"][field]["cutoff"],
                        )
                        np.testing.assert_array_equal(
                            actual["groups"][field]["freq"],
                            expected["groups"][field]["freq"],
                        )
                    self.assertEqual(
                        json.loads((actual["directory"] / "vocab.json").read_text()),
                        json.loads((expected["directory"] / "vocab.json").read_text()),
                    )
                    self.assertEqual(len(actual["y"]), 240 if max_rows is None else 40)
                    for split in ["valid", "test"]:
                        # Every user/item occurs once, so held-out IDs must stay unknown.
                        self.assertTrue((actual["X"][actual["splits"][split], :2] == 0).all())
                    split_sets = [set(indices) for indices in actual["splits"].values()]
                    self.assertFalse(split_sets[0] & split_sets[1])
                    self.assertFalse(split_sets[0] & split_sets[2])
                    self.assertFalse(split_sets[1] & split_sets[2])


if __name__ == "__main__":
    unittest.main()
