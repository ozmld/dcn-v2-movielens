"""Compare the readable module with the frozen handoff, without real data or training."""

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


def load_reference():
    path = Path(__file__).resolve().parents[1] / "reproducibility/original/h456/dcn_project.py"
    spec = importlib.util.spec_from_file_location("dcn_h456_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves annotations through sys.modules.
    spec.loader.exec_module(module)
    return module


class RefactorEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reference = load_reference()

    def assert_tensor_equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_public_signatures_and_default_configs(self):
        self.assertEqual(asdict(current.Config()), asdict(self.reference.Config()))
        names = [
            "write_json",
            "seed_all",
            "device_auto",
            "prepare_data",
            "CrossLayer",
            "Recommender",
            "ResidentLoader",
            "loader",
            "metrics",
            "predict",
            "sync",
            "train_run",
            "load_model",
            "evaluate_frozen",
            "experiments",
            "optional_frequency_configs",
            "validation_table",
            "select_for_final",
        ]
        optional_parameters = {
            "loader": {"device": None},
            "train_run": {"historical_epoch_check": False},
        }
        for name in names:
            with self.subTest(name=name):
                actual = inspect.signature(getattr(current, name))
                expected = inspect.signature(getattr(self.reference, name))
                if name not in optional_parameters:
                    self.assertEqual(actual, expected)
                    continue
                actual_parameters = list(actual.parameters.values())
                expected_parameters = list(expected.parameters.values())
                self.assertEqual(actual_parameters[: len(expected_parameters)], expected_parameters)
                additions = actual_parameters[len(expected_parameters) :]
                self.assertEqual(
                    {parameter.name: parameter.default for parameter in additions},
                    optional_parameters[name],
                )
                self.assertTrue(
                    all(
                        parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                        for parameter in additions
                    )
                )
        for name in ["experiments", "optional_frequency_configs"]:
            self.assertEqual(
                [asdict(config) for config in getattr(current, name)()],
                [asdict(config) for config in getattr(self.reference, name)()],
            )

    def test_logits_gradients_penalties_and_rng(self):
        variants = [
            {"model": "linear"},
            {"model": "mlp"},
            {"model": "dcn_v1"},
            {},
            {"ranks": (6, 6)},
            {"ranks": (9, 3)},
            {"ranks": (3, 9)},
            {"dropout_kind": "field", "dropout_p": 0.1},
            {"dropout_kind": "element", "dropout_p": 0.1},
            {"frequency_l2": 0.1, "frequency_mode": "inverse_sqrt"},
            {"frequency_l2": 0.1, "frequency_mode": "uniform"},
            {"norm_mode": "cross"},
            {"norm_mode": "both"},
            {"gate_mode": "constant"},
            {"gate_mode": "input"},
            {"cross_dropout": 0.1},
        ]
        sizes = [8] * 6
        counts = [np.array([0, 1, 4, 9, 16, 25, 36, 49])] * 6
        x = torch.arange(72).reshape(12, 6) % 8
        labels = (torch.arange(12) % 2).float()
        for variant in variants:
            with self.subTest(variant=variant):
                settings = dict(embedding_dim=4, hidden=(12, 6), **variant)
                self.reference.seed_all(17)
                expected = self.reference.Recommender(
                    sizes,
                    self.reference.Config(**settings),
                    counts,
                )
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
                    expected_penalty = expected.regularization()
                    expected_loss = (
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            expected_logits,
                            labels,
                        )
                        + expected_penalty
                    )
                    expected_loss.backward()
                    torch.manual_seed(123)
                    actual_logits = actual(x)
                    self.assert_tensor_equal(torch.get_rng_state(), expected_rng)
                    actual_penalty = actual.regularization()
                    actual_loss = (
                        torch.nn.functional.binary_cross_entropy_with_logits(actual_logits, labels)
                        + actual_penalty
                    )
                    actual_loss.backward()
                    self.assert_tensor_equal(actual_logits, expected_logits)
                    self.assert_tensor_equal(actual_penalty, expected_penalty)
                    self.assert_tensor_equal(actual_loss, expected_loss)
                    expected_parameters = dict(expected.named_parameters())
                    for name, parameter in actual.named_parameters():
                        gradient = expected_parameters[name].grad
                        if gradient is None:
                            self.assertIsNone(parameter.grad, name)
                        else:
                            self.assert_tensor_equal(parameter.grad, gradient)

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
