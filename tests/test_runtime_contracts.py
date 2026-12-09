"""Exercise launch and cache contracts without network access or scientific training."""

import contextlib
import importlib.util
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


def load_cli():
    path = Path(__file__).resolve().parents[1] / "scripts/run_config.py"
    spec = importlib.util.spec_from_file_location("runtime_contract_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLI = load_cli()


class LaunchContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = self.directory / "config.json"
        self.config.write_text(json.dumps({"name": "dcn_v2", "seed": 42}))
        self.output = self.directory / "output"

    def invoke(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["run_config.py", str(self.config), "--output", str(self.output), *arguments]
        with (
            mock.patch("sys.argv", argv),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            CLI.main()
        return stdout.getvalue()

    def write_manifest(self, seed):
        (self.directory / "data_manifest.json").write_text(json.dumps({"split_seed": seed}))

    def test_infers_manifest_seed_and_namespaces_dry_run(self):
        self.write_manifest(2027)
        for arguments in [(), ("--split-seed", "2027")]:
            with self.subTest(arguments=arguments):
                with mock.patch.object(CLI, "load_implementation") as load:
                    stdout = self.invoke("--implementation", "splitcheck", *arguments)
                load.assert_not_called()
                description, _ = json.JSONDecoder().raw_decode(stdout)
                self.assertEqual(description["split_seed"], 2027)
                self.assertEqual(description["run"], str(self.output / "split2027/dcn_v2_seed42"))
                self.assertIn("Inspection only", stdout)
        self.assertFalse(self.output.exists())

    def test_explicit_seed_without_manifest_and_default_seed(self):
        for arguments, expected in [((), 2026), (("--split-seed", "2028"), 2028)]:
            with self.subTest(arguments=arguments):
                description, _ = json.JSONDecoder().raw_decode(self.invoke(*arguments))
                self.assertEqual(description["split_seed"], expected)
                self.assertIn(f"split{expected}", description["run"])

    def test_rejects_seed_conflicting_with_manifest(self):
        self.write_manifest(2027)
        with mock.patch.object(CLI, "load_implementation") as load:
            with self.assertRaises(SystemExit) as error:
                self.invoke("--split-seed", "2028", "--train")
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_passes_resolved_seed_device_and_output_to_computations(self):
        self.write_manifest(2027)
        implementation = mock.Mock()
        implementation.evaluate_frozen.return_value = {"name": "dcn_v2", "seed": 42}
        with mock.patch.object(CLI, "load_implementation", return_value=implementation):
            self.invoke("--train", "--evaluate", "--device", "cpu", "--historical-epoch-check")
        implementation.prepare_data.assert_called_once_with(CLI.ROOT / "data", split_seed=2027)
        implementation.train_run.assert_called_once_with(
            implementation.prepare_data.return_value,
            implementation.Config.return_value,
            self.output / "split2027",
            "cpu",
            historical_epoch_check=True,
        )
        implementation.evaluate_frozen.assert_called_once_with(
            implementation.prepare_data.return_value,
            self.output / "split2027/dcn_v2_seed42",
            "cpu",
        )

    def test_historical_diagnostic_is_not_passed_to_snapshots(self):
        implementation = mock.Mock()
        with mock.patch.object(CLI, "load_implementation", return_value=implementation):
            self.invoke("--implementation", "splitcheck", "--train")
        self.assertEqual(implementation.train_run.call_args.kwargs, {})
        for name in [
            "main",
            "splitcheck",
            "mixema",
            "unequal",
            "baselines_ema",
            "dropout_ema",
            "splitcheck_ema",
        ]:
            with self.subTest(implementation=name), self.assertRaises(SystemExit) as error:
                self.invoke("--implementation", name, "--historical-epoch-check")
            self.assertEqual(error.exception.code, 2)


class TinyModel(nn.Module):
    """One fixed scalar is sufficient to test the training control flow."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        return self.bias.expand(len(inputs))

    def regularization(self):
        return self.bias.new_zeros(())


class RuntimeContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_explicit_cpu_loader_does_not_consult_auto_device(self):
        data = {
            "X": np.ones((3, 6), dtype=np.int64),
            "y": np.array([0, 1, 0], dtype=np.float32),
            "splits": {"train": np.arange(3)},
        }
        with mock.patch.object(
            current, "device_auto", side_effect=AssertionError("Unexpected auto")
        ):
            batches = current.loader(data, "train", current.Config(), device="cpu")
        self.assertEqual(batches.x.device.type, "cpu")
        self.assertEqual(sum(len(labels) for _, labels in batches), 3)

    def test_cache_rejects_manifest_mismatch_before_reading_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "data_manifest.json").write_text(json.dumps({"split_seed": 2026}))
            (run / "test_metrics.json").write_text(json.dumps({"name": "cached"}))
            with mock.patch.object(current, "load_model") as load:
                with self.assertRaisesRegex(ValueError, "Data protocol mismatch"):
                    current.evaluate_frozen({"manifest": {"split_seed": 2027}}, run, "cpu")
            load.assert_not_called()

    def test_compatible_cache_returns_saved_values_without_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            manifest = {"split_seed": 2027}
            cached = {"name": "dcn_v2", "seed": 42, "groups": []}
            (run / "data_manifest.json").write_text(json.dumps(manifest))
            (run / "test_metrics.json").write_text(json.dumps(cached))
            with mock.patch.object(current, "load_model") as load:
                self.assertEqual(
                    current.evaluate_frozen({"manifest": manifest}, run, "cpu"), cached
                )
            load.assert_not_called()

    def test_fresh_evaluation_passes_explicit_device_to_loader(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            data = {
                "manifest": {"split_seed": 2027},
                "splits": {"test": np.arange(2)},
                "X": np.ones((2, 6), dtype=np.int64),
                "groups": {},
            }
            (run / "data_manifest.json").write_text(json.dumps(data["manifest"]))
            config = current.Config()
            with (
                mock.patch.object(
                    current, "device_auto", side_effect=AssertionError("Unexpected auto")
                ),
                mock.patch.object(current, "load_model", return_value=(config, TinyModel())),
                mock.patch.object(current, "loader") as batches,
                mock.patch.object(
                    current, "predict", return_value=(np.array([0, 1]), np.array([0.3, 0.7]))
                ),
            ):
                result = current.evaluate_frozen(data, run, "cpu")
            batches.assert_called_once_with(data, "test", config, device="cpu")
            self.assertEqual(result["groups"][0]["n"], 2)

    def test_training_device_and_historical_diagnostic_are_explicit(self):
        data = {"sizes": [4] * 6, "counts": [], "manifest": {"split_seed": 2026}}
        config = current.Config(name="inverse_sqrt_0.1", max_epochs=1)
        batch = [(torch.ones((2, 6), dtype=torch.int64), torch.tensor([0.0, 1.0]))]
        cases = [(False, 0.5, False), (True, 0.5, True), (True, 0.3413417339324951, False)]
        for enabled, validation_loss, should_fail in cases:
            with (
                self.subTest(historical_epoch_check=enabled, validation_loss=validation_loss),
                tempfile.TemporaryDirectory() as output,
            ):
                with (
                    mock.patch.object(
                        current, "device_auto", side_effect=AssertionError("Unexpected auto")
                    ),
                    mock.patch.object(current, "seed_all"),
                    mock.patch.object(
                        current, "Recommender", side_effect=lambda *args: TinyModel()
                    ),
                    mock.patch.object(current, "loader", return_value=batch) as batches,
                    mock.patch.object(
                        current, "predict", return_value=(np.array([0, 1]), np.array([0.5, 0.5]))
                    ),
                    mock.patch.object(
                        current,
                        "metrics",
                        return_value={"logloss": validation_loss, "auc": 0.5, "n": 2},
                    ),
                    mock.patch.object(current.torch.optim, "Adam"),
                    mock.patch.object(current.torch, "save"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    if should_fail:
                        with self.assertRaisesRegex(AssertionError, "GPU loader equivalence check"):
                            current.train_run(
                                data, config, output, "cpu", historical_epoch_check=True
                            )
                    else:
                        summary = current.train_run(
                            data, config, output, "cpu", historical_epoch_check=enabled
                        )
                        self.assertEqual(summary["epochs"], 1)
                self.assertEqual(
                    batches.call_args_list,
                    [
                        mock.call(data, "train", config, True, device="cpu"),
                        mock.call(data, "valid", config, device="cpu"),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
