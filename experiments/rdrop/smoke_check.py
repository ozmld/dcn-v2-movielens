"""CPU-only synthetic checks. This file never opens the MovieLens archive."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
from pathlib import Path

import torch
from torch import nn

import prepare_cache
import train_rdrop as runner
import dcn_project as core
from cache_io import load_cache, sha256


def check_objective():
    torch.manual_seed(7)
    first = torch.randn(97, dtype=torch.float64, requires_grad=True)
    second = torch.randn(97, dtype=torch.float64, requires_grad=True)
    kl = runner.sym_kl_bernoulli(first, second)
    torch.testing.assert_close(kl, runner.sym_kl_bernoulli(second, first), rtol=0, atol=0)
    assert runner.sym_kl_bernoulli(first, first).item() == 0
    assert kl.item() >= 0
    p, q = torch.distributions.Bernoulli(logits=first), torch.distributions.Bernoulli(logits=second)
    reference = 0.5 * (torch.distributions.kl_divergence(p, q) + torch.distributions.kl_divergence(q, p)).mean()
    torch.testing.assert_close(kl, reference)
    gradients = torch.autograd.grad(kl, (first, second))
    assert all(gradient.abs().sum().item() > 0 for gradient in gradients)
    extreme = torch.tensor([-1e4, -1e3, 0, 1e3, 1e4], requires_grad=True)
    extreme_kl = runner.sym_kl_bernoulli(extreme, -extreme)
    extreme_kl.backward()
    assert torch.isfinite(extreme_kl) and torch.isfinite(extreme.grad).all()
    return ["symmetry", "identical_logits_zero", "nonnegative", "analytic_KL_identity", "both_branches_have_gradients", "extreme_logits_finite"]


def check_double0_gradient(data):
    core.seed_all(42)
    config = runner.load_config("double0", 42, smoke=True)
    actual = core.Recommender(data["sizes"], config, data["counts"]).train()
    reference = copy.deepcopy(actual)
    x, y = next(iter(core.loader(data, "train", config, device="cpu")))
    rng = torch.get_rng_state()
    loss, _, _ = runner.objective(actual, x, y, "double0")
    loss.backward()
    torch.set_rng_state(rng)
    first, second = reference(torch.cat([x, x])).chunk(2)
    expected = 0.5 * (nn.functional.binary_cross_entropy_with_logits(first, y)
                      + nn.functional.binary_cross_entropy_with_logits(second, y))
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    for left, right in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
    assert not torch.equal(first, second), "Concatenated duplicate inputs must get independent dropout masks"
    return ["lambda_zero_matches_mean_BCE_gradient", "independent_dropout_views"]


def check_checkpoint(run, data):
    config, model = core.load_model(data, run, "cpu")
    core.seed_all(config.seed)
    initial = core.Recommender(data["sizes"], config, data["counts"]).state_dict()
    raw = torch.load(run / "best_raw.pt", weights_only=True)
    ema = model.state_dict()
    parameter_names = dict(model.named_parameters())
    raw_changed = False
    for name in initial:
        if name in parameter_names:
            expected = initial[name].clone().mul_(config.ema_decay).add_(raw[name], alpha=1 - config.ema_decay)
            torch.testing.assert_close(ema[name], expected, rtol=0, atol=0)
            raw_changed |= not torch.equal(initial[name], raw[name])
        else:
            torch.testing.assert_close(ema[name], raw[name], rtol=0, atol=0)
    assert raw_changed
    model.eval()
    x, _ = next(iter(core.loader(data, "valid", config, device="cpu")))
    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)
    labels, probabilities = core.predict(model, core.loader(data, "valid", config, device="cpu"), "cpu")
    saved = json.loads((run / "best_validation.json").read_text())
    assert core.metrics(labels, probabilities)["logloss"] == saved["logloss"]
    assert json.loads((run / "summary.json").read_text())["optimizer_steps"] == 1
    assert not (run / "test_metrics.json").exists()
    assert not (run / "test_predictions.npz").exists()
    assert (run / "SMOKE_ONLY").is_file() and (run / "SUCCESS").is_file()
    metadata = json.loads((run / "metadata.json").read_text())
    assert all(sha256(run / name) == digest for name, digest in metadata["artifact_sha256"].items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New SMOKE_ONLY audit directory")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "SMOKE_ONLY").write_text("Synthetic correctness checks only; no experiment results.\n")
    torch.set_num_threads(1)
    checks = check_objective()
    cache = args.output / "cache"
    with contextlib.redirect_stdout(io.StringIO()):
        prepare_cache.main(["--synthetic", "--output", str(cache)])
    data, _ = load_cache(cache, core_sha256=sha256(runner.ROOT / "dcn_project.py"))
    checks.extend(check_double0_gradient(data))
    for mode in runner.MODES:
        run = args.output / mode
        runner.main(["--stage", "train", "--mode", mode, "--data-root", str(cache),
                     "--output", str(run), "--smoke", "--device", "cpu"])
        check_checkpoint(run, data)
    checks.extend(["all_four_modes_one_synthetic_optimizer_step", "saved_EMA_exact_one_step", "validation_matches_saved_EMA",
                   "evaluation_dropout_off", "train_never_reads_test", "artifacts_hashes", "smoke_markers"])
    # Preserve the frozen core's single-forward behavior exactly on the same RNG stream.
    config = runner.load_config("single", 42, smoke=True)
    with contextlib.redirect_stdout(io.StringIO()):
        baseline = core.train_run(data, config, output=args.output / "core_reference", device="cpu")
    baseline_state = torch.load(Path(baseline["run"]) / "best.pt", weights_only=True)
    single_state = torch.load(args.output / "single/best.pt", weights_only=True)
    for name, value in baseline_state.items():
        torch.testing.assert_close(value, single_state[name], rtol=0, atol=0)
    checks.append("single_checkpoint_bitwise_equals_frozen_core")
    for directory in (Path(baseline["run"]),):
        (directory / "SMOKE_ONLY").write_text("Synthetic frozen-core equivalence check.\n")
    result = dict(status="passed", smoke_only=True, real_dataset_opened=False,
                  train_rows_per_run=128, epochs_per_run=1, checks=checks,
                  runner_sha256=sha256(runner.__file__), core_sha256=sha256(runner.ROOT / "dcn_project.py"))
    core.write_json(args.output / "smoke_results.json", result)
    (args.output / "SUCCESS").write_text("Synthetic smoke checks passed.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
