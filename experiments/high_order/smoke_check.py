"""CPU synthetic correctness checks; no MovieLens archive, network, GPU, or full training."""

from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train as runner
from models import CASES, EXPECTED_PARAMETERS, ROOT, SEEDS, SelfCross, build_model, core, make_config
from cache_io import load_cache, save_cache, sha256, synthetic_data


def model_checks():
    frozen = json.loads((ROOT / "configs/dropout_ema/split2026/element_0.1_ema_seed42/data_manifest.json").read_text())
    states = {}
    for case in CASES:
        core.seed_all(47)
        model = build_model(frozen["sizes"], make_config(case, "lambda0", 47), None, case)
        assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS
        states[case] = model.state_dict()
    assert states["anchor4"].keys() == states["self4"].keys()
    for name in states["anchor4"]:
        torch.testing.assert_close(states["anchor4"][name], states["self4"][name], rtol=0, atol=0)
    core.seed_all(47)
    original = core.CrossLayer(180, rank=44)
    before_rng = torch.get_rng_state().clone()
    parameter_ids = {id(p) for p in original.parameters()}
    wrapped = SelfCross(original)
    assert parameter_ids == {id(p) for p in wrapped.parameters()}
    torch.testing.assert_close(torch.get_rng_state(), before_rng, rtol=0, atol=0)
    return ["all_four_frozen_vocab_parameter_counts_491149", "anchor4_self4_bitwise_initial_states",
            "self_wrapper_reuses_parameter_objects_without_RNG_draws"]


def manual_logits(model, x, self_anchor):
    embeddings = torch.stack([layer(x[:, i]) for i, layer in enumerate(model.embeddings)], dim=1)
    x0 = embeddings.flatten(1)
    crossed = x0
    for layer in model.cross:
        crossed = crossed + (crossed if self_anchor else x0) * (layer.kernel(crossed) + layer.bias)
    return model.head(torch.cat([model.deep(x0), crossed], dim=1)).squeeze(1)


def math_checks(data):
    checks = []
    for case in ("anchor4", "self4"):
        core.seed_all(47)
        config = make_config(case, "lambda0", 47, True)
        actual = build_model(data["sizes"], config, data["counts"], case).double().eval()
        reference = copy.deepcopy(actual)
        x = torch.from_numpy(data["X"][:17])
        logits = actual(x)
        expected = manual_logits(reference, x, case == "self4")
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        logits.square().mean().backward()
        expected.square().mean().backward()
        for left, right in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-12, atol=1e-14)
        checks.append(f"{case}_manual_forward_exact_and_double_precision_gradients_agree")
    first = torch.tensor([-1e4, -2.0, 0.0, 3.0, 1e4], requires_grad=True)
    second = (-first.detach()).requires_grad_(True)
    value = runner.sym_kl(first, second)
    torch.testing.assert_close(value, runner.sym_kl(second, first), rtol=0, atol=0)
    assert value >= 0 and runner.sym_kl(first, first) == 0
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()
    a = torch.tensor([-3.0, -0.5, 1.0, 4.0], dtype=torch.float64)
    b = torch.tensor([2.0, 1.5, 0.3, -2.0], dtype=torch.float64)
    p, q = torch.distributions.Bernoulli(logits=a), torch.distributions.Bernoulli(logits=b)
    reference = 0.5 * (torch.distributions.kl_divergence(p, q) + torch.distributions.kl_divergence(q, p)).mean()
    torch.testing.assert_close(runner.sym_kl(a, b), reference, rtol=1e-12, atol=1e-14)
    checks.append("KL_symmetric_nonnegative_zero_and_extreme_gradients_finite")
    for case in CASES:
        core.seed_all(47)
        config = make_config(case, "lambda0", 47, True)
        actual = build_model(data["sizes"], config, data["counts"], case).train()
        reference = copy.deepcopy(actual)
        x, y = next(iter(core.loader(data, "train", config, device="cpu")))
        rng = torch.get_rng_state()
        loss, _, _ = runner.objective(actual, x, y, 0.0)
        loss.backward()
        torch.set_rng_state(rng)
        a, b = reference(torch.cat([x, x])).chunk(2)
        expected = 0.5 * (nn.functional.binary_cross_entropy_with_logits(a, y)
                          + nn.functional.binary_cross_entropy_with_logits(b, y))
        expected.backward()
        assert torch.isfinite(loss) and not torch.equal(a, b)
        for left, right in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
    checks.append("all_cases_lambda0_matches_two_view_BCE_gradients_and_independent_masks")
    return checks


def checkpoint_check(run, data):
    config = core.Config(**json.loads((run / "config.json").read_text()))
    case = json.loads((run / "metadata.json").read_text())["case"]
    core.seed_all(config.seed)
    initial = build_model(data["sizes"], config, data["counts"], case)
    raw = torch.load(run / "best_raw.pt", weights_only=True)
    selected = torch.load(run / "best.pt", weights_only=True)
    parameter_names = dict(initial.named_parameters())
    for name, value in initial.state_dict().items():
        expected = value.clone().mul_(config.ema_decay).add_(raw[name], alpha=1 - config.ema_decay) if name in parameter_names else raw[name]
        torch.testing.assert_close(selected[name], expected, rtol=0, atol=0)
    initial.load_state_dict(selected)
    y, p = core.predict(initial, core.loader(data, "valid", config, device="cpu"), "cpu")
    assert core.metrics(y, p)["logloss"] == json.loads((run / "best_validation.json").read_text())["logloss"]
    assert not (run / "test_predictions.npz").exists()
    assert (run / "SMOKE_ONLY").is_file() and (run / "SUCCESS").is_file()
    metadata = json.loads((run / "metadata.json").read_text())
    assert all(sha256(run / name) == digest for name, digest in metadata["artifact_sha256"].items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New SMOKE_ONLY audit directory")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "SMOKE_ONLY").write_text("Synthetic smoke only; no scientific results.\n")
    torch.set_num_threads(1)
    checks = model_checks()
    cache = root / "cache"
    cache.mkdir()
    save_cache(synthetic_data(), cache, core_sha256=sha256(ROOT / "dcn_project.py"))
    data, data_meta = load_cache(cache, core_sha256=sha256(ROOT / "dcn_project.py"))
    checks.extend(math_checks(data))
    evidence = []
    for case in CASES:
        for mode in runner.MODES:
            for seed in SEEDS:
                run = root / "runs" / f"{case}_{mode}_seed{seed}"
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.main(["--stage", "train", "--case", case, "--mode", mode, "--seed", str(seed),
                                 "--data-root", str(cache), "--output", str(run), "--smoke", "--device", "cpu"])
                checkpoint_check(run, data)
                evidence.append(dict(case=case, mode=mode, seed=seed, relative_run=str(run.relative_to(root)),
                                     metadata_sha256=sha256(run / "metadata.json"), checkpoint_sha256=sha256(run / "best.pt"),
                                     data_manifest_sha256=data_meta["data_manifest_sha256"]))
    checks.append("all_32_synthetic_one_epoch_training_EMA_validation_and_artifact_integrity")
    gate_path = root / "evaluation_manifest.json"
    gate = dict(schema_version=1, status="authorized", experiment="high_order", protocol_sha256="SMOKE_ONLY",
                split_seed=2026, training_seeds=SEEDS, authorized_at_utc=datetime.now(timezone.utc).isoformat(),
                smoke_only=True, run_evidence=evidence)
    gate_path.write_text(json.dumps(gate, indent=2))
    run = root / evidence[-1]["relative_run"]
    evaluate_args = ["--stage", "evaluate", "--case", "self4", "--mode", "lambda1", "--seed", "50",
                     "--data-root", str(cache), "--output", str(run), "--smoke", "--device", "cpu"]
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            runner.main(evaluate_args)
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError("Test was allowed without an all-32 gate")
    for label, bad_gate in (("incomplete", {**gate, "run_evidence": evidence[:-1]}),
                            ("premature", {**gate, "authorized_at_utc": "2000-01-01T00:00:00+00:00"})):
        bad_path = root / f"{label}_evaluation_manifest.json"
        bad_path.write_text(json.dumps(bad_gate, indent=2))
        try:
            runner.main([*evaluate_args, "--evaluation-manifest", str(bad_path)])
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid {label} authorization was accepted")
        assert not (run / "test_predictions.npz").exists()
    complete_args = [*evaluate_args, "--evaluation-manifest", str(gate_path)]
    with contextlib.redirect_stdout(io.StringIO()):
        runner.main(complete_args)
    with np.load(run / "test_predictions.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["row_index"], data["splits"]["test"])
        np.testing.assert_array_equal(predictions["user_id"], data["X"][data["splits"]["test"], 0])
        assert predictions["p"].dtype == np.float32 and np.isfinite(predictions["p"]).all()
    try:
        runner.main(complete_args)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing test predictions were overwritten")
    checks.append("all_32_gate_required_self_model_evaluation_row_alignment_FP32_and_no_overwrite")
    result = dict(status="passed", smoke_only=True, real_dataset_opened=False, gpu_used=False,
                  train_rows_per_run=128, epochs_per_run=1, checks=checks, source_sha256=runner.sources())
    core.write_json(root / "smoke_results.json", result)
    (root / "SUCCESS").write_text("Synthetic high-order smoke checks passed.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
