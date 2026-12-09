"""CPU-only synthetic tests for the temporal adapter, equal budgets and raw-ID inference."""

from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train as runner
from cache import FORMAT, load_cache, sha256, write_synthetic_cache
from models import CASES, EMA_DECAY, EXPECTED_PARAMETERS, ROOT, SEEDS, SIZES, build_model, core, make_config


def model_checks():
    states = {}
    for case in CASES:
        core.seed_all(51)
        config = make_config(case, "lambda0", 51)
        assert config.batch_size == 2048 and config.max_epochs == 10 and config.ema_decay == 0.9999**16
        model = build_model(SIZES, config, None, case)
        assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS
        if case != "full2":
            states[case] = model.state_dict()
    assert states["anchor4"].keys() == states["self4"].keys()
    for name in states["anchor4"]:
        torch.testing.assert_close(states["anchor4"][name], states["self4"][name], rtol=0, atol=0)
    assert math.isclose(EMA_DECAY**1234, 0.9999**(16 * 1234), rel_tol=1e-12)
    return ["three_full_vocab_parameter_counts_6437719", "anchor4_self4_bitwise_initial_state",
            "batch_2048_fixed_10_epochs_and_EMA_sample_time_scaling"]


def math_checks(data):
    for case in CASES:
        core.seed_all(51)
        config = make_config(case, "lambda0", 51, True)
        actual = build_model(data["sizes"], config, data["counts"], case)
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
        actual.zero_grad(set_to_none=True)
        positive, _, kl = runner.objective(actual, x, y, 1.0)
        positive.backward()
        assert torch.isfinite(positive) and kl >= 0
        assert all(torch.isfinite(p.grad).all() for p in actual.parameters())
    a = torch.tensor([-1e4, -2.0, 0.0, 3.0, 1e4], requires_grad=True)
    b = (-a.detach()).requires_grad_(True)
    kl = runner.sym_kl(a, b)
    torch.testing.assert_close(kl, runner.sym_kl(b, a), rtol=0, atol=0)
    assert runner.sym_kl(a, a) == 0 and kl >= 0
    kl.backward()
    assert torch.isfinite(kl) and torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    return ["all_cases_exact_lambda0_gradient_and_independent_dropout_views",
            "lambda1_all_parameter_gradients_finite", "symmetric_KL_zero_nonnegative_and_extreme_gradients_finite"]


def checkpoint_check(run, data):
    config = core.Config(**json.loads((run / "config.json").read_text()))
    metadata = json.loads((run / "metadata.json").read_text())
    core.seed_all(config.seed)
    model = build_model(data["sizes"], config, data["counts"], metadata["case"])
    raw = torch.load(run / "best_raw.pt", weights_only=True)
    selected = torch.load(run / "best.pt", weights_only=True)
    parameter_names = dict(model.named_parameters())
    for name, value in model.state_dict().items():
        expected = value.clone().mul_(EMA_DECAY).add_(raw[name], alpha=1 - EMA_DECAY) if name in parameter_names else raw[name]
        torch.testing.assert_close(selected[name], expected, rtol=0, atol=0)
    model.load_state_dict(selected)
    y, p = core.predict(model, core.loader(data, "valid", config, device="cpu"), "cpu")
    assert core.metrics(y, p)["logloss"] == json.loads((run / "best_validation.json").read_text())["validation_bce"]
    assert all(sha256(run / name) == digest for name, digest in metadata["artifact_sha256"].items())
    assert (run / "SUCCESS").is_file() and (run / "SMOKE_ONLY").is_file()
    assert not (run / "test_predictions.npz").exists()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args(argv).output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "SMOKE_ONLY").write_text("Synthetic temporal correctness checks; no scientific results.\n")
    torch.set_num_threads(1)
    checks = model_checks()
    cache = write_synthetic_cache(root / "cache")
    data, data_meta = load_cache(cache, allow_smoke=True)
    train, valid, test = [data["splits"][name] for name in ("train", "valid", "test")]
    assert data["timestamp"][train].max() < data["timestamp"][valid].min()
    assert data["timestamp"][valid].max() < data["timestamp"][test].min()
    from experiments.rdrop.cache_io import load_cache as old_loader
    try:
        old_loader(cache, core_sha256=sha256(ROOT / "dcn_project.py"))
    except ValueError:
        pass
    else:
        raise AssertionError("Frozen ML1M loader accepted the temporal cache")
    try:
        load_cache(cache)
    except ValueError:
        pass
    else:
        raise AssertionError("Synthetic cache was accepted without explicit smoke")
    checks.extend(["temporal_schema_and_disjoint_chronological_smoke_splits",
                   "old_loader_rejects_new_format_and_smoke_requires_explicit_flag"])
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
    checks.append("all_18_synthetic_one_epoch_training_EMA_validation_and_artifact_integrity")
    gate = dict(schema_version=1, status="authorized", experiment="large_temporal", protocol_sha256="SMOKE_ONLY",
                training_seeds=SEEDS, data_manifest_sha256=data_meta["data_manifest_sha256"],
                arrays_sha256=data_meta["arrays_sha256"], authorized_at_utc=datetime.now(timezone.utc).isoformat(),
                smoke_only=True, run_evidence=evidence)
    gate_path = root / "evaluation_manifest.json"
    gate_path.write_text(json.dumps(gate, indent=2))
    run = root / evidence[-1]["relative_run"]
    evaluate_args = ["--stage", "evaluate", "--case", "self4", "--mode", "lambda1", "--seed", "53",
                     "--data-root", str(cache), "--output", str(run), "--smoke", "--device", "cpu"]
    for label, bad_gate in (("incomplete", {**gate, "run_evidence": evidence[:-1]}),
                            ("premature", {**gate, "authorized_at_utc": "2000-01-01T00:00:00+00:00"})):
        path = root / f"{label}_evaluation_manifest.json"
        path.write_text(json.dumps(bad_gate, indent=2))
        try:
            runner.main([*evaluate_args, "--evaluation-manifest", str(path)])
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid {label} authorization was accepted")
        assert not (run / "test_predictions.npz").exists()
    complete_args = [*evaluate_args, "--evaluation-manifest", str(gate_path)]
    with contextlib.redirect_stdout(io.StringIO()):
        runner.main(complete_args)
    with np.load(run / "test_predictions.npz", allow_pickle=False) as p:
        for key in ("source_row", "timestamp", "cold_user", "cold_movie", "raw_user_id", "raw_movie_id"):
            np.testing.assert_array_equal(p[key], data[key][test])
        np.testing.assert_array_equal(p["row_index"], test)
        np.testing.assert_array_equal(p["y"], data["y"][test])
        np.testing.assert_array_equal(p["user_id"], data["raw_user_id"][test])
        np.testing.assert_array_equal(p["movie_id"], data["raw_movie_id"][test])
        assert p["p"].dtype == np.float32 and np.isfinite(p["p"]).all()
        cold = p["cold_user"]
        assert np.unique(p["user_id"][cold]).size > 1 and (p["user_id"] != 0).all()
        assert np.unique(data["X"][test[cold], 0]).tolist() == [0]
    groups = {item["group"]: item for item in json.loads((run / "test_metrics.json").read_text())["groups"]}
    assert len(groups) == 9 and groups["all"]["n"] == len(test)
    assert groups["user_warm"]["n"] + groups["user_cold"]["n"] == len(test)
    assert groups["movie_warm"]["n"] + groups["movie_cold"]["n"] == len(test)
    assert sum(groups[name]["n"] for name in ("both_warm", "both_cold", "warm_user_cold_movie", "cold_user_warm_movie")) == len(test)
    try:
        runner.main(complete_args)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing test predictions were overwritten")
    checks.extend(["all_18_gate_rejects_incomplete_or_premature_authorization",
                   "raw_user_bootstrap_preserves_distinct_cold_users_despite_encoded_UNK0",
                   "prediction_source_rows_timestamps_cold_flags_labels_FP32_and_raw_ID_aliases",
                   "all_nine_prespecified_warm_cold_point_metric_groups_complete_and_no_overwrite"])
    result = dict(status="passed", smoke_only=True, real_dataset_opened=False, gpu_used=False,
                  data_format=FORMAT, train_rows_per_run=128, epochs_per_run=1,
                  checks=checks, source_sha256=runner.sources())
    core.write_json(root / "smoke_results.json", result)
    (root / "SUCCESS").write_text("Synthetic large-temporal smoke checks passed.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
