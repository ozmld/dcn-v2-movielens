"""Frozen R-Drop selection and paired user-cluster inference; never train here."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new_json(path, value):
    """Never replace results or a previously frozen selection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def run_path(root, stage, mode, seed):
    return Path(root) / f"stage_{stage.lower()}" / f"{mode}_seed{seed}"


def conditions(protocol, stage, selection=None):
    modes = protocol[f"stage_{stage.lower()}"]["conditions"]
    return [selection["winner_mode"] if mode == "selected_rdrop" else mode for mode in modes]


def verify_run(run, mode, seed, protocol_path=PROTOCOL, data_sha=None):
    """Complete-only resume: check identity and all committed artifact hashes."""
    run = Path(run)
    for name in ("SUCCESS", "metadata.json", "best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json"):
        if not (run / name).is_file() or (name != "SUCCESS" and not (run / name).stat().st_size):
            raise ValueError(f"Incomplete run: {run}/{name}")
    meta = read_json(run / "metadata.json")
    expected = {"status": "complete", "stage": "train", "mode": mode, "seed": seed, "split_seed": 2026, "smoke_only": False, "protocol_sha256": sha256(protocol_path)}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Run identity mismatch {run}: {key}")
    actual_data_sha = sha256(run / "data_manifest.json")
    if meta.get("data_manifest_sha256") != actual_data_sha or (data_sha and actual_data_sha != data_sha):
        raise ValueError(f"Data manifest hash mismatch: {run}")
    expected_data_sha = read_json(protocol_path)["frozen_sources"]["configs/dropout_ema/split2026/element_0.1_ema_seed42/data_manifest.json"]
    if actual_data_sha != expected_data_sha:
        raise ValueError(f"Run does not use the frozen incumbent split2026 manifest: {run}")
    # The trainer commits these hashes only after all writes are complete.
    hashes = meta.get("artifact_sha256", {})
    for name in ("best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json"):
        if hashes.get(name) != sha256(run / name):
            raise ValueError(f"Missing or changed committed artifact: {run}/{name}")
    best = read_json(run / "best_validation.json")
    loss = float(best["validation_bce"])
    if not math.isfinite(loss) or loss < 0:
        raise ValueError(f"Invalid validation BCE: {run}")
    config = read_json(run / "config.json")
    frozen = read_json(protocol_path)["frozen_config"]
    config_fields = {"model", "embedding_dim", "hidden", "cross_layers", "ranks", "dropout_kind", "dropout_p", "frequency_l2", "frequency_mode", "lr", "weight_decay", "batch_size", "max_epochs", "patience", "min_delta", "workers", "ema_decay"}
    for key in config_fields:
        if config.get(key) != frozen[key]:
            raise ValueError(f"Frozen config mismatch: {run}/{key}")
    if config.get("seed") != seed:
        raise ValueError(f"Config seed mismatch: {run}")
    if not math.isclose(loss, float(best["logloss"]), abs_tol=1e-12):
        raise ValueError(f"Validation metric aliases disagree: {run}")
    return {"mode": mode, "seed": seed, "validation_bce": loss, "metadata_sha256": sha256(run / "metadata.json"), "best_validation_sha256": sha256(run / "best_validation.json"), "data_manifest_sha256": actual_data_sha}


def verify_selection(root, protocol_path=PROTOCOL, selection_path=None):
    root = Path(root)
    selection = read_json(selection_path or root / "selection.json")
    expected = {"schema_version": 1, "status": "selected", "stage": "A", "split_seed": 2026, "protocol_sha256": sha256(protocol_path), "selection_metric": "mean_validation_bce", "training_seeds": [42, 43]}
    for key, value in expected.items():
        if selection.get(key) != value:
            raise ValueError(f"Selection manifest mismatch: {key}")
    if selection.get("winner_mode") not in ("rdrop0.5", "rdrop1.0"):
        raise ValueError("Invalid selected R-Drop condition")
    if selection.get("winner_lambda") != {"rdrop0.5": 0.5, "rdrop1.0": 1.0}[selection["winner_mode"]]:
        raise ValueError("Selected lambda disagrees with condition")
    evidence = selection.get("run_evidence", [])
    if {(item.get("mode"), item.get("seed")) for item in evidence} != {(mode, seed) for mode in ("single", "double0", "rdrop0.5", "rdrop1.0") for seed in (42, 43)} or len(evidence) != 8:
        raise ValueError("Selection must freeze all eight Stage A runs")
    verified = []
    for item in evidence:
        run = run_path(root, "A", item["mode"], item["seed"])
        result = verify_run(run, item["mode"], item["seed"], protocol_path)
        if read_json(run / "metadata.json").get("experiment_stage") != "A":
            raise ValueError(f"Expected exploratory Stage A training: {run}")
        if item.get("relative_run") != str(run.relative_to(root)):
            raise ValueError("Unexpected selection run path")
        for key in ("metadata_sha256", "best_validation_sha256", "validation_bce", "data_manifest_sha256"):
            if item.get(key) != result[key]:
                raise ValueError(f"Selection evidence changed: {run}/{key}")
        verified.append(result)
    means = {mode: sum(r["validation_bce"] for r in verified if r["mode"] == mode) / 2 for mode in ("rdrop0.5", "rdrop1.0")}
    winner = min(means, key=lambda mode: (means[mode], float(mode[5:])))
    if selection.get("candidate_means") != means or selection["winner_mode"] != winner:
        raise ValueError("Selection winner is not the fixed validation BCE rule")
    if len({item["data_manifest_sha256"] for item in verified}) != 1:
        raise ValueError("Stage A runs do not share one frozen split")
    return selection


def select(root, protocol_path=PROTOCOL, output=None):
    root, output = Path(root), Path(output or Path(root) / "selection.json")
    if output.exists():
        return verify_selection(root, protocol_path, output)
    evidence = []
    for mode in conditions(read_json(protocol_path), "A"):
        for seed in (42, 43):
            run = run_path(root, "A", mode, seed)
            if any((run / name).exists() for name in ("test_predictions.npz", "test_metrics.json", "test_metadata.json", "TEST_SUCCESS")):
                raise ValueError(f"Stage A test accessed before lambda selection: {run}")
            result = verify_run(run, mode, seed, protocol_path)
            if read_json(run / "metadata.json").get("experiment_stage") != "A":
                raise ValueError(f"Expected exploratory Stage A training: {run}")
            evidence.append({"relative_run": str(run.relative_to(root)), **result})
    if len({item["data_manifest_sha256"] for item in evidence}) != 1:
        raise ValueError("Stage A runs do not share one frozen split")
    means = {mode: sum(r["validation_bce"] for r in evidence if r["mode"] == mode) / 2 for mode in ("rdrop0.5", "rdrop1.0")}
    winner = min(means, key=lambda mode: (means[mode], float(mode[5:])))
    result = {"schema_version": 1, "status": "selected", "stage": "A", "protocol_sha256": sha256(protocol_path), "split_seed": 2026, "selection_metric": "mean_validation_bce", "training_seeds": [42, 43], "winner_mode": winner, "winner_lambda": float(winner[5:]), "candidate_means": means, "run_evidence": evidence, "selected_at_utc": datetime.now(timezone.utc).isoformat()}
    write_new_json(output, result)
    return result


def status(root, protocol_path=PROTOCOL):
    protocol = read_json(protocol_path)
    selection = verify_selection(root, protocol_path) if (Path(root) / "selection.json").exists() else None
    rows = []
    for stage in ("A", "B"):
        if stage == "B" and selection is None:
            continue
        for mode in conditions(protocol, stage, selection):
            for seed in protocol[f"stage_{stage.lower()}"]["seeds"]:
                run = run_path(root, stage, mode, seed)
                row = {"stage": stage, "mode": mode, "seed": seed, "status": "missing"}
                if run.exists():
                    try:
                        row.update(verify_run(run, mode, seed, protocol_path), status="complete", test_complete=(run / "TEST_SUCCESS").is_file())
                    except (ValueError, KeyError, OSError) as exc:
                        row.update(status="incomplete_or_invalid", reason=str(exc))
                rows.append(row)
    return {"selection": selection and selection["winner_mode"], "runs": rows}


def cluster_intervals(differences, users, replicates=10000, seed=20261209):
    """Microaverage all rows in sampled user clusters, with shared paired draws."""
    import numpy as np

    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim == 1:
        differences = differences[:, None]
    _, inverse = np.unique(users, return_inverse=True)
    n_users = int(inverse.max()) + 1
    counts = np.bincount(inverse)
    sums = np.column_stack([np.bincount(inverse, weights=differences[:, col]) for col in range(differences.shape[1])])
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, differences.shape[1]))
    for start in range(0, replicates, 128):
        indices = rng.integers(0, n_users, size=(min(128, replicates - start), n_users))
        samples[start:start + len(indices)] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    return {"n_users": n_users, "point": differences.mean(axis=0).tolist(), "ci95": np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(), "ci97_5_bonferroni": np.quantile(samples, [0.0125, 0.9875], axis=0).T.tolist()}


def final_analysis(root, protocol_path=PROTOCOL, selection_path=None):
    import numpy as np

    root = Path(root)
    protocol = read_json(protocol_path)
    selection_path = Path(selection_path or root / "selection.json")
    selection = verify_selection(root, protocol_path, selection_path)
    modes = conditions(protocol, "B", selection)
    seeds = protocol["stage_b"]["seeds"]
    reference, losses, evidence = None, {}, []
    data_sha = selection["run_evidence"][0]["data_manifest_sha256"]
    # Verify all training completions before reading any test prediction array.
    training_finished = []
    for mode in modes:
        for seed in seeds:
            run = run_path(root, "B", mode, seed)
            verify_run(run, mode, seed, protocol_path, data_sha)
            meta = read_json(run / "metadata.json")
            if meta.get("experiment_stage") != "B" or sha256(run / "selection_manifest.json") != sha256(selection_path):
                raise ValueError(f"Expected freshly trained frozen Stage B run: {run}")
            training_finished.append(datetime.fromisoformat(meta["finished_at_utc"]))
    for mode in modes:
        losses[mode] = []
        for seed in seeds:
            run = run_path(root, "B", mode, seed)
            if not (run / "TEST_SUCCESS").is_file():
                raise ValueError(f"Missing completed test evaluation: {run}")
            test_meta = read_json(run / "test_metadata.json")
            if datetime.fromisoformat(test_meta["evaluated_at_utc"]) < max(training_finished):
                raise ValueError(f"Test evaluated before all nine Stage B trainings finished: {run}")
            for key, value in {"protocol_sha256": sha256(protocol_path), "selection_manifest_sha256": sha256(selection_path), "checkpoint_sha256": sha256(run / "best.pt"), "predictions_sha256": sha256(run / "test_predictions.npz")}.items():
                if test_meta.get(key) != value:
                    raise ValueError(f"Test provenance mismatch: {run}/{key}")
            with np.load(run / "test_predictions.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in ("row_index", "y", "p", "user_id")}
            if not all(value.ndim == 1 and len(value) == len(arrays["y"]) for value in arrays.values()):
                raise ValueError(f"Malformed test arrays: {run}")
            if reference is None:
                reference = arrays
                if not len(arrays["y"]) or len(np.unique(arrays["row_index"])) != len(arrays["row_index"]):
                    raise ValueError("Test rows must be nonempty and unique")
                if len(arrays["y"]) != read_json(run / "data_manifest.json")["splits"]["test"]["n"]:
                    raise ValueError("Predictions do not cover the complete frozen test split")
            for key in ("row_index", "y", "user_id"):
                if not np.array_equal(arrays[key], reference[key]):
                    raise ValueError(f"Paired test rows differ: {run}/{key}")
            if arrays["p"].dtype != np.float32:
                raise ValueError(f"Frozen FP32 inference probabilities required: {run}")
            epsilon = np.finfo(arrays["p"].dtype).eps
            y, p = arrays["y"].astype(np.float64), arrays["p"].astype(np.float64)
            if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError(f"Invalid binary test labels/probabilities: {run}")
            # Match sklearn/core clipping for saved FP32 probabilities, then use
            # FP64 arithmetic for stable aggregation and cluster resampling.
            p = np.clip(p, epsilon, 1 - epsilon)
            row_loss = -(y * np.log(p) + (1 - y) * np.log1p(-p))
            all_metrics = [item for item in read_json(run / "test_metrics.json")["groups"] if item["group"] == "all"]
            if len(all_metrics) != 1 or all_metrics[0]["n"] != len(y) or not math.isclose(float(row_loss.mean()), all_metrics[0]["logloss"], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Per-example BCE does not reconcile with saved all-test LogLoss: {run}")
            losses[mode].append(row_loss)
            evidence.append({"mode": mode, "seed": seed, "run": str(run.relative_to(root)), "checkpoint_sha256": test_meta["checkpoint_sha256"], "predictions_sha256": test_meta["predictions_sha256"]})
    candidate = selection["winner_mode"]
    means = {mode: np.mean(losses[mode], axis=0) for mode in modes}
    controls = ["double0", "single"]
    differences = np.column_stack([means[candidate] - means[control] for control in controls])
    intervals = cluster_intervals(differences, reference["user_id"], protocol["inference"]["replicates"], protocol["inference"]["seed"])
    comparisons = []
    for index, control in enumerate(controls):
        corrected = intervals["ci97_5_bonferroni"][index]
        comparisons.append({"comparison": f"{candidate} minus {control}", "role": "primary" if index == 0 else "secondary", "delta_bce": intervals["point"][index], "ci95": intervals["ci95"][index], "ci97_5_bonferroni": corrected, "improvement_supported_familywise_0_05": corrected[1] < 0, "per_seed_delta_bce": {str(seed): float(np.mean(losses[candidate][i] - losses[control][i])) for i, seed in enumerate(seeds)}})
    return {"schema_version": 1, "status": "complete", "protocol_sha256": sha256(protocol_path), "selection_manifest_sha256": sha256(selection_path), "selected_mode": candidate, "training_seeds": seeds, "test_rows": len(reference["y"]), "test_users": intervals["n_users"], "mean_seed_bce": {mode: float(value.mean()) for mode, value in means.items()}, "bootstrap_replicates": protocol["inference"]["replicates"], "bootstrap_seed": protocol["inference"]["seed"], "comparisons": comparisons, "interpretation": protocol["inference"]["interpretation"], "dataset_limitations": protocol["limits"], "run_evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "select", "final"))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--protocol", default=PROTOCOL, type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON file; existing files are never replaced")
    args = parser.parse_args()
    if args.action == "status":
        result = status(args.output_root, args.protocol)
    elif args.action == "select":
        result = select(args.output_root, args.protocol, args.output)
    else:
        result = final_analysis(args.output_root, args.protocol, args.selection_manifest)
    if args.output and args.action != "select":
        write_new_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
