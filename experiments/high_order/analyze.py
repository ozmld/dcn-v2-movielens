"""Authorize all32 frozen tests and analyze two predeclared high-order contrasts."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROTOCOL = HERE / "protocol.json"
DATA_KEY = "configs/dropout_ema/split2026/element_0.1_ema_seed42/data_manifest.json"
ARTIFACTS = ("best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json")
TEST_ARTIFACTS = ("test_predictions.npz", "test_metrics.json", "test_metadata.json", "TEST_SUCCESS")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Timezone-aware UTC artifact timestamps required")
    return result


def cells(protocol):
    return [(case, mode, seed) for case in protocol["cases"] for mode in protocol["modes"] for seed in protocol["training_seeds"]]


def run_path(root, case, mode, seed):
    return Path(root) / "runs" / f"{case}_{mode}_seed{seed}"


def verify_run(run, case, mode, seed, protocol_path=PROTOCOL):
    run, protocol = Path(run), read_json(protocol_path)
    for name in (*ARTIFACTS, "metadata.json", "SUCCESS"):
        if not (run / name).is_file() or (name != "SUCCESS" and not (run / name).stat().st_size):
            raise ValueError(f"Incomplete run: {run}/{name}")
    meta = read_json(run / "metadata.json")
    expected = {"status": "complete", "stage": "train", "case": case, "mode": mode, "seed": seed, "split_seed": 2026, "smoke_only": False, "protocol_sha256": sha256(protocol_path), "data_manifest_sha256": protocol["frozen_sources"][DATA_KEY]}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Training identity mismatch: {run}/{key}")
    for name in ARTIFACTS:
        if meta.get("artifact_sha256", {}).get(name) != sha256(run / name):
            raise ValueError(f"Changed or uncommitted training artifact: {run}/{name}")
    required_sources = ("dcn_project.py", "experiments/high_order/models.py", "experiments/high_order/train.py", "experiments/rdrop/cache_io.py", "configs/dropout_ema/split2026/element_0.1_ema_seed42/config.json")
    for relative in required_sources:
        if meta.get("source_sha256", {}).get(relative) != sha256(REPO / relative):
            raise ValueError(f"Training source changed or uncommitted: {relative}")
    if sha256(run / "data_manifest.json") != expected["data_manifest_sha256"]:
        raise ValueError(f"Frozen split differs: {run}")
    config = read_json(run / "config.json")
    for key in ("model", "embedding_dim", "hidden", "dropout_kind", "dropout_p", "frequency_l2", "frequency_mode", "lr", "weight_decay", "batch_size", "max_epochs", "min_delta", "workers", "ema_decay"):
        if config.get(key) != protocol["frozen_config"][key]:
            raise ValueError(f"Frozen configuration mismatch: {run}/{key}")
    if config.get("seed") != seed or any(config.get(key) != protocol["cases"][case][key] for key in ("cross_layers", "ranks")):
        raise ValueError(f"Architecture/seed mismatch: {run}")
    summary, best = read_json(run / "summary.json"), read_json(run / "best_validation.json")
    if summary.get("parameters") != protocol["parameters"] or summary.get("epochs") != 20:
        raise ValueError(f"Exactly491149parameters and20epochs required: {run}")
    with (run / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in history] != list(range(1, 21)):
        raise ValueError(f"Complete20epoch history required: {run}")
    selected_loss, selected_epoch = math.inf, None
    for row in history:
        loss = float(row["valid_logloss"])
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Non-finite validation history: {run}")
        if loss < selected_loss - protocol["frozen_config"]["min_delta"]:
            selected_loss, selected_epoch = loss, int(row["epoch"])
    if best.get("epoch") != selected_epoch or not math.isclose(best["validation_bce"], selected_loss, rel_tol=0, abs_tol=1e-12) or not math.isclose(best["logloss"], selected_loss, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Checkpoint selection is not frozen EMA validation BCE rule: {run}")
    timestamp(meta["finished_at_utc"])
    if timestamp(meta["created_at_utc"]) > timestamp(meta["finished_at_utc"]):
        raise ValueError("Training finished before its creation timestamp")
    return {"case": case, "mode": mode, "seed": seed, "validation_bce": selected_loss, "metadata_sha256": sha256(run / "metadata.json"), "checkpoint_sha256": sha256(run / "best.pt"), "data_manifest_sha256": expected["data_manifest_sha256"], "finished_at_utc": meta["finished_at_utc"]}


def verify_authorization(root, protocol_path=PROTOCOL, manifest_path=None):
    root = Path(root)
    manifest = read_json(manifest_path or root / "evaluation_manifest.json")
    protocol = read_json(protocol_path)
    for key, value in {"schema_version": 1, "status": "authorized", "experiment": "high_order", "protocol_sha256": sha256(protocol_path), "split_seed": 2026, "training_seeds": [47, 48, 49, 50]}.items():
        if manifest.get(key) != value:
            raise ValueError(f"Evaluation authorization mismatch: {key}")
    expected = set(cells(protocol))
    evidence = manifest.get("run_evidence", [])
    if len(evidence) != 32 or {(row["case"], row["mode"], row["seed"]) for row in evidence} != expected:
        raise ValueError("Authorization must contain exactly all32 planned runs")
    for row in evidence:
        run = run_path(root, row["case"], row["mode"], row["seed"])
        verified = verify_run(run, row["case"], row["mode"], row["seed"], protocol_path)
        if row.get("relative_run") != str(run.relative_to(root)) or any(row.get(key) != value for key, value in verified.items()):
            raise ValueError(f"Authorization evidence changed: {run}")
        if timestamp(row["finished_at_utc"]) > timestamp(manifest["authorized_at_utc"]):
            raise ValueError("Test authorization predates a training completion")
    return manifest


def authorize(root, protocol_path=PROTOCOL, manifest_path=None):
    root, manifest_path = Path(root), Path(manifest_path or Path(root) / "evaluation_manifest.json")
    if manifest_path.exists():
        return verify_authorization(root, protocol_path, manifest_path)
    evidence = []
    for case, mode, seed in cells(read_json(protocol_path)):
        run = run_path(root, case, mode, seed)
        if any((run / name).exists() for name in TEST_ARTIFACTS):
            raise ValueError(f"Test accessed before global32 authorization: {run}")
        evidence.append({"relative_run": str(run.relative_to(root)), **verify_run(run, case, mode, seed, protocol_path)})
    now = datetime.now(timezone.utc)
    if any(timestamp(row["finished_at_utc"]) > now for row in evidence):
        raise ValueError("Training timestamp is in the future")
    result = {"schema_version": 1, "status": "authorized", "experiment": "high_order", "protocol_sha256": sha256(protocol_path), "split_seed": 2026, "training_seeds": [47, 48, 49, 50], "authorized_at_utc": now.isoformat(), "run_evidence": evidence}
    write_new_json(manifest_path, result)
    return result


def verify_test(run, case, mode, seed, protocol_path, manifest_path):
    run = Path(run)
    for name in TEST_ARTIFACTS:
        if not (run / name).is_file():
            raise ValueError(f"Incomplete test evaluation: {run}/{name}")
    meta = read_json(run / "test_metadata.json")
    expected = {"status": "complete", "stage": "evaluate", "case": case, "mode": mode, "seed": seed, "protocol_sha256": sha256(protocol_path), "evaluation_manifest_sha256": sha256(manifest_path), "checkpoint_sha256": sha256(run / "best.pt"), "predictions_sha256": sha256(run / "test_predictions.npz"), "test_metrics_sha256": sha256(run / "test_metrics.json"), "data_manifest_sha256": sha256(run / "data_manifest.json")}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Test identity/hash mismatch: {run}/{key}")
    if timestamp(meta["evaluated_at_utc"]) < timestamp(read_json(manifest_path)["authorized_at_utc"]):
        raise ValueError(f"Test predates global32 authorization: {run}")
    return meta


def cluster_intervals(differences, users, replicates=10000, seed=20261210):
    import numpy as np

    differences = np.asarray(differences, dtype=np.float64)
    _, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.column_stack([np.bincount(inverse, weights=differences[:, col]) for col in range(differences.shape[1])])
    rng, samples = np.random.default_rng(seed), np.empty((replicates, differences.shape[1]))
    for start in range(0, replicates, 128):
        indices = rng.integers(0, len(counts), size=(min(128, replicates - start), len(counts)))
        samples[start:start + len(indices)] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    return {"n_users": len(counts), "point": differences.mean(axis=0).tolist(), "ci95": np.quantile(samples, [.025, .975], axis=0).T.tolist(), "ci97_5_bonferroni": np.quantile(samples, [.0125, .9875], axis=0).T.tolist()}


def final_analysis(root, protocol_path=PROTOCOL, manifest_path=None):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    root, protocol = Path(root), read_json(protocol_path)
    manifest_path = Path(manifest_path or root / "evaluation_manifest.json")
    authorization = verify_authorization(root, protocol_path, manifest_path)
    losses, per_seed, reference, evidence = {}, [], None, []
    for case, mode, seed in cells(protocol):
        run = run_path(root, case, mode, seed)
        meta = verify_test(run, case, mode, seed, protocol_path, manifest_path)
        with np.load(run / "test_predictions.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in ("row_index", "y", "p", "user_id", "movie_id")}
        if not all(value.ndim == 1 and len(value) == len(arrays["y"]) for value in arrays.values()):
            raise ValueError(f"Malformed test arrays: {run}")
        if reference is None:
            reference = arrays
            manifest = read_json(run / "data_manifest.json")
            if len(arrays["y"]) != manifest["splits"]["test"]["n"] or len(np.unique(arrays["row_index"])) != len(arrays["y"]):
                raise ValueError("Predictions must cover every unique frozen test row")
        if any(not np.array_equal(arrays[key], reference[key]) for key in ("row_index", "y", "user_id", "movie_id")):
            raise ValueError(f"Paired test identity differs: {run}")
        y, p = arrays["y"].astype(np.float64), arrays["p"]
        if p.dtype != np.float32 or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"Invalid FP32 test probabilities/labels: {run}")
        eps = np.finfo(p.dtype).eps
        p = np.clip(p.astype(np.float64), eps, 1 - eps)
        row_loss = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        auc = float(roc_auc_score(y, arrays["p"]))
        metrics = [item for item in read_json(run / "test_metrics.json")["groups"] if item["group"] == "all"]
        if len(metrics) != 1 or metrics[0]["n"] != len(y) or not math.isclose(row_loss.mean(), metrics[0]["logloss"], rel_tol=0, abs_tol=1e-6) or not math.isclose(auc, metrics[0]["auc"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Saved BCE/AUC does not reconcile: {run}")
        cell = f"{case}.{mode}"
        losses.setdefault(cell, []).append(row_loss)
        summary = read_json(run / "summary.json")
        per_seed.append({"case": case, "mode": mode, "seed": seed, "test_bce": float(row_loss.mean()), "test_auc": auc, "validation_bce": read_json(run / "best_validation.json")["validation_bce"], "train_seconds": summary.get("train_seconds"), "peak_vram_mb": summary.get("peak_vram_mb")})
        evidence.append({"case": case, "mode": mode, "seed": seed, "predictions_sha256": meta["predictions_sha256"], "test_metrics_sha256": meta["test_metrics_sha256"]})
    means = {cell: np.mean(rows, axis=0) for cell, rows in losses.items()}
    names = list(protocol["contrasts"])
    differences = np.column_stack([sum(weight * means[cell] for cell, weight in protocol["contrasts"][name]["weights"].items()) for name in names])
    intervals = cluster_intervals(differences, reference["user_id"], protocol["inference"]["replicates"], protocol["inference"]["seed"])
    contrasts = []
    for index, name in enumerate(names):
        spec = protocol["contrasts"][name]
        by_seed = {str(seed): float(sum(weight * losses[cell][seed_index].mean() for cell, weight in spec["weights"].items())) for seed_index, seed in enumerate(protocol["training_seeds"])}
        contrasts.append({"name": name, "description": spec["description"], "delta_bce": intervals["point"][index], "ci95": intervals["ci95"][index], "ci97_5_bonferroni": intervals["ci97_5_bonferroni"][index], "negative_supported_familywise_0_05": intervals["ci97_5_bonferroni"][index][1] < 0, "per_seed_delta_bce": by_seed})
    summaries = {}
    for cell in means:
        rows = [row for row in per_seed if f"{row['case']}.{row['mode']}" == cell]
        summaries[cell] = {"mean_test_bce": float(means[cell].mean()), "mean_seed_test_auc": float(np.mean([row["test_auc"] for row in rows])), "validation_bce_sample_std": float(np.std([row["validation_bce"] for row in rows], ddof=1))}
    return {"schema_version": 1, "status": "complete", "protocol_sha256": sha256(protocol_path), "evaluation_manifest_sha256": sha256(manifest_path), "authorized_at_utc": authorization["authorized_at_utc"], "training_seeds": protocol["training_seeds"], "test_rows": len(reference["y"]), "test_users": intervals["n_users"], "bootstrap_replicates": protocol["inference"]["replicates"], "contrasts": contrasts, "descriptive_cells": summaries, "per_seed": per_seed, "interpretation": protocol["inference"]["interpretation"], "limitations": protocol["limits"], "run_evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "authorize", "final"))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--protocol", default=PROTOCOL, type=Path)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "authorize":
        result = authorize(args.output_root, args.protocol, args.evaluation_manifest)
    elif args.action == "final":
        result = final_analysis(args.output_root, args.protocol, args.evaluation_manifest)
    else:
        result = []
        for case, mode, seed in cells(read_json(args.protocol)):
            try:
                result.append({**verify_run(run_path(args.output_root, case, mode, seed), case, mode, seed, args.protocol), "status": "complete"})
            except (ValueError, KeyError, OSError) as exc:
                result.append({"case": case, "mode": mode, "seed": seed, "status": "incomplete_or_missing", "reason": str(exc)})
    if args.output:
        write_new_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
