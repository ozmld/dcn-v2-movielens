"""Frozen external temporal study: global18 test gate and raw-user cluster inference."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.high_order.analyze import cluster_intervals  # noqa: E402
PROTOCOL = HERE / "protocol.json"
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
    expected = {"status": "complete", "stage": "train", "case": case, "mode": mode, "seed": seed, "data_format": protocol["data_format"], "arrays_sha256": protocol["arrays_sha256"], "smoke_only": False, "protocol_sha256": sha256(protocol_path), "data_manifest_sha256": protocol["data_manifest_sha256"]}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Training identity mismatch: {run}/{key}")
    for name in ARTIFACTS:
        if meta.get("artifact_sha256", {}).get(name) != sha256(run / name):
            raise ValueError(f"Changed or uncommitted training artifact: {run}/{name}")
    required_sources = ("dcn_project.py", "experiments/high_order/models.py", "experiments/large_temporal/models.py", "experiments/large_temporal/cache.py", "experiments/large_temporal/train.py", "configs/dropout_ema/split2026/element_0.1_ema_seed42/config.json")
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
    if summary.get("parameters") != protocol["parameters"] or summary.get("epochs") != 10:
        raise ValueError(f"Exactly6437719parameters and10epochs required: {run}")
    with (run / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in history] != list(range(1, 11)):
        raise ValueError(f"Complete10epoch history required: {run}")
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


def verify_cache(data_root, protocol, load_test=False):
    data_root = Path(data_root)
    if not (data_root / "SUCCESS").is_file():
        raise ValueError("Prepared temporal cache must be complete")
    for filename, key in (("arrays.npz", "arrays_sha256"), ("data_manifest.json", "data_manifest_sha256"), ("cache_metadata.json", "cache_metadata_sha256"), ("vocab.json", "vocab_sha256")):
        if sha256(data_root / filename) != protocol[key]:
            raise ValueError(f"Pinned external cache differs: {filename}")
    manifest = read_json(data_root / "data_manifest.json")
    if manifest.get("format") != protocol["data_format"] or manifest.get("smoke_only"):
        raise ValueError("Wrong external data format or smoke cache")
    if not load_test:
        return None
    import numpy as np
    with np.load(data_root / "arrays.npz", allow_pickle=False) as archive:
        indices = archive["split_test"]
        reference = {name: archive[name][indices] for name in ("y", "raw_user_id", "raw_movie_id", "source_row", "timestamp", "cold_user", "cold_movie")}
    reference["row_index"] = indices
    reference["user_id"] = reference["raw_user_id"]
    reference["movie_id"] = reference["raw_movie_id"]
    if len(indices) != protocol["splits"]["test"] or len(np.unique(reference["source_row"])) != len(indices) or (reference["raw_user_id"] <= 0).any():
        raise ValueError("Invalid complete raw-ID/source-row cache coverage")
    return reference


def verify_authorization(root, protocol_path=PROTOCOL, manifest_path=None):
    root, protocol = Path(root), read_json(protocol_path)
    manifest = read_json(manifest_path or root / "evaluation_manifest.json")
    for key, value in {"schema_version": 1, "status": "authorized", "experiment": "large_temporal", "protocol_sha256": sha256(protocol_path), "data_format": protocol["data_format"], "arrays_sha256": protocol["arrays_sha256"], "data_manifest_sha256": protocol["data_manifest_sha256"], "training_seeds": [51, 52, 53]}.items():
        if manifest.get(key) != value:
            raise ValueError(f"Evaluation authorization mismatch: {key}")
    evidence = manifest.get("run_evidence", [])
    if len(evidence) != 18 or {(row["case"], row["mode"], row["seed"]) for row in evidence} != set(cells(protocol)):
        raise ValueError("Authorization must contain exactly all18 planned runs")
    for row in evidence:
        run = run_path(root, row["case"], row["mode"], row["seed"])
        verified = verify_run(run, row["case"], row["mode"], row["seed"], protocol_path)
        if row.get("relative_run") != str(run.relative_to(root)) or any(row.get(key) != value for key, value in verified.items()):
            raise ValueError(f"Authorization evidence changed: {run}")
        if timestamp(row["finished_at_utc"]) > timestamp(manifest["authorized_at_utc"]):
            raise ValueError("Authorization predates training completion")
    return manifest


def authorize(root, data_root, protocol_path=PROTOCOL, manifest_path=None):
    root, data_root = Path(root), Path(data_root).resolve()
    protocol = read_json(protocol_path)
    verify_cache(data_root, protocol)
    manifest_path = Path(manifest_path or root / "evaluation_manifest.json")
    if manifest_path.exists():
        return verify_authorization(root, protocol_path, manifest_path)
    evidence = []
    for case, mode, seed in cells(protocol):
        run = run_path(root, case, mode, seed)
        if any((run / name).exists() for name in TEST_ARTIFACTS):
            raise ValueError(f"Test accessed before global18 authorization: {run}")
        evidence.append({"relative_run": str(run.relative_to(root)), **verify_run(run, case, mode, seed, protocol_path)})
    now = datetime.now(timezone.utc)
    if any(timestamp(row["finished_at_utc"]) > now for row in evidence):
        raise ValueError("Training timestamp lies in the future")
    result = {"schema_version": 1, "status": "authorized", "experiment": "large_temporal", "protocol_sha256": sha256(protocol_path), "data_format": protocol["data_format"], "arrays_sha256": protocol["arrays_sha256"], "data_manifest_sha256": protocol["data_manifest_sha256"], "data_root": str(data_root), "training_seeds": [51, 52, 53], "authorized_at_utc": now.isoformat(), "run_evidence": evidence}
    write_new_json(manifest_path, result)
    return result


def verify_test(run, case, mode, seed, protocol_path, manifest_path):
    run, protocol = Path(run), read_json(protocol_path)
    for name in TEST_ARTIFACTS:
        if not (run / name).is_file():
            raise ValueError(f"Incomplete test evaluation: {run}/{name}")
    meta = read_json(run / "test_metadata.json")
    expected = {"status": "complete", "stage": "evaluate", "case": case, "mode": mode, "seed": seed, "protocol_sha256": sha256(protocol_path), "evaluation_manifest_sha256": sha256(manifest_path), "checkpoint_sha256": sha256(run / "best.pt"), "predictions_sha256": sha256(run / "test_predictions.npz"), "test_metrics_sha256": sha256(run / "test_metrics.json"), "data_manifest_sha256": protocol["data_manifest_sha256"], "arrays_sha256": protocol["arrays_sha256"]}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Test identity/hash mismatch: {run}/{key}")
    if timestamp(meta["evaluated_at_utc"]) < timestamp(read_json(manifest_path)["authorized_at_utc"]):
        raise ValueError(f"Test predates global18 authorization: {run}")
    return meta


def masks(reference):
    import numpy as np
    u, m = reference["cold_user"], reference["cold_movie"]
    return {"all": np.ones(len(u), dtype=bool), "user_warm": ~u, "user_cold": u, "movie_warm": ~m, "movie_cold": m, "both_warm": ~u & ~m, "both_cold": u & m, "warm_user_cold_movie": ~u & m, "cold_user_warm_movie": u & ~m}


def final_analysis(root, protocol_path=PROTOCOL, manifest_path=None, data_root=None):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    root, protocol = Path(root), read_json(protocol_path)
    manifest_path = Path(manifest_path or root / "evaluation_manifest.json")
    authorization = verify_authorization(root, protocol_path, manifest_path)
    reference = verify_cache(data_root or authorization["data_root"], protocol, load_test=True)
    groups, losses, per_seed, evidence = masks(reference), {}, [], []
    for case, mode, seed in cells(protocol):
        run = run_path(root, case, mode, seed)
        meta = verify_test(run, case, mode, seed, protocol_path, manifest_path)
        with np.load(run / "test_predictions.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in (*reference, "p")}
        if not all(value.ndim == 1 and len(value) == len(reference["y"]) for value in arrays.values()):
            raise ValueError(f"Malformed complete temporal test arrays: {run}")
        for key in reference:
            if not np.array_equal(arrays[key], reference[key]):
                raise ValueError(f"Raw/source/cold test identity differs from pinned cache: {run}/{key}")
        y, p = arrays["y"].astype(np.float64), arrays["p"]
        if p.dtype != np.float32 or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"Invalid FP32 probabilities/binary labels: {run}")
        eps = np.finfo(p.dtype).eps
        clipped = np.clip(p.astype(np.float64), eps, 1 - eps)
        row_loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
        saved = read_json(run / "test_metrics.json")["groups"]
        saved_groups = {row["group"]: row for row in saved}
        if set(saved_groups) != set(groups) or len(saved) != len(groups):
            raise ValueError(f"Fixed9 descriptive groups required: {run}")
        scored = {}
        for group, mask in groups.items():
            n = int(mask.sum())
            bce = float(row_loss[mask].mean()) if n else None
            auc = float(roc_auc_score(y[mask], p[mask])) if n and len(np.unique(y[mask])) == 2 else None
            row = saved_groups[group]
            if row["n"] != n or (bce is None and row["logloss"] is not None) or (bce is not None and not math.isclose(bce, row["logloss"], rel_tol=0, abs_tol=1e-6)) or (auc is None and row["auc"] is not None) or (auc is not None and not math.isclose(auc, row["auc"], rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"Saved group BCE/AUC does not reconcile: {run}/{group}")
            scored[group] = {"n": n, "bce": bce, "auc": auc}
        cell = f"{case}.{mode}"
        losses.setdefault(cell, []).append(row_loss)
        summary = read_json(run / "summary.json")
        per_seed.append({"case": case, "mode": mode, "seed": seed, "groups": scored, "validation_bce": read_json(run / "best_validation.json")["validation_bce"], "train_seconds": summary.get("train_seconds"), "peak_vram_mb": summary.get("peak_vram_mb")})
        evidence.append({"case": case, "mode": mode, "seed": seed, "predictions_sha256": meta["predictions_sha256"], "test_metrics_sha256": meta["test_metrics_sha256"]})
    means = {cell: np.mean(rows, axis=0) for cell, rows in losses.items()}
    names = list(protocol["contrasts"])
    differences = np.column_stack([sum(weight * means[cell] for cell, weight in protocol["contrasts"][name]["weights"].items()) for name in names])
    intervals = cluster_intervals(differences, reference["raw_user_id"], protocol["inference"]["replicates"], protocol["inference"]["seed"])
    contrasts = []
    for index, name in enumerate(names):
        spec = protocol["contrasts"][name]
        by_seed = {str(seed): float(sum(weight * losses[cell][seed_index].mean() for cell, weight in spec["weights"].items())) for seed_index, seed in enumerate(protocol["training_seeds"])}
        contrasts.append({"name": name, "description": spec["description"], "population": "all", "delta_bce": intervals["point"][index], "ci95": intervals["ci95"][index], "ci97_5_bonferroni": intervals["ci97_5_bonferroni"][index], "negative_supported_familywise_0_05": intervals["ci97_5_bonferroni"][index][1] < 0, "per_seed_delta_bce": by_seed})
    descriptive = {}
    for cell in means:
        rows = [row for row in per_seed if f"{row['case']}.{row['mode']}" == cell]
        summaries = {}
        for group in groups:
            bces = [row["groups"][group]["bce"] for row in rows]
            aucs = [row["groups"][group]["auc"] for row in rows]
            summaries[group] = {"n": rows[0]["groups"][group]["n"], "mean_seed_bce": float(np.mean(bces)) if all(x is not None for x in bces) else None, "mean_seed_auc": float(np.mean(aucs)) if all(x is not None for x in aucs) else None}
        descriptive[cell] = {"groups": summaries, "validation_bce_sample_std": float(np.std([row["validation_bce"] for row in rows], ddof=1))}
    return {"schema_version": 1, "status": "complete", "protocol_sha256": sha256(protocol_path), "evaluation_manifest_sha256": sha256(manifest_path), "data_manifest_sha256": protocol["data_manifest_sha256"], "arrays_sha256": protocol["arrays_sha256"], "training_seeds": protocol["training_seeds"], "test_rows": len(reference["y"]), "raw_test_users": intervals["n_users"], "test_cold_user_fraction": float(reference["cold_user"].mean()), "bootstrap_replicates": protocol["inference"]["replicates"], "bootstrap_seed": protocol["inference"]["seed"], "bootstrap_id": "raw_user_id", "contrasts": contrasts, "descriptive_cells": descriptive, "per_seed": per_seed, "interpretation": protocol["inference"]["interpretation"], "limitations": protocol["limits"], "run_evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "authorize", "final"))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Required for authorization; optional relocated cache override for final")
    parser.add_argument("--protocol", default=PROTOCOL, type=Path)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "authorize":
        if args.data_root is None:
            parser.error("authorize requires --data-root for pinned raw-ID provenance")
        result = authorize(args.output_root, args.data_root, args.protocol, args.evaluation_manifest)
    elif args.action == "final":
        result = final_analysis(args.output_root, args.protocol, args.evaluation_manifest, args.data_root)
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
