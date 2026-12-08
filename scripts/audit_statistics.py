"""Independent checks of the delivered DCN V2 predictions, aggregates and intervals.

No delivered analysis/verification code is executed; no training or network access.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

problems = []


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label, tolerance=1e-10):
    if not np.isfinite(actual) or abs(float(actual) - float(expected)) > tolerance:
        problems.append({"check": label, "actual": float(actual), "expected": float(expected)})


def logloss(y, p, clip):
    probability = np.clip(p.astype(np.float64), clip, 1 - clip)
    labels = y.astype(np.float64)
    return -(labels * np.log(probability) + (1 - labels) * np.log1p(-probability))


def rank_auc(y, p):
    order = np.argsort(p, kind="stable")
    sorted_p, sorted_y = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    ends = np.r_[starts[1:], len(p)]
    positive_counts = np.add.reduceat(sorted_y.astype(float), starts)
    average_ranks = (starts + 1 + ends) / 2
    positive = float(y.sum())
    negative = len(y) - positive
    return float(
        (np.dot(positive_counts, average_ranks) - positive * (positive + 1) / 2)
        / (positive * negative)
    )


def load_runs(base, new=False):
    models, metric_rows, runs = {}, {}, []
    paths = (
        base.glob("runs/split*/*/test_metrics.json")
        if new
        else base.glob("experiments/*/runs/*/test_metrics.json")
    )
    for path in sorted(paths):
        directory = path.parent
        config = json.loads((directory / "config.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        metrics = json.loads(path.read_text())
        split = int(directory.parent.name.removeprefix("split")) if new else 2026
        identity = (split, config["name"], config["seed"])
        assert identity not in models, identity
        with np.load(directory / "test_predictions.npz", allow_pickle=False) as archive:
            prediction = {name: archive[name].copy() for name in archive.files}
        assert len(np.unique(prediction["row_index"])) == len(prediction["row_index"])
        assert np.isfinite(prediction["p"]).all()
        assert ((prediction["p"] >= 0) & (prediction["p"] <= 1)).all()
        actual_loss = float(
            logloss(prediction["y"], prediction["p"], np.finfo(prediction["p"].dtype).eps).mean()
        )
        actual_auc = rank_auc(prediction["y"], prediction["p"])
        group_all = next(group for group in metrics["groups"] if group["group"] == "all")
        close(actual_loss, group_all["logloss"], f"{identity}: prediction logloss", 1e-7)
        close(actual_auc, group_all["auc"], f"{identity}: prediction auc", 1e-12)
        assert len(prediction["y"]) == group_all["n"] == 73902
        models[identity] = prediction
        for group in metrics["groups"]:
            key = identity + (group["group"],)
            assert key not in metric_rows
            metric_rows[key] = group
        runs.append(
            {
                "split_seed": split,
                "name": config["name"],
                "seed": config["seed"],
                "logloss": actual_loss,
                "auc": actual_auc,
                "epochs": summary["epochs"],
                "parameters": summary["parameters"],
            }
        )
        for field in ["user_id", "movie_id"]:
            rare = next(group for group in metrics["groups"] if group["group"] == field + "_rare")
            other = next(group for group in metrics["groups"] if group["group"] == field + "_other")
            assert rare["n"] + other["n"] == group_all["n"]
            combined = (rare["logloss"] * rare["n"] + other["logloss"] * other["n"]) / group_all[
                "n"
            ]
            close(combined, group_all["logloss"], f"{identity}: group loss partition {field}", 1e-7)
    return models, metric_rows, runs


def check_tables(base, metric_rows, new=False):
    raw = rows(base / ("all_per_seed.csv" if new else "results/all_per_seed.csv"))
    summary = rows(base / ("per_split_summary.csv" if new else "results/all_summary.csv"))
    seen = set()
    for row in raw:
        split = int(row["split_seed"]) if new else 2026
        key = (split, row["name"], int(row["seed"]), row["group"])
        assert key not in seen, key
        seen.add(key)
        saved = metric_rows[key]
        for metric in ["logloss", "auc", "n"]:
            close(float(row[metric]), saved[metric], f"{key}: CSV vs primary {metric}")
    assert seen == set(metric_rows)
    for row in summary:
        split = int(row["split_seed"]) if new else 2026
        matched = [
            item
            for key, item in metric_rows.items()
            if key[0] == split and key[1] == row["name"] and key[3] == row["group"]
        ]
        assert len(matched) == int(row["seeds"]) == 3
        for metric in ["logloss", "auc"]:
            values = [item[metric] for item in matched]
            close(
                statistics.mean(values),
                float(row[metric + "_mean"]),
                f"{split}/{row['name']}/{row['group']}: mean {metric}",
            )
            close(
                statistics.stdev(values),
                float(row[metric + "_std"]),
                f"{split}/{row['name']}/{row['group']}: std {metric}",
            )
    return raw, summary


def bootstrap_pair(models, split, a, b, users, repetitions, rng_seed, comparisons=None, clip=1e-12):
    differences = []
    for seed in [42, 43, 44]:
        aa, bb = models[(split, a, seed)], models[(split, b, seed)]
        assert all(
            np.array_equal(aa[key], bb[key]) for key in ["row_index", "y", "user_id", "movie_id"]
        )
        differences.append(logloss(aa["y"], aa["p"], clip) - logloss(bb["y"], bb["p"], clip))
    delta = np.stack(differences).mean(axis=0)
    _, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    generator = np.random.default_rng(rng_seed)
    draws = np.empty(repetitions)
    # Batched draws consume the same RNG stream as one integer-array draw per replicate.
    for start in range(0, repetitions, 100):
        length = min(100, repetitions - start)
        sample = generator.integers(0, len(sums), size=(length, len(sums)))
        draws[start : start + length] = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    result = {
        "split_seed": split,
        "model_a": a,
        "model_b": b,
        "mean_logloss_delta": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "users": len(sums),
        "test_n": len(delta),
        "replicates": repetitions,
    }
    if comparisons:
        tail = 0.05 / (2 * comparisons)
        lower, upper = np.quantile(draws, [tail, 1 - tail])
        result.update(bonferroni_low=float(lower), bonferroni_high=float(upper))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--handoff", type=Path, required=True, help="Extracted original handoff directory"
    )
    parser.add_argument(
        "--addendum", type=Path, required=True, help="Extracted split-robustness addendum"
    )
    parser.add_argument("--data", type=Path, required=True, help="Official MovieLens-1M ZIP")
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for statistics_audit.json"
    )
    args = parser.parse_args()
    old = args.handoff.resolve()
    new = args.addendum.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    problems.clear()
    assert (
        hashlib.sha256(data.read_bytes()).hexdigest()
        == "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
    )
    with zipfile.ZipFile(data) as archive:
        ratings = pd.read_csv(
            archive.open("ml-1m/ratings.dat"),
            sep="::",
            engine="python",
            names=["user_id", "movie_id", "rating", "timestamp"],
        )
    filtered = ratings.loc[ratings.rating.ne(3)].reset_index(drop=True)
    assert len(filtered) == 739012
    raw_users = filtered.user_id.to_numpy()
    labels = (filtered.rating.to_numpy() >= 4).astype(np.float32)
    old_models, old_metrics, old_runs = load_runs(old)
    new_models, new_metrics, new_runs = load_runs(new, new=True)
    assert len(old_models) == 48 and len(new_models) == 12
    models = {**old_models, **new_models}
    old_raw, old_summary = check_tables(old, old_metrics)
    new_raw, new_summary = check_tables(new, new_metrics, new=True)
    split_indices = {}
    for split in [2026, 2027, 2028]:
        train, rest = train_test_split(np.arange(len(filtered)), test_size=0.2, random_state=split)
        valid, test = train_test_split(rest, test_size=0.5, random_state=split)
        split_indices[split] = {"train": train, "valid": valid, "test": test}
        for key, prediction in models.items():
            if key[0] != split:
                continue
            assert np.array_equal(prediction["row_index"], test), key
            assert np.array_equal(prediction["y"], labels[test]), key
    bootstraps = []
    for stage, repetitions in [("main", 2000), ("h3", 2000), ("h456", 10000)]:
        table = rows(old / f"results/{stage}_paired_bootstrap.csv")
        for saved in table:
            a, b = saved["model_a"], saved["model_b"]
            users = old_models[(2026, a, 42)]["user_id"]
            result = bootstrap_pair(
                models,
                2026,
                a,
                b,
                users,
                repetitions,
                20261207,
                comparisons=8 if stage == "h456" else None,
                clip=np.finfo(np.float32).eps if stage == "h456" else 1e-12,
            )
            for name in ["mean_logloss_delta", "ci95_low", "ci95_high"] + (
                ["bonferroni_low", "bonferroni_high"] if stage == "h456" else []
            ):
                close(result[name], float(saved[name]), f"{stage}/{a}-{b}: bootstrap {name}", 1e-12)
            result["stage"] = stage
            bootstraps.append(result)
            print(f"Recomputed {stage}: {a} − {b}", flush=True)
    for saved in rows(new / "paired_bootstrap_logloss.csv"):
        split = int(saved["split_seed"])
        test = split_indices[split]["test"]
        result = bootstrap_pair(
            models,
            split,
            "element_0.1",
            "dcn_v2",
            raw_users[test],
            10000,
            20261208,
            comparisons=2,
            clip=np.finfo(np.float32).eps,
        )
        for name in ["mean_logloss_delta", "ci95_low", "ci95_high"]:
            close(result[name], float(saved[name]), f"split{split}: bootstrap {name}", 1e-12)
        for our_name, saved_name in [
            ("bonferroni_low", "bonferroni_2_low"),
            ("bonferroni_high", "bonferroni_2_high"),
        ]:
            close(
                result[our_name],
                float(saved[saved_name]),
                f"split{split}: bootstrap {saved_name}",
                1e-12,
            )
        assert result["users"] == int(saved["users"])
        result["stage"] = "splitcheck"
        bootstraps.append(result)
        print(f"Recomputed split {split}", flush=True)

    matched = []
    for split in [2027, 2028]:
        for seed in [42, 43, 44]:
            b = next(
                row
                for row in new_runs
                if row["split_seed"] == split and row["seed"] == seed and row["name"] == "dcn_v2"
            )
            d = next(
                row
                for row in new_runs
                if row["split_seed"] == split
                and row["seed"] == seed
                and row["name"] == "element_0.1"
            )
            saved = next(
                row
                for row in rows(new / "paired_per_seed.csv")
                if int(row["split_seed"]) == split and int(row["training_seed"]) == seed
            )
            delta = d["logloss"] - b["logloss"]
            close(
                delta, float(saved["logloss_delta"]), f"{split}/{seed}: paired scalar delta", 1e-7
            )
            matched.append(
                {
                    "split_seed": split,
                    "seed": seed,
                    "delta_logloss_from_raw_predictions": delta,
                    "saved_delta": float(saved["logloss_delta"]),
                }
            )
    assert sum(row["delta_logloss_from_raw_predictions"] < 0 for row in matched) == 5
    for saved in rows(new / "overall_descriptive.csv"):
        selected = [
            row for row in new_summary if row["name"] == saved["name"] and row["group"] == "all"
        ]
        assert len(selected) == int(saved["n_splits"]) == 2
        for metric in ["logloss", "auc"]:
            close(
                statistics.mean(float(row[metric + "_mean"]) for row in selected),
                float(saved[metric + "_mean_over_splits"]),
                f"{saved['name']}: descriptive {metric}",
            )
    training = rows(old / "results/all_training_runs.csv")
    assert len(training) == 55
    original_training_ids = {(2026, row["name"], int(row["seed"])) for row in training}
    assert len(original_training_ids) == 55
    new_training_ids = set(new_models)
    assert len(original_training_ids | new_training_ids) == 67
    overlap = []
    for split in [2027, 2028]:
        test = split_indices[split]["test"]
        overlap.append(
            {
                "split_seed": split,
                "test_n": len(test),
                "overlap_original_test": int(
                    np.intersect1d(test, split_indices[2026]["test"]).size
                ),
                "overlap_original_train": int(
                    np.intersect1d(test, split_indices[2026]["train"]).size
                ),
            }
        )
    result = {
        "status": "pass" if not problems else "discrepancy",
        "original_final_models": 48,
        "additional_final_models": 12,
        "unique_training_runs": 67,
        "raw_prediction_models_checked": len(models),
        "primary_group_cells_checked": len(old_metrics) + len(new_metrics),
        "bootstrap_comparisons_recomputed": len(bootstraps),
        "paired_new_seed_comparisons": matched,
        "split_overlap": overlap,
        "bootstrap": bootstraps,
        "problems": problems,
        "limitations": [
            "No new training performed; saved predictions and artifacts checked.",
            "Bootstrap is conditional on fitted models, fixed split and seed-averaged losses.",
            "Additional split analysis is same-dataset robustness after selection, not independent external confirmation.",
            "H1/H2 main and H3 intervals are nominal with no family-wide multiplicity correction.",
        ],
    }
    (output / "statistics_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"bootstrap", "paired_new_seed_comparisons"}
            },
            indent=2,
        )
    )
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
