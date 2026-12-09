"""Verify the final selection against its manifest and primary saved metadata."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"all", "user_id_rare", "user_id_other", "movie_id_rare", "movie_id_other"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite selected result")
    return value


def equal(actual, expected, label, tolerance=1e-10):
    if abs(number(actual) - number(expected)) > tolerance:
        raise ValueError(f"{label}: {actual} != {expected}")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify_run(run):
    directory = ROOT / run["path"]
    config = load_json(directory / "config.json")
    summary = load_json(directory / "summary.json")
    data = load_json(directory / "data_manifest.json")
    best = load_json(directory / "best_validation.json")
    history = load_csv(directory / "history.csv")
    environment = load_json(directory / "environment.json")
    label = run["run_id"]
    require(
        config["name"] == run["name"] and config["seed"] == run["seed"],
        f"{label}: config identity",
    )
    require(data["split_seed"] == run["split_seed"], f"{label}: split identity")
    require(
        summary["name"] == run["name"] and summary["seed"] == run["seed"],
        f"{label}: summary identity",
    )
    require(
        environment.get("python") and environment.get("torch"),
        f"{label}: environment absent",
    )
    require(
        len(history) == int(summary["epochs"]) <= int(config["max_epochs"]),
        f"{label}: history length",
    )
    require(len(history) > 0, f"{label}: empty history")
    for epoch, row in enumerate(history, 1):
        require(int(row["epoch"]) == epoch, f"{label}: non-consecutive epochs")
        for field in ["train_objective", "valid_logloss", "valid_auc"]:
            number(row[field])
    selected_epoch = int(best["epoch"])
    require(1 <= selected_epoch <= len(history), f"{label}: selected epoch")
    chosen = history[selected_epoch - 1]
    equal(
        best["logloss"],
        chosen["valid_logloss"],
        f"{label}: selected validation LogLoss",
    )
    equal(best["auc"], chosen["valid_auc"], f"{label}: selected validation AUC")
    equal(summary["best_valid_logloss"], best["logloss"], f"{label}: summary validation")
    equal(summary["parameters"], run["parameters"], f"{label}: parameters")
    equal(config.get("ema_decay", 0), run["ema_decay"], f"{label}: EMA protocol")
    # min_delta may keep an earlier checkpoint than the absolute minimum in history.
    if not run["final"]:
        require(
            not (directory / "test_metrics.json").exists(),
            f"{label}: screening test unexpectedly present",
        )
        return {}
    result = load_json(directory / "test_metrics.json")
    require(
        result["name"] == run["name"] and result["seed"] == run["seed"],
        f"{label}: test identity",
    )
    groups = {row["group"]: row for row in result["groups"]}
    require(set(groups) == GROUPS and len(result["groups"]) == 5, f"{label}: test groups")
    require(groups["all"]["n"] == data["splits"]["test"]["n"], f"{label}: test N")
    for row in groups.values():
        require(row["n"] > 0, f"{label}: empty group")
        require(
            number(row["logloss"]) >= 0 and 0 <= number(row["auc"]) <= 1,
            f"{label}: invalid metric",
        )
    for field in ["user_id", "movie_id"]:
        require(
            sum(groups[f"{field}_{suffix}"]["n"] for suffix in ["rare", "other"])
            == groups["all"]["n"],
            f"{label}: group partition",
        )
    return groups


def verify_family(family, definition, runs, metrics):
    prefix = ROOT / "results" / family
    per_seed = load_csv(prefix / "per_seed.csv")
    summaries = load_csv(prefix / "summary.csv")
    expected = {(run_id, group) for run_id in definition["run_ids"] for group in metrics[run_id]}
    require(len(per_seed) == len(expected), f"{family}: per-seed row count")
    observed, grouped = set(), {}
    for row in per_seed:
        key = (row["run_id"], row["group"])
        require(key in expected and key not in observed, f"{family}: unknown/repeated row")
        observed.add(key)
        run = runs[row["run_id"]]
        for field in ["seed", "split_seed", "parameters", "epochs", "ema_decay"]:
            equal(row[field], run[field], f"{family}: {field}")
        require(
            row["name"] == run["name"] and row["stage"] == run["stage"],
            f"{family}: run identity",
        )
        for field in ["logloss", "auc", "n"]:
            equal(
                row[field],
                metrics[row["run_id"]][row["group"]][field],
                f"{family}: primary {field}",
            )
        grouped.setdefault((row["split_seed"], row["name"], row["group"]), []).append(row)
    require(
        observed == expected and len(summaries) == len(grouped),
        f"{family}: incomplete tables",
    )
    all_summary = {}
    for row in summaries:
        values = grouped[(row["split_seed"], row["name"], row["group"])]
        require(
            {int(value["seed"]) for value in values} == {42, 43, 44} and len(values) == 3,
            f"{family}: seed repeats",
        )
        equal(row["seeds"], 3, f"{family}: summary seed count")
        for metric in ["logloss", "auc"]:
            numbers = [number(value[metric]) for value in values]
            equal(
                row[f"{metric}_mean"],
                statistics.mean(numbers),
                f"{family}: {metric} mean",
            )
            equal(
                row[f"{metric}_std"],
                statistics.stdev(numbers),
                f"{family}: {metric} sample std",
            )
        if row["group"] == "all":
            all_summary[(int(row["split_seed"]), row["name"])] = row
    comparisons = load_csv(prefix / "comparisons.csv")
    require(
        len(comparisons) == definition["comparison_count"],
        f"{family}: comparison count",
    )
    source_rows = {
        (row["source_ref"], row["source_row"]): row["source_values"]
        for row in definition["comparison_records"]
    }
    adjusted_fields = {
        "Bonferroni-5": ("bonferroni5_low", "bonferroni5_high"),
        "Bonferroni-3": ("bonferroni3_low", "bonferroni3_high"),
        "Bonferroni-2": ("bonferroni_2_low", "bonferroni_2_high"),
    }
    for row in comparisons:
        source = source_rows[(row["source_ref"], int(row["source_row"]))]
        point = source.get("mean_logloss_delta", source.get("mean_delta"))
        equal(row["mean_logloss_delta"], point, f"{family}: source delta")
        for field in ["ci95_low", "ci95_high"]:
            equal(row[field], source[field], f"{family}: source {field}")
        require(
            row["adjustment"] == definition["original_correction"],
            f"{family}: correction changed",
        )
        equal(
            row["original_family_size"],
            definition["original_family_size"],
            f"{family}: original family size",
        )
        if row["adjustment"] in adjusted_fields:
            for output, original in zip(
                ["adjusted_low", "adjusted_high"], adjusted_fields[row["adjustment"]]
            ):
                # The new split package spells these keys without the underscore.
                if original not in source and original.startswith("bonferroni_2_"):
                    original = original.replace("bonferroni_2_", "bonferroni2_")
                equal(row[output], source[original], f"{family}: adjusted source interval")
        else:
            require(
                not row["adjusted_low"] and not row["adjusted_high"],
                f"{family}: nominal interval relabeled",
            )
        left = all_summary[(int(row["split_seed"]), row["model_a"])]
        right = all_summary[(int(row["split_seed"]), row["model_b"])]
        equal(
            row["mean_logloss_delta"],
            number(left["logloss_mean"]) - number(right["logloss_mean"]),
            f"{family}: paired mean",
            tolerance=1e-7,
        )


def main():
    manifest = load_json(ROOT / "selection_manifest.json")
    for relative, record in manifest["files"].items():
        require(
            hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == record["sha256"],
            f"Source hash changed: {relative}",
        )
    for relative, record in manifest["derived_files"].items():
        require(
            hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == record["sha256"],
            f"Derived table changed: {relative}",
        )
    runs = {run["run_id"]: run for run in manifest["runs"]}
    actual_configs = {
        path.relative_to(ROOT).as_posix() for path in (ROOT / "configs").rglob("config.json")
    }
    expected_configs = {run["path"] + "/config.json" for run in runs.values()}
    require(actual_configs == expected_configs, "Unselected or missing configuration directory")
    require(
        {path.name for path in (ROOT / "results").iterdir() if path.is_dir()}
        == set(manifest["families"]),
        "Unselected or missing result family",
    )
    require(
        len(runs) == len(manifest["runs"]) == manifest["counts"]["completed_trainings"],
        "Repeated/missing selected run",
    )
    require(
        len({(r["stage"], r["split_seed"], r["name"], r["seed"]) for r in runs.values()})
        == len(runs),
        "Repeated selected identity",
    )
    require(
        len({r["source_checkpoint_sha256"] for r in runs.values()}) == len(runs),
        "Repeated checkpoint counted as new run",
    )
    metrics = {run_id: verify_run(run) for run_id, run in runs.items()}
    require(
        sum(bool(value) for value in metrics.values()) == manifest["counts"]["final_models"],
        "Final model count",
    )
    require(
        sum(len(value) for value in metrics.values()) == manifest["counts"]["unique_metric_rows"],
        "Unique test group count",
    )
    for family, definition in manifest["families"].items():
        verify_family(family, definition, runs, metrics)
    require(
        set(manifest["selection"]) == {"expert_ranks", "layer_ranks", "embedding_dropout"},
        "Unexpected hypothesis family",
    )
    print(
        f"OK: {len(runs)} selected completed trainings, {manifest['counts']['final_models']} final models, "
        f"{manifest['counts']['unique_metric_rows']} unique group rows; "
        f"{len(manifest['files'])} source hashes and {len(manifest['derived_files'])} derived artifacts verified."
    )
    print(
        f"{sum(family['comparison_count'] for family in manifest['families'].values())} "
        "retained comparisons preserve their source intervals; no training rerun."
    )


if __name__ == "__main__":
    main()
