"""Check the saved split-robustness addendum without training, NumPy or network access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {42, 43, 44}
SPLITS = {2027, 2028}
MODELS = {"dcn_v2", "element_0.1"}
GROUPS = {"all", "user_id_rare", "user_id_other", "movie_id_rare", "movie_id_other"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    result = float(value)
    require(math.isfinite(result), f"Non-finite number: {value!r}")
    return result


def integer(value):
    result = number(value)
    require(result.is_integer(), f"Not an integer: {value!r}")
    return int(result)


def same(actual, expected, label, tolerance=1e-10):
    require(abs(number(actual) - number(expected)) <= tolerance, f"{label}: {actual} != {expected}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def parameter_count(sizes, config):
    """The frozen addendum uses full-rank parallel DCN V2, with no extra modules."""
    width = len(sizes) * config["embedding_dim"]
    count = sum(sizes) * config["embedding_dim"]
    previous = width
    for hidden in config["hidden"]:
        count += previous * hidden + hidden
        previous = hidden
    count += config["cross_layers"] * (width * width + width)
    return count + previous + width + 1


def check_runs(root, results, protocol):
    frozen = {config["name"]: config for config in protocol["configs"]}
    require(set(frozen) == MODELS, "Unexpected frozen model set")
    expected = {(split, model, seed) for split in SPLITS for model in MODELS for seed in SEEDS}
    manifests = {split: read_json(results / f"data_manifest_split{split}.json") for split in SPLITS}
    primary = {}
    runs = {}
    for path in sorted((root / "configs/splitcheck").glob("split*/*/config.json")):
        directory = path.parent
        split = int(directory.parent.name.removeprefix("split"))
        config = read_json(path)
        identity = (split, config["name"], config["seed"])
        require(
            identity in expected and identity not in runs, f"Unexpected/duplicate run: {identity}"
        )
        require(
            directory.name == f"{config['name']}_seed{config['seed']}",
            f"Wrong run directory: {directory}",
        )
        normalized = dict(config, seed=42)
        require(normalized == frozen[config["name"]], f"Frozen configuration changed: {identity}")
        manifest = read_json(directory / "data_manifest.json")
        require(manifest == manifests[split], f"Data manifest differs: {identity}")
        require(
            manifest["split_seed"] == split and not manifest["smoke_only"],
            f"Wrong split/smoke: {identity}",
        )
        require(
            manifest["archive_sha256"]
            == "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
            "Wrong MovieLens source",
        )
        require(
            [manifest["splits"][name]["n"] for name in ["train", "valid", "test"]]
            == [591209, 73901, 73902],
            "Wrong split sizes",
        )
        require(
            manifest["features"] == ["user_id", "movie_id", "gender", "age", "occupation", "zip"],
            "Unexpected features",
        )
        summary = read_json(directory / "summary.json")
        best = read_json(directory / "best_validation.json")
        history = read_csv(directory / "history.csv")
        environment = read_json(directory / "environment.json")
        metrics = read_json(directory / "test_metrics.json")
        require(
            summary["name"] == metrics["name"] == config["name"], f"Run name mismatch: {identity}"
        )
        require(
            summary["seed"] == metrics["seed"] == config["seed"], f"Run seed mismatch: {identity}"
        )
        epochs = integer(summary["epochs"])
        require(
            0 < epochs == len(history) <= config["max_epochs"], f"Incomplete history: {identity}"
        )
        for epoch, row in enumerate(history, 1):
            require(integer(row["epoch"]) == epoch, f"Non-consecutive epochs: {identity}")
            for name in ["train_objective", "valid_logloss", "valid_auc"]:
                number(row[name])
        selected_epoch = integer(best["epoch"])
        require(1 <= selected_epoch <= epochs, f"Selected epoch missing: {identity}")
        selected = history[selected_epoch - 1]
        same(best["logloss"], summary["best_valid_logloss"], f"Best summary {identity}")
        same(best["logloss"], selected["valid_logloss"], f"Selected validation loss {identity}")
        same(best["auc"], selected["valid_auc"], f"Selected validation AUC {identity}")
        require(best["n"] == 73901, f"Wrong validation N: {identity}")
        require(
            summary["parameters"] == parameter_count(manifest["sizes"], config),
            f"Wrong parameter count: {identity}",
        )
        require(number(summary["train_seconds"]) > 0, f"Missing runtime: {identity}")
        require(
            environment.get("python") and environment.get("torch"),
            f"Missing environment: {identity}",
        )
        groups = {item["group"]: item for item in metrics["groups"]}
        require(set(groups) == GROUPS and len(metrics["groups"]) == 5, f"Wrong groups: {identity}")
        require(groups["all"]["n"] == 73902, f"Wrong test N: {identity}")
        for name, group in groups.items():
            require(
                integer(group["n"]) > 0
                and number(group["logloss"]) >= 0
                and 0 <= number(group["auc"]) <= 1,
                f"Invalid metrics: {identity}/{name}",
            )
            primary[identity + (name,)] = group
        for field in ["user_id", "movie_id"]:
            require(
                groups[field + "_rare"]["n"] + groups[field + "_other"]["n"] == 73902,
                f"Group partition mismatch: {identity}",
            )
        runs[identity] = summary
    require(set(runs) == expected, "Not all 12 frozen runs are present")
    return primary, runs


def check_tables(root, results, primary, runs):
    seed_rows = read_csv(results / "all_per_seed.csv")
    require(len(seed_rows) == 60, "Expected 60 per-seed group rows")
    keys = set()
    for row in seed_rows:
        identity = (integer(row["split_seed"]), row["name"], integer(row["seed"]))
        key = identity + (row["group"],)
        require(key in primary and key not in keys, f"Unexpected/duplicate CSV row: {key}")
        keys.add(key)
        for field in ["logloss", "auc", "n"]:
            same(row[field], primary[key][field], f"CSV metric {key}/{field}")
        for field in ["parameters", "epochs", "train_seconds"]:
            same(row[field], runs[identity][field], f"CSV metadata {key}/{field}")
    require(keys == set(primary), "Missing per-seed group rows")
    summaries = read_csv(results / "per_split_summary.csv")
    require(len(summaries) == 20, "Expected 20 per-split summary rows")
    seen = set()
    for row in summaries:
        split, model, group = integer(row["split_seed"]), row["name"], row["group"]
        identity = (split, model, group)
        require(identity not in seen, f"Duplicate summary: {identity}")
        seen.add(identity)
        values = [primary[(split, model, seed, group)] for seed in sorted(SEEDS)]
        require(integer(row["seeds"]) == 3, f"Wrong seed count: {identity}")
        for metric in ["logloss", "auc"]:
            same(
                row[metric + "_mean"],
                statistics.mean(item[metric] for item in values),
                f"Mean {identity}/{metric}",
            )
            same(
                row[metric + "_std"],
                statistics.stdev(item[metric] for item in values),
                f"Std {identity}/{metric}",
            )
        for value in values:
            same(row["n"], value["n"], f"N {identity}")
        same(row["parameters"], runs[(split, model, 42)]["parameters"], f"Parameters {identity}")
        for field in ["epochs", "train_seconds"]:
            same(
                row[field + "_mean"],
                statistics.mean(runs[(split, model, seed)][field] for seed in SEEDS),
                f"Mean metadata {identity}/{field}",
            )
    require(
        seen == {(split, model, group) for split in SPLITS for model in MODELS for group in GROUPS},
        "Missing/unexpected summaries",
    )
    paired = read_csv(results / "paired_per_seed.csv")
    require(len(paired) == 6, "Expected six paired seed comparisons")
    seen = set()
    for row in paired:
        split, seed = integer(row["split_seed"]), integer(row["training_seed"])
        require(
            (split, seed) not in seen and split in SPLITS and seed in SEEDS,
            "Duplicate/unexpected pair",
        )
        seen.add((split, seed))
        baseline = primary[(split, "dcn_v2", seed, "all")]
        dropout = primary[(split, "element_0.1", seed, "all")]
        for metric in ["logloss", "auc"]:
            same(
                row["base_" + metric], baseline[metric], f"Paired baseline {split}/{seed}/{metric}"
            )
            same(
                row["dropout_" + metric], dropout[metric], f"Paired dropout {split}/{seed}/{metric}"
            )
            same(
                row[metric + "_delta"],
                dropout[metric] - baseline[metric],
                f"Paired delta {split}/{seed}/{metric}",
            )
    require(
        sum(number(row["logloss_delta"]) < 0 for row in paired) == 5,
        "Expected five of six LogLoss improvements",
    )
    intervals = read_csv(results / "paired_bootstrap_logloss.csv")
    require(
        len(intervals) == 2 and {integer(row["split_seed"]) for row in intervals} == SPLITS,
        "Wrong interval rows",
    )
    independent = read_json(root / "reproducibility/audit/statistics_audit.json")
    require(independent["status"] == "pass", "Independent statistical audit did not pass")
    require(independent["raw_prediction_models_checked"] == 60, "Incomplete prediction audit")
    audited_intervals = {
        item["split_seed"]: item
        for item in independent["bootstrap"]
        if item["stage"] == "splitcheck"
    }
    require(set(audited_intervals) == SPLITS, "Independent audit lacks splitwise intervals")
    for row in intervals:
        split = integer(row["split_seed"])
        require(
            row["model_a"] == "element_0.1" and row["model_b"] == "dcn_v2",
            "Wrong bootstrap contrast",
        )
        delta = statistics.mean(
            primary[(split, "element_0.1", seed, "all")]["logloss"]
            - primary[(split, "dcn_v2", seed, "all")]["logloss"]
            for seed in SEEDS
        )
        same(row["mean_logloss_delta"], delta, f"Bootstrap mean {split}", 1e-7)
        point = number(row["mean_logloss_delta"])
        low, high = number(row["ci95_low"]), number(row["ci95_high"])
        lower, upper = number(row["bonferroni_2_low"]), number(row["bonferroni_2_high"])
        require(lower <= low <= point <= high <= upper, f"Inconsistent interval ordering: {split}")
        require(
            integer(row["bootstrap_replicates"]) == 10000
            and integer(row["training_seeds"]) == 3
            and integer(row["test_n"]) == 73902,
            "Wrong bootstrap metadata",
        )
        require(0 < integer(row["users"]) <= 6040, "Wrong user-cluster count")
        require("not independent" in row["scope"], "Missing bootstrap scope caveat")
        audited = audited_intervals[split]
        for field in ["mean_logloss_delta", "ci95_low", "ci95_high"]:
            same(row[field], audited[field], f"Independent bootstrap audit {split}/{field}", 1e-12)
        for saved, calculated in [
            ("bonferroni_2_low", "bonferroni_low"),
            ("bonferroni_2_high", "bonferroni_high"),
        ]:
            same(
                row[saved],
                audited[calculated],
                f"Independent bootstrap audit {split}/{saved}",
                1e-12,
            )
    description = read_csv(results / "overall_descriptive.csv")
    require(
        len(description) == 2 and {row["name"] for row in description} == MODELS,
        "Wrong descriptive rows",
    )
    for row in description:
        require(integer(row["n_splits"]) == 2, "Wrong descriptive split count")
        for metric in ["logloss", "auc"]:
            values = [
                number(item[metric + "_mean"])
                for item in summaries
                if item["name"] == row["name"] and item["group"] == "all"
            ]
            same(
                row[metric + "_mean_over_splits"],
                statistics.mean(values),
                f"Descriptive mean {row['name']}/{metric}",
            )
    reference = read_csv(results / "reference_original_split2026.csv")
    original = {
        row["name"]: row
        for row in read_csv(root / "results/all_summary.csv")
        if row["group"] == "all"
    }
    require(
        len(reference) == 2 and {row["name"] for row in reference} == MODELS, "Wrong reference rows"
    )
    for row in reference:
        require(
            integer(row["split_seed"]) == 2026 and row["group"] == "all",
            "Wrong reference split/group",
        )
        for field in ["logloss_mean", "logloss_std", "auc_mean", "auc_std", "seeds"]:
            same(
                row[field],
                original[row["name"]][field],
                f"Original reference {row['name']}/{field}",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check-provenance", action="store_true")
    parser.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results/splitcheck"
    protocol = read_json(results / "frozen_protocol.json")
    require(
        set(protocol["split_seeds"]) == SPLITS and set(protocol["training_seeds"]) == SEEDS,
        "Wrong frozen seeds",
    )
    require(
        protocol["expected_new_trainings"] == 12
        and protocol["selection"] == "none; fixed in advance",
        "Wrong addendum plan",
    )
    source = root / "reproducibility/original/splitcheck/dcn_project.py"
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == protocol["source_sha256"],
        "Frozen source SHA mismatch",
    )
    primary, runs = check_runs(root, results, protocol)
    check_tables(root, results, primary, runs)
    verified = 0
    provenance = read_json(root / "reproducibility/addendum_provenance.json")
    if args.check_provenance:
        for target, entry in provenance["files"].items():
            path = root / target
            require(path.resolve().is_relative_to(root), "Provenance path escapes repository")
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
                f"Provenance mismatch: {target}",
            )
            verified += 1
    if args.source_archive:
        require(
            hashlib.sha256(args.source_archive.read_bytes()).hexdigest()
            == provenance["source_archive_sha256"],
            "Source ZIP SHA mismatch",
        )
    print(
        f"OK: 12 additional runs, 60 metric cells, 20 per-split summaries, six paired seed comparisons and two saved bootstrap intervals; {verified} provenance files checked."
    )
    print(
        "Total scientific trainings: 55 + 12 = 67. Bootstrap intervals are validated against independent full-prediction audit, not recomputed by this lightweight check."
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError) as error:
        raise SystemExit(f"FAILED: {error}") from error
