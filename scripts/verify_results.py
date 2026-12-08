"""Verify saved experiment tables and JSON records without training or network access."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path


SEEDS = {42, 43, 44}
STAGES = {"main", "h3", "h456"}
GROUPS = {"all", "user_id_rare", "user_id_other", "movie_id_rare", "movie_id_other"}
TOLERANCE = 1e-10
SUMMARY_COLUMNS = {
    "name",
    "group",
    "logloss_mean",
    "logloss_std",
    "auc_mean",
    "auc_std",
    "seeds",
    "n",
    "first_stage",
}
PER_SEED_COLUMNS = {
    "name",
    "seed",
    "group",
    "logloss",
    "auc",
    "n",
    "parameters",
    "train_seconds",
    "epochs",
    "first_stage",
}
TRAINING_COLUMNS = {
    "name",
    "seed",
    "best_valid_logloss",
    "epochs",
    "train_seconds",
    "parameters",
    "peak_vram_mb",
    "run",
    "stage",
}


class VerificationError(Exception):
    """A saved artifact does not satisfy the published experiment contract."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    require(isinstance(value, dict), f"{path}: expected a JSON object")
    return value


def read_csv(path, required_columns):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        require(len(columns) == len(set(columns)), f"{path}: duplicate CSV columns")
        require(
            required_columns <= set(columns),
            (
                f"{path}: missing columns {sorted(required_columns - set(columns))}; "
                f"actual columns: {columns}"
            ),
        )
        rows = list(reader)
    for row_number, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"{path}:{row_number}: malformed row")
    return rows


def number(value, context):
    require(not isinstance(value, bool), f"{context}: expected a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise VerificationError(f"{context}: expected a finite number, got {value!r}") from error
    require(math.isfinite(result), f"{context}: non-finite value {value!r}")
    return result


def integer(value, context):
    result = number(value, context)
    require(result.is_integer(), f"{context}: expected an integer, got {value!r}")
    return int(result)


def equal_number(actual, expected, context):
    actual = number(actual, context)
    expected = number(expected, context)
    require(abs(actual - expected) <= TOLERANCE, f"{context}: {actual} != {expected}")


def index_rows(rows, fields, context):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f"{context}: duplicate {fields}={key}")
        result[key] = row
    return result


def check_runs(root, training_rows):
    records = {}
    final_metrics = {}
    config_paths = sorted((root / "configs").glob("*/*/config.json"))
    require(len(config_paths) == 55, f"configs: expected 55 runs, found {len(config_paths)}")
    for config_path in config_paths:
        directory = config_path.parent
        stage = directory.parent.name
        require(stage in STAGES, f"{directory}: unknown stage {stage!r}")
        config = read_json(config_path)
        summary = read_json(directory / "summary.json")
        best = read_json(directory / "best_validation.json")
        manifest = read_json(directory / "data_manifest.json")
        read_json(directory / "environment.json")
        history = read_csv(
            directory / "history.csv",
            {"epoch", "train_objective", "valid_logloss", "valid_auc"},
        )
        name = config["name"]
        seed = integer(config["seed"], f"{directory}: seed")
        require(seed in SEEDS, f"{directory}: unexpected seed {seed}")
        key = (stage, name, seed)
        require(key not in records, f"configs: duplicate run {key}")
        require(summary["name"] == name, f"{directory}: summary name differs from config")
        require(
            integer(summary["seed"], f"{directory}: summary seed") == seed,
            f"{directory}: summary seed differs from config",
        )
        epochs = integer(summary["epochs"], f"{directory}: epochs")
        require(epochs > 0 and len(history) == epochs, f"{directory}: incomplete history")
        require(
            epochs <= integer(config["max_epochs"], f"{directory}: max_epochs"),
            f"{directory}: history exceeds max_epochs",
        )
        for expected_epoch, row in enumerate(history, 1):
            require(
                integer(row["epoch"], f"{directory}: history epoch") == expected_epoch,
                f"{directory}: non-consecutive history epochs",
            )
            for field in ["train_objective", "valid_logloss", "valid_auc"]:
                number(row[field], f"{directory}: epoch {expected_epoch} {field}")
        best_epoch = integer(best["epoch"], f"{directory}: best epoch")
        require(1 <= best_epoch <= epochs, f"{directory}: best epoch missing from history")
        selected = history[best_epoch - 1]
        # min_delta permits a later, slightly lower loss without replacing this checkpoint.
        equal_number(best["logloss"], summary["best_valid_logloss"], f"{directory}: best LogLoss")
        equal_number(best["logloss"], selected["valid_logloss"], f"{directory}: selected LogLoss")
        equal_number(best["auc"], selected["valid_auc"], f"{directory}: selected AUC")
        require(
            manifest.get("smoke_only") is False, f"{directory}: smoke/unidentified data protocol"
        )
        valid_size = integer(manifest["splits"]["valid"]["n"], f"{directory}: validation size")
        require(
            integer(best["n"], f"{directory}: best n") == valid_size,
            f"{directory}: validation size mismatch",
        )
        records[key] = summary

        metrics_path = directory / "test_metrics.json"
        if not metrics_path.exists():
            continue
        metrics = read_json(metrics_path)
        require(metrics["name"] == name, f"{directory}: test metrics name mismatch")
        require(
            integer(metrics["seed"], f"{directory}: test seed") == seed,
            f"{directory}: test metrics seed mismatch",
        )
        groups = metrics["groups"]
        require(isinstance(groups, list), f"{directory}: test groups must be a list")
        groups = index_rows(groups, ("group",), str(metrics_path))
        require({key[0] for key in groups} == GROUPS, f"{directory}: unexpected test groups")
        group_sizes = {}
        for (group,), values in groups.items():
            metric_key = (name, seed, group)
            require(metric_key not in final_metrics, f"test metrics: reused/duplicate {metric_key}")
            loss = number(values["logloss"], f"{directory}: {group} LogLoss")
            auc = number(values["auc"], f"{directory}: {group} AUC")
            count = integer(values["n"], f"{directory}: {group} n")
            require(
                loss >= 0 and 0 <= auc <= 1 and count > 0,
                f"{directory}: invalid metrics for {group}",
            )
            group_sizes[group] = count
            final_metrics[metric_key] = dict(values, first_stage=stage)
        test_size = integer(manifest["splits"]["test"]["n"], f"{directory}: test size")
        require(group_sizes["all"] == test_size, f"{directory}: test size mismatch")
        for field in ["user_id", "movie_id"]:
            require(
                group_sizes[f"{field}_rare"] + group_sizes[f"{field}_other"] == test_size,
                f"{directory}: {field} groups do not partition test",
            )

    require(
        len(final_metrics) == 240, f"test metrics: expected 240 cells, found {len(final_metrics)}"
    )
    require(
        len({(name, seed) for name, seed, _ in final_metrics}) == 48,
        "test metrics: expected 48 primary run records",
    )
    require(
        len(training_rows) == 55, f"all_training_runs: expected 55 rows, found {len(training_rows)}"
    )
    indexed_training = {}
    for row in training_rows:
        key = (row["stage"], row["name"], integer(row["seed"], "all_training_runs: seed"))
        require(key not in indexed_training, f"all_training_runs: duplicate {key}")
        indexed_training[key] = row
    require(
        set(indexed_training) == set(records), "all_training_runs: config/run identities differ"
    )
    for key, row in indexed_training.items():
        summary = records[key]
        for field in ["best_valid_logloss", "epochs", "train_seconds", "parameters"]:
            equal_number(row[field], summary[field], f"all_training_runs {key}: {field}")
        if summary["peak_vram_mb"] is None:
            require(row["peak_vram_mb"] == "", f"all_training_runs {key}: peak_vram_mb mismatch")
        else:
            equal_number(
                row["peak_vram_mb"],
                summary["peak_vram_mb"],
                f"all_training_runs {key}: peak_vram_mb",
            )
        require(row["run"] == summary["run"], f"all_training_runs {key}: run path mismatch")
    return records, final_metrics


def check_tables(root):
    results = root / "results"
    summary_rows = read_csv(results / "all_summary.csv", SUMMARY_COLUMNS)
    per_seed_rows = read_csv(results / "all_per_seed.csv", PER_SEED_COLUMNS)
    training_rows = read_csv(results / "all_training_runs.csv", TRAINING_COLUMNS)
    require(len(summary_rows) == 80, f"all_summary: expected 80 rows, found {len(summary_rows)}")
    require(
        len(per_seed_rows) == 240, f"all_per_seed: expected 240 rows, found {len(per_seed_rows)}"
    )
    for row in per_seed_rows:
        row["seed"] = integer(row["seed"], "all_per_seed: seed")
    summaries = index_rows(summary_rows, ("name", "group"), "all_summary")
    per_seed = index_rows(per_seed_rows, ("name", "seed", "group"), "all_per_seed")
    names = {row["name"] for row in summary_rows}
    require(len(names) == 16, f"all_summary: expected 16 configurations, found {len(names)}")
    expected_summaries = {(name, group) for name in names for group in GROUPS}
    expected_cells = {(name, seed, group) for name, group in expected_summaries for seed in SEEDS}
    require(
        set(summaries) == expected_summaries, "all_summary: missing/unexpected configuration groups"
    )
    require(set(per_seed) == expected_cells, "all_per_seed: missing/unexpected seed/group cells")
    records, primary = check_runs(root, training_rows)
    require(set(primary) == expected_cells, "primary JSON metrics and CSV identities differ")

    missing_epochs = []
    for key, row in per_seed.items():
        name, seed, group = key
        original = primary[key]
        require(
            row["first_stage"] == original["first_stage"], f"all_per_seed {key}: stage mismatch"
        )
        for field in ["logloss", "auc", "n"]:
            equal_number(row[field], original[field], f"all_per_seed {key}: {field}")
        training = records[(row["first_stage"], name, seed)]
        for field in ["parameters", "train_seconds"]:
            equal_number(row[field], training[field], f"all_per_seed {key}: {field}")
        if row["epochs"].strip():
            equal_number(row["epochs"], training["epochs"], f"all_per_seed {key}: epochs")
        else:
            # The original H3/H456 CSV join omitted this metadata, not the primary epochs.
            require(
                row["first_stage"] in {"h3", "h456"},
                f"all_per_seed {key}: unexpected missing epochs in {row['first_stage']}",
            )
            missing_epochs.append(key)

    for key, row in summaries.items():
        name, group = key
        samples = [per_seed[(name, seed, group)] for seed in sorted(SEEDS)]
        require(
            integer(row["seeds"], f"all_summary {key}: seeds") == 3,
            f"all_summary {key}: expected three seeds",
        )
        counts = {integer(sample["n"], f"all_summary {key}: sample n") for sample in samples}
        require(len(counts) == 1, f"all_summary {key}: inconsistent sample counts")
        require(
            integer(row["n"], f"all_summary {key}: n") == next(iter(counts)),
            f"all_summary {key}: n mismatch",
        )
        stages = {sample["first_stage"] for sample in samples}
        require(stages == {row["first_stage"]}, f"all_summary {key}: first_stage mismatch")
        for metric in ["logloss", "auc"]:
            values = [number(sample[metric], f"all_summary {key}: {metric}") for sample in samples]
            equal_number(
                row[f"{metric}_mean"], statistics.mean(values), f"all_summary {key}: {metric}_mean"
            )
            equal_number(
                row[f"{metric}_std"],
                statistics.stdev(values),
                f"all_summary {key}: {metric}_std (sample, ddof=1)",
            )
    return len(names), len(primary) // len(GROUPS), len(records), missing_epochs


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_provenance(root, source_archive=None):
    provenance = read_json(root / "reproducibility/provenance.json")
    archive_hash = provenance["source_archive_sha256"]
    require(
        isinstance(archive_hash, str) and re.fullmatch(r"[0-9a-fA-F]{64}", archive_hash),
        "provenance: invalid source_archive_sha256",
    )
    files = provenance["files"]
    require(isinstance(files, dict) and files, "provenance: expected a nonempty files mapping")
    for relative, record in files.items():
        path = (root / relative).resolve()
        require(
            not Path(relative).is_absolute() and path.is_relative_to(root),
            f"provenance: target escapes repository: {relative!r}",
        )
        require(
            isinstance(record, dict) and isinstance(record.get("source"), str),
            f"provenance: invalid source record for {relative}",
        )
        expected = record.get("sha256")
        require(
            isinstance(expected, str) and re.fullmatch(r"[0-9a-fA-F]{64}", expected),
            f"provenance: invalid sha256 for {relative}",
        )
        require(sha256(path) == expected.lower(), f"provenance: SHA-256 mismatch for {relative}")
    if source_archive is not None:
        require(
            sha256(source_archive) == archive_hash.lower(),
            "provenance: source archive hash mismatch",
        )
    return len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--check-provenance", action="store_true", help="Verify every recorded file hash."
    )
    parser.add_argument("--source-archive", type=Path, help="Also verify the original ZIP hash.")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        configurations, final_runs, training_runs, missing_epochs = check_tables(root)
        provenance_files = None
        if args.check_provenance or args.source_archive is not None:
            provenance_files = check_provenance(root, args.source_archive)
    except (VerificationError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    message = (
        f"OK: {configurations} configurations, {final_runs} final runs, "
        f"240 metric cells, {training_runs} completed training runs; "
        "CSV aggregates and primary JSON records agree."
    )
    if provenance_files is not None:
        message += f" SHA-256 verified for {provenance_files} files."
        if args.source_archive is not None:
            message += " Source archive hash verified."
    if missing_epochs:
        affected_runs = {(name, seed) for name, seed, _ in missing_epochs}
        message += (
            f" Metadata caveat: all_per_seed epochs missing in {len(missing_epochs)} cells "
            f"across {len(affected_runs)} runs; all {training_runs} primary summary/history "
            "epoch records were strictly verified."
        )
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
