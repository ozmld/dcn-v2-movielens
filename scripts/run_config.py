"""Inspect a saved configuration or explicitly train/evaluate it in a new run directory."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_implementation(name):
    path = (
        ROOT / "dcn_project.py"
        if name == "cleaned"
        else ROOT / "reproducibility" / "original" / name / "dcn_project.py"
    )
    spec = importlib.util.spec_from_file_location("selected_dcn_implementation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="A saved config.json from configs/<stage>/<run>/")
    parser.add_argument(
        "--implementation",
        choices=[
            "cleaned",
            "main",
            "splitcheck",
            "mixema",
            "unequal",
            "baselines_ema",
            "dropout_ema",
            "splitcheck_ema",
        ],
        default="cleaned",
    )
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", default=None)
    parser.add_argument("--train", action="store_true", help="Start a fresh training run")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a frozen run on test")
    parser.add_argument(
        "--historical-epoch-check",
        action="store_true",
        help="Opt into the historical first-epoch diagnostic (cleaned implementation only)",
    )
    args = parser.parse_args()

    values = json.loads(args.config.read_text(encoding="utf-8"))
    manifest_path = args.config.parent / "data_manifest.json"
    manifest_seed = None
    if manifest_path.exists():
        manifest_seed = json.loads(manifest_path.read_text(encoding="utf-8")).get("split_seed")
        if type(manifest_seed) is not int or not 0 <= manifest_seed < 2**32:
            parser.error(f"Invalid split_seed in {manifest_path}")
    if args.split_seed is not None and not 0 <= args.split_seed < 2**32:
        parser.error("--split-seed must be between 0 and 2**32 - 1")
    if (
        args.split_seed is not None
        and manifest_seed is not None
        and args.split_seed != manifest_seed
    ):
        parser.error(
            f"--split-seed {args.split_seed} conflicts with {manifest_path} ({manifest_seed})"
        )
    split_seed = args.split_seed if args.split_seed is not None else manifest_seed
    if split_seed is None:
        split_seed = 2026
    if args.historical_epoch_check and args.implementation != "cleaned":
        parser.error("--historical-epoch-check is supported only by --implementation cleaned")

    output = args.output / f"split{split_seed}"
    run = output / f"{values['name']}_seed{values['seed']}"
    print(
        json.dumps(
            {
                "implementation": args.implementation,
                "split_seed": split_seed,
                "historical_epoch_check": args.historical_epoch_check,
                "run": str(run),
                "config": values,
            },
            indent=2,
        )
    )
    if not (args.train or args.evaluate):
        print("Inspection only. Add --train or --evaluate to run computations.")
        return

    implementation = load_implementation(args.implementation)
    config = implementation.Config(**values)
    data = implementation.prepare_data(args.data, split_seed=split_seed)
    if args.train:
        options = {}
        if args.implementation == "cleaned":
            options["historical_epoch_check"] = args.historical_epoch_check
        implementation.train_run(data, config, output, args.device, **options)
    if args.evaluate:
        result = implementation.evaluate_frozen(data, run, args.device)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
