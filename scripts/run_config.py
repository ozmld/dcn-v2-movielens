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
        "--implementation", choices=["cleaned", "main", "h3", "h456"], default="cleaned"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", default=None)
    parser.add_argument("--train", action="store_true", help="Start a fresh training run")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a frozen run on test")
    args = parser.parse_args()

    values = json.loads(args.config.read_text(encoding="utf-8"))
    run = args.output / f"{values['name']}_seed{values['seed']}"
    print(
        json.dumps(
            {"implementation": args.implementation, "run": str(run), "config": values}, indent=2
        )
    )
    if not (args.train or args.evaluate):
        print("Inspection only. Add --train or --evaluate to run computations.")
        return

    implementation = load_implementation(args.implementation)
    config = implementation.Config(**values)
    data = implementation.prepare_data(args.data)
    if args.train:
        implementation.train_run(data, config, args.output, args.device)
    if args.evaluate:
        result = implementation.evaluate_frozen(data, run, args.device)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
