"""Independently run saved checkpoints on reconstructed validation/test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[1]


def metric(y, p):
    return {
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)),
        "n": len(y),
    }


def predict(model, features):
    values = []
    with torch.inference_mode():
        for start in range(0, len(features), 4096):
            batch = torch.from_numpy(features[start : start + 4096])
            values.append(model(batch).sigmoid().numpy())
    return np.concatenate(values)


def main():
    sys.path.insert(0, str(REPO))
    import dcn_project as implementation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--addendum", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.data / "ml-1m.zip").is_file():
        parser.error(
            "--data must contain the original GroupLens ml-1m.zip; this audit does not download data"
        )
    torch.set_num_threads(1)
    started = time.monotonic()
    old = args.handoff / "experiments"
    new = args.addendum / "runs"
    runs = [(2026, p.parent) for p in sorted(old.glob("*/runs/*/config.json"))]
    runs += [
        (int(p.parts[-3].removeprefix("split")), p.parent)
        for p in sorted(new.glob("split*/*/config.json"))
    ]
    assert len(runs) == 67, len(runs)
    records, failures = [], []
    for split_seed in [2026, 2027, 2028]:
        data = implementation.prepare_data(args.data, split_seed=split_seed)
        indices = data["splits"]
        assert not set(indices["train"]) & set(indices["valid"])
        assert not set(indices["train"]) & set(indices["test"])
        assert not set(indices["valid"]) & set(indices["test"])
        assert sum(len(v) for v in indices.values()) == len(data["y"])
        print(
            json.dumps(
                {"phase": "data_ready", "split_seed": split_seed, "manifest": data["manifest"]}
            ),
            flush=True,
        )
        for _, run in [item for item in runs if item[0] == split_seed]:
            config = implementation.Config(**json.loads((run / "config.json").read_text()))
            saved_manifest = json.loads((run / "data_manifest.json").read_text())
            assert saved_manifest == data["manifest"], str(run)
            model = implementation.Recommender(data["sizes"], config, data["counts"])
            state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            valid = indices["valid"]
            validation = metric(data["y"][valid], predict(model, data["X"][valid]))
            saved_validation = json.loads((run / "best_validation.json").read_text())
            row = {
                "split_seed": split_seed,
                "name": config.name,
                "seed": config.seed,
                "run": str(run.relative_to(args.handoff))
                if split_seed == 2026
                else str(run.relative_to(args.addendum)),
                "validation": validation,
                "validation_logloss_error": abs(
                    validation["logloss"] - saved_validation["logloss"]
                ),
                "validation_auc_error": abs(validation["auc"] - saved_validation["auc"]),
            }
            if row["validation_logloss_error"] > 5e-6 or row["validation_auc_error"] > 5e-6:
                failures.append({"run": row["run"], "check": "validation_metrics", "record": row})
            if (run / "test_metrics.json").exists():
                test = indices["test"]
                y, p = data["y"][test], predict(model, data["X"][test])
                with np.load(run / "test_predictions.npz", allow_pickle=False) as saved:
                    assert np.array_equal(saved["row_index"], test)
                    assert np.array_equal(saved["y"], y)
                    assert np.array_equal(saved["user_id"], data["X"][test, 0])
                    assert np.array_equal(saved["movie_id"], data["X"][test, 1])
                    row["max_prediction_error"] = float(np.max(np.abs(p - saved["p"])))
                if row["max_prediction_error"] > 5e-6:
                    failures.append(
                        {
                            "run": row["run"],
                            "check": "test_predictions",
                            "error": row["max_prediction_error"],
                        }
                    )
                measured = {"all": metric(y, p)}
                for field, info in data["groups"].items():
                    frequencies = info["freq"][test]
                    for label, mask in [
                        ("rare", frequencies <= info["cutoff"]),
                        ("other", frequencies > info["cutoff"]),
                    ]:
                        measured[f"{field}_{label}"] = metric(y[mask], p[mask])
                saved_metrics = json.loads((run / "test_metrics.json").read_text())
                errors = []
                for group in saved_metrics["groups"]:
                    current = measured[group["group"]]
                    assert current["n"] == group["n"]
                    errors.extend(abs(current[key] - group[key]) for key in ["logloss", "auc"])
                row["test_groups"] = measured
                row["max_test_metric_error"] = max(errors)
                if max(errors) > 5e-6:
                    failures.append(
                        {"run": row["run"], "check": "test_group_metrics", "error": max(errors)}
                    )
            records.append(row)
            print(
                json.dumps(
                    {
                        "phase": "checkpoint_checked",
                        "split_seed": split_seed,
                        "name": config.name,
                        "seed": config.seed,
                        "completed": len(records),
                    }
                ),
                flush=True,
            )
    result = {
        "scope": "CPU inference from saved state_dict; no training rerun",
        "validation_checkpoints": len(records),
        "final_test_checkpoints": sum("test_groups" in row for row in records),
        "tolerance": 5e-6,
        "failures": failures,
        "seconds": time.monotonic() - started,
        "records": records,
    }
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
