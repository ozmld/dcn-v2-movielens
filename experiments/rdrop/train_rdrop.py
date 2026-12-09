"""DCN V2 + EMA R-Drop experiment. Default action is a read-only dry run."""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cache_io import load_cache, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dcn_project as core  # noqa: E402 -- script lives two levels below the frozen core

MODES = {"single": 0.0, "double0": 0.0, "rdrop0.5": 0.5, "rdrop1.0": 1.0}
BASE_CONFIG = ROOT / "configs/dropout_ema/split2026/element_0.1_ema_seed42/config.json"


def sym_kl_bernoulli(first, second):
    """Mean 0.5*(KL(Ber(p)||Ber(q)) + KL(Ber(q)||Ber(p)))."""
    return (0.5 * (first.sigmoid() - second.sigmoid()) * (first - second)).mean()


def objective(model, x, y, mode):
    if mode == "single":
        bce = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        kl = bce.new_zeros(())
    else:
        first, second = model(torch.cat([x, x], dim=0)).chunk(2)
        bce = 0.5 * (
            nn.functional.binary_cross_entropy_with_logits(first, y)
            + nn.functional.binary_cross_entropy_with_logits(second, y)
        )
        kl = sym_kl_bernoulli(first, second)
    return bce + MODES[mode] * kl, bce, kl


def load_config(mode, seed, smoke=False):
    config = core.Config(**json.loads(BASE_CONFIG.read_text()))
    required = dict(model="dcn_v2", embedding_dim=30, hidden=[128, 64], cross_layers=2,
                    ranks=None, dropout_kind="element", dropout_p=0.1, frequency_l2=0.0,
                    lr=0.001, weight_decay=1e-5, batch_size=128, max_epochs=20,
                    patience=3, min_delta=1e-5, ema_decay=0.9999)
    for key, value in required.items():
        if getattr(config, key) != value:
            raise ValueError(f"Frozen baseline configuration drift: {key}")
    return replace(config, name=f"element_0.1_ema_{mode}", seed=seed, max_epochs=1 if smoke else 20)


def validate_selection(path, protocol_hash, mode, split_seed):
    selection = json.loads(Path(path).read_text())
    if (selection.get("schema_version") != 1 or selection.get("status") != "selected"
            or selection.get("protocol_sha256") != protocol_hash
            or selection.get("split_seed") != split_seed
            or selection.get("stage") != "A"
            or selection.get("selection_metric") != "mean_validation_bce"
            or selection.get("training_seeds") != [42, 43]):
        raise ValueError("Invalid, incomplete, or incompatible lambda selection manifest")
    winner = selection.get("winner_mode")
    if winner not in {"rdrop0.5", "rdrop1.0"} or selection.get("winner_lambda") != MODES[winner]:
        raise ValueError("Invalid selected R-Drop lambda")
    if mode.startswith("rdrop") and mode != winner:
        raise ValueError("Only the validation-selected R-Drop lambda may enter Stage B")
    return selection


def validate_protocol(path, config, manifest_hash):
    protocol = json.loads(path.read_text())
    if protocol.get("status") != "frozen_before_training" or protocol.get("split_seed") != 2026:
        raise ValueError("An explicit frozen split2026 protocol is required")
    for relative, expected in protocol["frozen_sources"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    for key, value in protocol["frozen_config"].items():
        if hasattr(config, key) and getattr(config, key) != value:
            raise ValueError(f"Protocol/config mismatch: {key}")
    if manifest_hash != protocol["frozen_sources"][str(BASE_CONFIG.with_name("data_manifest.json").relative_to(ROOT))]:
        raise ValueError("Cache does not reproduce the frozen data manifest")


def environment(device):
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                platform=platform.platform(), device=str(device),
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
                core_sha256=sha256(ROOT / "dcn_project.py"),
                runner_sha256=sha256(__file__), tf32=False, precision="float32")


def train(data, cache_metadata, args, config, protocol_hash):
    run = args.output
    run.mkdir(parents=True, exist_ok=False)
    core.seed_all(config.seed)
    if str(args.device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(args.device)
    core.write_json(run / "config.json", asdict(config))
    shutil.copyfile(args.data_root / "data_manifest.json", run / "data_manifest.json")
    shutil.copyfile(args.data_root / "cache_metadata.json", run / "cache_metadata.json")
    if args.protocol:
        shutil.copyfile(args.protocol, run / "protocol.json")
    if args.selection_manifest:
        shutil.copyfile(args.selection_manifest, run / "selection_manifest.json")
    core.write_json(run / "environment.json", environment(args.device))
    metadata = dict(status="running", stage="train", experiment_stage="B" if args.selection_manifest else "A",
                    mode=args.mode, seed=args.seed, split_seed=data["manifest"]["split_seed"],
                    protocol_sha256=protocol_hash, data_manifest_sha256=cache_metadata["data_manifest_sha256"],
                    smoke_only=args.smoke, objective="mean_bce_plus_lambda_mean_symmetric_bernoulli_kl",
                    rdrop_lambda=MODES[args.mode], original_batch_size=128,
                    forwards_per_batch=1 if args.mode == "single" else 2,
                    optimizer_steps_per_batch=1, selection="EMA validation BCE",
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    core.write_json(run / "metadata.json", metadata)
    if args.smoke:
        (run / "SMOKE_ONLY").write_text("Synthetic/subset verification; not an experiment result.\n")
    model = core.Recommender(data["sizes"], config, data["counts"]).to(args.device)
    ema = core.ModelEMA(model, config.ema_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    train_batches = core.loader(data, "train", config, True, device=args.device)
    valid_batches = core.loader(data, "valid", config, device=args.device)
    history, best, bad = [], math.inf, 0
    core.sync(args.device)
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        totals = np.zeros(3, dtype=np.float64)
        sample_count = 0
        for x, y in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss, bce, kl = objective(model, x, y, args.mode)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training objective")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            totals += np.array([loss.item(), bce.item(), kl.item()]) * len(y)
            sample_count += len(y)
        labels, probabilities = core.predict(ema.model, valid_batches, args.device)
        validation = core.metrics(labels, probabilities)
        raw_labels, raw_probabilities = core.predict(model, valid_batches, args.device)
        row = dict(epoch=epoch, train_objective=float(totals[0] / sample_count),
                   train_bce=float(totals[1] / sample_count), train_symkl=float(totals[2] / sample_count),
                   valid_logloss=validation["logloss"], valid_auc=validation["auc"],
                   raw_valid_logloss=core.metrics(raw_labels, raw_probabilities)["logloss"], ema_steps=ema.steps)
        history.append(row)
        core.pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(json.dumps({"mode": args.mode, "seed": args.seed, **row}), flush=True)
        if validation["logloss"] < best - config.min_delta:
            best, bad = validation["logloss"], 0
            torch.save(ema.model.state_dict(), run / "best.pt")
            torch.save(model.state_dict(), run / "best_raw.pt")
            core.write_json(run / "best_validation.json", dict(epoch=epoch, validation_bce=best, **validation))
        else:
            bad += 1
        if bad >= config.patience:
            break
    core.sync(args.device)
    summary = dict(name=config.name, mode=args.mode, seed=args.seed, smoke_only=args.smoke,
                   best_valid_logloss=best, epochs=len(history), optimizer_steps=ema.steps,
                   train_seconds=time.perf_counter() - start,
                   parameters=sum(parameter.numel() for parameter in model.parameters()),
                   peak_vram_mb=torch.cuda.max_memory_allocated(args.device) / 2**20 if str(args.device).startswith("cuda") else None,
                   run=str(run.resolve()))
    core.write_json(run / "summary.json", summary)
    metadata.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                    best_checkpoint_sha256=sha256(run / "best.pt"),
                    artifact_sha256={filename: sha256(run / filename) for filename in
                                     ("best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json")})
    core.write_json(run / "metadata.json", metadata)
    (run / "SUCCESS").write_text("Training complete; test was not evaluated.\n")
    return summary


def evaluate(data, cache_metadata, args, protocol_hash):
    run = args.output
    if not (run / "SUCCESS").is_file():
        raise ValueError("Evaluation requires a completed training run")
    metadata = json.loads((run / "metadata.json").read_text())
    expected = dict(status="complete", stage="train", experiment_stage="B", mode=args.mode, seed=args.seed,
                    protocol_sha256=protocol_hash, data_manifest_sha256=cache_metadata["data_manifest_sha256"])
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Training metadata does not match the requested frozen Stage B run")
    if sha256(run / "best.pt") != metadata["best_checkpoint_sha256"]:
        raise ValueError("Best checkpoint changed after training")
    if sha256(run / "selection_manifest.json") != sha256(args.selection_manifest):
        raise ValueError("Selection manifest changed since training")
    if any((run / filename).exists() for filename in ("test_metrics.json", "test_predictions.npz", "TEST_SUCCESS")):
        raise FileExistsError("Test artifacts already exist; evaluation never overwrites or reuses them")
    result = core.evaluate_frozen(data, run, args.device)
    core.write_json(run / "test_metadata.json", dict(stage="evaluate", status="complete", mode=args.mode,
                    seed=args.seed, smoke_only=args.smoke, protocol_sha256=protocol_hash,
                    selection_manifest_sha256=sha256(args.selection_manifest),
                    checkpoint_sha256=metadata["best_checkpoint_sha256"],
                    predictions_sha256=sha256(run / "test_predictions.npz"),
                    evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
                    data_manifest_sha256=cache_metadata["data_manifest_sha256"]))
    (run / "TEST_SUCCESS").write_text("Frozen selected-checkpoint test evaluation complete.\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage", choices=["dry-run", "train", "evaluate"], default="dry-run")
    action.add_argument("--train", action="store_const", const="train", dest="stage")
    action.add_argument("--evaluate", action="store_const", const="evaluate", dest="stage")
    parser.add_argument("--mode", choices=MODES, default="rdrop0.5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, help="Immutable cache produced once by prepare_cache.py")
    parser.add_argument("--output", type=Path, help="Exact new run directory; existing directory for evaluate")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--device", default=core.device_auto())
    parser.add_argument("--smoke", action="store_true", help="One epoch on an explicitly smoke-only cache <=1000 rows")
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args(argv)
    config = load_config(args.mode, args.seed, args.smoke)
    if args.stage == "dry-run":
        print(json.dumps(dict(stage="dry-run", mode=args.mode, lambda_=MODES[args.mode],
                              config=asdict(config), output=str(args.output),
                              next="Explicit --stage train reads cache and creates a new run; test requires separate --stage evaluate."), indent=2))
        return
    if args.output is None or args.data_root is None:
        parser.error("--output and --data-root are required for an explicit stage")
    if not args.smoke and args.protocol is None:
        parser.error("Real experiments require the frozen --protocol")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    protocol_hash = sha256(args.protocol) if args.protocol else "SMOKE_ONLY"
    data, cache_metadata = load_cache(args.data_root, core_sha256=sha256(ROOT / "dcn_project.py"))
    if bool(data["manifest"].get("smoke_only")) != args.smoke:
        parser.error("--smoke must exactly match the prepared cache smoke_only flag")
    if args.smoke and len(data["y"]) > 1000:
        parser.error("Smoke training cannot exceed 1000 total rows")
    if not args.smoke and data["manifest"]["split_seed"] != 2026:
        parser.error("This protocol is frozen to split_seed=2026")
    if not args.smoke:
        validate_protocol(args.protocol, config, cache_metadata["data_manifest_sha256"])
        permitted_seeds = [44, 45, 46] if args.selection_manifest else [42, 43]
        if args.seed not in permitted_seeds:
            parser.error(f"Seed {args.seed} is outside this stage's frozen seeds {permitted_seeds}")
    if args.selection_manifest:
        validate_selection(args.selection_manifest, protocol_hash, args.mode, data["manifest"]["split_seed"])
    if args.stage == "evaluate" and not args.selection_manifest:
        parser.error("Test evaluation requires a frozen --selection-manifest")
    if args.stage == "train":
        result = train(data, cache_metadata, args, config, protocol_hash)
    else:
        result = evaluate(data, cache_metadata, args, protocol_hash)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
