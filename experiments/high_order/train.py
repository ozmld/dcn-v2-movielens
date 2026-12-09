"""Fixed-20-epoch high-order experiment; preview by default, test behind all-32 gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

from models import BASE_CONFIG, CASES, EXPECTED_PARAMETERS, ROOT, SEEDS, build_model, core, make_config

sys.path.insert(0, str(ROOT / "experiments/rdrop"))
from cache_io import load_cache, sha256  # noqa: E402 -- reuse the immutable frozen cache schema

MODES = {"lambda0": 0.0, "lambda1": 1.0}
ARTIFACTS = ("best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json")


def sources():
    paths = (ROOT / "dcn_project.py", Path(__file__), Path(__file__).with_name("models.py"),
             ROOT / "experiments/rdrop/cache_io.py", BASE_CONFIG)
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def sym_kl(first, second):
    return (0.5 * (first.sigmoid() - second.sigmoid()) * (first - second)).mean()


def objective(model, x, y, weight):
    first, second = model(torch.cat([x, x])).chunk(2)
    bce = 0.5 * (nn.functional.binary_cross_entropy_with_logits(first, y)
                 + nn.functional.binary_cross_entropy_with_logits(second, y))
    kl = sym_kl(first, second)
    return bce + weight * kl, bce, kl


def validate_protocol(args, data_meta, config):
    protocol = json.loads(args.protocol.read_text())
    if (protocol.get("experiment") != "high_order" or protocol.get("status") != "frozen_before_training"
            or protocol.get("split_seed") != 2026 or protocol.get("training_seeds") != SEEDS
            or protocol.get("modes") != MODES or protocol.get("parameters") != EXPECTED_PARAMETERS):
        raise ValueError("Expected the frozen high_order split2026 design")
    for case, (layers, ranks) in CASES.items():
        if any(protocol["cases"][case][key] != value for key, value in (("cross_layers", layers), ("ranks", ranks))):
            raise ValueError(f"Protocol architecture mismatch: {case}")
    for key, expected in protocol["frozen_config"].items():
        if hasattr(config, key) and getattr(config, key) != expected:
            raise ValueError(f"Frozen hyperparameter mismatch: {key}")
    for relative, expected in protocol.get("frozen_sources", {}).items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Protocol source mismatch: {relative}")
    if data_meta["data_manifest_sha256"] != sha256(BASE_CONFIG.with_name("data_manifest.json")):
        raise ValueError("Prepared cache differs from the frozen split2026 manifest")


def environment(device):
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                device=str(device), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
                precision="float32", amp=False, tf32=False, source_sha256=sources())


def train(data, data_meta, args, config, protocol_hash):
    run = args.output
    run.mkdir(parents=True, exist_ok=False)
    core.seed_all(config.seed)
    core.write_json(run / "config.json", asdict(config))
    shutil.copyfile(args.data_root / "data_manifest.json", run / "data_manifest.json")
    shutil.copyfile(args.data_root / "cache_metadata.json", run / "cache_metadata.json")
    if args.protocol:
        shutil.copyfile(args.protocol, run / "protocol.json")
    core.write_json(run / "environment.json", environment(args.device))
    metadata = dict(status="running", stage="train", experiment="high_order", case=args.case,
                    mode=args.mode, seed=args.seed, split_seed=data["manifest"]["split_seed"],
                    protocol_sha256=protocol_hash, data_manifest_sha256=data_meta["data_manifest_sha256"],
                    source_sha256=sources(), smoke_only=args.smoke,
                    objective="mean_two_view_BCE_plus_lambda_mean_symmetric_Bernoulli_KL",
                    rdrop_lambda=MODES[args.mode], original_batch_size=128,
                    stochastic_views_per_batch=2, optimizer_steps_per_batch=1,
                    checkpoint_selection="best EMA validation BCE with min_delta=1e-5; all 20 epochs",
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    core.write_json(run / "metadata.json", metadata)
    if args.smoke:
        (run / "SMOKE_ONLY").write_text("Synthetic/subset verification; never an experiment result.\n")
    model = build_model(data["sizes"], config, data["counts"], args.case).to(args.device)
    parameters = sum(p.numel() for p in model.parameters())
    if not args.smoke and parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"Parameter budget mismatch: {parameters}")
    ema = core.ModelEMA(model, config.ema_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    batches = core.loader(data, "train", config, True, device=args.device)
    valid_batches = core.loader(data, "valid", config, device=args.device)
    history, best = [], math.inf
    core.sync(args.device)
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total, count = np.zeros(3, dtype=np.float64), 0
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, bce, kl = objective(model, x, y, MODES[args.mode])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training objective")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += np.array([loss.item(), bce.item(), kl.item()]) * len(y)
            count += len(y)
        labels, probabilities = core.predict(ema.model, valid_batches, args.device)
        validation = core.metrics(labels, probabilities)
        if not math.isfinite(validation["logloss"]):
            raise RuntimeError("Non-finite validation BCE")
        raw_y, raw_p = core.predict(model, valid_batches, args.device)
        row = dict(epoch=epoch, train_objective=float(total[0] / count), train_bce=float(total[1] / count),
                   train_symkl=float(total[2] / count), valid_logloss=validation["logloss"],
                   valid_auc=validation["auc"], raw_valid_logloss=core.metrics(raw_y, raw_p)["logloss"],
                   ema_steps=ema.steps)
        history.append(row)
        core.pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(json.dumps({"case": args.case, "mode": args.mode, "seed": args.seed, **row}), flush=True)
        if validation["logloss"] < best - config.min_delta:
            best = validation["logloss"]
            torch.save(ema.model.state_dict(), run / "best.pt")
            torch.save(model.state_dict(), run / "best_raw.pt")
            core.write_json(run / "best_validation.json", dict(epoch=epoch, validation_bce=best, **validation))
    core.sync(args.device)
    summary = dict(case=args.case, mode=args.mode, seed=args.seed, smoke_only=args.smoke,
                   parameters=parameters, epochs=len(history), optimizer_steps=ema.steps,
                   best_valid_logloss=best, train_seconds=time.perf_counter() - start,
                   peak_vram_mb=torch.cuda.max_memory_allocated(args.device) / 2**20 if str(args.device).startswith("cuda") else None,
                   run=str(run.resolve()))
    core.write_json(run / "summary.json", summary)
    metadata.update(status="complete", parameters=parameters, epochs=len(history),
                    finished_at_utc=datetime.now(timezone.utc).isoformat(),
                    artifact_sha256={name: sha256(run / name) for name in ARTIFACTS})
    core.write_json(run / "metadata.json", metadata)
    (run / "SUCCESS").write_text("All prescribed training epochs completed; no test inference.\n")
    return summary


def validate_evaluation_gate(args, protocol_hash, data_hash):
    gate_path = args.evaluation_manifest.resolve()
    gate = json.loads(gate_path.read_text())
    expected = dict(schema_version=1, status="authorized", experiment="high_order",
                    protocol_sha256=protocol_hash, split_seed=2026, training_seeds=SEEDS)
    if any(gate.get(key) != value for key, value in expected.items()):
        raise ValueError("Invalid all-32 evaluation authorization")
    evidence = gate.get("run_evidence", [])
    identities = {(item["case"], item["mode"], item["seed"]) for item in evidence}
    if len(evidence) != 32 or identities != {(case, mode, seed) for case in CASES for mode in MODES for seed in SEEDS}:
        raise ValueError("Authorization must freeze all 32 distinct training runs")
    authorized = datetime.fromisoformat(gate["authorized_at_utc"])
    if authorized.tzinfo is None or authorized > datetime.now(timezone.utc):
        raise ValueError("Authorization must have a valid past UTC timestamp")
    own = None
    for item in evidence:
        relative = f"runs/{item['case']}_{item['mode']}_seed{item['seed']}"
        if item["relative_run"] != relative:
            raise ValueError("Unexpected authorized run path")
        run = gate_path.parent / relative
        metadata = json.loads((run / "metadata.json").read_text())
        if any(metadata.get(key) != item[key] for key in ("case", "mode", "seed")):
            raise ValueError("Authorized evidence and training identity disagree")
        if not (run / "SUCCESS").is_file() or metadata.get("status") != "complete" or metadata.get("stage") != "train":
            raise ValueError("Authorization contains incomplete training")
        if not args.smoke and (metadata.get("smoke_only") or metadata.get("epochs") != 20
                               or metadata.get("parameters") != EXPECTED_PARAMETERS):
            raise ValueError("Real authorization requires all 20 epochs and the exact parameter budget")
        for filename, key in (("metadata.json", "metadata_sha256"), ("best.pt", "checkpoint_sha256"), ("data_manifest.json", "data_manifest_sha256")):
            if sha256(run / filename) != item[key]:
                raise ValueError(f"Authorized artifact changed: {run}/{filename}")
        if item["data_manifest_sha256"] != data_hash or metadata["protocol_sha256"] != protocol_hash:
            raise ValueError("Authorized source/data protocol changed")
        if metadata["source_sha256"] != sources() or datetime.fromisoformat(metadata["finished_at_utc"]) > authorized:
            raise ValueError("Training source differs or authorization predates completion")
        if (item["case"], item["mode"], item["seed"]) == (args.case, args.mode, args.seed):
            own = run.resolve()
    if own != args.output.resolve():
        raise ValueError("Requested run is outside the frozen authorization")
    return gate


def evaluate(data, data_meta, args, protocol_hash):
    validate_evaluation_gate(args, protocol_hash, data_meta["data_manifest_sha256"])
    run = args.output
    if any((run / name).exists() for name in ("test_metrics.json", "test_predictions.npz", "test_metadata.json", "TEST_SUCCESS")):
        raise FileExistsError("Existing test outputs are never overwritten")
    metadata = json.loads((run / "metadata.json").read_text())
    for filename, digest in metadata["artifact_sha256"].items():
        if sha256(run / filename) != digest:
            raise ValueError(f"Committed training artifact changed: {filename}")
    config = core.Config(**json.loads((run / "config.json").read_text()))
    model = build_model(data["sizes"], config, data["counts"], args.case).to(args.device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=args.device, weights_only=True))
    labels, probabilities = core.predict(model, core.loader(data, "test", config, device=args.device), args.device)
    indices = data["splits"]["test"]
    rows = [dict(group="all", **core.metrics(labels, probabilities))]
    for field, info in data["groups"].items():
        frequency = info["freq"][indices]
        for label, mask in (("rare", frequency <= info["cutoff"]), ("other", frequency > info["cutoff"])):
            if mask.any():
                rows.append(dict(group=f"{field}_{label}", **core.metrics(labels[mask], probabilities[mask])))
    np.savez_compressed(run / "test_predictions.npz", row_index=indices, y=labels, p=probabilities,
                        user_id=data["X"][indices, 0], movie_id=data["X"][indices, 1])
    result = dict(name=config.name, case=args.case, mode=args.mode, seed=args.seed, groups=rows)
    core.write_json(run / "test_metrics.json", result)
    core.write_json(run / "test_metadata.json", dict(status="complete", stage="evaluate", case=args.case,
                    mode=args.mode, seed=args.seed, protocol_sha256=protocol_hash,
                    data_manifest_sha256=data_meta["data_manifest_sha256"],
                    evaluation_manifest_sha256=sha256(args.evaluation_manifest),
                    checkpoint_sha256=sha256(run / "best.pt"), predictions_sha256=sha256(run / "test_predictions.npz"),
                    test_metrics_sha256=sha256(run / "test_metrics.json"),
                    evaluated_at_utc=datetime.now(timezone.utc).isoformat(), smoke_only=args.smoke))
    (run / "TEST_SUCCESS").write_text("Frozen all-32-authorized test evaluation complete.\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dry-run", "train", "evaluate"), default="dry-run")
    parser.add_argument("--case", choices=CASES, default="full2")
    parser.add_argument("--mode", choices=MODES, default="lambda0")
    parser.add_argument("--seed", type=int, default=47)
    for name in ("data-root", "output", "protocol", "evaluation-manifest"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default=core.device_auto())
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="One epoch on an explicitly smoke-only cache <=1000 rows")
    args = parser.parse_args(argv)
    config = make_config(args.case, args.mode, args.seed, args.smoke)
    if args.stage == "dry-run":
        print(json.dumps(dict(stage="dry-run", case=args.case, mode=args.mode, config=asdict(config),
                              source_sha256=sources(), test_requires_all_32_gate=True), indent=2))
        return
    if args.output is None or args.data_root is None or (not args.smoke and args.protocol is None):
        parser.error("Explicit stages require --output --data-root and a real experiment requires --protocol")
    if args.cpu_threads < 1 or args.seed not in SEEDS:
        parser.error("Positive --cpu-threads and a frozen fresh seed 47..50 are required")
    if args.stage == "evaluate" and args.evaluation_manifest is None:
        parser.error("Test evaluation requires --evaluation-manifest authorizing all 32 completed runs")
    torch.set_num_threads(args.cpu_threads)
    if str(args.device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(args.device)
    protocol_hash = sha256(args.protocol) if args.protocol else "SMOKE_ONLY"
    data, data_meta = load_cache(args.data_root, core_sha256=sha256(ROOT / "dcn_project.py"))
    if bool(data["manifest"].get("smoke_only")) != args.smoke or (args.smoke and len(data["y"]) > 1000):
        parser.error("--smoke must match the cache flag and smoke is restricted to <=1000 total rows")
    if not args.smoke:
        validate_protocol(args, data_meta, config)
    if args.stage == "train":
        result = train(data, data_meta, args, config, protocol_hash)
    else:
        result = evaluate(data, data_meta, args, protocol_hash)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
