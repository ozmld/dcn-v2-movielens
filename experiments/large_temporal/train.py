"""Fixed-10-epoch temporal validation. Test requires all 18 completed frozen runs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
from torch import nn

from cache import FORMAT, load_cache, sha256
from models import BASE_CONFIG, CASES, EXPECTED_PARAMETERS, ROOT, SEEDS, build_model, core, make_config

MODES = {"lambda0": 0.0, "lambda1": 1.0}
ARTIFACTS = ("best.pt", "config.json", "data_manifest.json", "best_validation.json", "history.csv", "summary.json")


def sources():
    paths = (ROOT / "dcn_project.py", BASE_CONFIG, ROOT / "experiments/high_order/models.py",
             Path(__file__), Path(__file__).with_name("models.py"), Path(__file__).with_name("cache.py"))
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
    expected = dict(experiment="large_temporal", status="frozen_before_training", training_seeds=SEEDS,
                    modes=MODES, parameters=EXPECTED_PARAMETERS, data_format=FORMAT,
                    arrays_sha256=data_meta["arrays_sha256"], data_manifest_sha256=data_meta["data_manifest_sha256"])
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the frozen external ML32M temporal design and data hashes")
    for filename, key in (("cache_metadata.json", "cache_metadata_sha256"), ("vocab.json", "vocab_sha256")):
        if sha256(args.data_root / filename) != protocol[key]:
            raise ValueError(f"Protocol cache provenance changed: {filename}")
    for case, (layers, ranks) in CASES.items():
        if any(protocol["cases"][case][key] != value for key, value in (("cross_layers", layers), ("ranks", ranks))):
            raise ValueError(f"Protocol architecture mismatch: {case}")
    for key, expected_value in protocol["frozen_config"].items():
        if hasattr(config, key) and getattr(config, key) != expected_value:
            raise ValueError(f"Frozen hyperparameter mismatch: {key}")
    for relative, expected_hash in protocol["frozen_sources"].items():
        if sha256(ROOT / relative) != expected_hash:
            raise ValueError(f"Frozen source changed: {relative}")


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
    for name in ("data_manifest.json", "cache_metadata.json"):
        shutil.copyfile(args.data_root / name, run / name)
    if args.protocol:
        shutil.copyfile(args.protocol, run / "protocol.json")
    core.write_json(run / "environment.json", environment(args.device))
    metadata = dict(status="running", stage="train", experiment="large_temporal", case=args.case,
                    mode=args.mode, seed=args.seed, data_format=FORMAT, protocol_sha256=protocol_hash,
                    data_manifest_sha256=data_meta["data_manifest_sha256"], arrays_sha256=data_meta["arrays_sha256"],
                    source_sha256=sources(), smoke_only=args.smoke,
                    objective="mean_two_view_BCE_plus_lambda_mean_symmetric_Bernoulli_KL",
                    rdrop_lambda=MODES[args.mode], original_batch_size=2048, stochastic_views_per_batch=2,
                    optimizer_steps_per_batch=1, bootstrap_user_id="raw_user_id",
                    checkpoint_selection="best EMA validation BCE with min_delta=1e-5; all 10 epochs",
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    core.write_json(run / "metadata.json", metadata)
    if args.smoke:
        (run / "SMOKE_ONLY").write_text("Synthetic adapter verification; never a scientific result.\n")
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
                   valid_auc=validation["auc"], raw_valid_logloss=core.metrics(raw_y, raw_p)["logloss"], ema_steps=ema.steps)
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


def validate_evaluation_gate(args, protocol_hash, data_meta):
    path = args.evaluation_manifest.resolve()
    gate = json.loads(path.read_text())
    expected = dict(schema_version=1, status="authorized", experiment="large_temporal", training_seeds=SEEDS,
                    protocol_sha256=protocol_hash, data_manifest_sha256=data_meta["data_manifest_sha256"],
                    arrays_sha256=data_meta["arrays_sha256"])
    if any(gate.get(key) != value for key, value in expected.items()):
        raise ValueError("Invalid all-18 temporal evaluation authorization")
    evidence = gate.get("run_evidence", [])
    if len(evidence) != 18 or {(item["case"], item["mode"], item["seed"]) for item in evidence} != {
            (case, mode, seed) for case in CASES for mode in MODES for seed in SEEDS}:
        raise ValueError("Authorization must freeze all 18 distinct training runs")
    authorized = datetime.fromisoformat(gate["authorized_at_utc"])
    if authorized.tzinfo is None or authorized > datetime.now(timezone.utc):
        raise ValueError("Authorization must have a valid past UTC timestamp")
    own, source_hashes = None, sources()
    for item in evidence:
        relative = f"runs/{item['case']}_{item['mode']}_seed{item['seed']}"
        if item["relative_run"] != relative:
            raise ValueError("Unexpected authorized run path")
        run = path.parent / relative
        metadata = json.loads((run / "metadata.json").read_text())
        if any(metadata.get(key) != item[key] for key in ("case", "mode", "seed")):
            raise ValueError("Authorization evidence and training identity disagree")
        if not (run / "SUCCESS").is_file() or metadata.get("status") != "complete" or metadata.get("stage") != "train":
            raise ValueError("Authorization contains incomplete training")
        if not args.smoke and (metadata.get("smoke_only") or metadata.get("epochs") != 10
                               or metadata.get("parameters") != EXPECTED_PARAMETERS):
            raise ValueError("Real authorization requires all 10 epochs and exact parameter budget")
        for filename, key in (("metadata.json", "metadata_sha256"), ("best.pt", "checkpoint_sha256"), ("data_manifest.json", "data_manifest_sha256")):
            if sha256(run / filename) != item[key]:
                raise ValueError(f"Authorized artifact changed: {run}/{filename}")
        if metadata["protocol_sha256"] != protocol_hash or metadata["arrays_sha256"] != data_meta["arrays_sha256"] or item["data_manifest_sha256"] != data_meta["data_manifest_sha256"]:
            raise ValueError("Authorized data/protocol differs from the prepared cache")
        if metadata["source_sha256"] != source_hashes or datetime.fromisoformat(metadata["finished_at_utc"]) > authorized:
            raise ValueError("Source changed or authorization predates training completion")
        if (item["case"], item["mode"], item["seed"]) == (args.case, args.mode, args.seed):
            own = run.resolve()
    if own != args.output.resolve():
        raise ValueError("Requested run is outside the frozen all-18 authorization")
    return gate


def point_metrics(data, indices, labels, probabilities):
    cold_user, cold_movie = data["cold_user"][indices], data["cold_movie"][indices]
    masks = {"all": np.ones(len(indices), dtype=bool), "user_warm": ~cold_user, "user_cold": cold_user,
             "movie_warm": ~cold_movie, "movie_cold": cold_movie, "both_warm": ~cold_user & ~cold_movie,
             "both_cold": cold_user & cold_movie, "warm_user_cold_movie": ~cold_user & cold_movie,
             "cold_user_warm_movie": cold_user & ~cold_movie}
    return [dict(group=name, **(core.metrics(labels[mask], probabilities[mask]) if mask.any()
                                else dict(logloss=None, auc=None, n=0))) for name, mask in masks.items()]


def evaluate(data, data_meta, args, protocol_hash):
    validate_evaluation_gate(args, protocol_hash, data_meta)
    run = args.output
    if any((run / name).exists() for name in ("test_metrics.json", "test_predictions.npz", "test_metadata.json", "TEST_SUCCESS")):
        raise FileExistsError("Existing test outputs are never overwritten")
    metadata = json.loads((run / "metadata.json").read_text())
    for filename, expected_hash in metadata["artifact_sha256"].items():
        if sha256(run / filename) != expected_hash:
            raise ValueError(f"Committed training artifact changed: {filename}")
    config = core.Config(**json.loads((run / "config.json").read_text()))
    model = build_model(data["sizes"], config, data["counts"], args.case).to(args.device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=args.device, weights_only=True))
    labels, probabilities = core.predict(model, core.loader(data, "test", config, device=args.device), args.device)
    indices = data["splits"]["test"]
    rows = point_metrics(data, indices, labels, probabilities)
    raw_user, raw_movie = data["raw_user_id"][indices], data["raw_movie_id"][indices]
    np.savez_compressed(run / "test_predictions.npz", row_index=indices, y=labels, p=probabilities,
                        user_id=raw_user, raw_user_id=raw_user, movie_id=raw_movie, raw_movie_id=raw_movie,
                        source_row=data["source_row"][indices], timestamp=data["timestamp"][indices],
                        cold_user=data["cold_user"][indices], cold_movie=data["cold_movie"][indices])
    result = dict(name=config.name, case=args.case, mode=args.mode, seed=args.seed, groups=rows)
    core.write_json(run / "test_metrics.json", result)
    core.write_json(run / "test_metadata.json", dict(status="complete", stage="evaluate", case=args.case,
                    mode=args.mode, seed=args.seed, protocol_sha256=protocol_hash, data_format=FORMAT,
                    data_manifest_sha256=data_meta["data_manifest_sha256"], arrays_sha256=data_meta["arrays_sha256"],
                    evaluation_manifest_sha256=sha256(args.evaluation_manifest), checkpoint_sha256=sha256(run / "best.pt"),
                    predictions_sha256=sha256(run / "test_predictions.npz"), test_metrics_sha256=sha256(run / "test_metrics.json"),
                    bootstrap_user_id="raw_user_id", raw_id_bootstrap_required=True,
                    evaluated_at_utc=datetime.now(timezone.utc).isoformat(), smoke_only=args.smoke))
    (run / "TEST_SUCCESS").write_text("Frozen all-18-authorized temporal test complete; raw bootstrap IDs preserved.\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dry-run", "train", "evaluate"), default="dry-run")
    parser.add_argument("--case", choices=CASES, default="full2")
    parser.add_argument("--mode", choices=MODES, default="lambda0")
    parser.add_argument("--seed", type=int, default=51)
    for name in ("data-root", "output", "protocol", "evaluation-manifest"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default=core.device_auto())
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="One epoch on an explicitly synthetic cache <=1000 rows")
    args = parser.parse_args(argv)
    config = make_config(args.case, args.mode, args.seed, args.smoke)
    if args.stage == "dry-run":
        print(json.dumps(dict(stage="dry-run", case=args.case, mode=args.mode, config=asdict(config),
                              source_sha256=sources(), data_format=FORMAT, test_requires_all_18_gate=True), indent=2))
        return
    if args.output is None or args.data_root is None or (not args.smoke and args.protocol is None):
        parser.error("Explicit stages require --output --data-root and real experiments require --protocol")
    if args.seed not in SEEDS or args.cpu_threads < 1:
        parser.error("Frozen fresh seed 51..53 and positive CPU thread count required")
    if args.stage == "evaluate" and args.evaluation_manifest is None:
        parser.error("Test evaluation requires all-18 --evaluation-manifest")
    torch.set_num_threads(args.cpu_threads)
    if str(args.device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(args.device)
    protocol_hash = sha256(args.protocol) if args.protocol else "SMOKE_ONLY"
    data, data_meta = load_cache(args.data_root, allow_smoke=args.smoke)
    if not args.smoke:
        validate_protocol(args, data_meta, config)
    if args.stage == "train":
        result = train(data, data_meta, args, config, protocol_hash)
    else:
        result = evaluate(data, data_meta, args, protocol_hash)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
