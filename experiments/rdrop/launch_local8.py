"""Eight independent one-GPU R-Drop workers; preview by default, opt in --train."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from analyze import PROTOCOL, conditions, read_json, run_path, sha256, verify_run, verify_selection, write_new_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def gpu_tokens(requested=None, visible=None, expected_count=8):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    allowed = [item.strip() for item in visible.split(",")] if visible is not None else None
    tokens = [item.strip() for item in requested.split(",")] if requested else (allowed if allowed is not None else [str(i) for i in range(expected_count)])
    if len(tokens) != expected_count or len(set(tokens)) != expected_count or any(not item or item == "-1" for item in tokens):
        raise ValueError(f"Exactly {expected_count} distinct visible GPU IDs/UUIDs are required on this node")
    if allowed is not None and not set(tokens).issubset(allowed):
        raise ValueError("--gpus must be a subset of inherited CUDA_VISIBLE_DEVICES tokens (physical IDs/UUIDs)")
    return tokens


def verify_sources(protocol, repo):
    for relative, expected in protocol["frozen_sources"].items():
        if sha256(repo / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}; create a new protocol before any run")


def prepare_cache(args, preview):
    if args.data_root.exists():
        for name in ("arrays.npz", "data_manifest.json", "cache_metadata.json", "SUCCESS"):
            if not (args.data_root / name).is_file():
                raise ValueError(f"Partial cache is never overwritten: {args.data_root}/{name}")
        manifest = read_json(args.data_root / "data_manifest.json")
        if manifest.get("split_seed") != 2026 or manifest.get("smoke_only"):
            raise ValueError("The real experiment requires the frozen full split2026 cache")
        cache_meta = read_json(args.data_root / "cache_metadata.json")
        for name, key in (("arrays.npz", "arrays_sha256"), ("data_manifest.json", "data_manifest_sha256")):
            if cache_meta.get(key) != sha256(args.data_root / name):
                raise ValueError(f"Changed prepared cache artifact: {name}")
        if cache_meta.get("core_sha256") != sha256(REPO / "dcn_project.py"):
            raise ValueError("Prepared cache core hash mismatch")
        expected = read_json(args.protocol)["frozen_sources"]["configs/dropout_ema/split2026/element_0.1_ema_seed42/data_manifest.json"]
        if sha256(args.data_root / "data_manifest.json") != expected:
            raise ValueError("Cache manifest differs from the frozen incumbent split2026 manifest")
        return
    if args.node_count > 1 and not preview:
        raise ValueError("Multi-node launch requires a cache prepared once by the coordinator before either node starts")
    if args.source_root is None:
        raise ValueError("Cache missing: supply --source-root to prepare it once serially")
    command = [sys.executable, str(HERE / "prepare_cache.py"), "--source-root", str(args.source_root), "--output", str(args.data_root), "--split-seed", "2026"]
    if preview:
        print("PREPARE ONCE (before all workers):", shlex.join(command))
    else:
        subprocess.run(command, cwd=REPO, check=True)
        prepare_cache(args, preview=True)


def build_jobs(args, protocol, selection, tokens):
    jobs = []
    action = "evaluate" if args.evaluate else "train"
    for mode in conditions(protocol, args.phase, selection):
        for seed in protocol[f"stage_{args.phase.lower()}"]["seeds"]:
            run = run_path(args.output_root, args.phase, mode, seed)
            command = [sys.executable, str(HERE / "train_rdrop.py"), "--stage", action, "--data-root", str(args.data_root), "--output", str(run), "--mode", mode, "--seed", str(seed), "--device", "cuda", "--protocol", str(args.protocol), "--cpu-threads", str(args.cpu_threads)]
            if args.phase == "B":
                command += ["--selection-manifest", str(args.selection_manifest)]
            global_index = len(jobs)
            slot = global_index % 8
            owner, local_gpu = divmod(slot, 8 // args.node_count)
            jobs.append({"global_index": global_index, "slot": slot, "owner": owner, "local_gpu": local_gpu, "mode": mode, "seed": seed, "run": str(run), "command": command, "gpu": tokens[local_gpu]})
    return jobs


def verify_test(run, args):
    run = Path(run)
    if not (run / "TEST_SUCCESS").is_file():
        raise ValueError(f"Incomplete test evaluation cannot be resumed: {run}")
    metadata = read_json(run / "test_metadata.json")
    for key, expected in {"protocol_sha256": sha256(args.protocol), "selection_manifest_sha256": sha256(args.selection_manifest), "checkpoint_sha256": sha256(run / "best.pt"), "predictions_sha256": sha256(run / "test_predictions.npz")}.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Test provenance mismatch: {run}/{key}")


def verify_stage_b_training(job, args, data_sha):
    run = Path(job["run"])
    verify_run(run, job["mode"], job["seed"], args.protocol, data_sha)
    if read_json(run / "metadata.json").get("experiment_stage") != "B" or sha256(run / "selection_manifest.json") != sha256(args.selection_manifest):
        raise ValueError(f"Expected frozen selected Stage B training: {run}")


def completed_or_new(job, args, data_sha):
    run = Path(job["run"])
    if args.evaluate:
        verify_stage_b_training(job, args, data_sha)
        if any((run / name).exists() for name in ("TEST_SUCCESS", "test_predictions.npz", "test_metrics.json", "test_metadata.json")):
            if not args.resume:
                raise ValueError(f"Test outputs exist; use --resume only for verified complete runs: {run}")
            verify_test(run, args)
            return True
        return False
    if run.exists():
        if not args.resume:
            raise ValueError(f"Output exists; choose a fresh root or --resume: {run}")
        verify_run(run, job["mode"], job["seed"], args.protocol, data_sha)
        if read_json(run / "metadata.json").get("experiment_stage") != args.phase:
            raise ValueError(f"Experiment stage mismatch: {run}")
        return True
    return False


def execute_wave(jobs, args):
    processes = []
    try:
        for job in jobs:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = job["gpu"]
            env["PYTHONUNBUFFERED"] = "1"
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[variable] = str(args.cpu_threads)
            log_path = Path(job["run"]).parent / (Path(job["run"]).name + (".evaluate.log" if args.evaluate else ".train.log"))
            log = log_path.open("x")
            process = subprocess.Popen(job["command"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append((process, log, job))
            print(f"START GPU {job['gpu']}: {job['mode']} seed={job['seed']}; log={log_path}", flush=True)
        remaining = list(processes)
        while remaining:
            for entry in list(remaining):
                process, log, job = entry
                code = process.poll()
                if code is None:
                    continue
                log.close()
                remaining.remove(entry)
                if code:
                    raise RuntimeError(f"Worker failed ({code}): {job['run']}; stopped this wave, preserved outputs")
                print(f"FINISHED: {job['mode']} seed={job['seed']}", flush=True)
            if remaining:
                time.sleep(0.2)
    finally:
        for process, log, _ in processes:
            if process.poll() is None:
                process.terminate()
        for process, log, _ in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("A", "B"), default="A")
    parser.add_argument("--data-root", type=Path, required=True, help="Immutable prepared cache directory")
    parser.add_argument("--source-root", type=Path, help="Raw data directory, only used if cache is missing")
    parser.add_argument("--output-root", type=Path, required=True, help="Dedicated experiment directory, never overwrite")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--gpus", help="Local CUDA IDs/UUIDs (8 on one node, 4 per node on two), respecting inherited CUDA_VISIBLE_DEVICES")
    parser.add_argument("--node-count", type=int, choices=(1, 2), default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--train", action="store_true", help="Actually run costly training/evaluation; default prints commands only")
    parser.add_argument("--evaluate", action="store_true", help="Stage B only: evaluate test after all nine trainings are verified")
    parser.add_argument("--resume", action="store_true", help="Skip only hash-verified completed runs; incomplete runs are rejected")
    args = parser.parse_args()
    for name in ("data_root", "source_root", "output_root", "protocol", "selection_manifest"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    args.selection_manifest = args.selection_manifest or args.output_root / "selection.json"
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not 0 <= args.node_rank < args.node_count:
        parser.error("--node-rank must be in [0, --node-count)")
    if args.evaluate and args.phase != "B":
        parser.error("Stage A test evaluation is forbidden")
    protocol = read_json(args.protocol)
    verify_sources(protocol, REPO)
    tokens = gpu_tokens(args.gpus, expected_count=8 // args.node_count)
    selection = verify_selection(args.output_root, args.protocol, args.selection_manifest) if args.phase == "B" else None
    if args.phase == "A" and args.selection_manifest.exists():
        raise ValueError("Stage A is already selected/frozen; do not retrain after selection")
    jobs = build_jobs(args, protocol, selection, tokens)
    local_jobs = [job for job in jobs if job["owner"] == args.node_rank]
    print(f"{'EXECUTE' if args.train else 'DRY RUN'}: Stage {args.phase}, {len(jobs)} global independent workers, node {args.node_rank}/{args.node_count} owns {len(local_jobs)}, {len(tokens)} local GPU slots, no DDP", flush=True)
    # Preview is read-only: it does not create cache, outputs, logs or manifests.
    prepare_cache(args, preview=not args.train)
    data_sha = sha256(args.data_root / "data_manifest.json") if args.data_root.exists() else None
    if args.evaluate:
        # Both nodes enforce the complete global training barrier, even though
        # each evaluates only its owned subset. Remote test writes may be live.
        for job in jobs:
            verify_stage_b_training(job, args, data_sha)
    pending = []
    for job in jobs:
        if job["owner"] != args.node_rank:
            print(f"REMOTE: global_index={job['global_index']} slot={job['slot']} owner={job['owner']} {job['mode']} seed={job['seed']}")
            continue
        if completed_or_new(job, args, data_sha):
            print(f"VERIFIED/SKIP: {job['run']}")
        else:
            pending.append(job)
            print(f"CUDA_VISIBLE_DEVICES={job['gpu']} OMP_NUM_THREADS={args.cpu_threads} " + shlex.join(job["command"]))
    if not args.train:
        return
    stage_root = args.output_root / f"stage_{args.phase.lower()}"
    manifest_name = "evaluation_launcher_manifest" if args.evaluate else "launcher_manifest"
    if args.node_count > 1:
        manifest_name += f".rank{args.node_rank}"
    manifest_path = stage_root / f"{manifest_name}.json"
    code_hashes = {str(path.relative_to(REPO)): sha256(path) for path in (HERE / "launch_local8.py", HERE / "train_rdrop.py", HERE / "prepare_cache.py", HERE / "analyze.py", REPO / "dcn_project.py")}
    identity = {"protocol_sha256": sha256(args.protocol), "data_manifest_sha256": data_sha, "phase": args.phase, "action": "evaluate" if args.evaluate else "train", "node_count": args.node_count, "node_rank": args.node_rank, "code_sha256": code_hashes, "selection_manifest_sha256": sha256(args.selection_manifest) if args.phase == "B" else None}
    if manifest_path.exists():
        saved = read_json(manifest_path)
        if not args.resume or any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Launcher manifest exists or changed; cannot resume: {manifest_path}")
    else:
        write_new_json(manifest_path, {**identity, "created_at_utc": datetime.now(timezone.utc).isoformat(), "gpu_tokens": tokens, "cpu_threads": args.cpu_threads, "jobs": jobs})
    for wave_index in sorted({job["global_index"] // 8 for job in pending}):
        # Preserve fixed global slots on resume; global index 8 reuses slot 0
        # only after this node has completed its first-wave owned jobs.
        wave = [job for job in pending if job["global_index"] // 8 == wave_index]
        execute_wave(wave, args)
        for job in wave:
            verify_run(job["run"], job["mode"], job["seed"], args.protocol, data_sha)
            if args.evaluate:
                verify_test(job["run"], args)
    print(f"All workers owned by node {args.node_rank} completed and passed artifact verification; the coordinator must enforce global stage barriers.", flush=True)


if __name__ == "__main__":
    main()
