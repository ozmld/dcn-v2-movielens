"""Preview32 independent jobs; explicit --train opts into two-node GPU execution."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from analyze import DATA_KEY, PROTOCOL, TEST_ARTIFACTS, read_json, run_path, sha256, verify_authorization, verify_run, verify_test, write_new_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def gpu_tokens(requested=None, expected_count=4):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = [token.strip() for token in visible.split(",")] if visible is not None else None
    tokens = [token.strip() for token in requested.split(",")] if requested else (allowed if allowed is not None else [str(i) for i in range(expected_count)])
    if len(tokens) != expected_count or len(set(tokens)) != expected_count or any(not token or token == "-1" for token in tokens):
        raise ValueError(f"Exactly{expected_count}distinct local CUDA IDs/UUIDs required")
    if allowed is not None and not set(tokens).issubset(allowed):
        raise ValueError("Requested CUDA IDs must stay within inherited CUDA_VISIBLE_DEVICES")
    return tokens


def verify_cache(data_root, protocol):
    for name in ("arrays.npz", "data_manifest.json", "cache_metadata.json", "SUCCESS"):
        if not (data_root / name).is_file():
            raise ValueError(f"Prepare shared immutable cache before launch: {data_root}/{name}")
    metadata = read_json(data_root / "cache_metadata.json")
    if metadata.get("core_sha256") != protocol["frozen_sources"]["dcn_project.py"] or metadata.get("smoke_only"):
        raise ValueError("Cache source/smoke flag mismatch")
    for filename, key in (("arrays.npz", "arrays_sha256"), ("data_manifest.json", "data_manifest_sha256")):
        if metadata.get(key) != sha256(data_root / filename):
            raise ValueError(f"Changed cache artifact: {filename}")
    if sha256(data_root / "data_manifest.json") != protocol["frozen_sources"][DATA_KEY]:
        raise ValueError("Cache differs from frozen incumbent split2026")


def build_jobs(args, protocol, tokens):
    jobs = []
    for seed in protocol["training_seeds"]:
        for case in protocol["cases"]:
            for mode in protocol["modes"]:
                index = len(jobs)
                slot = index % 8
                owner, local_gpu = divmod(slot, 8 // args.node_count)
                run = run_path(args.output_root, case, mode, seed)
                command = [sys.executable, str(HERE / "train.py"), "--stage", "evaluate" if args.evaluate else "train", "--case", case, "--mode", mode, "--seed", str(seed), "--data-root", str(args.data_root), "--output", str(run), "--protocol", str(args.protocol), "--device", "cuda", "--cpu-threads", str(args.cpu_threads)]
                if args.evaluate:
                    command += ["--evaluation-manifest", str(args.evaluation_manifest)]
                jobs.append({"global_index": index, "slot": slot, "owner": owner, "local_gpu": local_gpu, "gpu": tokens[local_gpu], "case": case, "mode": mode, "seed": seed, "run": str(run), "command": command})
    return jobs


def execute_wave(jobs, args):
    processes = []
    try:
        for job in jobs:
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=job["gpu"], PYTHONUNBUFFERED="1")
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[key] = str(args.cpu_threads)
            log_path = Path(job["run"]).with_suffix(".evaluate.log" if args.evaluate else ".train.log")
            log = log_path.open("x")
            process = subprocess.Popen(job["command"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append((process, log, job))
            print(f"START rank{args.node_rank} slot{job['slot']}: {job['case']}.{job['mode']} seed{job['seed']}", flush=True)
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
                    raise RuntimeError(f"Worker failed code{code}: {job['run']}")
            if remaining:
                time.sleep(.2)
    finally:
        for process, _, _ in processes:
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
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--protocol", default=PROTOCOL, type=Path)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--node-count", type=int, choices=(1, 2), default=2)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--gpus")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--train", action="store_true", help="Actually execute; default is read-only preview")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate owned tests after global32training authorization")
    parser.add_argument("--phase", choices=("train", "evaluate"), default="train")
    parser.add_argument("--resume", action="store_true", help="Skip only complete hash-verified owned runs")
    args = parser.parse_args()
    args.evaluate = args.evaluate or args.phase == "evaluate"
    if not 0 <= args.node_rank < args.node_count or args.cpu_threads < 1:
        parser.error("Invalid node rank or CPU thread count")
    for name in ("data_root", "output_root", "protocol", "evaluation_manifest"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    args.evaluation_manifest = args.evaluation_manifest or args.output_root / "evaluation_manifest.json"
    protocol = read_json(args.protocol)
    for relative, expected in protocol["frozen_sources"].items():
        if sha256(REPO / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    tokens = gpu_tokens(args.gpus, 8 // args.node_count)
    jobs = build_jobs(args, protocol, tokens)
    if args.data_root.exists():
        verify_cache(args.data_root, protocol)
    elif args.train:
        raise ValueError("Shared cache must exist before actual execution")
    else:
        print("CACHE REQUIRED before actual execution:", args.data_root)
    if args.evaluate:
        verify_authorization(args.output_root, args.protocol, args.evaluation_manifest)
    elif args.evaluation_manifest.exists():
        raise ValueError("Training is frozen after global test authorization")
    print(f"{'EXECUTE' if args.train else 'DRY RUN'}:32global jobs; rank{args.node_rank}/{args.node_count};4global waves; no DDP")
    pending = []
    for job in jobs:
        if job["owner"] != args.node_rank:
            print(f"REMOTE index{job['global_index']} owner{job['owner']}")
            continue
        run = Path(job["run"])
        skip = False
        if args.evaluate:
            if any((run / name).exists() for name in TEST_ARTIFACTS):
                if not args.resume:
                    raise ValueError(f"Test outputs exist: {run}")
                verify_test(run, job["case"], job["mode"], job["seed"], args.protocol, args.evaluation_manifest)
                skip = True
        elif run.exists():
            if not args.resume:
                raise ValueError(f"Output exists; never overwrite: {run}")
            verify_run(run, job["case"], job["mode"], job["seed"], args.protocol)
            skip = True
        if skip:
            print("VERIFIED/SKIP:", run)
        else:
            pending.append(job)
            print(f"CUDA_VISIBLE_DEVICES={job['gpu']} " + shlex.join(job["command"]))
    if not args.train:
        return
    manifest_path = args.output_root / f"{'evaluate' if args.evaluate else 'train'}.launcher.rank{args.node_rank}.json"
    source_paths = [HERE / name for name in ("launch.py", "analyze.py", "models.py", "train.py", "protocol.json")]
    identity = {"protocol_sha256": sha256(args.protocol), "data_manifest_sha256": sha256(args.data_root / "data_manifest.json"), "node_count": args.node_count, "node_rank": args.node_rank, "evaluate": args.evaluate, "code_sha256": {str(path.relative_to(REPO)): sha256(path) for path in source_paths}, "evaluation_manifest_sha256": sha256(args.evaluation_manifest) if args.evaluate else None}
    if manifest_path.exists():
        if not args.resume or any(read_json(manifest_path).get(key) != value for key, value in identity.items()):
            raise ValueError("Launcher manifest changed or already exists")
    else:
        write_new_json(manifest_path, {**identity, "created_at_utc": datetime.now(timezone.utc).isoformat(), "gpu_tokens": tokens, "jobs": jobs})
    (args.output_root / "runs").mkdir(exist_ok=True)
    for wave_index in range(4):
        wave = [job for job in pending if job["global_index"] // 8 == wave_index]
        execute_wave(wave, args)
        for job in wave:
            verify_run(job["run"], job["case"], job["mode"], job["seed"], args.protocol)
            if args.evaluate:
                verify_test(job["run"], job["case"], job["mode"], job["seed"], args.protocol, args.evaluation_manifest)
    print(f"Rank{args.node_rank}owned work complete; coordinator must enforce global barriers", flush=True)


if __name__ == "__main__":
    main()
