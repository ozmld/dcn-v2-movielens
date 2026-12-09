"""Two-node, four-H100 coordinator. Read-only command preview unless --execute."""

from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

from analyze import read_json, sha256
from launch_local8 import gpu_tokens, prepare_cache, verify_sources

PROTOCOL_SHA = "3eeb702c79987c829806478f43eb0f77ec728b9d37a844b698ebba9a2037a33b"

def detect_rank(env, hostname, require_hostname=False):
    ranks = [int(env["PMIX_RANK"])] if "PMIX_RANK" in env else []
    for rank_key, size_key in (("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"), ("OMPI_RANK", "OMPI_SIZE"), ("PMI_RANK", "PMI_SIZE"), ("RANK", "WORLD_SIZE")):
        if (rank_key in env) != (size_key in env):
            raise ValueError(f"Incomplete paired rank namespace: {rank_key}/{size_key}")
        if rank_key in env:
            if int(env[size_key]) != 2:
                raise ValueError("Exactly two global ranks are required")
            ranks.append(int(env[rank_key]))
    local = [int(env[key]) for key in ("OMPI_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK", "MPI_LOCALRANKID", "LOCAL_RANK") if key in env]
    host = re.search(r"(?:^|-)mpi(master|worker)-(\d+)$", hostname.split(".")[0])
    if host:
        ranks.append(0 if host[1] == "master" and host[2] == "0" else int(host[2]) + 1 if host[1] == "worker" else -1)
    elif require_hostname:
        raise ValueError("Expected an allocated MPI master/worker hostname")
    if any(local_rank != 0 for local_rank in local):
        raise ValueError("Local rank zero is required")
    if ranks and (len(set(ranks)) != 1 or ranks[0] not in (0, 1)):
        raise ValueError("Rank namespaces/hostname conflict or rank is outside 0..1")
    return ranks[0] if ranks else None

def publish(path, value, *, existing_ok=False):
    """Publish a complete file atomically; an existing destination is never replaced."""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not existing_ok:
                raise
    finally:
        temporary.unlink(missing_ok=True)

def stop_owned(process):
    if getattr(process, "_rdrop_owned_pgid", None) != process.pid or process.pid == os.getpgrp():
        raise ValueError("Refusing to signal an unowned process group")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            time.sleep(1)
    process.wait(timeout=5)

def commands(args, rank, tokens):
    here = args.repo / "experiments/rdrop"
    common = ["--data-root", str(args.data_root), "--output-root", str(args.output_root), "--protocol", str(args.protocol)]
    launch = [sys.executable, str(here / "launch_local8.py"), *common, "--node-count", "2", "--node-rank", str(rank), "--gpus", ",".join(tokens), "--cpu-threads", str(args.cpu_threads), "--train"]
    analyze = [sys.executable, str(here / "analyze.py")]
    return {"A": [*launch, "--phase", "A"], "select": [*analyze, "select", *common[2:]],
            "B": [*launch, "--phase", "B"], "E": [*launch, "--phase", "B", "--evaluate"],
            "final": [*analyze, "final", *common[2:], "--output", str(args.output_root / "final_analysis.json")]}

def preflight(args):
    if args.repo != Path(__file__).resolve().parents[2] or sha256(args.protocol) != PROTOCOL_SHA:
        raise ValueError("Repository location or pinned protocol mismatch")
    manifest = args.repo / "experiments/rdrop/payload_manifest.json"
    if not args.payload_sha or sha256(manifest) != args.payload_sha:
        raise ValueError("The explicit payload manifest SHA-256 must match")
    files = read_json(manifest)["files"]
    required = {f"experiments/rdrop/{name}" for name in ("cluster_entry.py", "train_rdrop.py", "cache_io.py", "prepare_cache.py", "launch_local8.py", "analyze.py", "protocol.json")}
    if not required.issubset(files):
        raise ValueError("Payload manifest omits executable sources/protocol")
    for relative, expected in files.items():
        path = (args.repo / relative).resolve()
        if not path.is_relative_to(args.repo) or sha256(path) != expected:
            raise ValueError(f"Payload file hash mismatch: {relative}")
    verify_sources(read_json(args.protocol), args.repo)
    args.node_count, args.source_root = 2, None
    prepare_cache(args, preview=False)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise ValueError("Exactly four visible CUDA GPUs are required on each node")
    if any("H100" not in torch.cuda.get_device_name(index) for index in range(4)):
        raise ValueError("Every local GPU must be an H100")
    return {"protocol_sha256": PROTOCOL_SHA, "payload_sha256": args.payload_sha,
            "data_manifest_sha256": sha256(args.data_root / "data_manifest.json"),
            "arrays_sha256": sha256(args.data_root / "arrays.npz")}

def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data-root", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--payload-sha")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.cpu_threads < 1:
        parser.error("--timeout and --cpu-threads must be positive")
    for name in ("repo", "data_root", "output_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.protocol = (args.protocol or args.repo / "experiments/rdrop/protocol.json").resolve()
    state, process, rank = args.output_root / ".cluster", None, None
    phase, last_beat = "preflight", 0.0
    def guard():
        nonlocal last_beat
        if (state / "ABORT.json").exists():
            raise RuntimeError("Another worker published ABORT; stopping owned work")
        now = time.monotonic()
        if now - started >= args.timeout:
            raise TimeoutError("Allocated-worker wall-clock budget expired")
        if now - last_beat >= 15:
            beat = json.dumps({"rank": rank, "phase": phase, "elapsed_seconds": round(now - started, 1)})
            print(beat, flush=True)
            with (state / f"rank{rank}.heartbeat.jsonl").open("a") as heartbeat:
                heartbeat.write(beat + "\n")
            last_beat = now
    def wait_for(paths):
        while True:
            guard()
            if all(path.is_file() for path in paths):
                return
            time.sleep(0.5)
    def run(command):
        nonlocal process
        guard()
        with (state / f"rank{rank}.{phase}.{uuid.uuid4().hex}.log").open("x") as log:
            process = subprocess.Popen(command, cwd=args.repo, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            process._rdrop_owned_pgid = process.pid
            while process.poll() is None:
                guard()
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"Owned {phase} command failed with code {process.returncode}")
            process = None
    try:
        rank = detect_rank(os.environ, socket.gethostname(), args.execute)
        tokens = gpu_tokens(expected_count=4)
        if not args.execute:
            print(json.dumps({"dry_run": True, "plans": {str(r): commands(args, r, tokens) for r in ([rank] if rank is not None else [0, 1])}}, indent=2))
            return
        state.mkdir(parents=True, exist_ok=True)
        if rank is None:
            raise ValueError("No global rank namespace or recognized MPI hostname")
        def interrupted(signum, frame):
            raise RuntimeError(f"Worker interrupted by signal {signum}")
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupted)
        identity = preflight(args)
        guard()
        publish(state / "binding.json", identity, existing_ok=True)
        if read_json(state / "binding.json") != identity:
            raise ValueError("Shared experiment binding differs from this payload/data/protocol")
        publish(state / f"rank{rank}.claim.json", {"rank": rank, "pid": os.getpid(), "host": socket.gethostname()})
        plan = commands(args, rank, tokens)
        for phase in ("A", "B", "E"):
            run(plan[phase])
            publish(state / f"{phase}.rank{rank}.done", identity)
            wait_for([state / f"{phase}.rank{other}.done" for other in (0, 1)])
            if phase == "A":
                phase = "select"
                if rank == 0:
                    run(plan[phase])
                    publish(state / "selection.done", identity)
                wait_for([state / "selection.done"])
        phase = "final"
        if rank == 0:
            run(plan[phase])
            publish(state / "final.done", identity)
        wait_for([state / "final.done"])
        publish(state / f"rank{rank}.SUCCESS", identity)
    except BaseException as error:
        if args.execute:
            state.mkdir(parents=True, exist_ok=True)
            publish(state / "ABORT.json", {"rank": rank, "phase": phase, "error": str(error)}, existing_ok=True)
            if process is not None:
                stop_owned(process)
        raise

if __name__ == "__main__":
    main()
