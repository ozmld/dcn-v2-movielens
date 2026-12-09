"""Read-only adapter for the reviewed ML32M cache; raw IDs stay separate from OOV0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "ml32m_clean_polarity_global_chrono_v1"
FEATURES = ["user_id", "movie_id", "genres_combination", "release_year"]
MANIFEST_SHA = "662717a0805c988fc2d0e012e08f93fd1ff775a4e92f0f9c4bd56f51ecf3b8bd"
ARRAYS_SHA = "a1c9b1d0dfcb7db9a92590fceeadc1d782b268f27c070a7a20ea38fee792b636"
DTYPES = {"X": "int64", "y": "float32", "raw_user_id": "uint32", "raw_movie_id": "uint32",
          "timestamp": "int64", "source_row": "uint32", "cold_user": "bool", "cold_movie": "bool",
          "group_user_id": "uint32", "group_movie_id": "uint32",
          **{f"split_{name}": "int64" for name in ("train", "valid", "test")},
          **{f"count_{i}": "int64" for i in range(4)}}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_cache(directory, *, allow_smoke=False):
    directory = Path(directory)
    if not (directory / "SUCCESS").is_file():
        raise ValueError("Prepared temporal cache is incomplete")
    metadata = json.loads((directory / "cache_metadata.json").read_text())
    manifest = json.loads((directory / "data_manifest.json").read_text())
    if metadata.get("format_version") != FORMAT or manifest.get("format") != FORMAT:
        raise ValueError("This adapter only accepts the reviewed ML32M temporal format")
    smoke = bool(manifest.get("smoke_only"))
    if smoke != allow_smoke or (smoke and manifest["rows"] > 1000):
        raise ValueError("Smoke cache must be explicit, <=1000 rows, and distinct from real experiments")
    for filename, key in (("arrays.npz", "arrays_sha256"), ("data_manifest.json", "data_manifest_sha256"),
                          ("vocab.json", "vocab_sha256")):
        if sha256(directory / filename) != metadata[key]:
            raise ValueError(f"Temporal cache artifact changed: {filename}")
    if not smoke and (metadata["arrays_sha256"] != ARRAYS_SHA or metadata["data_manifest_sha256"] != MANIFEST_SHA):
        raise ValueError("Real cache is outside the frozen reviewed temporal dataset")
    if manifest["features"] != FEATURES or metadata["sizes"] != manifest["sizes"]:
        raise ValueError("Temporal feature/vocabulary schema changed")
    if set(metadata["array_schema"]) != set(DTYPES):
        raise ValueError("Temporal array schema is incomplete or changed")
    return manifest, metadata


def load_cache(directory, *, allow_smoke=False):
    directory = Path(directory)
    manifest, metadata = inspect_cache(directory, allow_smoke=allow_smoke)
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(DTYPES):
            raise ValueError("Temporal arrays differ from declared schema")
        arrays = {name: archive[name] for name in DTYPES}
    n, sizes = manifest["rows"], manifest["sizes"]
    for name, value in arrays.items():
        schema = metadata["array_schema"][name]
        if str(value.dtype) != DTYPES[name] or list(value.shape) != schema["shape"] or schema["dtype"] != DTYPES[name]:
            raise ValueError(f"Temporal array shape/dtype mismatch: {name}")
        if name == "X":
            shape = (n, 4)
        elif name.startswith("count_"):
            shape = (sizes[int(name[-1])],)
        elif name.startswith("split_"):
            shape = (manifest["splits"][name[6:]]["rows"],)
        else:
            shape = (n,)
        if value.shape != shape:
            raise ValueError(f"Temporal logical shape mismatch: {name}")
    if not np.isin(arrays["y"], [0, 1]).all() or (arrays["raw_user_id"] == 0).any():
        raise ValueError("Binary labels and nonzero raw bootstrap user IDs are required")
    for column, field in enumerate(("user", "movie")):
        if not np.array_equal(arrays[f"cold_{field}"], arrays["X"][:, column] == 0):
            raise ValueError("Cold-start flags disagree with train-vocabulary OOV encoding")
    data = dict(arrays, splits={name: arrays[f"split_{name}"] for name in ("train", "valid", "test")},
                sizes=sizes, counts=[arrays[f"count_{i}"] for i in range(4)], manifest=manifest,
                directory=directory)
    return data, metadata


def write_synthetic_cache(directory):
    """192 fake rows; many different cold raw users share the encoded zero embedding."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261210)
    n, sizes = 192, [19, 23, 7, 5]
    x = np.stack([rng.integers(1, size, size=n) for size in sizes], axis=1).astype(np.int64)
    raw_user, raw_movie = (100 + x[:, 0]).astype(np.uint32), (1000 + x[:, 1]).astype(np.uint32)
    for i in range(128, n):
        if i % 4 >= 2:
            x[i, 0], raw_user[i] = 0, 100000 + i // 4
        if i % 2:
            x[i, 1], raw_movie[i] = 0, 200000 + i // 2
    counts = [np.bincount(x[:128, i], minlength=size) for i, size in enumerate(sizes)]
    arrays = dict(X=x, y=(np.arange(n) % 2).astype(np.float32),
                  split_train=np.arange(128), split_valid=np.arange(128, 160), split_test=np.arange(160, 192),
                  raw_user_id=raw_user, raw_movie_id=raw_movie,
                  timestamp=(1700000000 + np.arange(n)).astype(np.int64),
                  source_row=(np.arange(n) * 2).astype(np.uint32), cold_user=x[:, 0] == 0, cold_movie=x[:, 1] == 0,
                  group_user_id=counts[0][x[:, 0]].astype(np.uint32), group_movie_id=counts[1][x[:, 1]].astype(np.uint32),
                  **{f"count_{i}": value for i, value in enumerate(counts)})
    manifest = dict(dataset="SYNTHETIC_SMOKE_ONLY", format=FORMAT, rows=n, features=FEATURES, sizes=sizes,
                    smoke_only=True, split_policy="Global chronological synthetic smoke", raw_id_bootstrap_required=True,
                    splits={name: {"rows": len(arrays[f"split_{name}"])} for name in ("train", "valid", "test")})
    np.savez_compressed(directory / "arrays.npz", **arrays)
    (directory / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    (directory / "vocab.json").write_text("{}\n")
    metadata = dict(format_version=FORMAT, sizes=sizes,
                    arrays_sha256=sha256(directory / "arrays.npz"), data_manifest_sha256=sha256(directory / "data_manifest.json"),
                    vocab_sha256=sha256(directory / "vocab.json"),
                    array_schema={name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()})
    (directory / "cache_metadata.json").write_text(json.dumps(metadata, indent=2))
    (directory / "SMOKE_ONLY").write_text("Synthetic adapter verification; never a scientific result.\n")
    (directory / "SUCCESS").write_text("Synthetic temporal cache complete.\n")
    return directory
