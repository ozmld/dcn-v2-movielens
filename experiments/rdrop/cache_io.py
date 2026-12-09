"""Immutable NumPy cache shared by independent R-Drop training processes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_cache(data, directory, *, core_sha256, vocab_source=None):
    """The caller owns a new directory; SUCCESS is written last."""
    directory = Path(directory)
    arrays = {"X": data["X"], "y": data["y"]}
    arrays.update({f"split_{name}": value for name, value in data["splits"].items()})
    arrays.update({f"count_{i}": value for i, value in enumerate(data["counts"])})
    arrays.update({f"group_{name}": value["freq"] for name, value in data["groups"].items()})
    np.savez_compressed(directory / "arrays.npz", **arrays)
    (directory / "data_manifest.json").write_text(json.dumps(data["manifest"], indent=2))
    if vocab_source is not None:
        (directory / "vocab.json").write_bytes(Path(vocab_source).read_bytes())
    metadata = {
        "format_version": 1,
        "core_sha256": core_sha256,
        "arrays_sha256": sha256(directory / "arrays.npz"),
        "data_manifest_sha256": sha256(directory / "data_manifest.json"),
        "sizes": list(data["sizes"]),
        "group_cutoffs": {name: info["cutoff"] for name, info in data["groups"].items()},
        "smoke_only": bool(data["manifest"].get("smoke_only", False)),
    }
    (directory / "cache_metadata.json").write_text(json.dumps(metadata, indent=2))
    if metadata["smoke_only"]:
        (directory / "SMOKE_ONLY").write_text("Synthetic/subset cache; never report as an experiment.\n")
    (directory / "SUCCESS").write_text("Immutable prepared cache complete.\n")
    return metadata


def load_cache(directory, *, core_sha256):
    directory = Path(directory)
    if not (directory / "SUCCESS").is_file():
        raise ValueError(f"Incomplete prepared cache: {directory}")
    metadata = json.loads((directory / "cache_metadata.json").read_text())
    if metadata["format_version"] != 1 or metadata["core_sha256"] != core_sha256:
        raise ValueError("Prepared cache format/core source mismatch")
    for filename, key in [("arrays.npz", "arrays_sha256"), ("data_manifest.json", "data_manifest_sha256")]:
        if sha256(directory / filename) != metadata[key]:
            raise ValueError(f"Prepared cache hash mismatch: {filename}")
    manifest = json.loads((directory / "data_manifest.json").read_text())
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        data = {
            "X": archive["X"],
            "y": archive["y"],
            "splits": {name: archive[f"split_{name}"] for name in ("train", "valid", "test")},
            "counts": [archive[f"count_{i}"] for i in range(len(metadata["sizes"]))],
            "sizes": metadata["sizes"],
            "groups": {
                name: {"freq": archive[f"group_{name}"], "cutoff": cutoff}
                for name, cutoff in metadata["group_cutoffs"].items()
            },
            "manifest": manifest,
            "directory": directory,
        }
    if data["X"].dtype != np.int64 or data["y"].dtype != np.float32:
        raise ValueError("Prepared cache dtype mismatch")
    if len(data["X"]) != manifest["rows"] or len(data["y"]) != manifest["rows"]:
        raise ValueError("Prepared cache row count mismatch")
    return data, metadata


def synthetic_data(seed=2026):
    """Exactly 128 train + 32 valid + 32 test examples; no real data read."""
    rng = np.random.default_rng(seed)
    sizes = [19, 23, 3, 5, 6, 8]
    x = np.stack([rng.integers(1, size, size=192) for size in sizes], axis=1).astype(np.int64)
    y = (np.arange(192) % 2).astype(np.float32)
    splits = {"train": np.arange(128), "valid": np.arange(128, 160), "test": np.arange(160, 192)}
    counts = [np.bincount(x[:128, i], minlength=size) for i, size in enumerate(sizes)]
    groups = {
        field: {"freq": counts[i][x[:, i]], "cutoff": float(np.quantile(counts[i][1:], 0.25))}
        for i, field in enumerate(["user_id", "movie_id"])
    }
    manifest = {
        "source": "SYNTHETIC_SMOKE_ONLY",
        "rows": 192,
        "split_seed": seed,
        "sizes": sizes,
        "features": ["user_id", "movie_id", "gender", "age", "occupation", "zip"],
        "smoke_only": True,
        "splits": {name: {"n": len(indices), "positive_rate": float(y[indices].mean())} for name, indices in splits.items()},
    }
    return dict(X=x, y=y, splits=splits, sizes=sizes, counts=counts, groups=groups, manifest=manifest)
