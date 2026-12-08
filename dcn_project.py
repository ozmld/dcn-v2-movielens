"""MovieLens experiments for DCN V2 and the course project extensions."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

# The paper does not enumerate its six scalar fields; this is our chosen set.
FEATURES = ["user_id", "movie_id", "gender", "age", "occupation", "zip"]
SOURCE = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def device_auto():
    # MPS was not validated for these experiments.
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Config:
    name: str = "dcn_v2"
    model: str = "dcn_v2"
    embedding_dim: int = 30
    hidden: tuple = (128, 64)
    cross_layers: int = 2
    ranks: tuple | None = None
    dropout_kind: str = "none"  # none / element / field, before both branches
    dropout_p: float = 0.0
    frequency_l2: float = 0.0
    frequency_mode: str = "inverse_sqrt"
    norm_mode: str = "none"
    gate_mode: str = "none"
    cross_dropout: float = 0.0
    seed: int = 42
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 20
    patience: int = 3
    min_delta: float = 1e-5
    workers: int = 0


def prepare_data(root="data", split_seed=2026, max_rows=None):
    """Split first; fit vocabularies and frequency statistics on train only.

    ``max_rows`` is for smoke tests, not reported reproduction results.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ml-1m.zip"
    if not archive.exists():
        download = archive.with_suffix(".download")
        urllib.request.urlretrieve(SOURCE, download)
        download.replace(archive)

    with zipfile.ZipFile(archive) as dataset:
        ratings = pd.read_csv(
            dataset.open("ml-1m/ratings.dat"),
            sep="::",
            engine="python",
            names=["user_id", "movie_id", "rating", "timestamp"],
        )
        users = pd.read_csv(
            dataset.open("ml-1m/users.dat"),
            sep="::",
            engine="python",
            names=["user_id", "gender", "age", "occupation", "zip"],
            dtype={"zip": str},
        )

    frame = ratings.loc[ratings.rating.ne(3)].merge(
        users,
        on="user_id",
        validate="many_to_one",
    )
    frame = frame.reset_index(drop=True)
    if max_rows is not None:
        frame = frame.sample(
            n=min(max_rows, len(frame)),
            random_state=split_seed,
        ).reset_index(drop=True)
    labels = (frame.rating >= 4).to_numpy(dtype=np.float32)

    # Non-stratified 80/10/10; the paper's exact split and seed are unavailable.
    train, rest = train_test_split(
        np.arange(len(frame)),
        test_size=0.2,
        random_state=split_seed,
    )
    valid, test = train_test_split(rest, test_size=0.5, random_state=split_seed)
    splits = {"train": train, "valid": valid, "test": test}
    features = np.zeros((len(frame), len(FEATURES)), dtype=np.int64)
    vocab, sizes, counts = {}, [], []
    for column, field in enumerate(FEATURES):
        raw = frame[field].astype(str)
        values = sorted(raw.iloc[train].unique())
        mapping = {value: index + 1 for index, value in enumerate(values)}
        features[:, column] = raw.map(mapping).fillna(0).to_numpy(dtype=np.int64)
        vocab[field] = mapping
        sizes.append(len(values) + 1)  # Row 0 is reserved for unknown values.
        counts.append(np.bincount(features[train, column], minlength=sizes[-1]))

    groups = {}
    for field in ["user_id", "movie_id"]:
        column = FEATURES.index(field)
        frequency = counts[column][features[:, column]]
        cutoff = float(np.quantile(counts[column][1:], 0.25))
        groups[field] = {"freq": frequency, "cutoff": cutoff}

    directory = root / f"prepared_{split_seed}_{max_rows or 'full'}"
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / "split_indices.npz", **splits)
    write_json(directory / "vocab.json", vocab)
    manifest = {
        "source": SOURCE,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "rows": len(frame),
        "split_seed": split_seed,
        "features": FEATURES,
        "sizes": sizes,
        "smoke_only": max_rows is not None,
        "labels": "1,2 -> 0; 4,5 -> 1; remove 3",
        "splits": {
            name: {"n": len(indices), "positive_rate": float(labels[indices].mean())}
            for name, indices in splits.items()
        },
        "feature_protocol": (
            "Six chosen scalar fields; author exact field list/split not available."
        ),
    }
    write_json(directory / "manifest.json", manifest)
    return dict(
        X=features,
        y=labels,
        splits=splits,
        sizes=sizes,
        counts=counts,
        groups=groups,
        manifest=manifest,
        directory=directory,
    )


class CrossLayer(nn.Module):
    def __init__(self, d, version="v2", rank=None):
        super().__init__()
        self.version = version
        if version == "v1":
            self.kernel = nn.Linear(d, 1, bias=False)
        elif rank is not None:
            if not 0 < rank <= d:
                raise ValueError("rank must be in [1, input dimension]")
            self.kernel = nn.Sequential(
                nn.Linear(d, rank, bias=False),
                nn.Linear(rank, d, bias=False),
            )
        else:
            self.kernel = nn.Linear(d, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x0, x):
        # V1 adds bias outside the product; V2 includes it inside (paper Eq. 1).
        if self.version == "v1":
            return x + x0 * self.kernel(x) + self.bias
        return x + x0 * (self.kernel(x) + self.bias)


class Recommender(nn.Module):
    def __init__(self, sizes, config, counts=None):
        super().__init__()
        self.config = config
        self.sizes = sizes
        if config.model not in {"linear", "mlp", "dcn_v1", "dcn_v2"}:
            raise ValueError(config.model)
        if config.dropout_kind not in {"none", "field", "element"} or not 0 <= config.dropout_p < 1:
            raise ValueError("Invalid dropout configuration")
        if config.ranks is not None and (
            len(config.ranks) != config.cross_layers or config.model != "dcn_v2"
        ):
            raise ValueError("One rank per cross layer, DCN V2 only")

        if config.model == "linear":
            # One-hot linear model, represented without a sparse input matrix.
            self.embeddings = nn.ModuleList(nn.Embedding(size, 1, padding_idx=0) for size in sizes)
            self.bias = nn.Parameter(torch.zeros(1))
            for embedding in self.embeddings:
                nn.init.zeros_(embedding.weight)
            return

        self.embeddings = nn.ModuleList(
            nn.Embedding(size, config.embedding_dim, padding_idx=0) for size in sizes
        )
        for embedding in self.embeddings:
            nn.init.normal_(embedding.weight, std=0.01)
            with torch.no_grad():
                embedding.weight[0].zero_()

        input_dim = len(sizes) * config.embedding_dim
        blocks, previous_width = [], input_dim
        for width in config.hidden:
            blocks += [nn.Linear(previous_width, width), nn.ReLU()]
            previous_width = width
        self.deep = nn.Sequential(*blocks)
        self.cross = nn.ModuleList()
        if config.model.startswith("dcn"):
            for index in range(config.cross_layers):
                version = "v1" if config.model == "dcn_v1" else "v2"
                rank = None if config.ranks is None else config.ranks[index]
                self.cross.append(CrossLayer(input_dim, version, rank))
        self.head = nn.Linear(previous_width + (input_dim if self.cross else 0), 1)

        # Build extensions after the head to preserve baseline initialization RNG.
        if config.norm_mode not in {"none", "cross", "both"} or config.gate_mode not in {
            "none",
            "constant",
            "input",
        }:
            raise ValueError("Invalid normalization/gating mode")
        if not 0 <= config.cross_dropout < 1:
            raise ValueError("Invalid cross dropout")
        self.input_norm = nn.LayerNorm(input_dim) if config.norm_mode != "none" else nn.Identity()
        self.gates = nn.ModuleList()
        self.gate_constants = nn.ParameterList()
        for _ in self.cross:
            if config.gate_mode == "input":
                gate = nn.Linear(input_dim, 1)
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)
                self.gates.append(gate)
            elif config.gate_mode == "constant":
                self.gate_constants.append(nn.Parameter(torch.zeros(1)))

        if counts is not None:
            for index, count in enumerate(counts):
                if config.frequency_mode not in {"inverse_sqrt", "uniform"}:
                    raise ValueError(config.frequency_mode)
                if config.frequency_mode == "inverse_sqrt":
                    weight = 1 / np.sqrt(np.maximum(count, 1))
                else:
                    weight = np.ones(len(count))
                weight[1:] /= weight[1:].mean()
                weight[0] = 0
                self.register_buffer(
                    f"freq_weight_{index}",
                    torch.tensor(weight, dtype=torch.float32),
                )

    def forward(self, x):
        embeddings = torch.stack(
            [embedding(x[:, index]) for index, embedding in enumerate(self.embeddings)],
            dim=1,
        )
        if self.config.model == "linear":
            return embeddings.sum((1, 2)) + self.bias

        probability = self.config.dropout_p
        if self.training and probability:
            if self.config.dropout_kind == "field":
                mask = embeddings.new_empty(
                    embeddings.shape[0],
                    embeddings.shape[1],
                    1,
                ).bernoulli_(1 - probability) / (1 - probability)
                embeddings = embeddings * mask
            elif self.config.dropout_kind == "element":
                embeddings = nn.functional.dropout(embeddings, p=probability, training=True)

        x0 = embeddings.flatten(1)
        normalized = self.input_norm(x0)
        cross_input = normalized if self.config.norm_mode in {"cross", "both"} else x0
        deep = self.deep(normalized if self.config.norm_mode == "both" else x0)
        if self.cross:
            crossed = cross_input
            for index, layer in enumerate(self.cross):
                # Apply gates/dropout to the interaction, preserving the identity skip.
                if layer.version == "v2":
                    delta = cross_input * (layer.kernel(crossed) + layer.bias)
                else:
                    delta = cross_input * layer.kernel(crossed) + layer.bias
                if self.config.gate_mode == "input":
                    delta = delta * (2 * torch.sigmoid(self.gates[index](x0)))
                elif self.config.gate_mode == "constant":
                    delta = delta * (2 * torch.sigmoid(self.gate_constants[index]))
                delta = nn.functional.dropout(
                    delta,
                    p=self.config.cross_dropout,
                    training=self.training,
                )
                crossed = crossed + delta
            deep = torch.cat([deep, crossed], dim=1)
        return self.head(deep).squeeze(1)

    def regularization(self):
        if not self.config.frequency_l2:
            return next(self.parameters()).new_zeros(())
        terms = []
        # Penalize all known user/item embeddings, not a minibatch-biased sample.
        for index in [0, 1]:
            weight = getattr(self, f"freq_weight_{index}")
            squared_norm = self.embeddings[index].weight.square().mean(1)
            terms.append((squared_norm * weight).sum() / (weight > 0).sum())
        return self.config.frequency_l2 * torch.stack(terms).mean()


class ResidentLoader:
    """Device-resident batches preserving the original DataLoader RNG schedule."""

    def __init__(self, x, y, batch_size, seed, shuffle, device):
        self.x, self.y = x.to(device), y.to(device)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        sample_count = len(self.y)
        # DataLoader consumes a base seed even when shuffling is disabled.
        torch.empty((), dtype=torch.int64).random_(generator=self.generator).item()
        if self.shuffle:
            order = torch.randperm(sample_count, generator=self.generator).to(self.x.device)
        for start in range(0, sample_count, self.batch_size):
            end = min(start + self.batch_size, sample_count)
            if self.shuffle:
                indices = order[start:end]
                yield self.x[indices], self.y[indices]
            else:
                yield self.x[start:end], self.y[start:end]
        if self.shuffle:
            # RandomSampler consumes a final randperm even with no remainder.
            torch.randperm(sample_count, generator=self.generator)

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size


def loader(data, split, config, shuffle=False, device=None):
    indices = data["splits"][split]
    return ResidentLoader(
        torch.from_numpy(data["X"][indices]),
        torch.from_numpy(data["y"][indices]),
        config.batch_size,
        config.seed,
        shuffle,
        device or device_auto(),
    )


def metrics(y, p):
    return {
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "n": int(len(y)),
    }


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    labels, probabilities = [], []
    for x, y in batches:
        probabilities.append(model(x.to(device)).sigmoid().cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def train_run(data, config, output="runs", device=None, historical_epoch_check=False):
    """Train/select on validation, with an opt-in historical first-epoch diagnostic."""
    device = device or device_auto()
    seed_all(config.seed)
    run = Path(output) / f"{config.name}_seed{config.seed}"
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", asdict(config))
    write_json(run / "data_manifest.json", data["manifest"])
    write_json(
        run / "environment.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        },
    )
    model = Recommender(data["sizes"], config, data["counts"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    train_batches = loader(data, "train", config, True, device=device)
    valid_batches = loader(data, "valid", config, device=device)
    history, best, bad = [], float("inf"), 0
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss, sample_count = 0.0, 0
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (
                nn.functional.binary_cross_entropy_with_logits(model(x), y) + model.regularization()
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            total_loss += loss.item() * len(y)
            sample_count += len(y)

        labels, probabilities = predict(model, valid_batches, device)
        validation = metrics(labels, probabilities)
        if (
            historical_epoch_check
            and config.name == "inverse_sqrt_0.1"
            and config.seed == 42
            and epoch == 1
        ):
            # Opt-in comparison with one historical A100 validation result.
            assert abs(validation["logloss"] - 0.3413417339324951) < 1e-6, (
                "GPU loader equivalence check failed"
            )
        history.append(
            dict(
                epoch=epoch,
                train_objective=total_loss / sample_count,
                valid_logloss=validation["logloss"],
                valid_auc=validation["auc"],
            )
        )
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(
            f"{config.name} seed={config.seed} epoch={epoch}: "
            f"val_loss={validation['logloss']:.5f} auc={validation['auc']}",
            flush=True,
        )
        if validation["logloss"] < best - config.min_delta:
            best, bad = validation["logloss"], 0
            torch.save(model.state_dict(), run / "best.pt")
            write_json(run / "best_validation.json", dict(epoch=epoch, **validation))
        else:
            bad += 1
        if bad >= config.patience:
            break

    sync(device)
    summary = {
        "name": config.name,
        "seed": config.seed,
        "best_valid_logloss": best,
        "epochs": len(history),
        "train_seconds": time.perf_counter() - start,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if str(device).startswith("cuda") else None
        ),
        "run": str(run),
    }
    write_json(run / "summary.json", summary)
    return summary


def load_model(data, run, device):
    run = Path(run)
    saved = json.loads((run / "data_manifest.json").read_text())
    if saved != data["manifest"]:
        raise ValueError("Data protocol mismatch with checkpoint")
    config = Config(**json.loads((run / "config.json").read_text()))
    model = Recommender(data["sizes"], config, data["counts"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    return config, model


def evaluate_frozen(data, run, device=None):
    """Read compatible cached metrics, or evaluate a frozen run and save predictions."""
    device = device or device_auto()
    run = Path(run)
    saved = json.loads((run / "data_manifest.json").read_text())
    if saved != data["manifest"]:
        raise ValueError("Data protocol mismatch with checkpoint")
    if (run / "test_metrics.json").exists():
        # A compatible cache is returned as saved; this does not rerun inference.
        return json.loads((run / "test_metrics.json").read_text())
    config, model = load_model(data, run, device)
    labels, probabilities = predict(model, loader(data, "test", config, device=device), device)
    indices = data["splits"]["test"]
    rows = [dict(group="all", **metrics(labels, probabilities))]
    for field, info in data["groups"].items():
        frequency = info["freq"][indices]
        subsets = [
            ("rare", frequency <= info["cutoff"]),
            ("other", frequency > info["cutoff"]),
        ]
        for label, mask in subsets:
            if mask.any():
                rows.append(
                    dict(
                        group=f"{field}_{label}",
                        **metrics(labels[mask], probabilities[mask]),
                    )
                )
    np.savez_compressed(
        run / "test_predictions.npz",
        row_index=indices,
        y=labels,
        p=probabilities,
        user_id=data["X"][indices, 0],
        movie_id=data["X"][indices, 1],
    )
    result = dict(name=config.name, seed=config.seed, groups=rows)
    write_json(run / "test_metrics.json", result)
    return result


def experiments():
    base = Config()
    configs = [
        replace(base, name=model, model=model) for model in ["linear", "mlp", "dcn_v1", "dcn_v2"]
    ]
    configs += [
        replace(base, name=f"rank_{first}_{second}", ranks=(first, second))
        for first, second in [(32, 32), (48, 16), (16, 48)]
    ]
    configs += [
        replace(base, name=f"{kind}_{probability}", dropout_kind=kind, dropout_p=probability)
        for kind in ["element", "field"]
        for probability in [0.05, 0.1]
    ]
    return configs


def optional_frequency_configs():
    # Uniform weight decay is the control for this optional hypothesis.
    return [
        replace(Config(), name=f"uniform_wd_{weight}", weight_decay=weight)
        for weight in [1e-5, 1e-4, 1e-3]
    ] + [
        replace(Config(), name=f"freq_l2_{weight}", frequency_l2=weight)
        for weight in [1e-5, 1e-4, 1e-3]
    ]


def validation_table(output="runs"):
    return pd.DataFrame(
        [json.loads(path.read_text()) for path in Path(output).glob("*/summary.json")]
    )


def select_for_final(table):
    """Keep baselines, all rank allocations, and best p per dropout kind on validation."""
    chosen = [
        "linear",
        "mlp",
        "dcn_v1",
        "dcn_v2",
        "rank_32_32",
        "rank_48_16",
        "rank_16_48",
    ]
    grouped = table.groupby("name").best_valid_logloss.mean()
    for prefix in ["element_", "field_"]:
        candidates = grouped[grouped.index.str.startswith(prefix)]
        if len(candidates):
            chosen.append(candidates.idxmin())
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", default="runs")
    parser.add_argument("--data", default="data")
    parser.add_argument(
        "--model",
        default="dcn_v2",
        choices=["linear", "mlp", "dcn_v1", "dcn_v2"],
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    data = prepare_data(args.data, max_rows=4096 if args.smoke else None)
    config = Config(name=args.model, model=args.model, max_epochs=1 if args.smoke else 20)
    train_run(data, config, args.output, args.device)
