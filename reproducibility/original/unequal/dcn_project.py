"""DCN course experiments. See notebook for protocol and reproduction limitations."""
from __future__ import annotations
import argparse
import copy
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
from torch.utils.data import DataLoader, TensorDataset

# Explicit project choice: paper does not enumerate all six fields in prose.
FEATURES = ['user_id', 'movie_id', 'gender', 'age', 'occupation', 'zip']
SOURCE = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'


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
    # CPU fallback is deliberately preferred to untested MPS behavior.
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@dataclass
class Config:
    name: str = 'dcn_v2'
    model: str = 'dcn_v2'
    embedding_dim: int = 30
    hidden: tuple = (128, 64)
    cross_layers: int = 2
    ranks: tuple | None = None
    dropout_kind: str = 'none'  # none / element / field, before both branches
    dropout_p: float = 0.0
    frequency_l2: float = 0.0
    frequency_mode: str = "inverse_sqrt"
    seed: int = 42
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 20
    patience: int = 3
    min_delta: float = 1e-5
    workers: int = 0
    ema_decay: float = 0.0
    mix_experts: int = 4
    mix_rank: int = 16
    mix_ranks: tuple | None = None


def prepare_data(root='data', split_seed=2026, max_rows=None):
    """Split first; learn vocabularies and all frequency statistics from train only.

    max_rows is ONLY for smoke tests, never a reported reproduction.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'ml-1m.zip'
    if not archive.exists():
        tmp = archive.with_suffix('.download')
        urllib.request.urlretrieve(SOURCE, tmp)
        tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        ratings = pd.read_csv(z.open('ml-1m/ratings.dat'), sep='::', engine='python',
                              names=['user_id', 'movie_id', 'rating', 'timestamp'])
        users = pd.read_csv(z.open('ml-1m/users.dat'), sep='::', engine='python',
                            names=['user_id', 'gender', 'age', 'occupation', 'zip'],
                            dtype={'zip': str})
    frame = ratings.loc[ratings.rating.ne(3)].merge(users, on='user_id', validate='many_to_one')
    frame = frame.reset_index(drop=True)
    if max_rows is not None:
        frame = frame.sample(n=min(max_rows, len(frame)), random_state=split_seed).reset_index(drop=True)
    y = (frame.rating >= 4).to_numpy(dtype=np.float32)
    # Non-stratified random 80/10/10; save indices rather than infer paper's seed.
    train, rest = train_test_split(np.arange(len(frame)), test_size=.2, random_state=split_seed)
    valid, test = train_test_split(rest, test_size=.5, random_state=split_seed)
    splits = {'train': train, 'valid': valid, 'test': test}
    X = np.zeros((len(frame), len(FEATURES)), dtype=np.int64)
    vocab, sizes, counts = {}, [], []
    for j, field in enumerate(FEATURES):
        raw = frame[field].astype(str)
        values = sorted(raw.iloc[train].unique())
        mapping = {v: i + 1 for i, v in enumerate(values)}  # 0 = unknown
        X[:, j] = raw.map(mapping).fillna(0).to_numpy(dtype=np.int64)
        vocab[field] = mapping
        sizes.append(len(values) + 1)
        counts.append(np.bincount(X[train, j], minlength=sizes[-1]))
    # Train-derived frequency groups; thresholds never use validation/test labels.
    groups = {}
    for field in ['user_id', 'movie_id']:
        j = FEATURES.index(field)
        freq = counts[j][X[:, j]]
        cutoff = float(np.quantile(counts[j][1:], .25))
        groups[field] = {'freq': freq, 'cutoff': cutoff}
    directory = root / f'prepared_{split_seed}_{max_rows or "full"}'
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / 'split_indices.npz', **splits)
    write_json(directory / 'vocab.json', vocab)
    manifest = {
        'source': SOURCE, 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'rows': len(frame), 'split_seed': split_seed, 'features': FEATURES,
        'sizes': sizes, 'smoke_only': max_rows is not None,
        'labels': '1,2 -> 0; 4,5 -> 1; remove 3',
        'splits': {k: {'n': len(v), 'positive_rate': float(y[v].mean())} for k, v in splits.items()},
        'feature_protocol': 'Six chosen scalar fields; author exact field list/split not available.',
    }
    write_json(directory / 'manifest.json', manifest)
    return dict(X=X, y=y, splits=splits, sizes=sizes, counts=counts,
                groups=groups, manifest=manifest, directory=directory)


class CrossLayer(nn.Module):
    def __init__(self, d, version='v2', rank=None):
        super().__init__()
        self.version = version
        if version == 'v1':
            self.kernel = nn.Linear(d, 1, bias=False)
        elif rank is not None:
            if not 0 < rank <= d:
                raise ValueError('rank must be in [1, input dimension]')
            self.kernel = nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d, bias=False))
        else:
            self.kernel = nn.Linear(d, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x0, x):
        # V1 bias is outside the product; V2 bias is inside (paper Eq.1).
        if self.version == 'v1':
            return x + x0 * self.kernel(x) + self.bias
        return x + x0 * (self.kernel(x) + self.bias)


class MixCrossLayer(nn.Module):
    """Paper Eq.4: dense softmax gating of nonlinear low-rank experts.

    Shared bias b is inside x0 product. Rank is PER expert, not total.
    """
    def __init__(self, d, rank=16, experts=4, ranks=None):
        super().__init__()
        ranks = [rank]*experts if ranks is None else list(ranks)
        if len(ranks) != experts or any(not isinstance(a, int) or not 0 < a <= d for a in ranks):
            raise ValueError('One positive rank <= d per expert is required')
        self.ranks = tuple(ranks)
        self.V = nn.ModuleList(nn.Linear(d, a, bias=False) for a in ranks)
        self.C = nn.ModuleList(nn.Linear(a, a, bias=False) for a in ranks)
        self.U = nn.ModuleList(nn.Linear(a, d, bias=False) for a in ranks)
        self.gate = nn.Linear(d, experts, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x0, x):
        weights = self.gate(x).softmax(dim=-1)
        experts = torch.stack([u(torch.tanh(c(torch.tanh(v(x)))))
                               for v, c, u in zip(self.V, self.C, self.U)], dim=1)
        mixed = (weights.unsqueeze(-1) * experts).sum(dim=1)
        return x + x0 * (mixed + self.bias)


class ModelEMA:
    """Full parameter EMA, initialized from initial weights; no warmup/bias correction."""
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must be in (0,1)')
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        target = list(self.model.parameters())
        source = list(model.parameters())
        torch._foreach_mul_(target, self.decay)
        torch._foreach_add_(target, source, alpha=1-self.decay)
        # Buffers are fixed train-frequency statistics, not parameters to average.
        for a, b in zip(self.model.buffers(), model.buffers()):
            a.copy_(b)
        self.steps += 1


class Recommender(nn.Module):
    def __init__(self, sizes, config, counts=None):
        super().__init__()
        self.config = config
        self.sizes = sizes
        if config.model not in {'linear', 'mlp', 'dcn_v1', 'dcn_v2', 'dcn_mix'}:
            raise ValueError(config.model)
        if config.dropout_kind not in {'none', 'field', 'element'} or not 0 <= config.dropout_p < 1:
            raise ValueError('Invalid dropout configuration')
        if config.ranks is not None and (len(config.ranks) != config.cross_layers or config.model != 'dcn_v2'):
            raise ValueError('One rank per cross layer, DCN V2 only')
        if config.model == 'linear':
            # Exact linear one-hot model without materializing the sparse matrix.
            self.embeddings = nn.ModuleList(nn.Embedding(s, 1, padding_idx=0) for s in sizes)
            self.bias = nn.Parameter(torch.zeros(1))
            for emb in self.embeddings:
                nn.init.zeros_(emb.weight)
            return
        self.embeddings = nn.ModuleList(nn.Embedding(s, config.embedding_dim, padding_idx=0) for s in sizes)
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, std=.01)
            with torch.no_grad():
                emb.weight[0].zero_()
        d = len(sizes) * config.embedding_dim
        blocks, previous = [], d
        for width in config.hidden:
            blocks += [nn.Linear(previous, width), nn.ReLU()]
            previous = width
        self.deep = nn.Sequential(*blocks)
        self.cross = nn.ModuleList()
        if config.model.startswith('dcn'):
            for i in range(config.cross_layers):
                if config.model == 'dcn_mix':
                    self.cross.append(MixCrossLayer(d, config.mix_rank, config.mix_experts, config.mix_ranks))
                    continue
                self.cross.append(CrossLayer(d, 'v1' if config.model == 'dcn_v1' else 'v2',
                                             None if config.ranks is None else config.ranks[i]))
        self.head = nn.Linear(previous + (d if self.cross else 0), 1)
        if counts is not None:
            for i, cnt in enumerate(counts):
                # Explicit hypothesis: stronger shrinkage for rare IDs, mean scale = 1.
                if config.frequency_mode not in {"inverse_sqrt", "uniform"}:
                    raise ValueError(config.frequency_mode)
                weight = (1 / np.sqrt(np.maximum(cnt, 1)) if config.frequency_mode == "inverse_sqrt" else np.ones(len(cnt)))
                weight[1:] /= weight[1:].mean()
                weight[0] = 0
                self.register_buffer(f'freq_weight_{i}', torch.tensor(weight, dtype=torch.float32))

    def forward(self, x):
        e = torch.stack([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)
        if self.config.model == 'linear':
            return e.sum((1, 2)) + self.bias
        p = self.config.dropout_p
        if self.training and p:
            if self.config.dropout_kind == 'field':
                mask = e.new_empty(e.shape[0], e.shape[1], 1).bernoulli_(1 - p) / (1 - p)
                e = e * mask
            elif self.config.dropout_kind == 'element':
                e = nn.functional.dropout(e, p=p, training=True)
        x0 = e.flatten(1)
        deep = self.deep(x0)
        if self.cross:
            h = x0
            for layer in self.cross:
                h = layer(x0, h)
            deep = torch.cat([deep, h], dim=1)
        return self.head(deep).squeeze(1)

    def regularization(self):
        if not self.config.frequency_l2:
            return next(self.parameters()).new_zeros(())
        terms = []
        for i in [0, 1]:  # ONLY user/item IDs, full-vocabulary penalty, not minibatch-biased
            weight = getattr(self, f'freq_weight_{i}')
            terms.append((self.embeddings[i].weight.square().mean(1) * weight).sum() / (weight > 0).sum())
        return self.config.frequency_l2 * torch.stack(terms).mean()


class ResidentLoader:
    """GPU-resident data with the exact original DataLoader generator schedule.

    Consume base_seed and RandomSampler's final empty randperm to preserve every
    shuffled batch across epochs. CPU fallback used by equivalence tests.
    """
    def __init__(self, x, y, batch_size, seed, shuffle, device):
        self.x, self.y = x.to(device), y.to(device)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        n = len(self.y)
        torch.empty((), dtype=torch.int64).random_(generator=self.generator).item()
        if self.shuffle:
            order = torch.randperm(n, generator=self.generator).to(self.x.device)
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            if self.shuffle:
                idx = order[start:end]
                yield self.x[idx], self.y[idx]
            else:
                yield self.x[start:end], self.y[start:end]
        if self.shuffle:
            # RandomSampler consumes another randperm even when remainder is 0.
            torch.randperm(n, generator=self.generator)

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size


def loader(data, split, config, shuffle=False):
    idx = data['splits'][split]
    return ResidentLoader(torch.from_numpy(data['X'][idx]), torch.from_numpy(data['y'][idx]),
                          config.batch_size, config.seed, shuffle, device_auto())


def metrics(y, p):
    return {'logloss': float(log_loss(y, p, labels=[0, 1])),
            'auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'n': int(len(y))}


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    yy, pp = [], []
    for x, y in batches:
        pp.append(model(x.to(device)).sigmoid().cpu().numpy())
        yy.append(y.cpu().numpy())
    return np.concatenate(yy), np.concatenate(pp)


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def train_run(data, config, output='runs', device=None):
    """Train/validate only. Test split is deliberately not evaluated here."""
    device = device or device_auto()
    seed_all(config.seed)
    run = Path(output) / f'{config.name}_seed{config.seed}'
    run.mkdir(parents=True, exist_ok=False)  # do not silently overwrite experiments
    write_json(run / 'config.json', asdict(config))
    write_json(run / 'data_manifest.json', data['manifest'])
    write_json(run / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
        'numpy': np.__version__, 'device': str(device),
        'gpu': torch.cuda.get_device_name() if str(device).startswith('cuda') else None})
    model = Recommender(data['sizes'], config, data['counts']).to(device)
    ema = ModelEMA(model, config.ema_decay) if config.ema_decay else None
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    train_batches = loader(data, 'train', config, True)
    valid_batches = loader(data, 'valid', config)
    history, best, bad = [], float('inf'), 0
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        losses, n = 0., 0
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), y) + model.regularization()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            losses += loss.item() * len(y)
            n += len(y)
        evaluated = ema.model if ema is not None else model
        yy, pp = predict(evaluated, valid_batches, device)
        val = metrics(yy, pp)
        row = dict(epoch=epoch, train_objective=losses / n, valid_logloss=val['logloss'], valid_auc=val['auc'])
        if ema is not None:
            raw_y, raw_p = predict(model, valid_batches, device)
            row['raw_valid_logloss'] = metrics(raw_y, raw_p)['logloss']
            row['ema_steps'] = ema.steps
        history.append(row)
        pd.DataFrame(history).to_csv(run / 'history.csv', index=False)
        print(f'{config.name} seed={config.seed} epoch={epoch}: val_loss={val["logloss"]:.5f} auc={val["auc"]}', flush=True)
        if val['logloss'] < best - config.min_delta:
            best, bad = val['logloss'], 0
            torch.save(evaluated.state_dict(), run / 'best.pt')
            if ema is not None:
                torch.save(model.state_dict(), run / 'best_raw.pt')
            write_json(run / 'best_validation.json', dict(epoch=epoch, **val))
        else:
            bad += 1
        if bad >= config.patience:
            break
    sync(device)
    summary = {'name': config.name, 'seed': config.seed, 'best_valid_logloss': best,
               'epochs': len(history), 'train_seconds': time.perf_counter() - start,
               'parameters': sum(p.numel() for p in model.parameters()),
               'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20 if str(device).startswith('cuda') else None,
               'run': str(run)}
    write_json(run / 'summary.json', summary)
    return summary


def load_model(data, run, device):
    run = Path(run)
    saved = json.loads((run / 'data_manifest.json').read_text())
    if saved != data['manifest']:
        raise ValueError('Data protocol mismatch with checkpoint')
    config = Config(**json.loads((run / 'config.json').read_text()))
    model = Recommender(data['sizes'], config, data['counts']).to(device)
    model.load_state_dict(torch.load(run / 'best.pt', map_location=device, weights_only=True))
    return config, model


def evaluate_frozen(data, run, device=None):
    """Call only after freezing validation-based selections. Saves final predictions."""
    device = device or device_auto()
    run = Path(run)
    if (run / 'test_metrics.json').exists():
        return json.loads((run / 'test_metrics.json').read_text())
    config, model = load_model(data, run, device)
    y, p = predict(model, loader(data, 'test', config), device)
    idx = data['splits']['test']
    rows = [dict(group='all', **metrics(y, p))]
    for field, info in data['groups'].items():
        freq = info['freq'][idx]
        for label, mask in [('rare', freq <= info['cutoff']), ('other', freq > info['cutoff'])]:
            if mask.any():
                rows.append(dict(group=f'{field}_{label}', **metrics(y[mask], p[mask])))
    np.savez_compressed(run / 'test_predictions.npz', row_index=idx, y=y, p=p,
                        user_id=data['X'][idx, 0], movie_id=data['X'][idx, 1])
    result = dict(name=config.name, seed=config.seed, groups=rows)
    write_json(run / 'test_metrics.json', result)
    return result


def experiments():
    base = Config()
    configs = [replace(base, name=m, model=m) for m in ['linear', 'mlp', 'dcn_v1', 'dcn_v2']]
    configs += [replace(base, name=f'rank_{a}_{b}', ranks=(a, b)) for a, b in [(32, 32), (48, 16), (16, 48)]]
    configs += [replace(base, name=f'{kind}_{p}', dropout_kind=kind, dropout_p=p)
                for kind in ['element', 'field'] for p in [.05, .1]]
    return configs


def optional_frequency_configs():
    # Uniform weight decay is an essential control for this optional hypothesis.
    return [replace(Config(), name=f'uniform_wd_{w}', weight_decay=w) for w in [1e-5, 1e-4, 1e-3]] + [
        replace(Config(), name=f'freq_l2_{w}', frequency_l2=w) for w in [1e-5, 1e-4, 1e-3]]


def validation_table(output='runs'):
    return pd.DataFrame([json.loads(p.read_text()) for p in Path(output).glob('*/summary.json')])


def select_for_final(table):
    """Four baselines, all rank allocations, best p per dropout kind. No test access."""
    chosen = ['linear', 'mlp', 'dcn_v1', 'dcn_v2', 'rank_32_32', 'rank_48_16', 'rank_16_48']
    grouped = table.groupby('name').best_valid_logloss.mean()
    for prefix in ['element_', 'field_']:
        candidates = grouped[grouped.index.str.startswith(prefix)]
        if len(candidates):
            chosen.append(candidates.idxmin())
    return chosen


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='runs')
    parser.add_argument('--data', default='data')
    parser.add_argument('--model', default='dcn_v2', choices=['linear', 'mlp', 'dcn_v1', 'dcn_v2'])
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    data = prepare_data(args.data, max_rows=4096 if args.smoke else None)
    c = Config(name=args.model, model=args.model, max_epochs=1 if args.smoke else 20)
    train_run(data, c, args.output, args.device)
