"""Equal-parameter four-field models for the frozen MovieLens32M temporal cache."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dcn_project as core  # noqa: E402 -- scripts live below the frozen core
from experiments.high_order.models import SelfCross  # noqa: E402 -- frozen parameter-reusing wrapper

BASE_CONFIG = ROOT / "configs/dropout_ema/split2026/element_0.1_ema_seed42/config.json"
CASES = {"full2": (2, None), "anchor4": (4, [29, 30, 30, 30]), "self4": (4, [29, 30, 30, 30])}
SEEDS = [51, 52, 53]
SIZES = [169786, 41404, 1499, 136]
EXPECTED_PARAMETERS = 6437719
EMA_DECAY = 0.9999**16


def make_config(case, mode, seed, smoke=False):
    layers, ranks = CASES[case]
    baseline = core.Config(**json.loads(BASE_CONFIG.read_text()))
    return replace(baseline, name=f"{case}_{mode}", seed=seed, cross_layers=layers, ranks=ranks,
                   batch_size=2048, max_epochs=1 if smoke else 10, ema_decay=EMA_DECAY)


def build_model(sizes, config, counts, case):
    layers, ranks = CASES[case]
    if len(sizes) != 4 or config.cross_layers != layers or config.ranks != ranks:
        raise ValueError("Four-field model configuration and architecture disagree")
    model = core.Recommender(sizes, config, counts)
    if case == "self4":
        model.cross = nn.ModuleList(SelfCross(layer) for layer in model.cross)
    return model
