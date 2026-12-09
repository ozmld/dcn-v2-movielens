"""Equal-parameter anchor/self cross networks built from the frozen DCN core."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dcn_project as core  # noqa: E402 -- scripts live below the frozen core

BASE_CONFIG = ROOT / "configs/dropout_ema/split2026/element_0.1_ema_seed42/config.json"
CASES = {
    "full2": (2, None),
    "factor2": (2, [90, 90]),
    "anchor4": (4, [44, 45, 45, 45]),
    "self4": (4, [44, 45, 45, 45]),
}
SEEDS = [47, 48, 49, 50]
EXPECTED_PARAMETERS = 491149


class SelfCross(nn.Module):
    """Reuse a constructed CrossLayer's parameters without initialization or RNG draws."""

    def __init__(self, layer):
        super().__init__()
        self.kernel = layer.kernel
        self.bias = layer.bias

    def forward(self, x0, x):
        return x + x * (self.kernel(x) + self.bias)


def make_config(case, mode, seed, smoke=False):
    layers, ranks = CASES[case]
    baseline = core.Config(**json.loads(BASE_CONFIG.read_text()))
    return replace(baseline, name=f"{case}_{mode}", seed=seed, cross_layers=layers,
                   ranks=ranks, max_epochs=1 if smoke else 20)


def build_model(sizes, config, counts, case):
    layers, ranks = CASES[case]
    if config.cross_layers != layers or config.ranks != ranks:
        raise ValueError("Cross architecture and case disagree")
    model = core.Recommender(sizes, config, counts)
    if case == "self4":
        model.cross = nn.ModuleList(SelfCross(layer) for layer in model.cross)
    return model
