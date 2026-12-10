import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[3]
out = root / "large_temporal/results/2026-12-10-temporal"
large = json.loads((out / "final_analysis.json").read_text())
small = json.loads((root / "high_order/results/2026-12-10-matched/final_analysis.json").read_text())
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "svg.fonttype": "none",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
for i, (data, color) in enumerate([(small, "#b24b44"), (large, "#147e82")]):
    p = next(c for c in data["contrasts"] if c["name"] == "P")
    value = p["delta_bce"] * 1000
    low, high = np.array(p["ci97_5_bonferroni"]) * 1000
    axes[0].errorbar(
        value,
        i,
        xerr=[[value - low], [high - value]],
        fmt="o",
        color=color,
        capsize=4,
        markersize=7,
        linewidth=2,
    )
    axes[0].text(value, i - 0.18, f"{value:+.3f}", ha="center", color=color, fontsize=11)
axes[0].set(
    yticks=[0, 1],
    yticklabels=["ML1M · случайный split", "ML32M · временной split"],
    ylim=(1.5, -0.55),
    xlim=(-1.8, 2.6),
    xlabel="Δ LogLoss, тысячные\nself4 + R-Drop минус full2 + R-Drop",
)
axes[0].set_title("Основное сравнение P", loc="left", fontsize=13, pad=18)
cells = large["descriptive_cells"]
for offset, group, label, color in [
    (-0.16, "user_warm", "Известные пользователи", "#d0806f"),
    (0.16, "user_cold", "Новые пользователи", "#3e9497"),
]:
    values = [
        (
            cells[c + ".lambda1"]["groups"][group]["mean_seed_bce"]
            - cells[c + ".lambda0"]["groups"][group]["mean_seed_bce"]
        )
        * 1000
        for c in ["full2", "anchor4", "self4"]
    ]
    axes[1].barh(np.arange(3) + offset, values, height=0.28, color=color, label=label)
axes[1].set(
    yticks=range(3),
    yticklabels=["full2", "anchor4", "self4"],
    ylim=(2.65, -0.7),
    xlim=(-2.8, 8.6),
    xlabel="Δ LogLoss, тысячные\nс R-Drop минус без KL",
)
axes[1].set_title("Эффект R-Drop на ML32M", loc="left", fontsize=13, pad=18)
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(
    handles, labels, frameon=False, loc="center left", bbox_to_anchor=(0.68, 0.18), fontsize=8
)
for ax in axes:
    ax.axvline(0, color="#6b7280", linewidth=0.8, linestyle="--", zorder=0)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
fig.subplots_adjust(left=0.18, right=0.985, bottom=0.36, top=0.78, wspace=0.55)
fig.text(0.015, 0.93, "Высокий порядок и R-Drop: два разных результата", fontsize=15, weight="bold")
fig.text(
    0.015,
    0.10,
    "Слева: интервалы Bonferroni2 по пользователям, при фиксированных 4 / 3 обученных сидах. Меньше — лучше.",
    fontsize=8.5,
)
fig.text(
    0.015,
    0.05,
    "Справа: описательные средние трёх сидов, без интервалов для срезов. Масштаб, признаки и разбиения ML1M / ML32M различаются.",
    fontsize=8.5,
)
fig.savefig(out / "overview.svg", facecolor="white")
svg = out / "overview.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
fig.savefig(out / "overview.png", dpi=200, facecolor="white")
print(out / "overview.png")
