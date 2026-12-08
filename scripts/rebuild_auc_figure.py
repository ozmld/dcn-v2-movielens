"""Rebuild the working AUC figure on fresh axes and update its report embedding."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    figure_path = ROOT / "figures/main_auc_comparison.png"
    previous = figure_path.read_bytes()
    table = pd.read_csv(ROOT / "results/all_summary.csv")
    table = table.loc[table["group"].eq("all") & table["first_stage"].eq("main")]
    table = table.sort_values("auc_mean")
    figure, axes = plt.subplots(figsize=(8, 5.2), layout="constrained")
    bars = axes.barh(
        table["name"], table["auc_mean"], xerr=table["auc_std"], color="#287A82", capsize=3
    )
    axes.bar_label(bars, labels=[f"{value:.6f}" for value in table["auc_mean"]], padding=5)
    axes.set_xlim(0, 1)
    axes.set_xlabel("Test ROC-AUC (mean +/- training-seed std, n=3)")
    axes.set_ylabel("Configuration")
    axes.set_title("MovieLens-1M, split seed 2026")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="x", alpha=0.18)
    axes.set_axisbelow(True)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    current = figure_path.read_bytes()
    report_path = ROOT / "report/hypotheses_and_results.html"
    report = report_path.read_text(encoding="utf-8")
    old_image = base64.b64encode(previous).decode()
    matches = report.count(old_image)
    if matches > 1:
        raise ValueError("Multiple matching AUC embeddings need review")
    if matches:
        report_path.write_text(
            report.replace(old_image, base64.b64encode(current).decode()), encoding="utf-8"
        )
    path = ROOT / "reproducibility/provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    for relative in ["figures/main_auc_comparison.png", "report/hypotheses_and_results.html"]:
        provenance["derived_files"][relative]["sha256"] = hashlib.sha256(
            (ROOT / relative).read_bytes()
        ).hexdigest()
    path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Rebuilt AUC figure from unchanged CSV; original source remains in handoff/figures.")


if __name__ == "__main__":
    main()
