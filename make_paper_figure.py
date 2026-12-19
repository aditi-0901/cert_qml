"""Build the paper figure for the quantum dataset results.

Reads results_advanced/table_all_rows_advanced_quantum.csv and writes
results_advanced/fig_qml_f1.pdf and fig_qml_f1.png. Each model family is
shown with its best strategy by F1, mean over three seeds with error bars.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_advanced"

QUANTUM = {"VQC-CZ", "VQC-CX", "QSVM-CZ"}

DISPLAY = {
    "VQC-CZ": "VQC-CZ (proposed)",
    "VQC-CX": "VQC-CX (ablation)",
    "QSVM-CZ": "QSVM-CZ",
    "SVM-RBF": "SVM-RBF",
    "XGBoost": "XGBoost",
    "1D-CNN": "1D-CNN",
    "RandForest": "Random forest",
    "KNN": "KNN",
    "MLP": "MLP",
    "SVM-lin": "SVM-lin",
    "LogReg": "Logistic regression",
    "DecTree": "Decision tree",
}

COLORS = {
    "VQC-CZ": "#14506e",
    "VQC-CX": "#5b8fa8",
    "QSVM-CZ": "#2a9d8f",
}
CLASSICAL_COLOR = "#7f8c99"


def main() -> None:
    frame = pd.read_csv(OUT / "table_all_rows_advanced_quantum.csv")
    best = (frame.sort_values("f1", ascending=False)
            .drop_duplicates("short", keep="first")
            .sort_values("f1", ascending=True)
            .reset_index(drop=True))

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.linewidth": 0.6,
    })

    height = 0.255 * len(best) + 0.55
    figure, axes = plt.subplots(figsize=(6.5, height))
    y = np.arange(len(best))

    for i, row in best.iterrows():
        short = row["short"]
        color = COLORS.get(short, CLASSICAL_COLOR)
        label = DISPLAY.get(short, short)
        axes.plot([0.79, row["f1"]], [i, i], color=color, linewidth=1.3, alpha=0.55, zorder=1)
        axes.errorbar(row["f1"], i, xerr=row["f1_std"], fmt="o", markersize=5.8,
                      color=color, ecolor=color, elinewidth=1.1, capsize=3.0, zorder=3)
        axes.text(min(row["f1"] + row["f1_std"] + 0.004, 0.975), i,
                  f"{row['f1']:.3f} \u00b1 {row['f1_std']:.3f}",
                  va="center", ha="left", fontsize=7.3, color="#20262c")

    axes.set_yticks(y)
    axes.set_yticklabels([DISPLAY.get(s, s) for s in best["short"]], fontsize=8.3)
    for tick, short in zip(axes.get_yticklabels(), best["short"]):
        if short == "VQC-CZ":
            tick.set_fontweight("bold")
            tick.set_color(COLORS["VQC-CZ"])
        elif short in QUANTUM:
            tick.set_color(COLORS[short])
        else:
            tick.set_color("#2b3137")
    axes.set_xlim(0.79, 0.986)
    axes.set_ylim(-0.65, len(best) - 0.35)
    axes.set_xlabel("Test F1 score (mean \u00b1 std over 3 seeds)", fontsize=8.6)
    axes.grid(axis="x", color="#d7dde2", linewidth=0.5, alpha=0.85)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="y", length=0, pad=4)
    axes.tick_params(axis="x", labelsize=7.8)
    figure.tight_layout()
    figure.savefig(OUT / "fig_qml_f1.pdf", bbox_inches="tight")
    figure.savefig(OUT / "fig_qml_f1.png", dpi=260, bbox_inches="tight")
    plt.close(figure)
    print("wrote fig_qml_f1.pdf and fig_qml_f1.png")


if __name__ == "__main__":
    main()
