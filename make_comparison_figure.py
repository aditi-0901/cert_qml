"""Build compact comparison graphs for the quantum dataset results.

Writes:
  results_advanced/fig_qml_comparison.pdf and .png  (three-panel figure)
  results_advanced/fig_qml_f1_bar.png               (panel a alone)
  results_advanced/fig_qml_metrics.png              (panel b alone)
  results_advanced/fig_qml_time.png                 (panel c alone)
All values come from table_all_rows_advanced_quantum.csv.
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
METRIC_COLORS = ["#14506e", "#5b8fa8", "#2a9d8f", "#d97706"]


def best_per_family(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame.sort_values("f1", ascending=False)
            .drop_duplicates("short", keep="first")
            .reset_index(drop=True))


def style_axis(ax: plt.Axes) -> None:
    ax.grid(color="#d7dde2", linewidth=0.45, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.5, labelsize=6.2, pad=2)


def panel_f1(ax: plt.Axes, best: pd.DataFrame) -> None:
    data = best.sort_values("f1", ascending=True).reset_index(drop=True)
    y = np.arange(len(data))
    colors = [COLORS.get(s, CLASSICAL_COLOR) for s in data["short"]]
    ax.barh(y, data["f1"], height=0.66, color=colors, alpha=0.92,
            edgecolor="none", zorder=2)
    ax.errorbar(data["f1"], y, xerr=data["f1_std"], fmt="none",
                ecolor="#2b3137", elinewidth=0.65, capsize=1.8, zorder=3)
    for i, row in data.iterrows():
        ax.text(min(row["f1"] + row["f1_std"] + 0.004, 1.003), i,
                f"{row['f1']:.3f}", va="center", ha="left", fontsize=5.2,
                color="#20262c")
    labels = [DISPLAY.get(s, s) for s in data["short"]]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.0)
    for tick, short in zip(ax.get_yticklabels(), data["short"]):
        if short == "VQC-CZ":
            tick.set_fontweight("bold")
            tick.set_color(COLORS["VQC-CZ"])
        elif short in QUANTUM:
            tick.set_color(COLORS[short])
    ax.set_xlim(0.78, 1.01)
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.set_xlabel("Test F1 score (mean $\\pm$ std)", fontsize=6.5, labelpad=2)
    ax.set_title("(a) F1 by model family", fontsize=7.4, fontweight="bold", pad=4)
    style_axis(ax)


def panel_metrics(ax: plt.Axes, best: pd.DataFrame) -> None:
    models = ["VQC-CZ", "MLP", "SVM-RBF", "XGBoost", "VQC-CX", "QSVM-CZ"]
    metrics = ["accuracy", "precision", "recall", "f1"]
    names = ["Acc", "Prec", "Rec", "F1"]
    sub = best.set_index("short").loc[models]
    x = np.arange(len(models))
    width = 0.19
    for j, (metric, name, color) in enumerate(zip(metrics, names, METRIC_COLORS)):
        ax.bar(x + (j - 1.5) * width, sub[metric], width=width,
               label=name, color=color, alpha=0.92, edgecolor="none", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["VQC-CZ", "MLP", "SVM-RBF", "XGBoost", "VQC-CX", "QSVM-CZ"],
                       rotation=28, ha="right", fontsize=5.6)
    ax.set_ylim(0.80, 1.005)
    ax.set_ylabel("Score", fontsize=6.5, labelpad=1)
    ax.set_title("(b) Accuracy, precision, recall, F1", fontsize=7.4, fontweight="bold", pad=4)
    ax.legend(ncol=4, fontsize=5.4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.005), handlelength=0.9, columnspacing=0.6,
              handletextpad=0.3)
    style_axis(ax)
    ax.grid(axis="x", visible=False)


def panel_time(ax: plt.Axes, best: pd.DataFrame) -> None:
    for _, row in best.iterrows():
        short = row["short"]
        color = COLORS.get(short, CLASSICAL_COLOR)
        marker = "D" if short == "VQC-CZ" else ("^" if short in QUANTUM else "o")
        size = 28 if short == "VQC-CZ" else 17
        ax.scatter(row["fit_seconds"], row["f1"], s=size, color=color,
                   marker=marker, edgecolor="white", linewidth=0.45, zorder=3)
    offsets = {
        "VQC-CZ": (-6, 8), "VQC-CX": (-16, -15), "QSVM-CZ": (3, -12),
        "MLP": (-4, -15), "SVM-RBF": (-18, -14), "XGBoost": (-24, 6),
    }
    for short, (dx, dy) in offsets.items():
        row = best[best["short"] == short]
        if not row.empty:
            r = row.iloc[0]
            ax.annotate(short, (r["fit_seconds"], r["f1"]),
                        xytext=(dx, dy), textcoords="offset points",
                        ha="right" if short == "VQC-CZ" else "left",
                        fontsize=5.2, color=COLORS.get(short, "#2b3137"),
                        fontweight="bold" if short == "VQC-CZ" else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.00035, 120)
    ax.set_ylim(0.80, 1.005)
    ax.set_xlabel("Fit time (s, log scale)", fontsize=6.5, labelpad=2)
    ax.set_ylabel("Test F1 score", fontsize=6.5, labelpad=1)
    ax.set_title("(c) F1 vs fit time", fontsize=7.4, fontweight="bold", pad=4)
    ax.annotate("faster", xy=(0.0006, 0.815), xytext=(0.0006, 0.815),
                fontsize=5.6, color="#5d6b75", ha="left")
    style_axis(ax)
    ax.grid(which="minor", color="#e7ebee", linewidth=0.3)


def save_panel(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")

def main() -> None:
    frame = pd.read_csv(OUT / "table_all_rows_advanced_quantum.csv")
    best = best_per_family(frame)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#4a555e",
        "text.color": "#1b1f23",
        "axes.labelcolor": "#1b1f23",
        "xtick.color": "#2b3137",
        "ytick.color": "#2b3137",
    })

    single_ax = plt.figure(figsize=(3.0, 3.05))
    ax = single_ax.add_subplot(111)
    panel_f1(ax, best)
    single_ax.tight_layout()
    save_panel(single_ax, OUT / "fig_qml_f1_bar.png")
    plt.close(single_ax)

    single_ax = plt.figure(figsize=(3.2, 2.45))
    ax = single_ax.add_subplot(111)
    panel_metrics(ax, best)
    single_ax.tight_layout()
    save_panel(single_ax, OUT / "fig_qml_metrics.png")
    plt.close(single_ax)

    single_ax = plt.figure(figsize=(3.1, 2.45))
    ax = single_ax.add_subplot(111)
    panel_time(ax, best)
    single_ax.tight_layout()
    save_panel(single_ax, OUT / "fig_qml_time.png")
    plt.close(single_ax)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.72),
                             gridspec_kw={"width_ratios": [1.42, 1.12, 1.0],
                                          "wspace": 0.36})
    panel_f1(axes[0], best)
    panel_metrics(axes[1], best)
    panel_time(axes[2], best)
    fig.subplots_adjust(left=0.145, right=0.988, top=0.88, bottom=0.22)
    fig.savefig(OUT / "fig_qml_comparison.pdf")
    fig.savefig(OUT / "fig_qml_comparison.png", dpi=320)
    plt.close(fig)
    print("wrote fig_qml_comparison.pdf/.png and three single-panel PNGs")


if __name__ == "__main__":
    main()
