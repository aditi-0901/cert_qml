"""Make the report pictures from the saved results.

Run:  python make_figures.py

It reads results/main_results.csv and writes:

    results/table_main.png      the results table as a picture (quantum rows
                                first, no rows borrowed from the paper)
    results/table3_style.png    Table 3 layout: models as columns, metrics as
                                rows, values in percent
    results/fig_bars.png        Fig. 8 layout: a 2x2 panel of bars for
                                accuracy, precision, recall and F1
    results/fig_bars_all.png    Fig. 9 layout: one grouped bar chart over all
                                models for the four metrics

Only the N=10, user-grouped rows are used. The value shown for each model is
its best imbalance strategy by F1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
QUANTUM = ("Quantum VQC (CZ)", "Quantum VQC (CX)", "QSVM (fidelity kernel, CZ)")
ORDER = [
    "Quantum VQC (CZ)",
    "Quantum VQC (CX)",
    "QSVM (fidelity kernel, CZ)",
]
COLOURS = {
    "Quantum VQC (CZ)": "#1f6f8b",
    "Quantum VQC (CX)": "#8e44ad",
    "QSVM (fidelity kernel, CZ)": "#2c9e8f",
}
CLASSICAL_COLOURS = ["#d98880", "#e59866", "#f4d03f", "#a9dfbf", "#85c1e9", "#aeb6bf", "#d7bde2"]


def load_rows() -> pd.DataFrame:
    """One row per model: the best strategy by F1, at 10 features."""
    frame = pd.read_csv(RESULTS / "main_results.csv")
    frame = frame[(frame["n_features"] == 10) & (~frame["model"].isna())]
    frame = frame.sort_values("f1_mean", ascending=False).drop_duplicates("model")
    frame["family"] = frame["model"].map(lambda m: "quantum" if m in QUANTUM else "classical")
    head = frame[frame["model"].isin(ORDER)].copy()
    head["rank"] = head["model"].map({name: i for i, name in enumerate(ORDER)})
    head = head.sort_values("rank")
    tail = frame[~frame["model"].isin(ORDER)].sort_values("f1_mean", ascending=False)
    return pd.concat([head, tail], ignore_index=True)


def colour_for(name: str, index: int) -> str:
    if name in COLOURS:
        return COLOURS[name]
    return CLASSICAL_COLOURS[index % len(CLASSICAL_COLOURS)]


def short(name: str) -> str:
    return {
        "Quantum VQC (CZ)": "VQC-CZ",
        "Quantum VQC (CX)": "VQC-CX",
        "QSVM (fidelity kernel, CZ)": "QSVM-CZ",
        "SVM (RBF)": "SVM-RBF",
        "SVM (linear)": "SVM-lin",
        "Logistic regression": "LogReg",
        "Random forest": "RandForest",
        "Decision tree": "DecTree",
        "KNN (k=5)": "KNN",
        "MLP (feed-forward)": "MLP",
        "1D-CNN": "1D-CNN",
        "XGBoost": "XGBoost",
    }.get(name, name)


# --------------------------------------------------------------------------
# 1. The results table as a picture
# --------------------------------------------------------------------------
def table_picture(
    rows: pd.DataFrame,
    name: str = "table_main.png",
    title: str = "Malicious user prediction: all models run in this study",
) -> None:
    headers = ["Model", "Strategy", "Params", "Acc", "Prec", "Rec", "F1 (mean±std)", "PR-AUC", "Fit s", "Inf ms"]
    cells: List[List[str]] = []
    for _, r in rows.iterrows():
        params = r["params"]
        cells.append(
            [
                short(r["model"]),
                str(r["strategy"]),
                "–" if pd.isna(params) else f"{int(params):,}",
                f"{r['accuracy_mean']:.3f}",
                f"{r['precision_mean']:.3f}",
                f"{r['recall_mean']:.3f}",
                f"{r['f1_mean']:.3f}±{r['f1_std']:.3f}",
                f"{r['pr_auc_mean']:.3f}",
                f"{r['fit_seconds_mean']:.1f}",
                f"{r['inference_ms_mean']:.2f}",
            ]
        )

    figure, axes = plt.subplots(figsize=(11.2, 0.36 * (len(cells) + 2) + 1.1))
    axes.axis("off")
    table = axes.table(cellText=cells, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.28)
    for column, width in enumerate([0.17, 0.11, 0.09, 0.075, 0.075, 0.075, 0.16, 0.075, 0.06, 0.06]):
        for row in range(len(cells) + 1):
            table[(row, column)].set_width(width)
    for column in range(len(headers)):
        table[(0, column)].set_facecolor("#e8eef4")
        table[(0, column)].set_text_props(weight="bold")
    for row, (_, r) in enumerate(rows.iterrows(), start=1):
        tint = "#eaf3f7" if r["model"] in QUANTUM else ("#ffffff" if row % 2 else "#f7f7f7")
        for column in range(len(headers)):
            table[(row, column)].set_facecolor(tint)
            if r["model"] in QUANTUM:
                table[(row, column)].set_text_props(weight="bold" if column == 0 else "normal")
    axes.set_title(
        f"{title}\n10 selected features, user-grouped 70/15/15 split, mean over 5 seeds",
        fontsize=10, pad=14,
    )
    figure.text(
        0.5, 0.015,
        "Source: synthetic stand-in (not CERT). Values are rounded; F1 shows mean±std over seeds.",
        ha="center", fontsize=7.5, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(RESULTS / name, dpi=220)
    plt.close(figure)


# --------------------------------------------------------------------------
# 2. Table 3 layout: models as columns, metrics as rows, percent
# --------------------------------------------------------------------------
def table3_picture(rows: pd.DataFrame) -> None:
    chosen = [
        "Quantum VQC (CZ)", "Quantum VQC (CX)", "QSVM (fidelity kernel, CZ)",
        "SVM (RBF)", "Random forest", "XGBoost", "MLP (feed-forward)", "1D-CNN",
    ]
    frame = rows[rows["model"].isin(chosen)].set_index("model").loc[chosen]
    metrics = [("PA (accuracy)", "accuracy_mean"), ("PP (precision)", "precision_mean"),
               ("PR (recall)", "recall_mean"), ("PF (F1)", "f1_mean")]
    cells = [[label] + [f"{100 * frame.loc[name, column]:.2f}" for name in chosen]
             for label, column in metrics]
    headers = ["Metric"] + [short(name) for name in chosen]

    figure, axes = plt.subplots(figsize=(10.4, 2.9))
    axes.axis("off")
    table = axes.table(cellText=cells, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.45)
    for column in range(len(headers)):
        table[(0, column)].set_facecolor("#e8eef4")
        table[(0, column)].set_text_props(weight="bold")
    for row in range(1, len(metrics) + 1):
        table[(row, 0)].set_text_props(weight="bold")
        for column in range(1, len(headers)):
            name = chosen[column - 1]
            if name in QUANTUM:
                table[(row, column)].set_facecolor("#eaf3f7")
                table[(row, column)].set_text_props(weight="bold")
    axes.set_title("Comparison for performance metrics of all models (values in %)", fontsize=10, pad=10)
    figure.tight_layout()
    figure.savefig(RESULTS / "table3_style.png", dpi=220)
    plt.close(figure)


# --------------------------------------------------------------------------
# 3. Fig. 8 layout: 2x2 panel of bars
# --------------------------------------------------------------------------
def bars_panel(rows: pd.DataFrame) -> None:
    metrics = [("Accuracy", "accuracy_mean", "accuracy_std"),
               ("Precision", "precision_mean", "precision_std"),
               ("Recall", "recall_mean", "recall_std"),
               ("F1-score", "f1_mean", "f1_std")]
    labels = [short(name) for name in rows["model"]]
    colours = [colour_for(name, i) for i, name in enumerate(rows["model"])]

    figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    for ax, (title, centre, spread) in zip(axes.ravel(), metrics):
        values = 100 * rows[centre].to_numpy()
        errors = 100 * rows[spread].fillna(0).to_numpy()
        bars = ax.bar(labels, values, color=colours, edgecolor="black", linewidth=0.5,
                      yerr=errors, capsize=2.5, error_kw={"elinewidth": 0.8})
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=6.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 110)
        ax.set_ylabel(f"{title} (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelrotation=55, labelsize=7.5)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    handles = [Patch(facecolor=COLOURS[name], edgecolor="black", label=short(name)) for name in ORDER]
    handles.append(Patch(facecolor="#d98880", edgecolor="black", label="classical baselines"))
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=True)
    figure.suptitle("Performance of the CZ model against the baselines (mean of 5 seeds, error bar = 1 std)",
                    fontsize=11)
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    figure.savefig(RESULTS / "fig_bars.png", dpi=200)
    plt.close(figure)


# --------------------------------------------------------------------------
# 4. Fig. 9 layout: one chart, grouped bars, models in the legend
# --------------------------------------------------------------------------
def bars_grouped(rows: pd.DataFrame) -> None:
    metrics = [("PA", "accuracy_mean"), ("PP", "precision_mean"),
               ("PR", "recall_mean"), ("PF", "f1_mean")]
    count = len(rows)
    width = 0.8 / count
    colours = [colour_for(name, i) for i, name in enumerate(rows["model"])]

    figure, axes = plt.subplots(figsize=(11.2, 4.6))
    for index, (_, r) in enumerate(rows.iterrows()):
        values = [100 * r[column] for _, column in metrics]
        positions = [i + (index - count / 2 + 0.5) * width for i in range(len(metrics))]
        axes.bar(positions, values, width=width * 0.92, color=colours[index],
                 edgecolor="black", linewidth=0.3, label=short(r["model"]))
    axes.set_xticks(range(len(metrics)))
    axes.set_xticklabels([name for name, _ in metrics])
    axes.set_ylim(0, 110)
    axes.set_ylabel("Performance (%)")
    axes.set_title("Comparison for performance metrics over all models", fontsize=11)
    axes.grid(axis="y", alpha=0.3)
    axes.legend(ncol=5, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    figure.tight_layout()
    figure.savefig(RESULTS / "fig_bars_all.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def load_all_rows() -> pd.DataFrame:
    """Every run at 10 features, quantum first, then classical by F1."""
    frame = pd.read_csv(RESULTS / "main_results.csv")
    frame = frame[(frame["n_features"] == 10) & (~frame["model"].isna())]
    head = frame[frame["model"].isin(ORDER)].copy()
    head["rank"] = head["model"].map({name: i for i, name in enumerate(ORDER)})
    head = head.sort_values(["rank", "f1_mean"], ascending=[True, False])
    tail = frame[~frame["model"].isin(ORDER)].sort_values("f1_mean", ascending=False)
    return pd.concat([head, tail], ignore_index=True)


def main() -> None:
    rows = load_rows()
    print(rows[["model", "strategy", "f1_mean"]].to_string(index=False))
    table_picture(rows)
    # The same table with every strategy, for the appendix.
    all_rows = load_all_rows()
    table_picture(all_rows, name="table_all_rows.png",
                  title="Malicious user prediction: every model and every imbalance strategy")
    table3_picture(rows)
    bars_panel(rows)
    bars_grouped(rows)
    print("wrote table_main.png, table3_style.png, fig_bars.png, fig_bars_all.png")


if __name__ == "__main__":
    main()
