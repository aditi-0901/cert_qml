"""Build full tables and pictures for advanced datasets, same models as 30k."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_advanced"

SHORT_NAMES = {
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
}

QUANTUM_MODELS = ["Quantum VQC (CZ)", "Quantum VQC (CX)", "QSVM (fidelity kernel, CZ)"]
STRATEGY_ORDER = {"class_weight": 0, "none": 1}


def build_full(dataset: str) -> pd.DataFrame:
    runs = pd.read_csv(OUT / "runs_full_all.csv")
    runs = runs[runs["dataset"] == dataset]
    if dataset == "quantum" and (OUT / "runs_full_quantum_tuned.csv").exists():
        tuned = pd.read_csv(OUT / "runs_full_quantum_tuned.csv")
        tuned["strategy"] = tuned["strategy"].fillna("class_weight")
        runs = pd.concat([runs[~runs["model"].str.startswith("Quantum VQC")], tuned],
                         ignore_index=True)
    runs["strategy"] = runs["strategy"].fillna("class_weight")
    rows = []
    for (model, strategy), g in runs.groupby(["model", "strategy"]):
        rows.append({
            "model": model,
            "short": SHORT_NAMES.get(model, model),
            "strategy": strategy,
            "accuracy": g["accuracy"].mean(),
            "precision": g["precision"].mean(),
            "recall": g["recall"].mean(),
            "f1": g["f1"].mean(),
            "f1_std": g["f1"].std(ddof=1) if len(g) > 1 else 0.0,
            "pr_auc": g["pr_auc"].mean(),
            "fit_seconds": g["fit_seconds"].mean(),
            "inference_ms": g["infer_ms"].mean(),
        })
    full = pd.DataFrame(rows)
    quantum = full[full["model"].isin(QUANTUM_MODELS)].copy()
    quantum["mrank"] = quantum["model"].map({m: i for i, m in enumerate(QUANTUM_MODELS)})
    quantum["srank"] = quantum["strategy"].map(STRATEGY_ORDER).fillna(9)
    quantum = quantum.sort_values(["mrank", "srank"])
    classical = full[~full["model"].isin(QUANTUM_MODELS)].copy()
    classical["srank"] = classical["strategy"].map(STRATEGY_ORDER).fillna(9)
    classical = classical.sort_values(["f1", "model", "srank"], ascending=[False, True, True])
    return pd.concat([quantum, classical], ignore_index=True).drop(columns=["mrank", "srank"])


def write_full(dataset: str, full: pd.DataFrame) -> None:
    base = f"table_all_rows_advanced_{dataset}"
    full.to_csv(OUT / f"{base}.csv", index=False)

    def num(value, fmt):
        return "–" if value is None or pd.isna(value) else fmt.format(value)

    headers = ["Model", "Strategy", "Acc", "Prec", "Rec",
               "F1 (mean±std)", "PR-AUC", "Fit s", "Inf ms"]
    cells = []
    for _, r in full.iterrows():
        f1 = "–" if pd.isna(r["f1"]) else f"{r['f1']:.3f}±{r['f1_std']:.3f}"
        cells.append([
            r["short"], str(r["strategy"]),
            num(r["accuracy"], "{:.3f}"), num(r["precision"], "{:.3f}"),
            num(r["recall"], "{:.3f}"), f1, num(r["pr_auc"], "{:.3f}"),
            num(r["fit_seconds"], "{:.1f}"), num(r["inference_ms"], "{:.2f}"),
        ])

    figure, axes = plt.subplots(figsize=(10.8, 0.355 * (len(cells) + 2) + 1.3))
    axes.axis("off")
    table = axes.table(cellText=cells, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1.0, 1.30)
    for column, width in enumerate([0.17, 0.13, 0.085, 0.085, 0.085, 0.18, 0.085, 0.07, 0.07]):
        for row in range(len(cells) + 1):
            table[(row, column)].set_width(width)
    for column in range(len(headers)):
        table[(0, column)].set_facecolor("#e8eef4")
        table[(0, column)].set_text_props(weight="bold")
    for row, (_, r) in enumerate(full.iterrows(), start=1):
        is_q = str(r["model"]).startswith("Quantum") or str(r["model"]).startswith("QSVM")
        tint = "#eaf3f7" if is_q else ("#ffffff" if row % 2 else "#f7f7f7")
        for column in range(len(headers)):
            table[(row, column)].set_facecolor(tint)
            if str(r["model"]).startswith("Quantum"):
                table[(row, column)].set_text_props(weight="bold" if column == 0 else "normal")
    axes.set_title(
        f"Advanced benchmark: {dataset} dataset, every model and strategy\n"
        "8 selected features, 60/20/20 split, threshold tuned on validation, mean over 3 seeds",
        fontsize=10, pad=14,
    )
    figure.text(
        0.5, 0.010,
        f"Source: {dataset} dataset. F1 shows mean±std over seeds. "
        "QSVM uses a capped subset of 200 training rows.",
        ha="center", fontsize=7.0, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(OUT / f"{base}.png", dpi=220)
    plt.close(figure)

    md = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in cells:
        md.append("| " + " | ".join(row) + " |")
    md.append("")
    md.append(f"All rows come from the advanced {dataset} benchmark (mean over 3 seeds).")
    (OUT / f"{base}.md").write_text("\n".join(md))

    def esc(text):
        value = str(text)
        for bad, good in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                          ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$")]:
            value = value.replace(bad, good)
        return value

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\begin{tabular}{@{}l l r r r l r r r@{}}", r"\toprule",
        " & ".join(esc(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in cells:
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Advanced benchmark, " + dataset + r" dataset.}",
              r"\end{table*}", ""]
    (OUT / f"{base}.tex").write_text("\n".join(lines))


def main():
    for dataset in ("breast", "moons", "quantum"):
        full = build_full(dataset)
        write_full(dataset, full)
        print(f"wrote table_all_rows_advanced_{dataset}.* ({len(full)} rows)")


if __name__ == "__main__":
    main()
