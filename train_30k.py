"""Train every model on exactly 30,000 training rows.

The professor asked for the same training-set size for every algorithm:
30,000 rows each. The dataset is the synthetic stand-in, made larger so that
the 70/15/15 user-grouped split gives at least 30,000 training rows. The
training part is then capped to exactly 30,000 rows with a stratified sample.

What runs
---------
* All classical baselines from ``baselines.model_zoo`` (SVM, logistic
  regression, decision tree, KNN, random forest, XGBoost, MLP, 1D-CNN).
* The quantum VQC (CZ ring and CX ablation), trained with Adam through a
  differentiable PyTorch statevector simulator. COBYLA (the old optimiser)
  cannot train on 30,000 rows in a sensible time.
* Not run at 30,000: QSVM quantum kernel. Its kernel matrix has
  30,000 x 30,000 = 900,000,000 entries (3.6 GB in float32) and every pair
  needs a state overlap, so it is out of reach for this machine. It is
  reported as a limit, not silently kept at its old 300-row cap.

Every model gets the same rows, the same features (10, mutual information),
the same user-grouped split and the same seeds. Imbalance strategies are
``none`` and ``class_weight``; SMOTE is left out because it changes the
number of training rows.

Run:
    python train_30k.py                       # full study, 5 seeds
    python train_30k.py --stage report        # rebuild tables and report
    python train_30k.py --seeds 0 --models "Logistic regression"

Stages run in separate processes on purpose
-------------------------------------------
On this Mac, xgboost (loaded by ``baselines``) and heavy PyTorch complex
tensor work crash with a segfault when both are loaded in one process. So
``--stage all`` starts one process for the classical models (xgboost first,
torch after) and one process for the quantum models (torch only), then a
third process builds the report. The CSV store makes every stage resumable.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data_loader import RAW_FEATURES, synthetic_table  # noqa: E402
from features import Split, prepare, user_split  # noqa: E402

OUT = ROOT / "results_30k"
TARGET_ROWS = 30000
STRATEGIES = ["none", "class_weight"]
SEEDS = [0, 1, 2, 3, 4]
N_USERS = 1600
N_DAYS = 30
N_INSIDERS = 160  # 10% of users, same ratio as the 200-user generator

COLUMNS = [
    "model", "strategy", "split", "n_features", "implementation", "params", "seed",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tpr", "fpr",
    "fit_seconds", "inference_ms", "tp", "tn", "fp", "fn", "note",
]


# --------------------------------------------------------------------------
# Data: bigger synthetic table, exactly 30,000 training rows per split
# --------------------------------------------------------------------------
def capped_split(frame: pd.DataFrame, seed: int, n_train: int = TARGET_ROWS) -> Split:
    """User-grouped split, then a stratified cap of the training part."""
    split = user_split(frame, seed)
    labels = frame["label"].to_numpy()
    idx = split.train
    if len(idx) < n_train:
        raise RuntimeError(f"only {len(idx)} training rows, need {n_train}")
    pos = idx[labels[idx] == 1]
    neg = idx[labels[idx] == 0]
    n_pos = int(round(n_train * len(pos) / len(idx)))
    n_neg = n_train - n_pos
    rng = np.random.default_rng(seed + 99991)
    keep = np.concatenate(
        [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
    )
    keep.sort()
    return Split(
        train=keep,
        val=split.val,
        test=split.test,
        kind=split.kind,
        n_users_train=split.n_users_train,
        n_users_test=split.n_users_test,
    )


def build_frame() -> pd.DataFrame:
    return synthetic_table(n_users=N_USERS, n_days=N_DAYS, n_insiders=N_INSIDERS, seed=7)


# --------------------------------------------------------------------------
# Small shared store
# --------------------------------------------------------------------------
def load_done(path: Path) -> set:
    if path.exists():
        frame = pd.read_csv(path)
        return set(zip(frame["model"].astype(str), frame["strategy"].astype(str), frame["seed"].astype(int)))
    return set()


def append_row(path: Path, row: Dict[str, object]) -> None:
    frame = pd.DataFrame([{key: row.get(key) for key in COLUMNS}])
    header = not path.exists()
    frame.to_csv(path, mode="a", header=header, index=False)


def metrics_row(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, object]:
    """All reported metrics, same definitions as train_eval.compute_metrics."""
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix, f1_score,
        precision_score, recall_score, roc_auc_score,
    )

    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, proba) if y_true.sum() else float("nan"),
        "tpr": tpr, "fpr": fpr, "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# --------------------------------------------------------------------------
# Stage 1: classical baselines (xgboost + sklearn + torch in one process)
# --------------------------------------------------------------------------
def stage_classical(seeds: Sequence[int], wanted: set, cap: int) -> None:
    from baselines import fit_baseline, model_zoo, predict_with_timing
    from train_eval import count_params  # noqa: F401  (train_eval loaded after baselines)

    frame = build_frame()
    OUT.mkdir(exist_ok=True)
    runs_path = OUT / "runs_30k.csv"
    done = load_done(runs_path)
    for seed in seeds:
        split = capped_split(frame, seed, cap)
        assert len(split.train) == cap
        prepared = prepare(frame, split, n_features=10, method="mi")
        assert not set(prepared.groups_train) & set(prepared.groups_test), "user leakage"
        print(f"[classical seed {seed}] train={len(prepared.X_train)} "
              f"pos={int(prepared.y_train.sum())} test={len(prepared.X_test)}", flush=True)
        for spec in model_zoo(prepared.n_features):
            if spec.name not in wanted:
                continue
            for strategy in STRATEGIES:
                key = (spec.name, strategy, seed)
                if key in done:
                    continue
                try:
                    model, best, fit_seconds, _ = fit_baseline(
                        spec, strategy, prepared.X_train, prepared.y_train, seed=seed
                    )
                except Exception as exc:
                    print(f"  {spec.name} {strategy}: NOT RUN {type(exc).__name__}: {exc}", flush=True)
                    continue
                labels, proba, seconds = predict_with_timing(model, prepared.X_test)
                metrics = metrics_row(prepared.y_test, proba)
                row = {
                    "model": spec.name, "strategy": strategy, "split": prepared.split.kind,
                    "n_features": prepared.n_features, "implementation": spec.note,
                    "params": count_params(model), "seed": seed, **metrics,
                    "fit_seconds": fit_seconds, "inference_ms": seconds * 1000.0,
                    "note": f"train rows {len(prepared.X_train)}; tuned: " +
                            ", ".join(f"{k}={v}" for k, v in best.items()),
                }
                append_row(runs_path, row)
                done.add(key)
                print(f"  {spec.name:22s} {strategy:12s} F1={metrics['f1']:.3f} "
                      f"fit={fit_seconds:.1f}s", flush=True)


# --------------------------------------------------------------------------
# Stage 2: quantum VQC (torch only, no xgboost in this process)
# --------------------------------------------------------------------------
def stage_quantum(seeds: Sequence[int], wanted: set, cap: int,
                  epochs: int, batch_size: int, lr: float) -> None:
    import torch
    import torch.nn.functional as F
    from torch_models import TorchVQC, count_parameters

    frame = build_frame()
    OUT.mkdir(exist_ok=True)
    runs_path = OUT / "runs_30k.csv"
    done = load_done(runs_path)
    for seed in seeds:
        split = capped_split(frame, seed, cap)
        assert len(split.train) == cap
        prepared = prepare(frame, split, n_features=10, method="mi")
        print(f"[quantum seed {seed}] train={len(prepared.X_train)} "
              f"pos={int(prepared.y_train.sum())} test={len(prepared.X_test)}", flush=True)
        for entangler, name in (("cz", "Quantum VQC (CZ)"), ("cx", "Quantum VQC (CX)")):
            if name not in wanted:
                continue
            for strategy in STRATEGIES:
                key = (name, strategy, seed)
                if key in done:
                    continue
                record = run_vqc(
                    TorchVQC, F, torch, prepared, entangler, strategy, seed,
                    epochs, batch_size, lr, count_parameters,
                )
                append_row(runs_path, record)
                done.add(key)
                print(f"  {name:22s} {strategy:12s} F1={record['f1']:.3f} "
                      f"fit={record['fit_seconds']:.1f}s", flush=True)


def run_vqc(TorchVQC, F, torch, prepared, entangler: str, strategy: str, seed: int,
            epochs: int, batch_size: int, lr: float, count_parameters) -> Dict[str, object]:
    model = TorchVQC(n_qubits=prepared.n_features, blocks=2, entangler=entangler, seed=seed)
    n_params = count_parameters(model)
    assert n_params == 51, f"expected 51 VQC parameters, got {n_params}"

    angles = prepared.angles_train.astype(np.float32)
    y = prepared.y_train.astype(np.float32)
    n = len(y)
    X_t = torch.from_numpy(angles)
    y_t = torch.from_numpy(y)
    if strategy == "class_weight":
        pos = float(y.sum())
        neg = float(n - pos)
        weights = np.where(y == 1.0, n / (2.0 * max(pos, 1.0)), n / (2.0 * max(neg, 1.0))).astype(np.float32)
        w_t: Optional[torch.Tensor] = torch.from_numpy(weights)
    else:
        w_t = None

    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    started = time.perf_counter()
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = torch.from_numpy(order[start:start + batch_size])
            optimiser.zero_grad()
            logits = model(X_t[batch])
            bce = F.binary_cross_entropy_with_logits(logits, y_t[batch], reduction="none")
            loss = (bce * w_t[batch]).mean() if w_t is not None else bce.mean()
            loss.backward()
            optimiser.step()
    fit_seconds = time.perf_counter() - started

    model.eval()
    test_angles = torch.from_numpy(prepared.angles_test.astype(np.float32))
    started = time.perf_counter()
    with torch.no_grad():
        proba = torch.sigmoid(model(test_angles)).numpy()
    inference_ms = (time.perf_counter() - started) * 1000.0 / max(len(proba), 1)
    metrics = metrics_row(prepared.y_test, proba)
    label = "CZ ring" if entangler == "cz" else "CX ring (ablation)"
    return {
        "model": f"Quantum VQC ({'CZ' if entangler == 'cz' else 'CX'})",
        "strategy": strategy, "split": prepared.split.kind,
        "n_features": prepared.n_features,
        "implementation": (
            "PyTorch statevector (complex64), "
            f"{'CZ' if entangler == 'cz' else 'CX'} ring, Adam (COBYLA too slow at 30k rows)"
        ),
        "params": n_params, "seed": seed, **metrics,
        "fit_seconds": fit_seconds, "inference_ms": inference_ms,
        "note": f"{label}; Adam epochs {epochs}, batch {batch_size}, lr {lr}; train rows {len(y)}",
    }


# --------------------------------------------------------------------------
# Stage 3: aggregate, tables, report, figures
# --------------------------------------------------------------------------
def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    runs = runs.copy()
    runs["split"] = runs["split"].astype(str).str.replace(r" \(seed \d+\)", "", regex=True)
    keys = ["model", "strategy", "n_features", "split"]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
               "tpr", "fpr", "fit_seconds", "inference_ms"]
    grouped = runs.groupby(keys, dropna=False)
    out = grouped[metrics].agg(["mean", "std"]).reset_index()
    out.columns = ["_".join([c for c in col if c]).strip("_") for col in out.columns.to_flat_index()]
    out["seeds"] = grouped.size().to_numpy()
    out["params"] = grouped["params"].median().to_numpy()
    out["implementation"] = grouped["implementation"].first().to_numpy()
    out["note"] = grouped["note"].first().to_numpy()
    return out.sort_values("f1_mean", ascending=False).reset_index(drop=True)


def write_report(agg: pd.DataFrame, meta: Dict[str, object], path: Path) -> None:
    def best(model: str) -> Tuple[str, float, float]:
        rows = agg[agg["model"] == model]
        if not len(rows):
            return "-", float("nan"), float("nan")
        row = rows.loc[rows["f1_mean"].idxmax()]
        return str(row["strategy"]), float(row["f1_mean"]), float(row["f1_std"])

    names = list(dict.fromkeys(agg.sort_values("f1_mean", ascending=False)["model"]))
    cz = best("Quantum VQC (CZ)")
    cx = best("Quantum VQC (CX)")
    lines = [
        "# 30,000-row run: every model on the same 30,000 training rows",
        "",
        "Generated from `results_30k/runs_30k.csv` and `results_30k/main_results_30k.csv`.",
        f"Data: **{meta['data_source']}** synthetic stand-in, {meta['rows']} user-days, "
        f"{meta['users']} users, {meta['malicious_days']} malicious rows "
        f"({meta['class_rate']:.2%}).",
        f"Training rows per model per seed: **{meta['train_rows']}** (capped stratified sample "
        "of a user-grouped 70/15/15 split; no user is in two parts).",
        f"Seeds: {meta['seeds']}. Imbalance strategies: {', '.join(meta['strategies'])}. "
        "SMOTE is not used because it changes the number of training rows.",
        "",
        "## Result table (best strategy by mean F1, mean ± std over seeds)",
        "",
        "| Model | Params | Strategy | Accuracy | Precision | Recall | F1 | PR-AUC |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for name in names:
        rows = agg[agg["model"] == name]
        row = rows.loc[rows["f1_mean"].idxmax()]
        lines.append(
            f"| {name} | {int(row['params']) if pd.notna(row['params']) else '-'} "
            f"| {row['strategy']} | {row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f} "
            f"| {row['precision_mean']:.3f}±{row['precision_std']:.3f} "
            f"| {row['recall_mean']:.3f}±{row['recall_std']:.3f} "
            f"| {row['f1_mean']:.3f}±{row['f1_std']:.3f} "
            f"| {row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} |"
        )
    lines += [
        "",
        "## What changed",
        "",
        f"- Every model trains on exactly {meta['train_rows']} rows. The old study trained "
        "classical models on all training rows (about 4,800) and capped the quantum model at 500.",
        "- The dataset is larger synthetic data (1,600 users, 30 days) so the train split can "
        "hold 30,000 rows. It is still synthetic, not CERT.",
        "- The quantum VQC keeps the same 51 trainable parameters and the CZ (or CX) ring, "
        "but is trained with Adam through a PyTorch statevector simulator instead of COBYLA. "
        "COBYLA cannot search on 30,000 rows in a sensible time.",
        "- SMOTE is dropped: it adds synthetic rows, which would break the equal 30,000-row rule.",
        "- QSVM is not run at 30,000 rows: its kernel matrix is 30,000 x 30,000 (900 million "
        "entries, 3.6 GB in float32) and every pair needs a state overlap.",
        "",
        "## Headline numbers",
        "",
        f"- Quantum VQC (CZ): best F1 {cz[1]:.3f} ± {cz[2]:.3f} ({cz[0]} strategy).",
        f"- Quantum VQC (CX): best F1 {cx[1]:.3f} ± {cx[2]:.3f} ({cx[0]} strategy).",
    ]
    if len(agg):
        top = agg.sort_values("f1_mean", ascending=False).iloc[0]
        lines += [f"- Best model overall: {top['model']} with F1 {top['f1_mean']:.3f} ± {top['f1_std']:.3f}."]
    lines += [
        "",
        "## Limits",
        "",
        "1. Synthetic data only. These numbers describe the generator, not CMU CERT.",
        "2. All models train on the same rows, but their model sizes still differ "
        "(0 to about 100,000 stored parameters); the professor asked for equal training rows, not equal weights.",
        "3. The quantum simulator is exact and noiseless, on a CPU. PyTorch MPS (the Mac GPU) "
        "does not support backward through complex tensors, so the VQC runs on the CPU.",
        "4. QSVM is missing from this table because it cannot train on 30,000 rows here.",
        "5. The classical models use a small 3-fold grid search; the VQC uses fixed Adam settings. "
        "Tuning budgets are not equal.",
        "",
    ]
    path.write_text("\n".join(lines))


def make_figures(agg: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = agg.sort_values("f1_mean", ascending=False).drop_duplicates("model")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    colours = ["#1f6f8b" if str(m).startswith("Quantum") else "#8899a6" for m in best["model"]]
    ax.barh(best["model"], best["f1_mean"], xerr=best["f1_std"], color=colours, alpha=0.9, capsize=2)
    ax.set_xlabel("F1 (mean of seeds, error bar = std)")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title("Every model trained on 30,000 rows (synthetic data)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "f1_bar_30k.png", dpi=170)
    plt.close(fig)

    cols = ["model", "params", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "pr_auc_mean"]
    labels = ["Model", "Params", "Acc", "Prec", "Rec", "F1", "PR-AUC"]
    rows = best[cols].copy()
    for c in cols[2:]:
        rows[c] = rows[c].map(lambda v: f"{v:.3f}")
    rows["params"] = rows["params"].map(lambda v: "-" if pd.isna(v) else str(int(v)))
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * (len(rows) + 2) + 0.6))
    ax.axis("off")
    table = ax.table(cellText=rows.values.tolist(), colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5dd")
        if r == 0:
            cell.set_facecolor("#e8eef3")
            cell.set_text_props(weight="bold")
    ax.set_title("30,000 training rows per model (synthetic data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "table_30k.png", dpi=180)
    plt.close(fig)


QUANTUM_ORDER = ["Quantum VQC (CZ)", "Quantum VQC (CX)", "QSVM (fidelity kernel, CZ)"]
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


def full_table_rows(agg: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Every model and strategy row, quantum first, like table_all_rows.png."""
    quantum = agg[agg["model"].isin(QUANTUM_ORDER[:2])].copy()
    quantum["rank"] = quantum["model"].map({n: i for i, n in enumerate(QUANTUM_ORDER[:2])})
    quantum = quantum.sort_values(["rank", "f1_mean"], ascending=[True, False])
    classical = agg[~agg["model"].isin(QUANTUM_ORDER)].sort_values(["f1_mean", "model"], ascending=[False, True])
    rows = []
    for _, r in pd.concat([quantum, classical], ignore_index=True).iterrows():
        rows.append({
            "model": r["model"],
            "short": SHORT_NAMES.get(r["model"], r["model"]),
            "strategy": r["strategy"],
            "accuracy": r["accuracy_mean"],
            "precision": r["precision_mean"],
            "recall": r["recall_mean"],
            "f1": r["f1_mean"],
            "f1_std": r["f1_std"],
            "pr_auc": r["pr_auc_mean"],
            "fit_seconds": r["fit_seconds_mean"],
            "inference_ms": r["inference_ms_mean"],
        })
    rows.append({
        "model": "QSVM (fidelity kernel, CZ)",
        "short": "QSVM-CZ",
        "strategy": "class_weight",
        "accuracy": None, "precision": None, "recall": None,
        "f1": None, "f1_std": None, "pr_auc": None,
        "fit_seconds": None, "inference_ms": None,
    })
    return pd.DataFrame(rows)


def write_full_table(full: pd.DataFrame) -> None:
    full.to_csv(OUT / "table_all_rows_30k.csv", index=False)

    def num(value, fmt: str) -> str:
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
        is_quantum = str(r["model"]).startswith("Quantum") or str(r["model"]).startswith("QSVM")
        tint = "#eaf3f7" if is_quantum else ("#ffffff" if row % 2 else "#f7f7f7")
        for column in range(len(headers)):
            table[(row, column)].set_facecolor(tint)
            if str(r["model"]).startswith("Quantum"):
                table[(row, column)].set_text_props(weight="bold" if column == 0 else "normal")
    axes.set_title(
        "Malicious user prediction: every model and every imbalance strategy\n"
        "Every model trains on 30,000 rows (same rows per seed), 10 selected features, "
        "user-grouped 70/15/15 split, mean over 5 seeds",
        fontsize=10, pad=14,
    )
    figure.text(
        0.5, 0.010,
        "Source: synthetic stand-in (not CERT). F1 shows mean±std over seeds.\n"
        "QSVM-CZ is not run at 30,000 rows: the kernel matrix is too large for this machine. "
        "SMOTE is not used because it changes the number of training rows.",
        ha="center", fontsize=7.0, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(OUT / "table_all_rows_30k.png", dpi=220)
    plt.close(figure)

    md = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in cells:
        md.append("| " + " | ".join(row) + " |")
    md.append("")
    md.append("All rows come from the 30,000-row run (every model trains on 30,000 rows, "
              "same rows per seed, mean over 5 seeds). QSVM-CZ was not run at 30,000 rows: "
              "its kernel matrix is too large for this machine. SMOTE is not used because "
              "it changes the number of training rows.")
    (OUT / "table_all_rows_30k.md").write_text("\n".join(md))

    def esc(text: object) -> str:
        value = str(text)
        for bad, good in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                          ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$")]:
            value = value.replace(bad, good)
        return value

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\begin{tabular}{@{}l l r r r l r r r@{}}", r"\toprule",
        " & ".join(esc(h) for h in headers) + r" \\", r"\midrule",
    ]
    for row in cells:
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{All models and strategies in the 30,000-row study. "
              r"QSVM was not run at 30,000 rows (kernel matrix too large); SMOTE is not used.}",
              r"\end{table*}", ""]
    (OUT / "table_all_rows_30k.tex").write_text("\n".join(lines))


def stage_report(seeds: Sequence[int], cap: int, epochs: int, batch: int, lr: float) -> None:
    runs_path = OUT / "runs_30k.csv"
    frame_data = build_frame()
    runs = pd.read_csv(runs_path)
    runs = runs[runs["seed"].isin(seeds)].reset_index(drop=True)
    # Correct the CX implementation text saved by the earlier run.
    runs.loc[runs["model"] == "Quantum VQC (CX)", "implementation"] = (
        "PyTorch statevector (complex64), CX ring, Adam (COBYLA too slow at 30k rows)"
    )
    runs.loc[runs["model"] == "Quantum VQC (CZ)", "implementation"] = (
        "PyTorch statevector (complex64), CZ ring, Adam (COBYLA too slow at 30k rows)"
    )
    agg = aggregate(runs)
    agg.to_csv(OUT / "main_results_30k.csv", index=False)

    # Table in the same columns as the old table2_style.
    table_rows = []
    for _, row in agg.iterrows():
        table_rows.append({
            "model": row["model"], "strategy": row["strategy"],
            "dataset": "synthetic 30k, user-day", "implementation": row["implementation"],
            "params": int(row["params"]) if pd.notna(row["params"]) else "-",
            "result": (
                f"acc {row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f}, "
                f"prec {row['precision_mean']:.3f}, rec {row['recall_mean']:.3f}, "
                f"F1 {row['f1_mean']:.3f}±{row['f1_std']:.3f}, "
                f"PR-AUC {row['pr_auc_mean']:.3f}"
            ),
        })
    table = pd.DataFrame(table_rows)
    table.to_csv(OUT / "table2_style_30k.csv", index=False)

    def esc(value: object) -> str:
        text = str(value)
        for bad, good in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                          ("_", r"\_"), ("#", r"\#")]:
            text = text.replace(bad, good)
        return text

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\begin{tabular}{@{}p{0.24\textwidth}p{0.12\textwidth}p{0.11\textwidth}p{0.22\textwidth}p{0.07\textwidth}p{0.19\textwidth}@{}}",
        r"\toprule",
        r"Model / approach & Strategy & Dataset & Implementation & Params & Result \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(
            " & ".join(esc(row[c]) for c in ["model", "strategy", "dataset", "implementation", "params", "result"])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{All models trained on 30,000 synthetic user-days. QSVM not run (kernel too large).}",
              r"\end{table*}", ""]
    (OUT / "table2_style_30k.tex").write_text("\n".join(lines))

    full = full_table_rows(agg, cap)
    write_full_table(full)

    meta = {
        "data_source": "synthetic",
        "rows": int(len(frame_data)),
        "users": int(frame_data["user_id"].nunique()),
        "malicious_days": int(frame_data["label"].sum()),
        "class_rate": float(frame_data["label"].mean()),
        "train_rows": int(cap),
        "seeds": list(seeds),
        "strategies": STRATEGIES,
        "generator": {"n_users": N_USERS, "n_days": N_DAYS, "n_insiders": N_INSIDERS, "seed": 7},
        "quantum_optimizer": {"name": "Adam", "epochs": epochs, "batch": batch, "lr": lr,
                              "params": 51, "device": "cpu"},
        "not_run": {"QSVM (fidelity kernel, CZ)":
                    "not run at 30,000 rows: kernel matrix 30,000x30,000 = 900M entries (~3.6 GB float32) "
                    "and 900M state overlaps; not feasible on this machine"},
        "python": platform.python_version(),
        "features_used": RAW_FEATURES,
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "run_metadata_30k.json").write_text(json.dumps(meta, indent=2))
    write_report(agg, meta, OUT / "analysis_30k.md")
    make_figures(agg)
    print(f"[report] wrote {len(agg)} model/strategy rows to {OUT}", flush=True)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train every model on 30,000 rows.")
    parser.add_argument("--stage", choices=["all", "classical", "quantum", "report"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=6, help="Adam epochs for the VQC")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--cap", type=int, default=TARGET_ROWS)
    args = parser.parse_args(argv)
    OUT.mkdir(exist_ok=True)

    if args.stage == "all":
        base = [sys.executable, str(Path(__file__).resolve()),
                "--seeds", *[str(s) for s in args.seeds],
                "--epochs", str(args.epochs), "--batch", str(args.batch),
                "--lr", str(args.lr), "--cap", str(args.cap)]
        if args.models:
            base += ["--models", *args.models]
        t0 = time.perf_counter()
        for stage in ("classical", "quantum"):
            rc = subprocess.call(base + ["--stage", stage])
            if rc != 0:
                print(f"[stage {stage}] exit code {rc}", flush=True)
                return rc
        rc = subprocess.call(base + ["--stage", "report"])
        print(f"[all] finished in {time.perf_counter() - t0:.0f}s", flush=True)
        return rc

    if args.stage == "classical":
        from baselines import model_zoo
        classical = [spec.name for spec in model_zoo(10)]
        wanted = set(args.models) if args.models else set(classical)
        stage_classical(args.seeds, wanted, args.cap)
        return 0
    if args.stage == "quantum":
        quantum = ["Quantum VQC (CZ)", "Quantum VQC (CX)"]
        wanted = set(args.models) if args.models else set(quantum)
        stage_quantum(args.seeds, wanted, args.cap, args.epochs, args.batch, args.lr)
        return 0

    stage_report(args.seeds, args.cap, args.epochs, args.batch, args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
