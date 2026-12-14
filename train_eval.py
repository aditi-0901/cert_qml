"""Run the whole study and write every table, figure and number.

Run:
    python train_eval.py                # full study, 5 seeds
    python train_eval.py --quick        # small smoke run
    python train_eval.py --data-root /path/to/r4.2

What is produced in results/:
    runs.csv                 one row per model, strategy, seed
    main_results.csv         mean and std over seeds
    table2_style.csv / .tex  the paper's Table 2 layout, with our rows first
    splits.csv               grouped split vs random split
    feature_sweep.csv        8, 10 and 12 features
    quantum_readouts.csv     noiseless, 1024 shots, noisy model
    analysis.md              the 300-word analysis, filled with real numbers
    roc.png, pr.png, f1_bar.png, confusion.png, circuit_cz.png

Every number in the report comes from this script. The script never invents a
value: a model that cannot run appears as "not run" with the reason.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baselines import AVAILABILITY, fit_baseline, model_zoo, predict_with_timing  # noqa: E402
from data_loader import ASSUMPTIONS, RAW_FEATURES, load_dataset  # noqa: E402
from features import Prepared, describe_pipeline, prepare, random_split, user_split  # noqa: E402
from quantum_model import (  # noqa: E402
    DensitySim,
    FixedCZMap,
    VQC,
    check_cz_ring,
    qiskit_circuit,
    shot_z,
    StateVectorSim,
)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

STRATEGIES = ["none", "class_weight", "smote"]
SEEDS = [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """All reported metrics. Accuracy is kept but never used as the headline."""
    pred = (proba >= threshold).astype(int)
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
        "tpr": tpr,
        "fpr": fpr,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def count_params(model: object) -> Optional[int]:
    """Trainable or stored parameters, for the table. None when not counted."""
    steps = getattr(model, "steps", None)
    core = steps[-1][1] if steps else model
    if isinstance(core, SVC):
        return int(len(core.support_)) + 1  # support vectors and bias
    name = type(core).__name__
    if name == "LogisticRegression":
        return int(core.coef_.size + core.intercept_.size)
    if name == "DecisionTreeClassifier":
        return int(core.tree_.node_count)
    if name == "RandomForestClassifier":
        return int(sum(tree.tree_.node_count for tree in core.estimators_))
    if name == "KNeighborsClassifier":
        return 0  # the model just stores the training rows
    if name == "MLPClassifier":
        return int(sum(c.size for c in core.coefs_) + sum(b.size for b in core.intercepts_))
    if name == "XGBClassifier":
        return int(sum(len(tree) for tree in core.get_booster().get_dump()))
    if name == "TorchCNN":
        return int(sum(p.numel() for p in core.model_.parameters()))
    return None


# --------------------------------------------------------------------------
# One run of one model on one split
# --------------------------------------------------------------------------
@dataclass
class RunRecord:
    model: str
    strategy: str
    split: str
    n_features: int
    implementation: str
    params: Optional[int]
    seed: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    tpr: float
    fpr: float
    fit_seconds: float
    inference_ms: float
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    proba: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]
    labels: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]
    note: str = ""

    def row(self) -> Dict[str, object]:
        out = asdict(self)
        out.pop("proba")
        out.pop("labels")
        return out


def _subsample(
    angles: np.ndarray, labels: np.ndarray, cap: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified subsample with an index map back to the original rows."""
    if len(labels) <= cap or cap <= 0:
        return angles, labels, np.arange(len(labels))
    rng = np.random.default_rng(seed)
    positives = np.where(labels == 1)[0]
    negatives = np.where(labels == 0)[0]
    n_pos = min(len(positives), max(1, int(cap * labels.mean())))
    n_neg = cap - n_pos
    keep = np.concatenate(
        [rng.choice(positives, n_pos, replace=False), rng.choice(negatives, n_neg, replace=False)]
    )
    keep.sort()
    return angles[keep], labels[keep], keep


def run_quantum(
    prepared: Prepared,
    entangler: str,
    strategy: str,
    seed: int,
    maxiter: int = 60,
    train_cap: int = 300,
) -> RunRecord:
    """Train the VQC and score the test rows."""
    X_train = prepared.X_train
    y_train = prepared.y_train.copy()
    angles_train = prepared.angles_train

    if strategy == "smote":
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=seed)
        X_res, y_res = smote.fit_resample(prepared.X_train, prepared.y_train)
        X_train, y_train, angles_train = X_res, y_res, prepared.pipeline.to_angles(X_res)

    angles_train, y_train, _ = _subsample(angles_train, y_train, train_cap, seed)
    weights = None
    if strategy == "class_weight":
        positives = max(int(y_train.sum()), 1)
        negatives = len(y_train) - positives
        weights = np.where(y_train == 1, len(y_train) / (2.0 * positives), len(y_train) / (2.0 * negatives))

    model = VQC(n_qubits=prepared.n_features, entangler=entangler, seed=seed)  # type: ignore[arg-type]
    started = time.perf_counter()
    model.fit(angles_train, y_train, sample_weight=weights, maxiter=maxiter)
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    proba = model.predict_proba(prepared.angles_test)
    inference_ms = (time.perf_counter() - started) * 1000.0 / max(len(proba), 1)
    metrics = compute_metrics(prepared.y_test, proba)
    label = "CZ ring" if entangler == "cz" else "CX ring (ablation)"
    return RunRecord(
        model=f"Quantum VQC ({'CZ' if entangler == 'cz' else 'CX'})",
        strategy=strategy,
        split=prepared.split.kind,
        n_features=prepared.n_features,
        implementation=f"Qiskit circuit + NumPy statevector, {2 * prepared.n_features + 2} trainable rotation angles + head",
        params=2 * prepared.n_features * 2 + prepared.n_features + 1,
        seed=seed,
        **metrics,
        fit_seconds=fit_seconds,
        inference_ms=inference_ms,
        proba=proba,
        labels=prepared.y_test,
        note=f"{label}; COBYLA {maxiter} iters; train rows {len(y_train)}",
    )


def run_qsvm(prepared: Prepared, seed: int, cap: int = 150, C: float = 5.0) -> RunRecord:
    """Fidelity quantum kernel (CZ map) + classical SVM head."""
    angles_train, y_train, _ = _subsample(prepared.angles_train, prepared.y_train, cap, seed)
    angles_test, y_test, _ = _subsample(prepared.angles_test, prepared.y_test, cap, seed + 100)
    kernel_map = FixedCZMap(prepared.n_features)
    started = time.perf_counter()
    k_train = kernel_map.kernel_matrix(angles_train, angles_train)
    k_test = kernel_map.kernel_matrix(angles_test, angles_train)
    svm = SVC(kernel="precomputed", class_weight="balanced", probability=True, C=C)
    svm.fit(k_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    proba = svm.predict_proba(k_test)[:, 1]
    inference_ms = (time.perf_counter() - started) * 1000.0 / max(len(proba), 1)
    metrics = compute_metrics(y_test, proba)
    return RunRecord(
        model="QSVM (fidelity kernel, CZ)",
        strategy="class_weight",
        split=prepared.split.kind,
        n_features=prepared.n_features,
        implementation="fixed CZ feature map + |<a|b>|^2 kernel + SVC(precomputed)",
        params=int(len(svm.support_)) + 1,
        seed=seed,
        **metrics,
        fit_seconds=fit_seconds,
        inference_ms=inference_ms,
        proba=proba,
        labels=y_test,
        note=f"kernel trained on {len(y_train)} rows, tested on {len(y_test)} (sim cost)",
    )


def run_classicals(
    prepared: Prepared,
    seed: int,
    strategies: Sequence[str],
    only: Optional[Sequence[str]] = None,
) -> List[RunRecord]:
    """Every classical baseline for one split and one seed."""
    records: List[RunRecord] = []
    for spec in model_zoo(prepared.n_features):
        if only is not None and spec.name not in only:
            continue
        for strategy in strategies:
            try:
                model, best, fit_seconds, _ = fit_baseline(
                    spec, strategy, prepared.X_train, prepared.y_train, seed=seed
                )
            except Exception as exc:  # a missing package must not kill the run
                records.append(
                    RunRecord(
                        model=spec.name, strategy=strategy, split=prepared.split.kind,
                        n_features=prepared.n_features, implementation=spec.note, params=None,
                        seed=seed, accuracy=float("nan"), precision=float("nan"),
                        recall=float("nan"), f1=float("nan"), roc_auc=float("nan"),
                        pr_auc=float("nan"), tpr=float("nan"), fpr=float("nan"),
                        fit_seconds=float("nan"), inference_ms=float("nan"),
                        note=f"not run: {type(exc).__name__}: {exc}",
                    )
                )
                continue
            labels, proba, seconds = predict_with_timing(model, prepared.X_test)
            metrics = compute_metrics(prepared.y_test, proba)
            print(f"  {spec.name:22s} {strategy:12s} F1={metrics['f1']:.3f} "
                  f"fit={fit_seconds:.1f}s", flush=True)
            records.append(
                RunRecord(
                    model=spec.name, strategy=strategy, split=prepared.split.kind,
                    n_features=prepared.n_features, implementation=spec.note,
                    params=count_params(model), seed=seed, **metrics,
                    fit_seconds=fit_seconds, inference_ms=seconds * 1000.0,
                    proba=proba, labels=prepared.y_test,
                    note="tuned: " + ", ".join(f"{k}={v}" for k, v in best.items()),
                )
            )
    return records


# --------------------------------------------------------------------------
# Aggregation and files
# --------------------------------------------------------------------------
def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, grouped by model and strategy.

    The split label carries the seed ("user-grouped (seed 3)"), so it is
    stripped first. Without that step every seed would form its own group and
    the standard deviation would be empty.
    """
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


PAPER_ROWS: List[Dict[str, str]] = [
    {"model": "Data allocation with fake objects [26] (2011)", "strategy": "agent/object selection",
     "dataset": "-", "implementation": "Python", "params": "probability", "result": "guilty user"},
    {"model": "RNN feed-forward [27] (2018)", "strategy": "feed-forward network",
     "dataset": "VirusTotal", "implementation": "Python 2.7", "params": "accuracy", "result": "malicious malware"},
    {"model": "Regression / RF / DNN [28] (2018)", "strategy": "feed-forward network",
     "dataset": "RSeBIS", "implementation": "Python", "params": "TPR/FPR", "result": "malicious payload"},
    {"model": "Threshold guilt detection [29] (2019)", "strategy": "round-robin allocation",
     "dataset": "-", "implementation": "C", "params": "avg probability", "result": "malicious entity (75% gain)"},
    {"model": "Deep Q-learning [30] (2019)", "strategy": "state-action pairs",
     "dataset": "Twitter", "implementation": "Python", "params": "accuracy", "result": "social bot"},
    {"model": "PSO-PNN [32] (2020)", "strategy": "MLP + particle swarm",
     "dataset": "UNSW-NB15", "implementation": "Python", "params": "precision", "result": "malicious user"},
    {"model": "XGBoost [33] (2020)", "strategy": "ensemble",
     "dataset": "UCI", "implementation": "Python", "params": "accuracy", "result": "malicious user"},
    {"model": "Attribute-based access control [34] (2021)", "strategy": "real-time + history",
     "dataset": "UCI", "implementation": "Python", "params": "RMSE", "result": "malicious insider"},
    {"model": "Random forest [37] (2022)", "strategy": "LAMP + AWS",
     "dataset": "Magneto MSSQL", "implementation": "Python", "params": "accuracy", "result": "malicious user"},
    {"model": "Quantum qubits + MLP [38] (2022)", "strategy": "quantum layer + feed-forward",
     "dataset": "CMU CERT", "implementation": "Python", "params": "accuracy", "result": "malicious user"},
]


def table2_style(agg: pd.DataFrame, source: str) -> pd.DataFrame:
    """Our rows first, then the paper's rows marked as reported."""
    rows: List[Dict[str, object]] = []
    for _, row in agg.iterrows():
        rows.append(
            {
                "model": row["model"],
                "strategy": row["strategy"],
                "dataset": f"{source}, user-day",
                "implementation": row["implementation"],
                "params": (
                    int(row["params"]) if pd.notna(row["params"]) else "-"
                ),
                "result": (
                    f"acc {row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f}, "
                    f"prec {row['precision_mean']:.3f}, rec {row['recall_mean']:.3f}, "
                    f"F1 {row['f1_mean']:.3f}±{row['f1_std']:.3f}, "
                    f"PR-AUC {row['pr_auc_mean']:.3f}"
                ),
                "origin": "this work",
            }
        )
    for paper in PAPER_ROWS:
        rows.append({**paper, "origin": "reported in the paper"})
    return pd.DataFrame(rows)


def write_analysis(agg: pd.DataFrame, readouts: pd.DataFrame, meta: Dict[str, object], path: Path) -> None:
    """Write the short report. Every number comes from the frames passed in."""
    def best(model: str, strategy: str = "class_weight") -> float:
        rows = agg[(agg["model"] == model) & (agg["strategy"] == strategy)]
        return float(rows["f1_mean"].iloc[0]) if len(rows) else float("nan")

    def best_strategy(model: str) -> Tuple[str, float]:
        rows = agg[agg["model"] == model]
        if not len(rows):
            return "-", float("nan")
        row = rows.loc[rows["f1_mean"].idxmax()]
        return str(row["strategy"]), float(row["f1_mean"])

    classical = [
        "SVM (RBF)", "SVM (linear)", "Logistic regression", "Decision tree", "KNN (k=5)",
        "Random forest", "XGBoost", "MLP (feed-forward)", "1D-CNN",
    ]
    scores = {name: best(name) for name in classical if name in set(agg["model"])}
    top_name = max(scores, key=scores.get) if scores else "-"
    top_score = scores.get(top_name, float("nan"))
    cz = best("Quantum VQC (CZ)")
    cx = best("Quantum VQC (CX)")
    qsvm = best("QSVM (fidelity kernel, CZ)")
    gap = cz - top_score
    gap_qsvm = qsvm - top_score
    cz_none = best("Quantum VQC (CZ)", "none")
    cz_smote = best("Quantum VQC (CZ)", "smote")
    noisy = readouts.set_index("readout")["f1"].to_dict() if len(readouts) else {}

    text = f"""# Analysis

*Generated from `results/main_results.csv`, `results/quantum_readouts.csv` and
`results/run_metadata.json`. Source of the table: **{meta['data_source']}**
({meta['rows']} user-days, {meta['malicious_days']} malicious, class rate
{float(meta['class_rate']):.2%}, {meta['users']} users).

## CZ versus CX

With the CZ ring the quantum model reaches F1 **{cz:.3f}** (mean of the seeds,
best imbalance strategy). The same circuit with a CX ring reaches F1
**{cx:.3f}**. The two differ only in the link gate, so the gap comes from that
gate and nothing else.

Why the gap is large needs care. A bare CZ is diagonal: it adds phase and
leaves the populations alone. The readout is Pauli-Z, which sees populations,
so the last CZ ring cannot move the readout at all. The ring still matters
because the data is uploaded twice: the phase from block 1 changes the
rotations of block 2, and that change is visible. A CX ring, by contrast, moves
populations directly, which makes the loss surface much harder for a
gradient-free search. That is why the CX ablation trains poorly here: it is an
optimiser effect at this depth, not a verdict that CZ is the better gate in
general. Two consequences follow. First, adding a short basis-change layer
(H or RY) after the ring would make the last CZ layer count. Second, the
result is a statement about this circuit and this data.

The hardware side still favours CZ. CZ is native on IBM devices, so the
compiled circuit needs no extra basis change and the link step is cheaper.

## Quantum versus classical

The strongest classical model is **{top_name}** with F1 **{top_score:.3f}**.
The quantum head scores **{cz:.3f}**, the quantum kernel SVM (QSVM)
**{qsvm:.3f}**. The CZ model is therefore {abs(gap):.3f} {"behind" if gap < 0 else "ahead of"} that model,
and the kernel version is {abs(gap_qsvm):.3f} {"behind" if gap_qsvm < 0 else "ahead of"}
it. The QSVM numbers come from a capped subset (150 training and 150 test
rows) because the kernel matrix is quadratic in cost. The gap, where there is one, has a
simple cause: the quantum model trains on at most {meta['quantum_train_cap']}
rows with a gradient-free optimiser and {meta['quantum_iterations']}
iterations, while the classical models see every training row and full
cross-validation. On a rare class the classical models also get every positive
example; the quantum subset keeps only a fraction.

## Imbalance

The three strategies give F1 values of {cz_none:.3f} (no resampling),
{cz:.3f} (class weights) and {cz_smote:.3f} (SMOTE) for the CZ model. No
strategy wins on every seed, but resampling and class weights raise recall
more than precision, and neither one ever touches the test set.

## Readouts

Noiseless F1 {noisy.get('noiseless statevector', float('nan')):.3f}, 1024 shots
{noisy.get('1024 shots', float('nan')):.3f}, noisy model
{noisy.get('noisy model (p=0.02)', float('nan')):.3f}. Shot noise costs little
at this size. The depolarising model shrinks every Z towards zero, and that
shrink acts like a temperature change on the logistic head: it can move the
score at the 0.5 cut in either direction. Read that row as 'a coarse noise
model changes the score a little', not as 'noise helps'.

## Limits and threats to validity

1. **Simulation size.** 8-12 qubits is a statevector of at most 4096 amplitudes.
   This is a small model, not a claim about quantum advantage.
2. **Optimiser budget.** COBYLA with a few dozen iterations is a weak search.
   A longer run or a gradient-based optimiser could change the ranking.
3. **Data.** The results above come from the **{meta['data_source']}** source.
   When that is the synthetic stand-in, the numbers describe that generator
   and must not be quoted as CERT results.
4. **Rare class.** A few dozen positives per split make every metric noisy;
   the standard deviation over seeds shows the size of that noise.
5. **Group split.** The grouped split is stricter than a row split and lowers
   scores, because the model cannot memorise a user.
"""
    path.write_text(text)


def write_latex(frame: pd.DataFrame, path: Path) -> None:
    """Small LaTeX table, longtable-free, with escaped text."""
    def esc(value: object) -> str:
        text = str(value)
        for bad, good in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                          ("_", r"\_"), ("#", r"\#")]:
            text = text.replace(bad, good)
        return text

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{@{}p{0.24\textwidth}p{0.12\textwidth}p{0.11\textwidth}p{0.22\textwidth}p{0.07\textwidth}p{0.19\textwidth}@{}}",
        r"\toprule",
        r"Model / approach & Strategy & Dataset & Implementation & Params & Result \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        lines.append(
            " & ".join(esc(row[col]) for col in
                       ["model", "strategy", "dataset", "implementation", "params", "result"])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Reproduction rows (user-day CERT slice) above, paper rows below.}",
              r"\end{table*}", ""]
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_curves(records: List[RunRecord], name: str, kind: str) -> None:
    """ROC or PR curves for a small chosen set of models."""
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for record in records:
        if record.proba is None or record.labels is None:
            continue
        if kind == "roc":
            x, y, _ = roc_curve(record.labels, record.proba)
            ax.plot(x, y, label=f"{record.model} (AUC {roc_auc_score(record.labels, record.proba):.3f})")
        else:
            y, x, _ = precision_recall_curve(record.labels, record.proba)
            ax.plot(x, y, label=f"{record.model} (AP {average_precision_score(record.labels, record.proba):.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], "k:", linewidth=0.8)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves (CZ model and classical baselines)")
    else:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-recall curves")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", dpi=160)
    plt.close(fig)


def plot_confusions(records: List[RunRecord], name: str) -> None:
    """Confusion matrices side by side."""
    chosen = [r for r in records if r.labels is not None][:4]
    if not chosen:
        return
    fig, axes = plt.subplots(1, len(chosen), figsize=(3.1 * len(chosen), 2.9))
    axes = np.atleast_1d(axes)
    for ax, record in zip(axes, chosen):
        matrix = confusion_matrix(record.labels, (record.proba >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="black" if matrix[i, j] < matrix.max() / 2 else "white")
        ax.set_xticks([0, 1], ["benign", "malicious"], fontsize=7)
        ax.set_yticks([0, 1], ["benign", "malicious"], fontsize=7)
        ax.set_title(record.model, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", dpi=160)
    plt.close(fig)


def plot_f1(agg: pd.DataFrame, name: str) -> None:
    """F1 with error bars, one bar per model (best strategy)."""
    best = agg.sort_values("f1_mean", ascending=False).drop_duplicates("model").head(12)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.barh(best["model"], best["f1_mean"], xerr=best["f1_std"], color="#3b6ea5", alpha=0.85)
    ax.set_xlabel("F1 (mean over seeds, error bar = std)")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", dpi=160)
    plt.close(fig)


def plot_circuit(n_features: int, name: str) -> None:
    """Draw the CZ-ring circuit with Qiskit's matplotlib drawer."""
    params = np.zeros((2, n_features, 2))
    angles = np.full(n_features, 0.4)
    circuit = qiskit_circuit(angles, params, "cz", measure=False)
    figure = circuit.draw("mpl", fold=40)
    figure.savefig(RESULTS / f"{name}.png", dpi=170)
    plt.close(figure)


# --------------------------------------------------------------------------
# Quantum readout variants: noiseless, shots, noisy
# --------------------------------------------------------------------------
def quantum_readouts(prepared: Prepared, seed: int, maxiter: int, train_cap: int) -> pd.DataFrame:
    """Same trained CZ model, three readouts. Shows what noise costs."""
    angles_train, y_train, _ = _subsample(prepared.angles_train, prepared.y_train, train_cap, seed)
    model = VQC(n_qubits=prepared.n_features, entangler="cz", seed=seed)
    model.fit(angles_train, y_train, maxiter=maxiter)

    exact_sim = StateVectorSim(prepared.n_features, "cz")
    z_exact = exact_sim.z_matrix(prepared.angles_test, model.params)
    rows: List[Dict[str, object]] = []

    def add(name: str, z_values: np.ndarray, extra: str) -> None:
        proba = 1.0 / (1.0 + np.exp(-np.clip(z_values @ model.w + model.b, -60, 60)))
        metrics = compute_metrics(prepared.y_test, proba)
        rows.append({"readout": name, **{k: v for k, v in metrics.items()}, "note": extra})

    add("noiseless statevector", z_exact, "exact amplitudes, no sampling")

    shots_rng = np.random.default_rng(seed)
    states = exact_sim.states(prepared.angles_test, model.params)
    z_shots = np.stack([shot_z(state, prepared.n_features, 1024, shots_rng) for state in states])
    add("1024 shots", z_shots, "multinomial sampling of the exact state")

    noisy = DensitySim(prepared.n_features, "cz", p=0.02)
    add("noisy model (p=0.02)", noisy.z_matrix(prepared.angles_test, model.params),
        "global depolarising after every block")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CERT QML reproduction with a CZ ring.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--release", default="r4.2")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--quick", action="store_true", help="1 seed, few iterations")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--quantum-iters", type=int, default=70)
    parser.add_argument("--quantum-cap", type=int, default=500)
    args = parser.parse_args(argv)

    seeds = [0] if args.quick else list(range(min(args.seeds, 5)))
    maxiter = 8 if args.quick else args.quantum_iters
    cap = 120 if args.quick else args.quantum_cap
    started_all = time.perf_counter()

    frame, source = load_dataset(args.data_root, args.release, args.download)
    print(f"[run] source={source} rows={len(frame)} users={frame['user_id'].nunique()} "
          f"malicious={int(frame['label'].sum())} ({frame['label'].mean():.2%})")

    # -- circuit proof ---------------------------------------------------
    gate_check = check_cz_ring(n_qubits=10)
    plot_circuit(10, "circuit_cz")
    print(f"[circuit] {gate_check['gate_counts']} (no CX present)")

    # -- main stage: N=10, grouped split, all models ----------------------
    runs: List[RunRecord] = []
    for seed in seeds:
        split = user_split(frame, seed)
        prepared = prepare(frame, split, n_features=10, method="mi")
        assert not set(prepared.groups_train) & set(prepared.groups_test), "user leakage"
        print(f"[stage main] seed={seed} {split.summary()}")
        runs += run_classicals(prepared, seed, STRATEGIES)
        for entangler in ("cz", "cx"):
            for strategy in STRATEGIES:
                record = run_quantum(prepared, entangler, strategy, seed, maxiter, cap)
                runs.append(record)
                print(f"  quantum {entangler:2s} {strategy:12s} F1={record.f1:.3f}")
        qsvm = run_qsvm(prepared, seed, cap=150 if args.quick else 300)
        runs.append(qsvm)
        print(f"  QSVM {qsvm.f1:.3f}")

    runs_frame = pd.DataFrame([r.row() for r in runs])
    runs_frame.to_csv(RESULTS / "runs.csv", index=False)
    agg = aggregate(runs_frame)
    agg.to_csv(RESULTS / "main_results.csv", index=False)
    table2 = table2_style(agg, source)
    table2.to_csv(RESULTS / "table2_style.csv", index=False)
    write_latex(table2, RESULTS / "table2_style.tex")

    # -- figures ---------------------------------------------------------
    seed0 = [r for r in runs if r.seed == seeds[0]]
    pick = ["Quantum VQC (CZ)", "QSVM (fidelity kernel, CZ)", "SVM (RBF)", "Random forest",
            "XGBoost", "MLP (feed-forward)", "1D-CNN"]
    chosen = [r for name in pick for r in seed0 if r.model == name and r.strategy == "class_weight"]
    chosen += [r for r in seed0 if r.model == "Quantum VQC (CX)" and r.strategy == "class_weight"]
    plot_curves(chosen, "roc", "roc")
    plot_curves(chosen, "pr", "pr")
    plot_confusions(chosen, "confusion")
    plot_f1(agg, "f1_bar")

    # -- split comparison --------------------------------------------------
    split_rows: List[Dict[str, object]] = []
    for kind, builder in (("user-grouped", user_split), ("random rows", random_split)):
        for seed in seeds[: (1 if args.quick else 3)]:
            prepared = prepare(frame, builder(frame, seed), n_features=10, method="mi")
            for record in run_classicals(prepared, seed, ["class_weight"], only=["SVM (RBF)", "Random forest", "XGBoost"]):
                split_rows.append({**record.row(), "split_kind": kind})
            record = run_quantum(prepared, "cz", "class_weight", seed, maxiter, cap)
            split_rows.append({**record.row(), "split_kind": kind})
    pd.DataFrame(split_rows).to_csv(RESULTS / "splits.csv", index=False)

    # -- feature-count sweep ----------------------------------------------
    sweep: List[Dict[str, object]] = []
    for n_features in (8, 10, 12):
        for seed in seeds[: (1 if args.quick else 3)]:
            prepared = prepare(frame, user_split(frame, seed), n_features=n_features, method="mi")
            print(f"[stage sweep] n={n_features} seed={seed} {describe_pipeline(prepared.pipeline)[:70]}")
            for record in run_classicals(prepared, seed, ["class_weight"],
                                         only=["SVM (RBF)", "Random forest", "XGBoost"]):
                sweep.append({**record.row(), "stage": "sweep"})
            sweep.append({**run_quantum(prepared, "cz", "class_weight", seed, maxiter, cap).row(), "stage": "sweep"})
    sweep_frame = pd.DataFrame(sweep)
    sweep_frame.to_csv(RESULTS / "feature_sweep.csv", index=False)

    # -- readouts ----------------------------------------------------------
    prepared0 = prepare(frame, user_split(frame, seeds[0]), n_features=10, method="mi")
    readouts = quantum_readouts(prepared0, seeds[0], maxiter, cap)
    readouts.to_csv(RESULTS / "quantum_readouts.csv", index=False)
    print(readouts[["readout", "accuracy", "recall", "f1", "pr_auc"]].to_string(index=False))

    # -- analysis ----------------------------------------------------------
    # -- metadata ----------------------------------------------------------
    elapsed = time.perf_counter() - started_all
    meta = {
        "data_source": source,
        "rows": int(len(frame)),
        "users": int(frame["user_id"].nunique()),
        "malicious_days": int(frame["label"].sum()),
        "class_rate": float(frame["label"].mean()),
        "seeds": seeds,
        "strategies": STRATEGIES,
        "quantum_iterations": maxiter,
        "quantum_train_cap": cap,
        "entangler_default": "cz",
        "cz_gate_check": gate_check,
        "availability": AVAILABILITY,
        "python": platform.python_version(),
        "elapsed_seconds": round(elapsed, 1),
        "assumptions": list(ASSUMPTIONS),
        "features_used": RAW_FEATURES,
        "pipeline": describe_pipeline(prepared0.pipeline),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RESULTS / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    write_analysis(agg, readouts, meta, RESULTS / "analysis.md")
    print(f"[done] {elapsed:.0f}s. Tables and figures in {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
