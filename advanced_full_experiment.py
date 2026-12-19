"""Full advanced benchmark: same models and strategies as the 30k table.

Stages avoid a known macOS crash: XGBoost and complex PyTorch tensors cannot
share one process. Run one stage per process:

  python advanced_full_experiment.py --stage quantum
  python advanced_full_experiment.py --stage classical
  python advanced_full_experiment.py --stage xgb
  python advanced_full_experiment.py --stage cnn
  python advanced_full_experiment.py --stage merge

Each stage writes results_advanced/runs_full_<dataset>.csv or a partial file.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                            precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))
from advanced_qml import (DATASETS, load_breast, load_moons, load_quantum,
                          select_features_mi, minmax_fit, to_angles,
                          best_threshold, metrics, run_qsvm)

OUT = ROOT / "results_advanced"
OUT.mkdir(exist_ok=True)


def prepare_data(name: str, seed: int):
    X, y, _ = DATASETS[name](seed)
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest, random_state=seed + 1)
    Xtr, Xva, Xte, _ = select_features_mi(Xtr, ytr, Xva, Xte, k=8)
    mn, rng = minmax_fit(Xtr)
    Xtr_a = to_angles(Xtr, mn, rng)
    Xva_a = to_angles(Xva, mn, rng)
    Xte_a = to_angles(Xte, mn, rng)
    return Xtr, ytr, Xva, yva, Xte, yte, Xtr_a, Xva_a, Xte_a


def train_vqc(Xtr_a, ytr, Xva_a, yva, Xte_a, yte, entangler, strategy, seed, epochs):
    import torch
    import torch.nn as nn
    from torch_models import TorchVQC
    torch.manual_seed(seed)
    model = TorchVQC(n_qubits=Xtr_a.shape[1], blocks=3, entangler=entangler,
                     head_sizes=(), seed=seed)
    if strategy == "class_weight":
        pos = max(int(ytr.sum()), 1)
        neg = len(ytr) - pos
        pos_weight = torch.tensor(neg / pos, dtype=torch.float32)
    else:
        pos_weight = torch.tensor(1.0, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    bs = 256
    Xtr = torch.tensor(Xtr_a, dtype=torch.float32)
    ytr_t = torch.tensor(ytr.astype(np.float32))
    Xva = torch.tensor(Xva_a, dtype=torch.float32)
    Xte = torch.tensor(Xte_a, dtype=torch.float32)
    best_state = None
    best_val_f1 = -1.0
    best_thr = 0.5
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = criterion(model(Xtr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_proba = torch.sigmoid(model(Xva)).numpy()
        thr = best_threshold(yva, val_proba)
        val_f1 = f1_score(yva, (val_proba >= thr).astype(int), zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_thr = thr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    fit_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        test_proba = torch.sigmoid(model(Xte)).numpy()
    infer_ms = (time.perf_counter() - started) * 1000.0 / max(len(test_proba), 1)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    m = metrics(yte, test_proba, best_thr)
    return {"model": f"Quantum VQC ({'CZ' if entangler == 'cz' else 'CX'})",
            "strategy": strategy, "threshold": best_thr, "params": n_params,
            "fit_seconds": fit_seconds, "infer_ms": infer_ms, **m}


def run_stage_quantum(datasets, seeds, epochs):
    rows = []
    for name in datasets:
        for seed in seeds:
            Xtr, ytr, Xva, yva, Xte, yte, Xtr_a, Xva_a, Xte_a = prepare_data(name, seed)
            for entangler in ("cz", "cx"):
                for strategy in ("none", "class_weight"):
                    row = train_vqc(Xtr_a, ytr, Xva_a, yva, Xte_a, yte,
                                    entangler, strategy, seed, epochs)
                    row.update({"dataset": name, "seed": seed, "n_features": Xtr.shape[1]})
                    rows.append(row)
                    print(f"[q] {name} seed{seed} {entangler} {strategy} F1={row['f1']:.3f}", flush=True)
            qsvm_row, _ = run_qsvm(Xtr_a, ytr, Xva_a, yva, Xte_a, yte, seed, cap=200)
            qsvm_row["strategy"] = "class_weight"
            qsvm_row.update({"dataset": name, "seed": seed, "n_features": Xtr.shape[1]})
            rows.append(qsvm_row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs_full_quantum.csv", index=False)
    print("wrote runs_full_quantum.csv", len(df))


def run_classical_one(name, strategy, Xtr, ytr, Xva, yva, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
    cw = "balanced" if strategy == "class_weight" else None
    specs = [
        ("Logistic regression", lambda: LogisticRegression(max_iter=5000, class_weight=cw, C=1.0)),
        ("SVM (RBF)", lambda: SVC(kernel="rbf", class_weight=cw, probability=True, C=3.0, gamma="scale")),
        ("SVM (linear)", lambda: SVC(kernel="linear", class_weight=cw, probability=True, C=1.0)),
        ("Random forest", lambda: RandomForestClassifier(n_estimators=300,
                                                         class_weight="balanced_subsample" if strategy == "class_weight" else None,
                                                         random_state=0, n_jobs=-1)),
        ("Decision tree", lambda: DecisionTreeClassifier(max_depth=6, class_weight=cw, random_state=0)),
        ("KNN (k=5)", lambda: KNeighborsClassifier(n_neighbors=5)),
        ("MLP (feed-forward)", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                                                     alpha=1e-3, random_state=0)),
    ]
    rows = []
    for mname, factory in specs:
        started = time.perf_counter()
        model = factory()
        model.fit(Xtr_s, ytr)
        fit_seconds = time.perf_counter() - started
        if hasattr(model, "predict_proba"):
            val_proba = model.predict_proba(Xva_s)[:, 1]
            test_proba = model.predict_proba(Xte_s)[:, 1]
        else:
            val_proba = model.decision_function(Xva_s)
            test_proba = model.decision_function(Xte_s)
        thr = best_threshold(yva, val_proba)
        started = time.perf_counter()
        _ = model.predict_proba(Xte_s)
        infer_ms = (time.perf_counter() - started) * 1000.0 / max(len(Xte_s), 1)
        m = metrics(yte, test_proba, thr)
        rows.append({"model": mname, "strategy": strategy, "threshold": thr,
                     "fit_seconds": fit_seconds, "infer_ms": infer_ms, **m})
    return rows


def run_stage_classical(datasets, seeds):
    rows = []
    for name in datasets:
        for seed in seeds:
            Xtr, ytr, Xva, yva, Xte, yte, *_ = prepare_data(name, seed)
            for strategy in ("none", "class_weight"):
                for row in run_classical_one(name, strategy, Xtr, ytr, Xva, yva, Xte, yte, seed):
                    row.update({"dataset": name, "seed": seed, "n_features": Xtr.shape[1]})
                    rows.append(row)
                    print(f"[c] {name} seed{seed} {row['model']} {strategy} F1={row['f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "runs_full_classical.csv", index=False)


def run_stage_xgb(datasets, seeds):
    from xgboost import XGBClassifier
    rows = []
    for name in datasets:
        for seed in seeds:
            Xtr, ytr, Xva, yva, Xte, yte, *_ = prepare_data(name, seed)
            scaler = StandardScaler().fit(Xtr)
            Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
            for strategy in ("none", "class_weight"):
                pos = max(int(ytr.sum()), 1)
                spw = (len(ytr) - pos) / pos if strategy == "class_weight" else 1.0
                started = time.perf_counter()
                model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                      subsample=0.9, eval_metric="logloss", random_state=0,
                                      n_jobs=2, scale_pos_weight=spw)
                model.fit(Xtr_s, ytr)
                fit_seconds = time.perf_counter() - started
                val_proba = model.predict_proba(Xva_s)[:, 1]
                test_proba = model.predict_proba(Xte_s)[:, 1]
                thr = best_threshold(yva, val_proba)
                started = time.perf_counter()
                _ = model.predict_proba(Xte_s)
                infer_ms = (time.perf_counter() - started) * 1000.0 / max(len(Xte_s), 1)
                m = metrics(yte, test_proba, thr)
                rows.append({"model": "XGBoost", "strategy": strategy, "threshold": thr,
                             "fit_seconds": fit_seconds, "infer_ms": infer_ms,
                             **m, "dataset": name, "seed": seed, "n_features": Xtr.shape[1]})
                print(f"[x] {name} seed{seed} {strategy} F1={m['f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "runs_full_xgb.csv", index=False)


def run_stage_cnn(datasets, seeds):
    from baselines import TorchCNN
    rows = []
    for name in datasets:
        for seed in seeds:
            Xtr, ytr, Xva, yva, Xte, yte, *_ = prepare_data(name, seed)
            scaler = StandardScaler().fit(Xtr)
            Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
            for strategy in ("none", "class_weight"):
                started = time.perf_counter()
                model = TorchCNN(n_features=Xtr.shape[1], epochs=60, lr=0.01, channels=16, seed=seed)
                model.fit(Xtr_s, ytr)
                fit_seconds = time.perf_counter() - started
                val_proba = model.predict_proba(Xva_s)[:, 1]
                test_proba = model.predict_proba(Xte_s)[:, 1]
                thr = best_threshold(yva, val_proba)
                started = time.perf_counter()
                _ = model.predict_proba(Xte_s)
                infer_ms = (time.perf_counter() - started) * 1000.0 / max(len(Xte_s), 1)
                m = metrics(yte, test_proba, thr)
                rows.append({"model": "1D-CNN", "strategy": strategy, "threshold": thr,
                             "fit_seconds": fit_seconds, "infer_ms": infer_ms,
                             **m, "dataset": name, "seed": seed, "n_features": Xtr.shape[1]})
                print(f"[cnn] {name} seed{seed} {strategy} F1={m['f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "runs_full_cnn.csv", index=False)


def merge():
    frames = []
    for part in ("quantum", "classical", "xgb", "cnn"):
        for p in sorted(OUT.glob(f"runs_full_{part}.csv")):
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "runs_full_all.csv", index=False)
    print("merged", len(df), "rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True,
                        choices=["quantum", "classical", "xgb", "cnn", "merge"])
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    datasets = ["breast", "moons", "quantum"] if args.datasets == "all" else args.datasets.split(",")
    seeds = list(range(args.seeds))
    if args.stage == "quantum":
        run_stage_quantum(datasets, seeds, args.epochs)
    elif args.stage == "classical":
        run_stage_classical(datasets, seeds)
    elif args.stage == "xgb":
        run_stage_xgb(datasets, seeds)
    elif args.stage == "cnn":
        run_stage_cnn(datasets, seeds)
    elif args.stage == "merge":
        merge()


if __name__ == "__main__":
    main()
