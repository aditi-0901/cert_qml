"""Standalone XGBoost stage for advanced datasets (no torch import)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                            precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_advanced"
OUT.mkdir(exist_ok=True)


def load_data(name: str, seed: int):
    if name == "breast":
        data = load_breast_cancer()
        return data.data, data.target
    if name == "moons":
        return make_classification(n_samples=2000, n_features=8, n_informative=5,
                                   n_redundant=2, n_clusters_per_class=2,
                                   weights=[0.5, 0.5], flip_y=0.05, random_state=seed)
    if name == "quantum":
        from quantum_model import StateVectorSim
        rng = np.random.default_rng(seed)
        n_features, n_samples = 8, 1500
        angles = rng.uniform(0.0, np.pi / 2.0, size=(n_samples, n_features))
        params = rng.normal(0.0, 0.6, size=(2, n_features, 2))
        z = StateVectorSim(n_features, "cz", 2).z_matrix(angles, params)
        score = z @ rng.normal(size=n_features) + 0.8 * z[:, 0] * z[:, 1]
        y = (score > np.median(score)).astype(int)
        X = angles / (np.pi / 2.0)
        return X, y
    raise ValueError(name)


def best_threshold(y_true, proba):
    ts = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f1s))])


def metrics(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "pr_auc": average_precision_score(y_true, proba)}


def main():
    rows = []
    for name in ("breast", "moons", "quantum"):
        for seed in range(3):
            X, y = load_data(name, seed)
            Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
            Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest, random_state=seed + 1)
            if Xtr.shape[1] > 8:
                scores = mutual_info_classif(Xtr, ytr, random_state=0)
                keep = np.sort(np.argsort(-scores)[:8])
                Xtr, Xva, Xte = Xtr[:, keep], Xva[:, keep], Xte[:, keep]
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
    print("wrote runs_full_xgb.csv")


if __name__ == "__main__":
    main()
