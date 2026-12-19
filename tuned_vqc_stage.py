"""Rerun the VQC rows on the quantum dataset with the validation-selected config.

The earlier tuned benchmark (advanced_qml.py) selected the VQC architecture on
the validation split for all three seeds: 2 blocks, classical head (32, 16),
learning rate 0.01, batch 256. This stage applies that architecture to CZ and
CX with both class-weight strategies, using the same 60/20/20 split and 60
epochs as the full benchmark. It writes runs_full_quantum_tuned.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from advanced_full_experiment import prepare_data
from advanced_qml import best_threshold, metrics
from torch_models import TorchVQC

OUT = ROOT / "results_advanced"


def train_one(Xtr_a, ytr, Xva_a, yva, Xte_a, yte, entangler, strategy, seed, epochs=60):
    torch.manual_seed(seed)
    model = TorchVQC(n_qubits=Xtr_a.shape[1], blocks=2, entangler=entangler,
                     head_sizes=(32, 16), seed=seed)
    if strategy == "class_weight":
        pos = max(int(ytr.sum()), 1)
        neg = len(ytr) - pos
        pos_weight = torch.tensor(neg / pos, dtype=torch.float32)
    else:
        pos_weight = torch.tensor(1.0, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    batch = 256
    Xtr = torch.tensor(Xtr_a, dtype=torch.float32)
    ytr_t = torch.tensor(ytr.astype(np.float32))
    Xva = torch.tensor(Xva_a, dtype=torch.float32)
    Xte = torch.tensor(Xte_a, dtype=torch.float32)
    best_state, best_val_f1, best_thr = None, -1.0, 0.5
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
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


def main() -> None:
    rows = []
    for seed in (0, 1, 2):
        Xtr, ytr, Xva, yva, Xte, yte, Xtr_a, Xva_a, Xte_a = prepare_data("quantum", seed)
        for entangler in ("cz", "cx"):
            for strategy in ("none", "class_weight"):
                row = train_one(Xtr_a, ytr, Xva_a, yva, Xte_a, yte,
                                entangler, strategy, seed)
                row.update({"dataset": "quantum", "seed": seed,
                            "n_features": Xtr.shape[1]})
                rows.append(row)
                print(f"[tuned] seed{seed} {entangler} {strategy} "
                      f"F1={row['f1']:.4f} params={row['params']}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "runs_full_quantum_tuned.csv", index=False)
    print("wrote runs_full_quantum_tuned.csv", len(frame))


if __name__ == "__main__":
    main()
