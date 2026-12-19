# 30,000-row run: every model on the same 30,000 training rows

Generated from `results_30k/runs_30k.csv` and `results_30k/main_results_30k.csv`.
Data: **synthetic** synthetic stand-in, 48000 user-days, 1600 users, 1909 malicious rows (3.98%).
Training rows per model per seed: **30000** (capped stratified sample of a user-grouped 70/15/15 split; no user is in two parts).
Seeds: [0, 1, 2, 3, 4]. Imbalance strategies: none, class_weight. SMOTE is not used because it changes the number of training rows.

## Result table (best strategy by mean F1, mean ± std over seeds)

| Model | Params | Strategy | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---:|---|---|---|---|---|---|
| Logistic regression | 11 | none | 0.996±0.001 | 0.969±0.012 | 0.933±0.012 | 0.951±0.007 | 0.986±0.006 |
| SVM (linear) | 311 | none | 0.996±0.001 | 0.968±0.010 | 0.933±0.012 | 0.950±0.006 | 0.985±0.006 |
| SVM (RBF) | 739 | none | 0.996±0.001 | 0.961±0.010 | 0.927±0.017 | 0.944±0.010 | 0.973±0.012 |
| XGBoost | 104562 | none | 0.996±0.001 | 0.970±0.011 | 0.911±0.020 | 0.939±0.012 | 0.982±0.007 |
| Random forest | 83358 | none | 0.995±0.000 | 0.966±0.013 | 0.908±0.017 | 0.936±0.009 | 0.979±0.006 |
| MLP (feed-forward) | 2817 | class_weight | 0.994±0.001 | 0.938±0.016 | 0.913±0.041 | 0.925±0.023 | 0.972±0.021 |
| KNN (k=5) | 0 | class_weight | 0.994±0.002 | 0.988±0.007 | 0.863±0.035 | 0.921±0.019 | 0.955±0.014 |
| Quantum VQC (CZ) | 51 | class_weight | 0.991±0.002 | 0.834±0.040 | 0.972±0.011 | 0.897±0.023 | 0.983±0.007 |
| Decision tree | 93 | none | 0.992±0.001 | 0.934±0.011 | 0.845±0.011 | 0.887±0.007 | 0.868±0.010 |
| 1D-CNN | 1665 | class_weight | 0.990±0.003 | 0.809±0.060 | 0.967±0.015 | 0.880±0.037 | 0.979±0.010 |
| Quantum VQC (CX) | 51 | class_weight | 0.981±0.008 | 0.685±0.114 | 0.972±0.008 | 0.799±0.085 | 0.964±0.023 |

## What changed

- Every model trains on exactly 30000 rows. The old study trained classical models on all training rows (about 4,800) and capped the quantum model at 500.
- The dataset is larger synthetic data (1,600 users, 30 days) so the train split can hold 30,000 rows. It is still synthetic, not CERT.
- The quantum VQC keeps the same 51 trainable parameters and the CZ (or CX) ring, but is trained with Adam through a PyTorch statevector simulator instead of COBYLA. COBYLA cannot search on 30,000 rows in a sensible time.
- SMOTE is dropped: it adds synthetic rows, which would break the equal 30,000-row rule.
- QSVM is not run at 30,000 rows: its kernel matrix is 30,000 x 30,000 (900 million entries, 3.6 GB in float32) and every pair needs a state overlap.

## Headline numbers

- Quantum VQC (CZ): best F1 0.897 ± 0.023 (class_weight strategy).
- Quantum VQC (CX): best F1 0.799 ± 0.085 (class_weight strategy).
- Best model overall: Logistic regression with F1 0.951 ± 0.007.

## Limits

1. Synthetic data only. These numbers describe the generator, not CMU CERT.
2. All models train on the same rows, but their model sizes still differ (0 to about 100,000 stored parameters); the professor asked for equal training rows, not equal weights.
3. The quantum simulator is exact and noiseless, on a CPU. PyTorch MPS (the Mac GPU) does not support backward through complex tensors, so the VQC runs on the CPU.
4. QSVM is missing from this table because it cannot train on 30,000 rows here.
5. The classical models use a small 3-fold grid search; the VQC uses fixed Adam settings. Tuning budgets are not equal.
