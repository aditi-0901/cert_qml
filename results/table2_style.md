| # | Model / approach | Strategy | Dataset | Implementation | Predicted parameters | Result | Origin |
|---|---|---|---|---|---|---|---|
| 1 | Logistic regression | none | synthetic, user-day | strong baseline on tabular data | 11 | acc 0.995±0.001, prec 0.974, rec 0.903, F1 0.936±0.014, PR-AUC 0.986 | this work |
| 2 | SVM (linear) | none | synthetic, user-day | linear SVM | 60 | acc 0.995±0.001, prec 0.974, rec 0.903, F1 0.936±0.014, PR-AUC 0.990 | this work |
| 3 | SVM (linear) | class_weight | synthetic, user-day | linear SVM | 128 | acc 0.995±0.001, prec 0.965, rec 0.906, F1 0.934±0.021, PR-AUC 0.980 | this work |
| 4 | Random forest | none | synthetic, user-day | the paper's 2022 baseline [37] | 21514 | acc 0.995±0.001, prec 0.973, rec 0.883, F1 0.925±0.022, PR-AUC 0.980 | this work |
| 5 | SVM (RBF) | none | synthetic, user-day | kernel SVM on the scaled features | 219 | acc 0.994±0.002, prec 0.945, rec 0.895, F1 0.917±0.036, PR-AUC 0.958 | this work |
| 6 | KNN (k=5) | class_weight | synthetic, user-day | no training cost, slow at inference | 0 | acc 0.993±0.004, prec 1.000, rec 0.840, F1 0.913±0.012, PR-AUC 0.923 | this work |
| 7 | KNN (k=5) | none | synthetic, user-day | no training cost, slow at inference | 0 | acc 0.993±0.004, prec 1.000, rec 0.840, F1 0.913±0.012, PR-AUC 0.923 | this work |
| 8 | 1D-CNN | smote | synthetic, user-day | 1-D CNN, PyTorch | 1665 | acc 0.994±0.002, prec 0.928, rec 0.901, F1 0.912±0.048, PR-AUC 0.972 | this work |
| 9 | SVM (linear) | smote | synthetic, user-day | linear SVM | - | acc 0.993±0.003, prec 0.874, rec 0.953, F1 0.911±0.031, PR-AUC 0.983 | this work |
| 10 | XGBoost | smote | synthetic, user-day | the paper's 2020 baseline [33] | 80423 | acc 0.994±0.002, prec 0.936, rec 0.893, F1 0.909±0.053, PR-AUC 0.982 | this work |
| 11 | MLP (feed-forward) | smote | synthetic, user-day | same family as the paper's QNN comparison [38] | - | acc 0.994±0.004, prec 0.950, rec 0.879, F1 0.909±0.046, PR-AUC 0.954 | this work |
| 12 | MLP (feed-forward) | class_weight | synthetic, user-day | same family as the paper's QNN comparison [38] | 2817 | acc 0.993±0.003, prec 0.967, rec 0.861, F1 0.906±0.048, PR-AUC 0.952 | this work |
| 13 | MLP (feed-forward) | none | synthetic, user-day | same family as the paper's QNN comparison [38] | 2817 | acc 0.993±0.003, prec 0.967, rec 0.861, F1 0.906±0.048, PR-AUC 0.952 | this work |
| 14 | SVM (RBF) | class_weight | synthetic, user-day | kernel SVM on the scaled features | 250 | acc 0.993±0.003, prec 0.919, rec 0.895, F1 0.905±0.050, PR-AUC 0.959 | this work |
| 15 | Logistic regression | smote | synthetic, user-day | strong baseline on tabular data | - | acc 0.993±0.003, prec 0.860, rec 0.958, F1 0.905±0.037, PR-AUC 0.986 | this work |
| 16 | Quantum VQC (CZ) | class_weight | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.992±0.004, prec 0.887, rec 0.916, F1 0.901±0.024, PR-AUC 0.963 | this work |
| 17 | 1D-CNN | none | synthetic, user-day | 1-D CNN, PyTorch | 1665 | acc 0.988±0.015, prec 0.830, rec 0.959, F1 0.884±0.077, PR-AUC 0.987 | this work |
| 18 | 1D-CNN | class_weight | synthetic, user-day | 1-D CNN, PyTorch | 1665 | acc 0.988±0.015, prec 0.830, rec 0.959, F1 0.884±0.077, PR-AUC 0.987 | this work |
| 19 | Logistic regression | class_weight | synthetic, user-day | strong baseline on tabular data | 11 | acc 0.991±0.003, prec 0.816, rec 0.970, F1 0.884±0.045, PR-AUC 0.984 | this work |
| 20 | XGBoost | none | synthetic, user-day | the paper's 2020 baseline [33] | 67546 | acc 0.992±0.003, prec 0.965, rec 0.824, F1 0.884±0.068, PR-AUC 0.976 | this work |
| 21 | Quantum VQC (CZ) | smote | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.990±0.002, prec 0.811, rec 0.953, F1 0.875±0.039, PR-AUC 0.973 | this work |
| 22 | SVM (RBF) | smote | synthetic, user-day | kernel SVM on the scaled features | - | acc 0.992±0.005, prec 0.961, rec 0.815, F1 0.872±0.093, PR-AUC 0.942 | this work |
| 23 | XGBoost | class_weight | synthetic, user-day | the paper's 2020 baseline [33] | 87153 | acc 0.990±0.006, prec 0.923, rec 0.805, F1 0.845±0.139, PR-AUC 0.957 | this work |
| 24 | KNN (k=5) | smote | synthetic, user-day | no training cost, slow at inference | - | acc 0.987±0.007, prec 0.787, rec 0.912, F1 0.842±0.052, PR-AUC 0.873 | this work |
| 25 | QSVM (fidelity kernel, CZ) | class_weight | synthetic, user-day | fixed CZ feature map + /<a/b>/^2 kernel + SVC(precomputed) | 24 | acc 0.987±0.012, prec 0.931, rec 0.737, F1 0.807±0.182, PR-AUC 0.926 | this work |
| 26 | Random forest | smote | synthetic, user-day | the paper's 2022 baseline [37] | 27368 | acc 0.988±0.010, prec 0.962, rec 0.731, F1 0.784±0.269, PR-AUC 0.971 | this work |
| 27 | Quantum VQC (CZ) | none | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.987±0.002, prec 0.996, rec 0.630, F1 0.765±0.099, PR-AUC 0.954 | this work |
| 28 | Decision tree | smote | synthetic, user-day | single tree, depth capped | 31 | acc 0.976±0.011, prec 0.646, rec 0.793, F1 0.698±0.190, PR-AUC 0.626 | this work |
| 29 | Decision tree | none | synthetic, user-day | single tree, depth capped | 41 | acc 0.982±0.011, prec 0.840, rec 0.622, F1 0.692±0.264, PR-AUC 0.601 | this work |
| 30 | Random forest | class_weight | synthetic, user-day | the paper's 2022 baseline [37] | 25906 | acc 0.985±0.010, prec 0.961, rec 0.620, F1 0.689±0.350, PR-AUC 0.944 | this work |
| 31 | Decision tree | class_weight | synthetic, user-day | single tree, depth capped | 55 | acc 0.972±0.011, prec 0.541, rec 0.700, F1 0.596±0.333, PR-AUC 0.523 | this work |
| 32 | Quantum VQC (CX) | none | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.976±0.006, prec 0.943, rec 0.372, F1 0.518±0.166, PR-AUC 0.811 | this work |
| 33 | Quantum VQC (CX) | smote | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.844±0.123, prec 0.281, rec 0.860, F1 0.380±0.198, PR-AUC 0.635 | this work |
| 34 | Quantum VQC (CX) | class_weight | synthetic, user-day | Qiskit circuit + NumPy statevector, 22 trainable rotation angles + head | 51 | acc 0.813±0.069, prec 0.185, rec 0.916, F1 0.295±0.136, PR-AUC 0.549 | this work |
| 35 | Data allocation with fake objects [26] (2011) | agent/object selection | - | Python | probability | guilty user | reported in the paper |
| 36 | RNN feed-forward [27] (2018) | feed-forward network | VirusTotal | Python 2.7 | accuracy | malicious malware | reported in the paper |
| 37 | Regression / RF / DNN [28] (2018) | feed-forward network | RSeBIS | Python | TPR/FPR | malicious payload | reported in the paper |
| 38 | Threshold guilt detection [29] (2019) | round-robin allocation | - | C | avg probability | malicious entity (75% gain) | reported in the paper |
| 39 | Deep Q-learning [30] (2019) | state-action pairs | Twitter | Python | accuracy | social bot | reported in the paper |
| 40 | PSO-PNN [32] (2020) | MLP + particle swarm | UNSW-NB15 | Python | precision | malicious user | reported in the paper |
| 41 | XGBoost [33] (2020) | ensemble | UCI | Python | accuracy | malicious user | reported in the paper |
| 42 | Attribute-based access control [34] (2021) | real-time + history | UCI | Python | RMSE | malicious insider | reported in the paper |
| 43 | Random forest [37] (2022) | LAMP + AWS | Magneto MSSQL | Python | accuracy | malicious user | reported in the paper |
| 44 | Quantum qubits + MLP [38] (2022) | quantum layer + feed-forward | CMU CERT | Python | accuracy | malicious user | reported in the paper |

Our rows: 5 seeds, mean ± std, user-grouped 70/15/15 split, 10 selected features, source = synthetic. Paper rows: numbers not comparable.
