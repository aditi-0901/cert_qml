| Model | Strategy | Acc | Prec | Rec | F1 (mean±std) | PR-AUC | Fit s | Inf ms |
|---|---|---|---|---|---|---|---|---|
| VQC-CZ | class_weight | 0.991 | 0.834 | 0.972 | 0.897±0.023 | 0.983 | 86.7 | 0.10 |
| VQC-CZ | none | 0.962 | 0.600 | 0.021 | 0.040±0.042 | 0.873 | 88.1 | 0.09 |
| VQC-CX | class_weight | 0.981 | 0.685 | 0.972 | 0.799±0.085 | 0.964 | 93.0 | 0.10 |
| VQC-CX | none | 0.982 | 0.999 | 0.525 | 0.685±0.068 | 0.968 | 94.3 | 0.10 |
| LogReg | none | 0.996 | 0.969 | 0.933 | 0.951±0.007 | 0.986 | 0.1 | 0.00 |
| SVM-lin | none | 0.996 | 0.968 | 0.933 | 0.950±0.006 | 0.985 | 3.4 | 0.00 |
| SVM-lin | class_weight | 0.996 | 0.969 | 0.931 | 0.949±0.007 | 0.985 | 9.3 | 0.01 |
| SVM-RBF | none | 0.996 | 0.961 | 0.927 | 0.944±0.010 | 0.973 | 10.3 | 0.02 |
| XGBoost | none | 0.996 | 0.970 | 0.911 | 0.939±0.012 | 0.982 | 0.8 | 0.00 |
| XGBoost | class_weight | 0.995 | 0.926 | 0.949 | 0.937±0.012 | 0.981 | 0.8 | 0.00 |
| RandForest | none | 0.995 | 0.966 | 0.908 | 0.936±0.009 | 0.979 | 3.0 | 0.00 |
| MLP | class_weight | 0.994 | 0.938 | 0.913 | 0.925±0.023 | 0.972 | 16.1 | 0.00 |
| MLP | none | 0.994 | 0.938 | 0.913 | 0.925±0.023 | 0.972 | 16.1 | 0.00 |
| RandForest | class_weight | 0.994 | 0.967 | 0.887 | 0.925±0.011 | 0.977 | 3.5 | 0.01 |
| SVM-RBF | class_weight | 0.994 | 0.913 | 0.936 | 0.924±0.018 | 0.953 | 12.6 | 0.03 |
| KNN | class_weight | 0.994 | 0.988 | 0.863 | 0.921±0.019 | 0.955 | 1.5 | 0.03 |
| KNN | none | 0.994 | 0.988 | 0.863 | 0.921±0.019 | 0.955 | 1.5 | 0.03 |
| DecTree | none | 0.992 | 0.934 | 0.845 | 0.887±0.007 | 0.868 | 0.1 | 0.00 |
| 1D-CNN | class_weight | 0.990 | 0.809 | 0.967 | 0.880±0.037 | 0.979 | 33.9 | 0.01 |
| 1D-CNN | none | 0.990 | 0.809 | 0.967 | 0.880±0.037 | 0.979 | 34.4 | 0.01 |
| LogReg | class_weight | 0.988 | 0.768 | 0.982 | 0.861±0.038 | 0.985 | 0.1 | 0.00 |
| DecTree | class_weight | 0.978 | 0.647 | 0.955 | 0.769±0.055 | 0.847 | 0.2 | 0.00 |
| QSVM-CZ | class_weight | – | – | – | – | – | – | – |

All rows come from the 30,000-row run (every model trains on 30,000 rows, same rows per seed, mean over 5 seeds). QSVM-CZ was not run at 30,000 rows: its kernel matrix is too large for this machine. SMOTE is not used because it changes the number of training rows.