# Quantum malicious-user prediction on CERT, with a CZ ring

Reproduction and extension of *Quantum Machine Learning Driven Malicious User
Prediction* (Cluster Computing 27:6167-6184, 2024).

The change the professor asked for: **the entangling gate is CZ, not CNOT.**
The code counts the gates of every model circuit and raises an error if `cx`
appears in the CZ model.

## What is here

| File | Job |
|---|---|
| `data_loader.py` | download / locate CERT r4.2 (or r6.2), parse the raw CSVs into one row per user-day, or build a synthetic stand-in with the same columns |
| `features.py` | impute, select 8/10/12 features (mutual information or PCA), MinMax to [0, 1], map to RY angles in [0, pi/2], grouped and random splits |
| `quantum_model.py` | CZ-ring variational circuit, exact statevector and noisy simulators, shot sampling, Qiskit circuit and the CX guard, fidelity kernel |
| `baselines.py` | SVM (RBF, linear), logistic regression, decision tree, KNN, random forest, XGBoost, MLP, 1D-CNN, with a small grid search |
| `train_eval.py` | runs every experiment, writes tables (CSV and LaTeX), figures and the analysis |
| `bb84.py` | BB84 quantum key distribution: sifting, eavesdropper attack, QBER, error correction, privacy amplification, and a one-time-pad demo on the alert message |
| `torch_models.py` | differentiable PyTorch copy of the CZ-ring VQC (51 trainable parameters) for training on large row counts |
| `train_30k.py` | the 30,000-training-row study: every model gets the same 30,000 rows (larger synthetic table, user-grouped split, stratified cap) |
| `results/` | what the last run produced |
| `results_30k/` | output of the 30,000-training-row run (`runs_30k.csv`, `main_results_30k.csv`, `table2_style_30k.*`, `table_all_rows_30k.csv/.md/.tex/.png`, `analysis_30k.md`, `table_30k.png`, `f1_bar_30k.png`) |

## 30,000-row run

The professor asked for the same training-set size for every algorithm. `train_30k.py` builds
a larger synthetic table (1,600 users x 30 days = 48,000 user-days), splits 70/15/15 by user,
and caps the training part to exactly 30,000 rows for every model and seed. Run:

```bash
python train_30k.py --stage all --epochs 12
```

Notes:
- The VQC keeps 51 parameters and the CZ (or CX) ring, trained with Adam on CPU (PyTorch MPS
  does not support backward through complex tensors). COBYLA cannot train on 30,000 rows.
- QSVM is not run at 30,000 rows: the 30,000 x 30,000 kernel matrix needs 900 million entries.
- SMOTE is dropped because it changes the number of training rows.
- Classical and quantum stages run in separate processes: xgboost and PyTorch complex ops
  crash together on this Mac.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, NumPy 2.5, scikit-learn 1.10, qiskit 2.6, pandas 3.1,
xgboost 3.4, torch 2.15 on CPU (macOS arm64).

## Data

**Option A, local CERT release (recommended).** Download the archive from
<https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247>
in a browser (the record has a click-through agreement). Unpack it, then:

```bash
python data_loader.py --data-root /path/to/r4.2          # check the parse
python train_eval.py --data-root /path/to/r4.2
```

The folder must contain `logon.csv`, `device.csv`, `email.csv`, `file.csv`,
`http.csv`, `psychometric.csv`, `LDAP/` and `answers/`. The default release is
**r4.2**; pass `--release r6.2` for the bigger one (slower to parse).

**Option B, download attempt.** `python train_eval.py --download` tries the
KiltHub endpoints. The record is behind an agreement, so this usually returns
an HTML page instead of a zip. The code checks the payload and refuses to
unpack anything that is not a zip. It then prints the manual instructions.

**Option C, synthetic stand-in.** With no data and no download the loader builds
a 200-user x 30-day table (6000 user-days, about 4% malicious) with the same 24
columns. Insiders are malicious only inside a window of days, and their other
days look normal. Every result file then records `source: synthetic`.

## Run

```bash
python train_eval.py                 # full study, 5 seeds, about 15 minutes on CPU
python train_eval.py --quick         # 1 seed, small budget, about 1 minute
python train_eval.py --seeds 3 --quantum-iters 100 --quantum-cap 600
```

## What the run writes

`results/`:

* `runs.csv` -- one row per model, imbalance strategy and seed.
* `main_results.csv` -- mean and standard deviation over seeds.
* `table2_style.csv` / `table2_style.tex` -- the paper's Table 2 layout: our
  rows first, then the paper's rows marked `reported in the paper`.
* `splits.csv` -- grouped split against random row split.
* `feature_sweep.csv` -- 8, 10 and 12 features.
* `quantum_readouts.csv` -- noiseless, 1024 shots, noisy model.
* `run_metadata.json` -- data source, seeds, gate check, assumptions.
* `analysis.md` -- the short report, filled from the real numbers.
* `roc.png`, `pr.png`, `confusion.png`, `f1_bar.png`, `circuit_cz.png`.

## Method

**Unit.** One user-day. The ground truth gives a start and an end time per
insider, so a day can be labelled without guessing, and daily counts are the
natural features. User-week would give 5x fewer rows for an already rare class.

**Label.** 1 on days inside an answers window, else 0. Users not in the answers
file have no malicious days.

**Features (24 -> N).** Logon count, after-hours logons (< 8:00 or >= 19:00),
weekend flag, distinct PCs; USB connects and after-hours connects; file copies
and distinct names; email count, attachments, external recipients, total size;
HTTP count, job sites, cloud storage, leak sites; five OCEAN scores; role and
business-unit codes. Selection keeps the source order, so feature *k* always
drives qubit *k*.

**Imbalance.** No resampling, balanced class weights, and SMOTE inside the
training pipeline only. The test set is never resampled.

**Splits.** Primary: 70/15/15 grouped by user, stratified by "user has any
malicious day", so insiders reach all three parts and no user appears twice.
Secondary: stratified row split, for comparison with the paper's setup.

**Circuit.** RY angle encoding, 2 re-uploading blocks, trainable RZ and RY per
qubit per block, then `CZ(i, (i+1) mod n)`. Pauli-Z expectation per qubit, then
a logistic head. Trained with COBYLA on the log-loss, with a warm start for the
head. The CX ablation swaps only the ring gate.

## Assumptions

* Working hours are 08:00-19:00 and the weekend is Saturday and Sunday.
* Psychometric scores are per user and copied to every day of that user.
* CERT dates are day-first (`dd/mm/yyyy`); the parser also accepts ISO.
* The quantum model trains on a capped, stratified subsample (default 500 rows)
  because a statevector objective is expensive. The cap is in
  `run_metadata.json` and in every table's note.
* The noisy readout is a global depolarising model, p = 0.02 per block. It is a
  coarse model, not a calibrated device.
* The 1D-CNN is a small PyTorch network over the feature vector.

## Limits

Small circuits (8-12 qubits), a gradient-free optimiser with a few dozen
iterations, a capped training set for the quantum model, and a very rare
positive class. Read the standard deviations before comparing any two rows.
