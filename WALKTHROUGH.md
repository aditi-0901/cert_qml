# What we did, step by step

A plain-language record of the CERT / CZ quantum study, for the meeting with the professor.

## 0. One sentence

We rebuilt the malicious-user model from the 2024 Cluster Computing paper, replaced the CNOT link gate with CZ, and compared it with classical models on the same data, features and splits.

## 1. The goal

Three questions:
1. Can we reproduce the paper's model on a normal computer, without a quantum machine?
2. What changes when the link gate is CZ instead of CNOT?
3. How does the quantum model compare with SVM, random forest, XGBoost, CNN and the rest?

## 2. The data

The paper uses the CMU CERT insider-threat dataset. We wrote a loader with three options:

1. **Local CERT folder** (`--data-root`). It parses `logon.csv`, `device.csv`, `email.csv`, `file.csv`, `http.csv`, `psychometric.csv`, `LDAP/` and `answers/`.
2. **Download** from CMU KiltHub. This failed: the record needs a click-through agreement, so the server sends a web page, not a zip file.
3. **Synthetic stand-in.** A generator makes a table with the same columns and about the same class rate.

Every result file records which source ran. Ours says `synthetic`. The numbers therefore describe the generator, not CERT.

**One row = one user-day.** A user is malicious on days inside a window listed in the answers file, and benign on other days. A user with no window is always benign. We chose user-day because the ground truth gives a start and an end time, and because daily counts are natural features. A user-week would give five times fewer rows, and the malicious class is already rare.

Scale: 200 users, 30 days, 6000 rows, 263 malicious rows, class rate 4.38%.

## 3. The features

23 raw features, fixed order:

- logons (4): count, after hours, weekend, number of PCs
- USB (2): connections, after hours
- files (2): copies, distinct names
- email (4): count, attachments, external, size
- web (4): count, job sites, cloud storage, leak sites
- personality OCEAN (5): one score per user, copied to every day
- organisation (2): role, business unit

Working hours are 08:00–19:00. Everything else is "after hours". Saturday and Sunday are weekend.

## 4. Cleaning and scaling

1. Fill missing values with the training median.
2. Choose the best 10 features by mutual information, computed on training rows only. The 10 that won: after-hours logons, USB connections, USB after hours, file copies, distinct file names, and all five OCEAN scores. The OCEAN scores won because in the generator they carry a little class signal; in real CERT they would probably matter less.
3. Scale each feature to [0, 1] with MinMax.
4. Map [0, 1] to [0, 90°] for the RY gate.

The order of features never changes, so feature *k* always goes to qubit *k*.

## 5. Splits

We use two.

**Main split: 70/15/15 by user.** No user is in two parts, so the model cannot memorise a person. The split is stratified on "this user has at least one malicious day". Without that, one seed put every insider in training and the test set had no positives, so F1 was 0.

**Second split: 70/15/15 by row**, stratified. This matches what the paper most likely did, where a user can appear in train and test. We report both.

## 6. The rare class

Only 4.38% of rows are malicious. We test three strategies:

- `none`: plain fit.
- `class_weight`: give the rare class more weight.
- `smote`: make synthetic copies of rare rows.

SMOTE and scaling happen inside the training fold, inside cross-validation. The test set is never resampled.

## 7. The quantum model

- 10 qubits, one per feature.
- **Encode:** RY(angle) on each qubit.
- **Two blocks, data uploaded twice.** Each block: RY(data), then trainable RZ and RY on each qubit, then a ring of CZ gates, CZ(i, (i+1) mod 10).
- **Readout:** the Z value of each qubit, 10 numbers, then a small logistic head that gives a probability.
- **Training:** COBYLA, a gradient-free optimiser, 70 steps, on at most 500 training rows, subsampled in a stratified way so positives stay in.
- 51 parameters in total, including the head.

**Why CZ and not CNOT.** The professor asked for this. CZ is also native on IBM hardware, so the compiled circuit is cheaper.

**Important detail.** We used a bare CZ, with no H gate around it. CZ only changes phase. The readout is Z, which sees probability, so the last CZ layer cannot change the score by itself. The ring still matters because the data is uploaded twice: the phase from block 1 changes the rotations of block 2. If we had wrapped CZ in H gates, it would be the same as CNOT, and the comparison would be meaningless.

**The check.** The code counts gates and raises an error if a `cx` gate appears in the CZ circuit. Counts: 40 RY, 20 RZ, 20 CZ, 10 measurements, depth 27. No CNOT.

**Three ways to read the circuit out:**
- exact simulation (no noise)
- 1024 shots per sample
- a coarse noise model: global depolarising, p = 0.02 per block

**The CX ablation.** The same circuit with CX rings, as a control. It runs only when asked.

**The quantum kernel SVM (QSVM).** A fixed CZ feature map, kernel = squared overlap of two states, then a classical SVM. Costs grow with the square of the row count, so it uses 300 training rows and 300 test rows.

## 8. The classical models

SVM with RBF kernel, SVM linear, logistic regression, decision tree, KNN, random forest, XGBoost, MLP, 1D-CNN.

Each one gets a small grid search with 3-fold cross-validation, scored on PR-AUC. Scaling sits inside the pipeline. Fit time and inference time are recorded.

## 9. Metrics and seeds

Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion counts, TPR and FPR. Five seeds (0–4). We report mean and standard deviation, and we keep every single run in `runs.csv`.

## 10. What ran

170 runs, about 21 minutes on a laptop CPU. Outputs: `runs.csv`, `main_results.csv`, `table2_style.csv/.tex/.md`, `splits.csv`, `feature_sweep.csv`, `quantum_readouts.csv`, `run_metadata.json`, `analysis.md`, and the figures.

## 11. Results, 10 features, grouped split

| Model | F1 | Note |
|---|---|---|
| Logistic regression | 0.936 ± 0.014 | best overall |
| SVM linear | 0.936 ± 0.014 | same answer, different form |
| Random forest | 0.925 ± 0.022 | |
| SVM RBF | 0.917 ± 0.036 | |
| KNN | 0.913 | |
| 1D-CNN | 0.912 ± 0.048 | |
| XGBoost | 0.909 | |
| MLP | 0.909 | |
| **Quantum, CZ** | **0.901 ± 0.024** | 3rd place would be wrong: it is 9th of 12, but only 0.035 behind the best |
| Quantum kernel (QSVM) | 0.807 ± 0.182 | small subset, high variance |
| Decision tree | 0.698 | weak on its own |
| **Quantum, CX** | **0.518 ± 0.166** | collapsed: recall 0.37, precision 0.94, or the reverse with weights |

Per seed, CZ F1 goes from 0.875 to 0.926. That range is the real uncertainty.

Readout study: exact 0.835, 1024 shots 0.822, noisy model 0.872. Shot noise costs little. The noisy row is a coarse model, and its small rise is a change of where the 0.5 cut falls, not evidence that noise helps.

Split study: a row split is easier than a user split. For example, random forest goes from 0.829 to 0.912, XGBoost from 0.902 to 0.965, quantum from 0.897 to 0.905. So the grouped split is stricter, and the quantum model loses the least.

Feature study: 8 features, quantum 0.764; 10 features, 0.897; 12 features, 0.919. More features help both families.

## 12. What the results mean

Valid:
- the code runs end to end, and every number comes from it
- no user is in two splits, and test rows are never resampled
- five seeds, so the spread is visible
- the CZ circuit is checked to contain no CNOT

Not yet strong:
1. Accuracy is not a usable headline. A model that always says "benign" scores 93.7–97.4% on these test rows. Our 99% is only 2 points above that.
2. The test set has 20–56 malicious rows per seed. That is why F1 moves by ±0.03.
3. The quantum model gets a smaller budget: 500 rows and 70 optimiser steps, against all 4200 rows and grid search for the classical models. So the ranking is not a fair fight.
4. The CX row is a failed fit, not a fair gate comparison. With class weights it predicts "malicious" almost always: recall 0.87–1.00, precision 0.17–0.28.
5. The data is synthetic.

So the honest claim: the CZ model reaches about 0.90 F1, close to the classical models but not ahead; and the CZ-versus-CX gap is a training effect, not proof that CZ is the better gate in general.

## 13. Limits and next steps

Limits: 8–12 qubits is tiny; COBYLA is weak; the class is rare; the noise model is coarse; no real CERT, no real quantum hardware.

Next, in order:
1. Run on real CERT r4.2 and fix column-name mismatches.
2. Choose the cut on the validation set, not 0.5.
3. Give the quantum model more rows and more optimiser steps, or a gradient optimiser, so the budget matches.
4. Add a basis-change layer after the CZ ring, so the last CZ layer can affect the readout.
5. Report PR-AUC first, and F1 second.

## 14. Questions the professor may ask

**Why user-day, not event or user?** The labels give a start and an end time. A user-day is the finest unit we can label without guessing. Event level has no label. User level loses the "when".

**Does CZ make the circuit weaker?** Not in principle. CZ is a real entangler and native to IBM. But our bare CZ is diagonal, so the final ring cannot move a Z readout. Two data uploads are what make the ring count.

**Is the quantum model better?** No. It is close: 0.901 against 0.936 for the best classical model. We do not claim an advantage.

**Why is accuracy 99%?** The class is rare. Always answering "benign" already gives 94–97%. Use F1, recall and PR-AUC.

**Is this CERT data?** No. It is a synthetic stand-in, because the download needs a click-through agreement. The code accepts the real folder through `--data-root`.

**How do you know there is no leakage?** Split by user, scaler and selector fit on training rows only, SMOTE inside the training fold, test set untouched.

**Why 10 features?** We tested 8, 10 and 12. 10 is a middle point before cost grows.

**Why simulate?** No cloud quantum account, and a 10-qubit statevector is exact, so simulation is not an approximation here.

**Is the comparison fair?** Not fully. The quantum model has a much smaller training budget. Say this before anyone quotes the ranking.

**What would change your mind?** Real CERT data, a validation-set threshold, and an equal budget. If the quantum model stays behind, that is the finding.
