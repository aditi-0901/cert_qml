# Analysis

*Generated from `results/main_results.csv`, `results/quantum_readouts.csv` and
`results/run_metadata.json`. Source of the table: **synthetic**
(6000 user-days, 263 malicious, class rate
4.38%, 200 users).

## CZ versus CX

With the CZ ring the quantum model reaches F1 **0.901** (mean of the seeds,
best imbalance strategy). The same circuit with a CX ring reaches F1
**0.295**. The two differ only in the link gate, so the gap comes from that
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

The strongest classical model is **SVM (linear)** with F1 **0.934**.
The quantum head scores **0.901**, the quantum kernel SVM (QSVM)
**0.807**. The CZ model is therefore 0.033 behind that model,
and the kernel version is 0.128 behind
it. The QSVM numbers come from a capped subset (150 training and 150 test
rows) because the kernel matrix is quadratic in cost. The gap, where there is one, has a
simple cause: the quantum model trains on at most 500
rows with a gradient-free optimiser and 70
iterations, while the classical models see every training row and full
cross-validation. On a rare class the classical models also get every positive
example; the quantum subset keeps only a fraction.

## Imbalance

The three strategies give F1 values of 0.765 (no resampling),
0.901 (class weights) and 0.875 (SMOTE) for the CZ model. No
strategy wins on every seed, but resampling and class weights raise recall
more than precision, and neither one ever touches the test set.

## Readouts

Noiseless F1 0.835, 1024 shots
0.822, noisy model
0.872. Shot noise costs little
at this size. The depolarising model shrinks every Z towards zero, and that
shrink acts like a temperature change on the logistic head: it can move the
score at the 0.5 cut in either direction. Read that row as 'a coarse noise
model changes the score a little', not as 'noise helps'.

## Limits and threats to validity

1. **Simulation size.** 8-12 qubits is a statevector of at most 4096 amplitudes.
   This is a small model, not a claim about quantum advantage.
2. **Optimiser budget.** COBYLA with a few dozen iterations is a weak search.
   A longer run or a gradient-based optimiser could change the ranking.
3. **Data.** The results above come from the **synthetic** source.
   When that is the synthetic stand-in, the numbers describe that generator
   and must not be quoted as CERT results.
4. **Rare class.** A few dozen positives per split make every metric noisy;
   the standard deviation over seeds shows the size of that noise.
5. **Group split.** The grouped split is stricter than a row split and lowers
   scores, because the model cannot memorise a user.
