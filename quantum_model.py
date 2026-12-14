"""The variational quantum classifier, with a CZ ring and no CNOT.

Design
------
* One qubit per selected feature. Angle encoding with RY.
* Two re-uploading blocks. Per block: RY(data), then trainable RZ and RY per
  qubit, then a ring of CZ gates, CZ(i, (i+1) mod n).
* Readout: Pauli-Z expectation values (n numbers), then a logistic head.

Two simulators, both in this file:
  * ``StateVectorSim`` -- exact, noiseless, NumPy. Used for training and for
    the reported noiseless scores. It is the same maths Qiskit applies.
  * ``DensitySim`` -- density matrix with a global depolarising channel after
    every block. Used for the "noisy backend model" row. It is a coarse
    model, not a calibrated device.

Shot-based evaluation samples 1024 bitstrings per request from the exact
state and estimates each Z from the counts.

The CX ablation exists only to show the effect of the professor's change. It
is a separate flag and it is never the default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

Entangler = Literal["cz", "cx"]
BLOCKS = 2
SEED = 20261210
SHOTS = 1024


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------
def ry(theta) -> np.ndarray:
    """RY. Accepts a scalar or an array (one angle per row of a batch)."""
    theta = np.asarray(theta, dtype=np.float64)
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    if theta.ndim == 0:
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2).astype(np.complex128)


def rz(theta) -> np.ndarray:
    """RZ. Accepts a scalar or an array (one angle per row of a batch)."""
    theta = np.asarray(theta, dtype=np.float64)
    minus = np.exp(-0.5j * theta)
    plus = np.exp(0.5j * theta)
    zeros = np.zeros_like(minus, dtype=np.complex128)
    if theta.ndim == 0:
        return np.array([[minus, 0.0], [0.0, plus]], dtype=np.complex128)
    return np.stack(
        [np.stack([minus, zeros], axis=-1), np.stack([zeros, plus], axis=-1)], axis=-2
    ).astype(np.complex128)


def h_gate() -> np.ndarray:
    f = 1.0 / math.sqrt(2.0)
    return np.array([[f, f], [f, -f]], dtype=np.complex128)


def apply_1q(state: np.ndarray, mat: np.ndarray, q: int, n: int) -> None:
    view = state.reshape(1 << (n - 1 - q), 2, 1 << q)
    a0 = view[:, 0, :].copy()
    a1 = view[:, 1, :].copy()
    view[:, 0, :] = mat[0, 0] * a0 + mat[0, 1] * a1
    view[:, 1, :] = mat[1, 0] * a0 + mat[1, 1] * a1


def apply_cz(state: np.ndarray, control: int, target: int, n: int) -> None:
    idx = np.arange(1 << n)
    sel = (((idx >> control) & 1) == 1) & (((idx >> target) & 1) == 1)
    state[sel] *= -1.0


def apply_cx(state: np.ndarray, control: int, target: int, n: int) -> None:
    idx = np.arange(1 << n)
    sel = (((idx >> control) & 1) == 1) & (((idx >> target) & 1) == 0)
    a = idx[sel]
    b = a | (1 << target)
    sa, sb = state[a].copy(), state[b].copy()
    state[a] = sb
    state[b] = sa


def z_expectations(state: np.ndarray, n: int) -> np.ndarray:
    probs = np.abs(state) ** 2
    idx = np.arange(1 << n)
    signs = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
    return (probs[:, None] * signs).sum(axis=0)


# --------------------------------------------------------------------------
# Circuit program
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Op:
    name: str  # "ry", "rz", "cz", "cx"
    qubits: Tuple[int, ...]
    angle: float = 0.0


def program(
    angle_list: Sequence[float],
    params: np.ndarray,
    entangler: Entangler = "cz",
    blocks: int = BLOCKS,
) -> List[Op]:
    """Gate list of the circuit. ``params`` has shape (blocks, n, 2)."""
    n = len(angle_list)
    ops: List[Op] = []
    for b in range(blocks):
        ops.extend(Op("ry", (i,), float(angle_list[i])) for i in range(n))
        for i in range(n):
            ops.append(Op("rz", (i,), float(params[b, i, 0])))
            ops.append(Op("ry", (i,), float(params[b, i, 1])))
        if entangler == "cz":
            ops.extend(Op("cz", (i, (i + 1) % n)) for i in range(n))
        elif entangler == "cx":
            ops.extend(Op("cx", (i, (i + 1) % n)) for i in range(n))
        else:
            raise ValueError(f"unknown entangler {entangler!r}")
    return ops


def run_program(ops: Sequence[Op], n: int) -> np.ndarray:
    """Apply a gate list to |0...0> and return the statevector."""
    state = np.zeros(1 << n, dtype=np.complex128)
    state[0] = 1.0
    for op in ops:
        if op.name == "ry":
            apply_1q(state, ry(op.angle), op.qubits[0], n)
        elif op.name == "rz":
            apply_1q(state, rz(op.angle), op.qubits[0], n)
        elif op.name == "cz":
            apply_cz(state, op.qubits[0], op.qubits[1], n)
        elif op.name == "cx":
            apply_cx(state, op.qubits[0], op.qubits[1], n)
        else:
            raise ValueError(f"unknown gate {op.name!r}")
    return state


def _apply_1q_batch(psi: np.ndarray, mat: np.ndarray, q: int, n: int) -> None:
    """Apply a 2x2 gate to qubit ``q`` of every row of a (batch, 2^n) array.

    ``mat`` is either one 2x2 matrix or a (batch, 2, 2) stack of matrices.
    """
    batch = psi.shape[0]
    view = psi.reshape(batch, 1 << (n - 1 - q), 2, 1 << q)
    if mat.ndim == 2:
        m00, m01, m10, m11 = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
    else:
        m00 = mat[:, 0, 0][:, None, None]
        m01 = mat[:, 0, 1][:, None, None]
        m10 = mat[:, 1, 0][:, None, None]
        m11 = mat[:, 1, 1][:, None, None]
    a0 = view[:, :, 0, :].copy()
    a1 = view[:, :, 1, :].copy()
    view[:, :, 0, :] = m00 * a0 + m01 * a1
    view[:, :, 1, :] = m10 * a0 + m11 * a1


def _ring_phase_mask(n: int) -> np.ndarray:
    """Diagonal of the CZ ring: -1 where two neighbouring bits are both 1."""
    basis = np.arange(1 << n)
    bits = (basis[:, None] >> np.arange(n)[None, :]) & 1
    sign = np.ones(1 << n, dtype=np.complex128)
    for i in range(n):
        both = bits[:, i] & bits[:, (i + 1) % n]
        sign *= 1.0 - 2.0 * both
    return sign


class StateVectorSim:
    """Exact noiseless simulator. The batch path is vectorised over samples."""

    def __init__(self, n_qubits: int, entangler: Entangler = "cz", blocks: int = BLOCKS) -> None:
        self.n = n_qubits
        self.entangler = entangler
        self.blocks = blocks
        self._mask = _ring_phase_mask(n_qubits) if entangler == "cz" else None

    def states(self, angles: np.ndarray, params: np.ndarray) -> np.ndarray:
        """One statevector per row. Used by the kernel and the diagram."""
        return np.stack(
            [run_program(program(a, params, self.entangler, self.blocks), self.n) for a in angles]
        )

    def z_matrix(self, angles: np.ndarray, params: np.ndarray) -> np.ndarray:
        """(batch, n) Pauli-Z expectations, computed for the whole batch at once."""
        angles = np.atleast_2d(np.asarray(angles, dtype=np.float64))
        batch, n = angles.shape
        if n != self.n:
            raise ValueError(f"expected {self.n} angles per row, got {n}")
        dim = 1 << n
        psi = np.zeros((batch, dim), dtype=np.complex128)
        psi[:, 0] = 1.0
        for b in range(self.blocks):
            for i in range(n):
                _apply_1q_batch(psi, ry(angles[:, i]), i, n)
            for i in range(n):
                _apply_1q_batch(psi, rz(params[b, i, 0]), i, n)
                _apply_1q_batch(psi, ry(params[b, i, 1]), i, n)
            if self.entangler == "cz":
                psi *= self._mask
            else:
                for i in range(n):
                    target = (i + 1) % n
                    idx = np.arange(dim)[(((np.arange(dim) >> i) & 1) == 1)
                                          & (((np.arange(dim) >> target) & 1) == 0)]
                    other = idx | (1 << target)
                    a, c = psi[:, idx].copy(), psi[:, other].copy()
                    psi[:, idx], psi[:, other] = c, a
        probs = np.abs(psi) ** 2
        basis = np.arange(dim)
        signs = 1.0 - 2.0 * ((basis[:, None] >> np.arange(n)[None, :]) & 1)
        return probs @ signs


# --------------------------------------------------------------------------
# Noisy model: global depolarising channel after every block
# --------------------------------------------------------------------------
class DensitySim(StateVectorSim):
    """Coarse noise model: rho -> (1-p) rho + p I/2^n after each block.

    Why this is cheap and still correct for our readout: the identity part of
    the channel contributes 0 to every traceless observable, so the effect on
    the Pauli-Z readout is an exact shrink by (1-p) per block. No density
    matrix is needed, and the number is still a real model result, not a
    guess. It is a coarse model: it ignores gate-specific and readout errors.
    """

    def __init__(
        self, n_qubits: int, entangler: Entangler = "cz", blocks: int = BLOCKS, p: float = 0.02
    ) -> None:
        super().__init__(n_qubits, entangler, blocks)
        self.p = float(p)

    def z_matrix(self, angles: np.ndarray, params: np.ndarray) -> np.ndarray:
        exact = super().z_matrix(angles, params)
        return exact * (1.0 - self.p) ** self.blocks


def shot_z(state: np.ndarray, n: int, shots: int = SHOTS, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Estimate Z from ``shots`` bitstring samples."""
    rng = rng or np.random.default_rng(0)
    probs = np.abs(state) ** 2
    probs = probs / probs.sum()
    counts = rng.multinomial(shots, probs)
    basis = np.arange(1 << n)
    signs = 1.0 - 2.0 * ((basis[:, None] >> np.arange(n)[None, :]) & 1)
    return (counts[:, None] * signs).sum(axis=0) / shots


# --------------------------------------------------------------------------
# Qiskit side: circuit drawing and the CX guard
# --------------------------------------------------------------------------
def qiskit_circuit(
    angle_list: Sequence[float],
    params: np.ndarray,
    entangler: Entangler = "cz",
    blocks: int = BLOCKS,
    measure: bool = True,
):
    """Same circuit in Qiskit, for the diagram and for the gate check."""
    from qiskit import QuantumCircuit

    n = len(angle_list)
    qc = QuantumCircuit(n, n if measure else 0)
    for b in range(blocks):
        for i in range(n):
            qc.ry(float(angle_list[i]), i)
        for i in range(n):
            qc.rz(float(params[b, i, 0]), i)
            qc.ry(float(params[b, i, 1]), i)
        for i in range(n):
            if entangler == "cz":
                qc.cz(i, (i + 1) % n)
            else:
                qc.cx(i, (i + 1) % n)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def assert_no_cx(circuit) -> Dict[str, int]:
    """Fail loudly if the circuit contains a CX. Returns the gate counts."""
    counts = dict(circuit.count_ops())
    if "cx" in counts:
        raise AssertionError(f"CNOT found in the CZ model: {counts}")
    return counts


def check_cz_ring(n_qubits: int = 10, blocks: int = BLOCKS) -> Dict[str, object]:
    """Build the model circuit and prove the link gates are CZ only."""
    params = np.zeros((blocks, n_qubits, 2))
    angles = np.full(n_qubits, 0.4)
    qc = qiskit_circuit(angles, params, "cz", blocks)
    counts = assert_no_cx(qc)
    expected = n_qubits * blocks
    if counts.get("cz", 0) != expected:
        raise AssertionError(f"expected {expected} CZ gates, saw {counts.get('cz', 0)}")
    return {"gate_counts": counts, "cz_expected": expected, "depth": qc.depth()}


# --------------------------------------------------------------------------
# The classifier
# --------------------------------------------------------------------------
@dataclass
class VQC:
    """Variational quantum classifier: CZ ring + Pauli-Z readout + logistic head."""

    n_qubits: int
    entangler: Entangler = "cz"
    blocks: int = BLOCKS
    seed: int = 0
    params: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None
    b: float = 0.0
    history_: List[float] = field(default_factory=list)
    l2: float = 1e-3

    def __post_init__(self) -> None:
        if self.params is None:
            rng = np.random.default_rng(SEED + self.seed)
            self.params = rng.normal(0.0, 0.05, size=(self.blocks, self.n_qubits, 2))
        if self.w is None:
            self.w = np.zeros(self.n_qubits)
        self.sim = StateVectorSim(self.n_qubits, self.entangler, self.blocks)

    # -- parameter helpers ----------------------------------------------
    def _pack(self) -> np.ndarray:
        return np.concatenate([np.ravel(self.params), self.w, [self.b]])

    def _unpack(self, vector: np.ndarray) -> None:
        cut = self.blocks * self.n_qubits * 2
        self.params = vector[:cut].reshape(self.blocks, self.n_qubits, 2)
        self.w = vector[cut:cut + self.n_qubits]
        self.b = float(vector[-1])

    # -- model -----------------------------------------------------------
    def decision(self, angles: np.ndarray) -> np.ndarray:
        z = self.sim.z_matrix(angles, self.params)
        return z @ self.w + self.b

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    def predict_proba(self, angles: np.ndarray) -> np.ndarray:
        return self._sigmoid(self.decision(angles))

    def z_values(self, angles: np.ndarray) -> np.ndarray:
        return self.sim.z_matrix(angles, self.params)

    # -- training --------------------------------------------------------
    def _loss(self, vector: np.ndarray, angles: np.ndarray, labels: np.ndarray,
              weights: np.ndarray) -> float:
        self._unpack(vector)
        logits = self.decision(angles)
        p = self._sigmoid(logits)
        eps = 1e-9
        nll = -(weights * (labels * np.log(p + eps) + (1 - labels) * np.log(1 - p + eps))).sum() / weights.sum()
        reg = self.l2 * float(np.sum(np.square(self.params)))
        return float(nll + reg)

    def fit(
        self,
        angles: np.ndarray,
        labels: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        maxiter: int = 60,
        verbose: bool = False,
    ) -> "VQC":
        """COBYLA on the log-loss. Gradient-free, as in the paper's setting."""
        y = labels.astype(np.float64)
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        # Warm start: fit the small head on the Z values of the random
        # rotations. COBYLA then only has to refine, which is much more stable
        # on a rare class than starting from w = 0.
        if np.allclose(self.w, 0.0):
            try:
                from sklearn.linear_model import LogisticRegression

                z = self.sim.z_matrix(angles, self.params)
                head = LogisticRegression(max_iter=1000, class_weight="balanced")
                head.fit(z, labels.astype(int))
                self.w = head.coef_[0].astype(np.float64)
                self.b = float(head.intercept_[0])
            except Exception:
                pass
        x0 = self._pack()
        self.history_ = []

        def objective(vec: np.ndarray) -> float:
            value = self._loss(vec, angles, y, w)
            self.history_.append(value)
            return value

        result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter, "tol": 1e-4})
        self._unpack(np.asarray(result.x))
        if verbose:
            print(f"[qml] COBYLA iters={result.nfev} loss={result.fun:.4f}")
        return self


# --------------------------------------------------------------------------
# Quantum kernel (fidelity) with the same CZ feature map
# --------------------------------------------------------------------------
class FixedCZMap:
    """Fixed feature map: RY(data), fixed RZ/RY, CZ ring. No training."""

    def __init__(self, n_qubits: int, blocks: int = BLOCKS, seed: int = SEED, spread: float = 0.8) -> None:
        self.n = n_qubits
        self.blocks = blocks
        rng = np.random.default_rng(seed)
        self.params = rng.normal(0.0, spread, size=(blocks, n_qubits, 2))

    def states(self, angles: np.ndarray) -> np.ndarray:
        sim = StateVectorSim(self.n, "cz", self.blocks)
        return sim.states(angles, self.params)

    def kernel_matrix(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """|<phi(a)|phi(b)>|^2 for every pair. Fidelity kernel."""
        sl = self.states(left)
        sr = self.states(right)
        overlap = np.abs(sl @ sr.conj().T) ** 2
        return np.clip(overlap, 0.0, 1.0)


__all__ = [
    "VQC", "StateVectorSim", "DensitySim", "FixedCZMap", "qiskit_circuit",
    "assert_no_cx", "check_cz_ring", "program", "run_program", "shot_z",
    "z_expectations", "SHOTS",
]
