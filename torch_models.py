"""Differentiable PyTorch version of the CZ/CX variational quantum classifier.

This is the same circuit as ``quantum_model.VQC``:

    for each block:
        RY(data angle) on every qubit
        RZ and RY (trainable) on every qubit
        ring of CZ gates  (or CX gates for the ablation)
    readout: Pauli-Z expectation values -> linear head -> sigmoid

The point of this file is training on a much larger training set. The original
``VQC.fit`` uses COBYLA, a gradient-free search. That is slow when the model
sees 30,000 rows, so here the same 51 trainable parameters (2 blocks x 10
qubits x 2 angles + 10 readout weights + 1 bias) are trained with Adam.

The simulator uses complex64 tensors. On this Mac the PyTorch MPS (GPU)
backend supports forward complex ops but not backward through them, so the
quantum state simulation runs on the CPU. The number equals the NumPy
statevector simulator to about 1e-6.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

BLOCKS = 2


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _ring_mask(n: int) -> torch.Tensor:
    """Sign of the CZ ring for every basis state, shape (2^n,)."""
    dim = 1 << n
    idx = torch.arange(dim, dtype=torch.long)
    sign = torch.ones(dim, dtype=torch.float32)
    for i in range(n):
        j = (i + 1) % n
        both = ((idx >> i) & 1) & ((idx >> j) & 1)
        sign = sign * (1.0 - 2.0 * both.float())
    return sign.to(torch.complex64)


def _cx_permutation(n: int) -> torch.Tensor:
    """Index map for the CX ring in gate order i = 0 .. n-1.

    Returns ``perm`` such that ``new_psi[j] = old_psi[perm[j]]``.
    """
    dim = 1 << n
    forward = torch.empty(dim, dtype=torch.long)
    for k in range(dim):
        state = k
        for i in range(n):
            j = (i + 1) % n
            if (state >> i) & 1:
                state ^= 1 << j
        forward[k] = state
    perm = torch.empty(dim, dtype=torch.long)
    perm[forward] = torch.arange(dim, dtype=torch.long)
    return perm


def _apply_ry_batch(psi: torch.Tensor, theta: torch.Tensor, q: int, n: int) -> torch.Tensor:
    """RY on qubit q. ``theta`` has shape (batch,)."""
    c = torch.cos(theta * 0.5).view(-1, 1, 1)
    s = torch.sin(theta * 0.5).view(-1, 1, 1)
    view = psi.reshape(psi.shape[0], 1 << (n - 1 - q), 2, 1 << q)
    a0 = view[:, :, 0, :]
    a1 = view[:, :, 1, :]
    b0 = c * a0 - s * a1
    b1 = s * a0 + c * a1
    return torch.stack([b0, b1], dim=2).reshape(psi.shape)


def _apply_ry_scalar(psi: torch.Tensor, theta: torch.Tensor, q: int, n: int) -> torch.Tensor:
    c = torch.cos(theta * 0.5)
    s = torch.sin(theta * 0.5)
    view = psi.reshape(psi.shape[0], 1 << (n - 1 - q), 2, 1 << q)
    a0 = view[:, :, 0, :]
    a1 = view[:, :, 1, :]
    b0 = c * a0 - s * a1
    b1 = s * a0 + c * a1
    return torch.stack([b0, b1], dim=2).reshape(psi.shape)


def _apply_rz_scalar(psi: torch.Tensor, theta: torch.Tensor, q: int, n: int) -> torch.Tensor:
    minus = torch.exp(-0.5j * theta)
    plus = torch.exp(0.5j * theta)
    view = psi.reshape(psi.shape[0], 1 << (n - 1 - q), 2, 1 << q)
    a0 = view[:, :, 0, :] * minus
    a1 = view[:, :, 1, :] * plus
    return torch.stack([a0, a1], dim=2).reshape(psi.shape)


class TorchVQC(nn.Module):
    """CZ-ring circuit with a linear readout: 51 trainable parameters at n=10."""

    def __init__(
        self,
        n_qubits: int = 10,
        blocks: int = BLOCKS,
        entangler: str = "cz",
        head_sizes: Sequence[int] = (),
        seed: int = 0,
    ) -> None:
        super().__init__()
        if entangler not in ("cz", "cx"):
            raise ValueError(f"unknown entangler {entangler!r}")
        self.n = int(n_qubits)
        self.blocks = int(blocks)
        self.entangler = entangler

        g = torch.Generator().manual_seed(20261210 + int(seed))
        self.theta = nn.Parameter(
            torch.randn(self.blocks, self.n, 2, generator=g, dtype=torch.float32) * 0.05
        )

        layers: List[nn.Module] = []
        prev = self.n
        for width in head_sizes:
            layers.append(nn.Linear(prev, int(width)))
            layers.append(nn.ReLU())
            prev = int(width)
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

        self.register_buffer("cz_mask", _ring_mask(self.n))
        self.register_buffer("cx_perm", _cx_permutation(self.n))

    def statevectors(self, angles: torch.Tensor) -> torch.Tensor:
        """Exact statevector for each row. ``angles`` shape (batch, n)."""
        batch = angles.shape[0]
        dim = 1 << self.n
        psi = torch.zeros((batch, dim), dtype=torch.complex64, device=angles.device)
        psi[:, 0] = 1.0
        for b in range(self.blocks):
            for i in range(self.n):
                psi = _apply_ry_batch(psi, angles[:, i], i, self.n)
            for i in range(self.n):
                psi = _apply_rz_scalar(psi, self.theta[b, i, 0], i, self.n)
                psi = _apply_ry_scalar(psi, self.theta[b, i, 1], i, self.n)
            if self.entangler == "cz":
                psi = psi * self.cz_mask
            else:
                psi = psi[:, self.cx_perm]
        return psi

    def z_values(self, angles: torch.Tensor) -> torch.Tensor:
        psi = self.statevectors(angles)
        probs = psi.real * psi.real + psi.imag * psi.imag
        dim = 1 << self.n
        idx = torch.arange(dim, device=angles.device)
        signs = 1.0 - 2.0 * ((idx[:, None] >> torch.arange(self.n, device=angles.device)) & 1).float()
        return probs @ signs

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        z = self.z_values(angles)
        return self.head(z).squeeze(-1)
