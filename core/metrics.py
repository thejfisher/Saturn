"""Standard Ising / Max-Cut evaluation metrics including TTS_99."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


def ising_energy_batch(spins: np.ndarray, J: np.ndarray, h: np.ndarray | None = None) -> np.ndarray:
    """Compute Ising Hamiltonian H(s) = -0.5 * s^T J s - h^T s for spins of shape (B, N)."""
    S = np.atleast_2d(spins).astype(np.float64)
    e = -0.5 * np.sum((S @ J) * S, axis=1)
    if h is not None:
        e = e - S @ h
    return e


def maxcut_value_batch(spins: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Compute weighted Max-Cut value C(s) = 0.25 * sum_{i,j} W_ij (1 - s_i s_j)."""
    S = np.atleast_2d(spins).astype(np.float64)
    total_w = 0.5 * float(np.sum(W))
    quad = 0.5 * np.sum((S @ W) * S, axis=1)
    return 0.5 * (total_w - quad)


def exact_ising_ground_state(J: np.ndarray, h: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Exact brute-force ground state for N <= 20 (uses Z2 symmetry when h is zero)."""
    n = J.shape[0]
    if n > 20:
        raise ValueError(f"Exact brute-force is limited to N <= 20 (got N={n}).")
    use_z2 = h is None or np.allclose(h, 0.0)
    bits = n - 1 if use_z2 else n
    total = 1 << bits
    chunk = min(total, 32768)
    best_e = math.inf
    best_s = np.ones(n, dtype=np.float64)

    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.int32)
        tail = (((idx[:, None] >> np.arange(bits)) & 1) * 2 - 1).astype(np.float64)
        if use_z2:
            S = np.hstack([np.ones((len(idx), 1), dtype=np.float64), tail])
        else:
            S = tail
        energies = ising_energy_batch(S, J, h)
        i_min = int(np.argmin(energies))
        if energies[i_min] < best_e:
            best_e = float(energies[i_min])
            best_s = S[i_min].copy()
    return best_e, best_s


def compute_tts99(time_per_shot_s: float, p_succ: float) -> float:
    """
    Standard Ising-machine Time-to-Solution at 99% confidence:
        TTS_99 = T_shot * ceil(log(1 - 0.99) / log(1 - p_succ))   (continuous form used in literature)
    Returns float('inf') if p_succ <= 0, or time_per_shot_s if p_succ >= 0.99.
    """
    if p_succ <= 0.0:
        return math.inf
    if p_succ >= 0.99:
        return float(time_per_shot_s)
    return float(time_per_shot_s * math.log(0.01) / math.log(1.0 - p_succ))


@dataclass
class SolverSummary:
    solver_name: str
    n_shots: int
    n_steps: int
    wall_time_s: float
    time_per_shot_ms: float
    best_energy: float
    mean_energy: float
    best_cut: float | None
    mean_cut: float | None
    p_target: float
    tts99_ms: float
