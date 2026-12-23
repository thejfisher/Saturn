"""
Saturn Minimal — Zero-Dependency Pure-NumPy Continuous Ising Annealer.
Solves any Stanford Gset .txt graph or symmetric coupling matrix J (H = -0.5 s^T J s).
Requires only: pip install numpy
"""

from __future__ import annotations

import sys
import time
import numpy as np


def load_gset(path: str) -> tuple[np.ndarray, np.ndarray]:
    lines = [
        ln.strip()
        for ln in open(path, encoding="utf-8")
        if ln.strip() and not ln.strip().startswith(("#", "%"))
    ]
    n, _ = map(int, lines[0].split()[:2])
    W = np.zeros((n, n), dtype=np.float64)
    for ln in lines[1:]:
        p = ln.split()
        u, v = int(p[0]) - 1, int(p[1]) - 1
        w = float(p[2]) if len(p) >= 3 else 1.0
        if 0 <= u < n and 0 <= v < n and u != v:
            W[u, v] = W[v, u] = w
    return W, -W


def maxcut_batch(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    return 0.5 * (0.5 * np.sum(W) - 0.5 * np.sum((S @ W) * S, axis=1))


def solve_bsb(J: np.ndarray, shots: int = 64, steps: int = 500, discrete: bool = False, seed: int = 42):
    """Ballistic (discrete=False) or Discrete (discrete=True) Simulated Bifurcation (Goto 2021)."""
    rng = np.random.default_rng(seed)
    n = J.shape[0]
    c0 = 0.5 / max(np.sqrt(n) * float(np.sqrt(np.mean(J * J))), 1e-8)
    max_row = float(np.max(np.sum(np.abs(J), axis=1)))
    dt = min(0.55, 1.4 / np.sqrt(max(1.0 + c0 * max_row, 1.0)))

    x = rng.uniform(-0.02, 0.02, size=(shots, n))
    y = np.zeros_like(x)
    t0 = time.perf_counter()
    for s in range(steps):
        a_t = s / max(steps - 1, 1)
        src = np.where(x >= 0.0, 1.0, -1.0) if discrete else x
        y += (-(1.0 - a_t) * x + c0 * (src @ J)) * dt
        x += y * dt
        over = np.abs(x) > 1.0
        x[over] = np.sign(x[over])
        y[over] = 0.0
    return np.where(x >= 0.0, 1.0, -1.0), (time.perf_counter() - t0) * 1000.0


def solve_saturn_soft_flood(J: np.ndarray, shots: int = 64, steps: int = 500, curl: float = 0.12, seed: int = 42):
    """Saturn Soft-Flood with positive-eigenvalue normalization and optional non-reciprocal curl."""
    rng = np.random.default_rng(seed)
    n = J.shape[0]
    eigs = np.linalg.eigvalsh(J)
    lam_pos = max(float(eigs[-1]), 1e-6)
    lam_neg = abs(min(float(eigs[0]), 0.0))
    J_norm = J / lam_pos
    dt = min(0.18, 0.9 / max(1.0 + lam_neg / lam_pos, 1.0))

    omega = None
    if curl > 0.0:
        raw = rng.normal(0.0, 1.0, size=(n, n))
        omega = raw - raw.T
        omega /= max(float(np.linalg.norm(omega, 2)), 1e-8)

    v = rng.normal(0.0, 0.04, size=(shots, n))
    t0 = time.perf_counter()
    for s in range(steps):
        prog = s / max(steps - 1, 1)
        gain = 0.75 + 3.2 * prog
        latch = max(0.0, (prog - 0.65) * 1.2)
        drive = (v @ J_norm) + latch * v
        if omega is not None:
            drive = drive + (curl * np.sin(np.pi * prog) * (1.0 - 0.4 * prog)) * (v @ omega)
        v += dt * (-v + np.tanh(np.clip(gain * drive, -15.0, 15.0)))
    return np.where(v >= 0.0, 1.0, -1.0), (time.perf_counter() - t0) * 1000.0


if __name__ == "__main__":
    if len(sys.argv) > 1:
        W, J = load_gset(sys.argv[1])
        S_bsb, ms_bsb = solve_bsb(J, shots=32, steps=500, discrete=False)
        S_dsb, ms_dsb = solve_bsb(J, shots=32, steps=500, discrete=True)
        S_sf, ms_sf = solve_saturn_soft_flood(J, shots=32, steps=500)
        print(f"File: {sys.argv[1]} (N={W.shape[0]})")
        print(f"  bSB        : best={maxcut_batch(S_bsb, W).max():.1f}, mean={maxcut_batch(S_bsb, W).mean():.1f} ({ms_bsb:.1f} ms)")
        print(f"  dSB        : best={maxcut_batch(S_dsb, W).max():.1f}, mean={maxcut_batch(S_dsb, W).mean():.1f} ({ms_dsb:.1f} ms)")
        print(f"  Soft-Flood : best={maxcut_batch(S_sf, W).max():.1f}, mean={maxcut_batch(S_sf, W).mean():.1f} ({ms_sf:.1f} ms)")
    else:
        W6 = np.ones((6, 6)) - np.eye(6)
        S_bsb, ms_bsb = solve_bsb(-W6, shots=32, steps=300)
        S_sf, ms_sf = solve_saturn_soft_flood(-W6, shots=32, steps=300)
        print(f"K6 bSB        : best={maxcut_batch(S_bsb, W6).max():.1f}/9 ({ms_bsb:.1f} ms)")
        print(f"K6 Soft-Flood : best={maxcut_batch(S_sf, W6).max():.1f}/9 ({ms_sf:.1f} ms)")
