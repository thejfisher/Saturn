"""
Saturn Core Ising Solvers (PyTorch GPU / CPU vectorized).

Implements five clean, side-by-side classical optimization engines on the exact same
Ising Hamiltonian H(s) = -0.5 * s^T J s:

  1. SA          : Classical Metropolis Simulated Annealing (parallel batch baseline)
  2. bSB         : Ballistic Simulated Bifurcation (Goto et al., Science Advances 2021)
  3. dSB         : Discrete Simulated Bifurcation (Goto et al., Science Advances 2021)
  4. OIM         : Oscillator-Based Ising Machine (Wang & Roychowdhury, 2019)
  5. Soft-Flood  : Continuous gain-ramp + end-latch relaxation with optional non-reciprocal
                   antisymmetric curl (Omega = -Omega^T) for shallow-trap escape.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class RunTrace:
    solver_name: str
    device: str
    final_spins: np.ndarray        # (B, N) in {-1, +1}
    final_energies: np.ndarray     # (B,)
    best_spins: np.ndarray         # (N,)
    best_energy: float
    wall_time_s: float
    n_shots: int
    n_steps: int
    # Recorded trajectories for the best shot (for publication plots):
    trace_steps: np.ndarray        # (T_rec,)
    trace_x: np.ndarray            # (T_rec, N_plot) continuous state / phase trajectories
    trace_energy_best: np.ndarray  # (T_rec,) best energy across batch at step t
    trace_energy_mean: np.ndarray  # (T_rec,) mean energy across batch at step t


def resolve_torch_device(prefer: str = "auto") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _energy_torch(S: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    return -0.5 * ((S @ J) * S).sum(dim=1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_ballistic_sb(
    J_np: np.ndarray,
    n_shots: int = 64,
    n_steps: int = 500,
    dt: float = 0.5,
    device: str = "auto",
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Ballistic Simulated Bifurcation (bSB) — Goto et al., Science Advances 7, eabe7953 (2021).
    Equations:
        y <- y + [-(a0 - a(t)) * x + c0 * (J @ x)] * dt
        x <- x + a0 * y * dt
        Inelastic walls: if |x_i| > 1 -> x_i = sign(x_i), y_i = 0.
    """
    dev = resolve_torch_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = J_np.shape[0]
    J = torch.tensor(J_np, dtype=torch.float32, device=dev)

    # Goto scaling constant c0 with symplectic CFL guard on |lambda_min| (critical for +1 Max-Cut graphs)
    a0 = 1.0
    j_std = float(np.sqrt(np.mean(J_np * J_np)))
    c0 = 0.5 * a0 / max(math.sqrt(n) * j_std, 1e-8)
    max_row = float(np.max(np.sum(np.abs(J_np), axis=1)))
    dt_eff = min(dt, 1.4 / math.sqrt(max(a0 + c0 * max_row, 1.0)))

    _sync(dev)
    t0 = time.perf_counter()

    x = (torch.rand((n_shots, n), generator=gen, device=dev) * 2.0 - 1.0) * 0.02
    y = torch.zeros((n_shots, n), dtype=torch.float32, device=dev)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    for step in range(n_steps):
        a_t = a0 * (step / max(n_steps - 1, 1))
        y.add_((-(a0 - a_t) * x + c0 * (x @ J)) * dt_eff)
        x.add_(a0 * y * dt_eff)
        over = x.abs() > 1.0
        if over.any():
            x = torch.where(over, x.sign(), x)
            y = torch.where(over, torch.zeros_like(y), y)

        if step % record_every == 0 or step == n_steps - 1:
            s_bin = torch.where(x >= 0.0, 1.0, -1.0)
            e = _energy_torch(s_bin, J)
            rec_steps.append(step)
            rec_e_best.append(float(e.min().item()))
            rec_e_mean.append(float(e.mean().item()))
            rec_x_all.append(x[:, :n_plot].detach().cpu().numpy().copy())

    s_final = torch.where(x >= 0.0, 1.0, -1.0)
    e_final = _energy_torch(s_final, J)
    _sync(dev)
    wall = time.perf_counter() - t0

    e_np = e_final.cpu().numpy()
    s_np = s_final.cpu().numpy()
    best_i = int(np.argmin(e_np))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    return RunTrace(
        solver_name="bSB (Goto 2021)",
        device=str(dev),
        final_spins=s_np,
        final_energies=e_np,
        best_spins=s_np[best_i].copy(),
        best_energy=float(e_np[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_steps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )


@torch.no_grad()
def run_discrete_sb(
    J_np: np.ndarray,
    n_shots: int = 64,
    n_steps: int = 500,
    dt: float = 0.5,
    device: str = "auto",
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Discrete Simulated Bifurcation (dSB) — Goto et al., Science Advances 7, eabe7953 (2021).
    Replaces continuous x in the coupling term with sign(x) to suppress analog amplitude heterogeneity.
    """
    dev = resolve_torch_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = J_np.shape[0]
    J = torch.tensor(J_np, dtype=torch.float32, device=dev)

    a0 = 1.0
    j_std = float(np.sqrt(np.mean(J_np * J_np)))
    c0 = 0.5 * a0 / max(math.sqrt(n) * j_std, 1e-8)
    max_row = float(np.max(np.sum(np.abs(J_np), axis=1)))
    dt_eff = min(dt, 1.4 / math.sqrt(max(a0 + c0 * max_row, 1.0)))

    _sync(dev)
    t0 = time.perf_counter()

    x = (torch.rand((n_shots, n), generator=gen, device=dev) * 2.0 - 1.0) * 0.02
    y = torch.zeros((n_shots, n), dtype=torch.float32, device=dev)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    for step in range(n_steps):
        a_t = a0 * (step / max(n_steps - 1, 1))
        s_sign = torch.where(x >= 0.0, 1.0, -1.0)
        y.add_((-(a0 - a_t) * x + c0 * (s_sign @ J)) * dt_eff)
        x.add_(a0 * y * dt_eff)
        over = x.abs() > 1.0
        if over.any():
            x = torch.where(over, x.sign(), x)
            y = torch.where(over, torch.zeros_like(y), y)

        if step % record_every == 0 or step == n_steps - 1:
            s_bin = torch.where(x >= 0.0, 1.0, -1.0)
            e = _energy_torch(s_bin, J)
            rec_steps.append(step)
            rec_e_best.append(float(e.min().item()))
            rec_e_mean.append(float(e.mean().item()))
            rec_x_all.append(x[:, :n_plot].detach().cpu().numpy().copy())

    s_final = torch.where(x >= 0.0, 1.0, -1.0)
    e_final = _energy_torch(s_final, J)
    _sync(dev)
    wall = time.perf_counter() - t0

    e_np = e_final.cpu().numpy()
    s_np = s_final.cpu().numpy()
    best_i = int(np.argmin(e_np))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    return RunTrace(
        solver_name="dSB (Goto 2021)",
        device=str(dev),
        final_spins=s_np,
        final_energies=e_np,
        best_spins=s_np[best_i].copy(),
        best_energy=float(e_np[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_steps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )


@torch.no_grad()
def run_oim(
    J_np: np.ndarray,
    n_shots: int = 64,
    n_steps: int = 500,
    dt: float = 0.08,
    noise_std: float = 0.08,
    device: str = "auto",
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Oscillator-Based Ising Machine (OIM) — Wang & Roychowdhury (2019).
    Kuramoto phase dynamics with sub-harmonic injection locking (SHIL):
        d(phi_i)/dt = -K * sum_j J_ij * sin(phi_i - phi_j) - K_s(t) * sin(2 * phi_i) + noise
    Note: sin(phi_i - phi_j) = sin(phi_i) cos(phi_j) - cos(phi_i) sin(phi_j), so the
    all-to-all sum runs as two fast GPU matrix multiplications!
    Spins read out via cos(phi_i) in [-1, +1] -> sign(cos(phi_i)).
    """
    dev = resolve_torch_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = J_np.shape[0]
    J = torch.tensor(J_np, dtype=torch.float32, device=dev)

    # Normalize coupling scale by spectral norm estimate / rms
    j_scale = float(torch.sqrt(torch.mean(J * J)).item() * math.sqrt(n))
    J_norm = J / max(j_scale, 1e-8)

    _sync(dev)
    t0 = time.perf_counter()

    # Initialize phases uniformly in [0, 2*pi)
    phi = torch.rand((n_shots, n), generator=gen, device=dev) * (2.0 * math.pi)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    for step in range(n_steps):
        prog = step / max(n_steps - 1, 1)
        ks = 1.8 * prog  # Ramp 2nd-harmonic injection locking to binarize phases to {0, pi}
        s_phi = torch.sin(phi)
        c_phi = torch.cos(phi)
        # sum_j J_ij sin(phi_i - phi_j) = s_i (J c)_i - c_i (J s)_i
        # Sign check: H = -0.5 sum J_ij cos(phi_i - phi_j) -> -dH/dphi_i = -sum J_ij sin(phi_i - phi_j)
        # Wait: d/dphi_i [-cos(phi_i - phi_j)] = +sin(phi_i - phi_j), so gradient descent -dH/dphi_i = -sum J_ij sin(phi_i - phi_j)!
        # For J_ij > 0 (ferro), phi_i -> phi_j: if phi_i > phi_j, sin > 0 -> dphi_i/dt < 0 (pulls toward phi_j). Exact!
        coup = -(s_phi * (c_phi @ J_norm) - c_phi * (s_phi @ J_norm))
        shil = -ks * torch.sin(2.0 * phi)
        n_env = noise_std * (1.0 - 0.85 * prog)
        noise = torch.randn((n_shots, n), generator=gen, device=dev) * (n_env * math.sqrt(dt))
        phi.add_((coup + shil) * dt + noise)

        if step % record_every == 0 or step == n_steps - 1:
            proj = torch.cos(phi)
            s_bin = torch.where(proj >= 0.0, 1.0, -1.0)
            e = _energy_torch(s_bin, J)
            rec_steps.append(step)
            rec_e_best.append(float(e.min().item()))
            rec_e_mean.append(float(e.mean().item()))
            rec_x_all.append(proj[:, :n_plot].detach().cpu().numpy().copy())

    proj_final = torch.cos(phi)
    s_final = torch.where(proj_final >= 0.0, 1.0, -1.0)
    e_final = _energy_torch(s_final, J)
    _sync(dev)
    wall = time.perf_counter() - t0

    e_np = e_final.cpu().numpy()
    s_np = s_final.cpu().numpy()
    best_i = int(np.argmin(e_np))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    return RunTrace(
        solver_name="OIM (Wang 2019)",
        device=str(dev),
        final_spins=s_np,
        final_energies=e_np,
        best_spins=s_np[best_i].copy(),
        best_energy=float(e_np[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_steps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )


@torch.no_grad()
def run_saturn_soft_flood(
    J_np: np.ndarray,
    n_shots: int = 64,
    n_steps: int = 500,
    dt: float = 0.20,
    curl_strength: float = 0.18,
    use_discrete_coupling: bool = True,
    device: str = "auto",
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Saturn Soft-Flood Relaxation (+ optional non-reciprocal antisymmetric curl Omega = -Omega^T).
    Software generalization of the Mark I analog op-amp soft-flood + latch-at-end dynamics:
        v <- v + dt * (-v + tanh(gain(t) * [J_norm @ f(v) + latch(t) * v + curl(t) * (Omega @ v)]))
    With optional dynamic error-feedback / discrete coupling (suppressing hub amplitude heterogeneity).
    """
    dev = resolve_torch_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = J_np.shape[0]
    J = torch.tensor(J_np, dtype=torch.float32, device=dev)

    # Normalize by the largest POSITIVE eigenvalue (the ground-state bifurcation mode),
    # while safeguarding step size dt_eff against large negative eigenvalues (e.g. G1 +1 Max-Cut).
    eigs = np.linalg.eigvalsh(J_np)
    lam_pos = max(float(eigs[-1]), 1e-6)
    lam_neg = abs(min(float(eigs[0]), 0.0))
    J_norm = J / lam_pos
    dt_eff = min(dt, 0.9 / max(1.0 + lam_neg / lam_pos, 1.0))

    if curl_strength > 0.0:
        raw = torch.randn((n, n), generator=gen, device=dev)
        omega = raw - raw.T
        omega.div_(max(float(torch.linalg.matrix_norm(omega, ord=2).item()), 1e-8))
    else:
        omega = None

    _sync(dev)
    t0 = time.perf_counter()

    v = torch.randn((n_shots, n), generator=gen, device=dev) * 0.05
    # Amplitude-equalizing feedback weights (suppresses hub saturation / ancilla dominance)
    amp_fb = torch.ones((n_shots, n), dtype=torch.float32, device=dev)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    best_e_running = torch.full((n_shots,), float("inf"), device=dev)
    best_s_running = torch.ones((n_shots, n), device=dev)

    for step in range(n_steps):
        prog = step / max(n_steps - 1, 1)
        gain = 0.75 + 3.2 * prog
        latch = max(0.0, (prog - 0.65) * 1.2)

        # Hybrid coupling: smooth early bifurcation -> discrete sign blend to kill amplitude heterogeneity
        if use_discrete_coupling and prog > 0.20:
            blend = min(1.0, (prog - 0.20) / 0.35)
            src = (1.0 - blend) * v + blend * torch.where(v >= 0.0, 1.0, -1.0)
        else:
            src = v

        drive = amp_fb * (src @ J_norm) + latch * v
        if omega is not None:
            curl_env = curl_strength * math.sin(math.pi * prog) * (1.0 - 0.4 * prog)
            drive = drive + curl_env * (v @ omega)

        # Annealed thermal tie-breaker (analog resistor Johnson noise) fading cleanly before end-latch
        noise_env = 0.14 * max(0.0, 1.0 - prog / 0.85)
        if noise_env > 0.0:
            drive = drive + torch.randn((n_shots, n), generator=gen, device=dev) * noise_env

        v.add_(dt_eff * (-v + torch.tanh(gain * drive)))
        if prog < 0.78:
            amp_fb.add_(0.08 * dt_eff * (1.0 - v * v) * amp_fb)
            amp_fb.clamp_(0.25, 3.5)
        else:
            amp_fb.lerp_(torch.ones_like(amp_fb), 0.15)

        if step % record_every == 0 or step == n_steps - 1:
            s_bin = torch.where(v >= 0.0, 1.0, -1.0)
            e = _energy_torch(s_bin, J)
            improved = e < best_e_running
            if improved.any():
                best_e_running = torch.where(improved, e, best_e_running)
                best_s_running = torch.where(improved[:, None], s_bin, best_s_running)
            rec_steps.append(step)
            rec_e_best.append(float(best_e_running.min().item()))
            rec_e_mean.append(float(e.mean().item()))
            rec_x_all.append(v[:, :n_plot].detach().cpu().numpy().copy())

    s_final = best_s_running
    e_final = best_e_running
    _sync(dev)
    wall = time.perf_counter() - t0

    e_np = e_final.cpu().numpy()
    s_np = s_final.cpu().numpy()
    best_i = int(np.argmin(e_np))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    tag = f"Saturn Soft-Flood (curl={curl_strength:.2f})" if curl_strength > 0 else "Saturn Soft-Flood (no curl)"
    return RunTrace(
        solver_name=tag,
        device=str(dev),
        final_spins=s_np,
        final_energies=e_np,
        best_spins=s_np[best_i].copy(),
        best_energy=float(e_np[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_steps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )


def _augment_with_field(J_np: np.ndarray, h_np: np.ndarray | None) -> tuple[np.ndarray, bool]:
    """
    Exact ancilla-spin homogenization for linear Ising fields h:
        H(s) = -0.5 s^T J s - h^T s  <==>  -0.5 [s, s_0]^T J_aug [s, s_0]
    with J_aug[i, N] = J_aug[N, i] = h_i. Restoring gauge s <- s_0 * s recovers exact energies.
    """
    if h_np is None or np.allclose(h_np, 0.0):
        return J_np, False
    n = J_np.shape[0]
    J_aug = np.zeros((n + 1, n + 1), dtype=np.float64)
    J_aug[:n, :n] = J_np
    J_aug[:n, n] = h_np
    J_aug[n, :n] = h_np
    return J_aug, True


def _unwrap_ancilla(trace: RunTrace, J_orig: np.ndarray, h_orig: np.ndarray | None, augmented: bool) -> RunTrace:
    if not augmented:
        return trace
    n = J_orig.shape[0]
    anc = trace.final_spins[:, n:n + 1]
    spins = trace.final_spins[:, :n] * anc
    energies = -0.5 * np.sum((spins @ J_orig) * spins, axis=1) - spins @ h_orig
    best_i = int(np.argmin(energies))
    return RunTrace(
        solver_name=trace.solver_name,
        device=trace.device,
        final_spins=spins,
        final_energies=energies,
        best_spins=spins[best_i].copy(),
        best_energy=float(energies[best_i]),
        wall_time_s=trace.wall_time_s,
        n_shots=trace.n_shots,
        n_steps=trace.n_steps,
        trace_steps=trace.trace_steps,
        trace_x=trace.trace_x[:, :min(n, trace.trace_x.shape[1])],
        trace_energy_best=trace.trace_energy_best,
        trace_energy_mean=trace.trace_energy_mean,
    )


def run_solver_by_key(
    key: str,
    J_np: np.ndarray,
    h_np: np.ndarray | None = None,
    *,
    n_shots: int = 128,
    n_steps: int = 500,
    curl_strength: float = 0.18,
    cac_beta: float = 0.25,
    oim_noise: float = 0.08,
    device: str = "auto",
    seed: int = 42,
) -> RunTrace:
    """Unified dispatcher supporting linear local fields h across all 7 solvers."""
    J_work, aug = _augment_with_field(J_np, h_np)
    if key == "sa":
        tr = run_simulated_annealing(J_work, n_shots=n_shots, n_sweeps=n_steps, seed=seed)
    elif key == "bsb":
        tr = run_ballistic_sb(J_work, n_shots=n_shots, n_steps=n_steps, device=device, seed=seed)
    elif key == "dsb":
        tr = run_discrete_sb(J_work, n_shots=n_shots, n_steps=n_steps, device=device, seed=seed)
    elif key == "oim":
        tr = run_oim(J_work, n_shots=n_shots, n_steps=n_steps, noise_std=oim_noise, device=device, seed=seed)
    elif key == "cac":
        tr = run_cim_cac(J_work, n_shots=n_shots, n_steps=n_steps, beta=cac_beta, device=device, seed=seed)
    elif key == "sf":
        tr = run_saturn_soft_flood(J_work, n_shots=n_shots, n_steps=n_steps, curl_strength=0.0, device=device, seed=seed)
    elif key == "sf_curl":
        tr = run_saturn_soft_flood(J_work, n_shots=n_shots, n_steps=n_steps, curl_strength=curl_strength, device=device, seed=seed)
    else:
        raise ValueError(f"Unknown solver key: {key}")
    return _unwrap_ancilla(tr, J_np, h_np, aug)


@torch.no_grad()
def run_cim_cac(
    J_np: np.ndarray,
    n_shots: int = 64,
    n_steps: int = 500,
    dt: float = 0.05,
    beta: float = 0.25,
    device: str = "auto",
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Coherent Ising Machine with Chaotic Amplitude Control (CIM-CAC)
    Leleu, Yamamoto, McMahon & Aihara, PRL 122, 040607 (2019) / Comm. Phys. 4, 266 (2021).

    Equations:
        dx_i/dt = (p(t) - 1) * x_i - x_i^3 + xi * e_i * (J @ x)_i
        de_i/dt = -beta * (x_i^2 - a_target) * e_i
    Error variables e_i dynamically equalize spin amplitudes to eliminate amplitude heterogeneity
    and drive chaotic escape from suboptimal local attractors.
    """
    dev = resolve_torch_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = J_np.shape[0]
    J = torch.tensor(J_np, dtype=torch.float32, device=dev)

    # Normalize coupling so typical local field is O(1)
    j_scale = float(np.sqrt(np.mean(J_np * J_np)) * math.sqrt(n))
    xi = 0.85 / max(j_scale, 1e-8)

    _sync(dev)
    t0 = time.perf_counter()

    x = torch.randn((n_shots, n), generator=gen, device=dev) * 0.05
    e_var = torch.ones((n_shots, n), dtype=torch.float32, device=dev)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    best_e_running = torch.full((n_shots,), float("inf"), device=dev)
    best_s_running = torch.ones((n_shots, n), device=dev)

    for step in range(n_steps):
        prog = step / max(n_steps - 1, 1)
        # Ramp pump from sub-threshold (-0.5) through chaotic regime (+0.8)
        p_t = -0.4 + 1.2 * prog
        a_target = 0.9 + 0.2 * prog

        field = x @ J
        dx = (p_t - 1.0) * x - (x * x * x) + xi * e_var * field
        de = -beta * (x * x - a_target) * e_var

        x.add_(dx * dt)
        x.clamp_(-1.6, 1.6)
        e_var.add_(de * dt)
        e_var.clamp_(0.05, 6.0)

        # Periodically track best Ising spin state visited during chaotic search
        if step % record_every == 0 or step == n_steps - 1:
            s_bin = torch.where(x >= 0.0, 1.0, -1.0)
            en = _energy_torch(s_bin, J)
            improved = en < best_e_running
            if improved.any():
                best_e_running = torch.where(improved, en, best_e_running)
                best_s_running = torch.where(improved[:, None], s_bin, best_s_running)
            rec_steps.append(step)
            rec_e_best.append(float(best_e_running.min().item()))
            rec_e_mean.append(float(en.mean().item()))
            rec_x_all.append(x[:, :n_plot].clamp(-1.15, 1.15).detach().cpu().numpy().copy())

    s_final = best_s_running
    e_final = best_e_running
    _sync(dev)
    wall = time.perf_counter() - t0

    e_np = e_final.cpu().numpy()
    s_np = s_final.cpu().numpy()
    best_i = int(np.argmin(e_np))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    return RunTrace(
        solver_name="CIM-CAC (Leleu 2019)",
        device=str(dev),
        final_spins=s_np,
        final_energies=e_np,
        best_spins=s_np[best_i].copy(),
        best_energy=float(e_np[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_steps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )


def run_simulated_annealing(
    J_np: np.ndarray,
    n_shots: int = 32,
    n_sweeps: int = 200,
    seed: int = 42,
    record_every: int = 5,
    max_trace_nodes: int = 32,
) -> RunTrace:
    """
    Vectorized batch Metropolis Simulated Annealing (CPU NumPy, exact incremental local fields).
    All `n_shots` replicas run in parallel per spin index for fair, fast comparison.
    """
    rng = np.random.default_rng(seed)
    n = J_np.shape[0]
    J = np.asarray(J_np, dtype=np.float64)

    t0 = time.perf_counter()
    S = rng.choice([-1.0, 1.0], size=(n_shots, n))
    fields = S @ J  # (B, N)

    # Scale temperature schedule automatically to typical local field magnitude
    f_rms = float(np.sqrt(np.mean(fields ** 2)))
    t_high = max(2.5 * f_rms, 1.0)
    t_low = max(0.03 * f_rms, 0.02)
    temps = np.geomspace(t_high, t_low, n_sweeps)

    rec_steps, rec_e_best, rec_e_mean, rec_x_all = [], [], [], []
    n_plot = min(n, max_trace_nodes)

    for sweep, temp in enumerate(temps):
        inv_t = 1.0 / temp
        order = rng.permutation(n)
        for idx in order:
            delta_e = 2.0 * S[:, idx] * fields[:, idx]
            accept = (delta_e <= 0.0) | (rng.random(n_shots) < np.exp(-np.clip(delta_e * inv_t, 0.0, 60.0)))
            if np.any(accept):
                S[accept, idx] = -S[accept, idx]
                fields[accept] += (2.0 * S[accept, idx])[:, None] * J[idx][None, :]

        if sweep % record_every == 0 or sweep == n_sweeps - 1:
            e = -0.5 * np.sum(fields * S, axis=1)
            rec_steps.append(sweep)
            rec_e_best.append(float(np.min(e)))
            rec_e_mean.append(float(np.mean(e)))
            rec_x_all.append(S[:, :n_plot].copy())

    e_final = -0.5 * np.sum(fields * S, axis=1)
    wall = time.perf_counter() - t0
    best_i = int(np.argmin(e_final))
    trace_x = np.stack([arr[best_i] for arr in rec_x_all], axis=0)

    return RunTrace(
        solver_name="Simulated Annealing (SA)",
        device="cpu",
        final_spins=S,
        final_energies=e_final,
        best_spins=S[best_i].copy(),
        best_energy=float(e_final[best_i]),
        wall_time_s=wall,
        n_shots=n_shots,
        n_steps=n_sweeps,
        trace_steps=np.asarray(rec_steps),
        trace_x=trace_x,
        trace_energy_best=np.asarray(rec_e_best),
        trace_energy_mean=np.asarray(rec_e_mean),
    )
