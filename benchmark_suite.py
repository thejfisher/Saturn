"""Head-to-head GPU verification benchmark for Saturn v0.1.0."""

from __future__ import annotations

import numpy as np
from core.benchmarks import (
    make_frustrated_hub_16,
    make_sk_spin_glass,
    make_erdos_renyi_maxcut,
    IsingProblem,
)
from core.metrics import maxcut_value_batch, compute_tts99
from core.solvers import (
    run_simulated_annealing,
    run_ballistic_sb,
    run_discrete_sb,
    run_oim,
    run_saturn_soft_flood,
    resolve_torch_device,
)


def evaluate_problem(prob: IsingProblem, n_shots: int = 128, n_steps: int = 500, sa_shots: int = 32, sa_sweeps: int = 200):
    print("\n" + "=" * 96)
    target_str = ""
    if prob.exact_cut is not None:
        target_str = f" | EXACT Max-Cut = {prob.exact_cut:.0f} (E* = {prob.exact_energy:.1f})"
    elif prob.exact_energy is not None:
        target_str = f" | EXACT Ground E* = {prob.exact_energy:.1f}"
    print(f"BENCHMARK: {prob.name}{target_str}")
    print("=" * 96)

    runs = [
        run_simulated_annealing(prob.J, n_shots=sa_shots, n_sweeps=sa_sweeps, seed=42),
        run_ballistic_sb(prob.J, n_shots=n_shots, n_steps=n_steps, seed=42),
        run_discrete_sb(prob.J, n_shots=n_shots, n_steps=n_steps, seed=42),
        run_oim(prob.J, n_shots=n_shots, n_steps=n_steps, seed=42),
        run_saturn_soft_flood(prob.J, n_shots=n_shots, n_steps=n_steps, curl_strength=0.0, seed=42),
        run_saturn_soft_flood(prob.J, n_shots=n_shots, n_steps=n_steps, curl_strength=0.18, seed=42),
    ]

    # Reference target: exact optimum if known, else 99.5% of best energy found across all solvers
    best_overall_e = min(r.best_energy for r in runs)
    e_target = prob.exact_energy + 1e-4 if prob.exact_energy is not None else best_overall_e * 0.995

    if prob.W is not None:
        hdr = f"{'Solver':<30} | {'Dev':<4} | {'Best Cut':>8} | {'Mean Cut':>8} | {'P_hit':>6} | {'Wall(ms)':>8} | {'TTS99(ms)':>10}"
    else:
        hdr = f"{'Solver':<30} | {'Dev':<4} | {'Best E':>9} | {'Mean E':>9} | {'P_hit':>6} | {'Wall(ms)':>8} | {'TTS99(ms)':>10}"
    print(hdr)
    print("-" * len(hdr))

    for r in runs:
        p_hit = float(np.mean(r.final_energies <= e_target))
        t_shot_s = r.wall_time_s / r.n_shots
        tts_ms = compute_tts99(t_shot_s, p_hit) * 1000.0
        tts_str = f"{tts_ms:10.2f}" if np.isfinite(tts_ms) else "       inf"
        if prob.W is not None:
            cuts = maxcut_value_batch(r.final_spins, prob.W)
            print(
                f"{r.solver_name:<30} | {r.device:<4} | {cuts.max():8.1f} | {cuts.mean():8.1f} | "
                f"{p_hit*100:5.1f}% | {r.wall_time_s*1000:8.1f} | {tts_str}"
            )
        else:
            print(
                f"{r.solver_name:<30} | {r.device:<4} | {r.best_energy:9.1f} | {r.final_energies.mean():9.1f} | "
                f"{p_hit*100:5.1f}% | {r.wall_time_s*1000:8.1f} | {tts_str}"
            )


def main():
    dev = resolve_torch_device("auto")
    print(f"Saturn v0.1.0 Verification Suite — PyTorch device: {dev}")
    # Warm up CUDA allocator once so timings are clean
    _ = run_ballistic_sb(make_sk_spin_glass(16, seed=1).J, n_shots=16, n_steps=20)

    evaluate_problem(make_frustrated_hub_16(), n_shots=128, n_steps=300, sa_shots=64, sa_sweeps=150)
    evaluate_problem(make_sk_spin_glass(16, seed=2026), n_shots=128, n_steps=300, sa_shots=64, sa_sweeps=150)
    evaluate_problem(make_sk_spin_glass(200, seed=2026), n_shots=128, n_steps=500, sa_shots=32, sa_sweeps=150)
    evaluate_problem(make_erdos_renyi_maxcut(800, edge_prob=0.06, signed=False, seed=1), n_shots=128, n_steps=600, sa_shots=16, sa_sweeps=120)


if __name__ == "__main__":
    main()
