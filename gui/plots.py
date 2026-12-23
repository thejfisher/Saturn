"""Publication-grade matplotlib figures for Saturn (white-background paper style)."""

from __future__ import annotations

import numpy as np
import matplotlib
from matplotlib.figure import Figure

from core.benchmarks import IsingProblem
from core.metrics import maxcut_value_batch, compute_tts99
from core.solvers import RunTrace

PAPER_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#222222",
    "axes.labelcolor": "#111111",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "axes.grid": True,
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "lines.linewidth": 1.6,
}

SOLVER_COLORS = [
    "#1F77B4",  # blue
    "#D95F02",  # orange
    "#2CA02C",  # green
    "#9467BD",  # purple
    "#8C564B",  # brown (CIM-CAC)
    "#E7298A",  # magenta
    "#17BECF",  # teal
]


def _short_label(name: str) -> str:
    if "Simulated Annealing" in name:
        return "SA"
    if name.startswith("bSB"):
        return "bSB"
    if name.startswith("dSB"):
        return "dSB"
    if name.startswith("OIM"):
        return "OIM"
    if name.startswith("CIM-CAC"):
        return "CIM-CAC"
    if "curl=" in name:
        return "Soft-Flood\n+ Curl"
    if "Soft-Flood" in name:
        return "Soft-Flood"
    return name.split(" (")[0]


def build_four_panel_figure(prob: IsingProblem, runs: list[RunTrace], focus_idx: int = 0) -> Figure:
    """
    Standard 4-panel Ising machine research figure:
      A. Bifurcation Trajectory x_i(t) (pitchfork spin splitting)
      B. Convergence Curve (Max-Cut or Ising Energy vs. Step)
      C. Shot Distribution (Cut or Energy histogram/violin across batch)
      D. Time-to-Solution (TTS_99) & Wall-Time comparison
    """
    with matplotlib.rc_context(PAPER_STYLE):
        fig = Figure(figsize=(11.0, 7.6), dpi=110)
        axs = fig.subplots(2, 2)
        ax_bif, ax_conv = axs[0, 0], axs[0, 1]
        ax_dist, ax_tts = axs[1, 0], axs[1, 1]

        if not runs:
            return fig

        is_cut = prob.W is not None
        total_w = 0.5 * float(np.sum(prob.W)) if is_cut else 0.0

        def to_metric(e_arr: np.ndarray) -> np.ndarray:
            # For J = -W, H = 0.5 s^T W s, so Cut = 0.5 * (total_w - H)
            return 0.5 * (total_w - e_arr) if is_cut else e_arr

        # Pick continuous focus run for Panel A (prefer non-SA if available)
        if focus_idx >= len(runs):
            focus_idx = 0
        focus_run = runs[focus_idx]
        if "Simulated Annealing" in focus_run.solver_name:
            for r in runs:
                if "Simulated Annealing" not in r.solver_name:
                    focus_run = r
                    break

        # --- Panel A: Bifurcation Trajectory ---
        tx = focus_run.trace_x
        steps = focus_run.trace_steps
        n_show = min(tx.shape[1], 24)
        for i in range(n_show):
            col = "#0057A8" if focus_run.best_spins[i] >= 0 else "#C84B31"
            ax_bif.plot(steps, tx[:, i], color=col, alpha=0.55, lw=1.0)
        ax_bif.axhline(1.0, color="#444444", ls="--", lw=0.8)
        ax_bif.axhline(-1.0, color="#444444", ls="--", lw=0.8)
        ax_bif.axhline(0.0, color="#888888", ls=":", lw=0.7)
        ax_bif.set_ylim(-1.18, 1.18)
        ax_bif.set_title(f"A. Bifurcation Trajectory — {focus_run.solver_name}")
        ax_bif.set_xlabel("Iteration Step")
        ax_bif.set_ylabel("Continuous Spin Amplitude x_i(t)")

        # --- Panel B: Convergence ---
        for idx, r in enumerate(runs):
            c = SOLVER_COLORS[idx % len(SOLVER_COLORS)]
            y_best = to_metric(r.trace_energy_best)
            ax_conv.plot(r.trace_steps, y_best, color=c, label=r.solver_name)
        if is_cut and prob.exact_cut is not None:
            ax_conv.axhline(prob.exact_cut, color="#111111", ls="--", lw=1.0, label=f"Exact Cut ({prob.exact_cut:.0f})")
        elif is_cut and prob.reference_cut is not None:
            ax_conv.axhline(prob.reference_cut, color="#111111", ls="--", lw=1.0, label=f"Published Best ({prob.reference_cut:.0f})")
        elif (not is_cut) and prob.exact_energy is not None:
            ax_conv.axhline(prob.exact_energy, color="#111111", ls="--", lw=1.0, label=f"Exact E* ({prob.exact_energy:.1f})")
        ax_conv.set_title("B. Best Solution Convergence")
        ax_conv.set_xlabel("Iteration Step / Sweep")
        ax_conv.set_ylabel("Best Max-Cut Value" if is_cut else "Best Ising Energy H(s)")
        ax_conv.legend(fontsize=7.5, loc="best")

        # --- Panel C: Shot Quality Distribution ---
        data_c = []
        labels_c = []
        for r in runs:
            vals = maxcut_value_batch(r.final_spins, prob.W) if is_cut else r.final_energies
            data_c.append(vals)
            labels_c.append(_short_label(r.solver_name))
        bp = ax_dist.boxplot(data_c, labels=labels_c, patch_artist=True, widths=0.55)
        for idx, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(SOLVER_COLORS[idx % len(SOLVER_COLORS)])
            patch.set_alpha(0.55)
        max_shots = max(r.n_shots for r in runs)
        ax_dist.set_title(f"C. Batch Solution Distribution (up to {max_shots} parallel shots)")
        ax_dist.set_ylabel("Final Max-Cut Value" if is_cut else "Final Ising Energy H(s)")
        ax_dist.tick_params(axis="x", rotation=0, labelsize=8)

        # --- Panel D: Time-to-Solution (TTS_99) ---
        best_overall_e = min(r.best_energy for r in runs)
        e_target = prob.exact_energy + 1e-4 if prob.exact_energy is not None else best_overall_e * 0.995
        tts_vals, wall_vals, names_d, p_hits = [], [], [], []
        for r in runs:
            p_hit = float(np.mean(r.final_energies <= e_target))
            tts_ms = compute_tts99(r.wall_time_s / r.n_shots, p_hit) * 1000.0
            tts_vals.append(tts_ms if np.isfinite(tts_ms) else np.nan)
            wall_vals.append(r.wall_time_s * 1000.0)
            names_d.append(_short_label(r.solver_name))
            p_hits.append(p_hit * 100.0)

        x_pos = np.arange(len(runs))
        finite_tts = [v for v in tts_vals if np.isfinite(v) and v > 0]
        ymax = max(finite_tts) * 3.0 if finite_tts else max(wall_vals) * 2.0
        for idx, val in enumerate(tts_vals):
            c = SOLVER_COLORS[idx % len(SOLVER_COLORS)]
            if np.isfinite(val) and val > 0:
                ax_tts.bar(x_pos[idx], val, color=c, alpha=0.85, width=0.55)
                ax_tts.text(x_pos[idx], val * 1.15, f"{val:.1f} ms\n({p_hits[idx]:.0f}%)",
                            ha="center", va="bottom", fontsize=7.5)
            else:
                ax_tts.bar(x_pos[idx], ymax * 0.65, color="#CCCCCC", hatch="//", edgecolor="#666666", width=0.55)
                ax_tts.text(x_pos[idx], ymax * 0.72, f"0% hit\n({wall_vals[idx]:.0f} ms)",
                            ha="center", va="bottom", fontsize=7.5, color="#555555")
        ax_tts.set_yscale("log")
        ax_tts.set_ylim(bottom=max(min(finite_tts) * 0.3, 0.05) if finite_tts else 0.1, top=ymax * 2.8)
        ax_tts.set_xticks(x_pos)
        ax_tts.set_xticklabels(names_d, rotation=0, fontsize=8)
        target_label = "Exact Ground" if prob.exact_energy is not None else "99.5% Best"
        ax_tts.set_title(f"D. Time-to-Solution TTS_99 ({target_label}, lower is better)")
        ax_tts.set_ylabel("TTS_99 (ms, log scale)")

        fig.suptitle(f"Saturn Ising Dynamics Benchmark — {prob.name}", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def build_partition_matrix_figure(prob: IsingProblem, best_run: RunTrace) -> Figure:
    """Visualizes coupling matrix J reordered into Group A (+1) vs Group B (-1) spin partitions."""
    with matplotlib.rc_context(PAPER_STYLE):
        fig = Figure(figsize=(9.5, 4.4), dpi=110)
        ax1, ax2 = fig.subplots(1, 2)

        spins = best_run.best_spins
        order = np.argsort(-spins)  # +1 spins first, -1 spins second
        split = int(np.sum(spins >= 0))

        # Subsample cleanly if N > 250 so matplotlib renders crisply
        n = prob.n
        stride = max(1, n // 250)
        idx_sub = order[::stride]
        J_raw = prob.J[::stride, ::stride]
        J_ord = prob.J[np.ix_(idx_sub, idx_sub)]
        split_sub = int(np.sum(spins[idx_sub] >= 0))

        vmax = max(float(np.max(np.abs(prob.J))), 1e-6)
        ax1.imshow(J_raw, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax1.set_title(f"Original Coupling Matrix J_ij (N={n})")
        ax1.set_xlabel("Node Index")
        ax1.set_ylabel("Node Index")

        im = ax2.imshow(J_ord, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax2.axhline(split_sub - 0.5, color="#111111", lw=1.2, ls="--")
        ax2.axvline(split_sub - 0.5, color="#111111", lw=1.2, ls="--")
        ax2.set_title(f"Partitioned by {best_run.solver_name} (+1: {split}, -1: {n - split})")
        ax2.set_xlabel("Sorted Spin Group (+1 | -1)")
        ax2.set_ylabel("Sorted Spin Group (+1 | -1)")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="J_ij")
        fig.tight_layout()
    return fig


def build_parameter_sweep_figure(
    prob: IsingProblem,
    solver_label: str,
    param_name: str,
    param_vals: list[float],
    best_vals: list[float],
    mean_vals: list[float],
    p_hits: list[float],
    tts_ms: list[float],
) -> Figure:
    """Two-panel research sweet-spot curve: Quality & Success Probability / TTS_99 vs. Parameter."""
    with matplotlib.rc_context(PAPER_STYLE):
        fig = Figure(figsize=(10.5, 4.4), dpi=110)
        ax1, ax2 = fig.subplots(1, 2)

        is_cut = prob.W is not None
        x = np.asarray(param_vals, dtype=float)
        ax1.plot(x, best_vals, marker="o", color="#1A5FB4", lw=2.0, label="Best Shot")
        ax1.plot(x, mean_vals, marker="s", color="#D95F02", lw=1.6, ls="--", label="Batch Mean")
        if is_cut and prob.exact_cut is not None:
            ax1.axhline(prob.exact_cut, color="#111111", ls=":", lw=1.0, label=f"Exact ({prob.exact_cut:.0f})")
        elif is_cut and prob.reference_cut is not None:
            ax1.axhline(prob.reference_cut, color="#111111", ls=":", lw=1.0, label=f"Published Best ({prob.reference_cut:.0f})")
        ax1.set_title(f"A. Solution Quality vs. {param_name}")
        ax1.set_xlabel(param_name)
        ax1.set_ylabel("Max-Cut Value" if is_cut else "Ising Energy H(s)")
        ax1.legend(fontsize=8)

        ax2.plot(x, np.asarray(p_hits) * 100.0, marker="o", color="#2CA02C", lw=2.0, label="Success Rate P_hit (%)")
        ax2.set_ylim(-5, 108)
        ax2.set_xlabel(param_name)
        ax2.set_ylabel("Success Rate P_hit (%)", color="#2CA02C")
        ax2.tick_params(axis="y", labelcolor="#2CA02C")
        ax2.set_title(f"B. Success Rate & TTS_99 vs. {param_name}")

        ax2b = ax2.twinx()
        tts_arr = np.asarray(tts_ms, dtype=float)
        finite = np.isfinite(tts_arr)
        if np.any(finite):
            ax2b.plot(x[finite], tts_arr[finite], marker="^", color="#9467BD", lw=1.8, ls="--", label="TTS_99 (ms)")
            ax2b.set_ylabel("TTS_99 (ms)", color="#9467BD")
            ax2b.tick_params(axis="y", labelcolor="#9467BD")

        fig.suptitle(f"Saturn Parameter Sweep — {solver_label} on {prob.name}", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig
