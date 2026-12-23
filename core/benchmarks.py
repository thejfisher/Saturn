"""Standard Ising / Max-Cut benchmark generators and Gset file loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from core.metrics import exact_ising_ground_state


@dataclass
class IsingProblem:
    name: str
    description: str
    J: np.ndarray                   # Symmetric zero-diagonal Ising coupling (H = -0.5 s^T J s)
    W: np.ndarray | None = None     # Optional Max-Cut weight matrix (J = -W)
    h: np.ndarray | None = None     # Optional local field
    exact_energy: float | None = None
    exact_cut: float | None = None
    reference_cut: float | None = None  # Known literature best cut (e.g., Gset)

    @property
    def n(self) -> int:
        return int(self.J.shape[0])


def make_sk_spin_glass(n: int = 16, seed: int = 42, binary: bool = True) -> IsingProblem:
    """Dense Sherrington-Kirkpatrick (+/-1 or Gaussian) frustrated spin glass."""
    rng = np.random.default_rng(seed)
    if binary:
        raw = rng.choice([-1.0, 1.0], size=(n, n))
        label = f"SK-{n} (+/-1 Spin Glass, seed={seed})"
    else:
        raw = rng.normal(0.0, 1.0, size=(n, n))
        label = f"SK-{n} (Gaussian Spin Glass, seed={seed})"
    J = np.triu(raw, 1)
    J = J + J.T
    exact_e = None
    if n <= 18:
        exact_e, _ = exact_ising_ground_state(J)
    return IsingProblem(
        name=label,
        description=f"All-to-all frustrated Sherrington-Kirkpatrick spin glass (N={n}).",
        J=J,
        W=None,
        exact_energy=exact_e,
    )


def make_frustrated_hub_16() -> IsingProblem:
    """16-node bipartite ring + chords + frustrated keystone hub at node 13 (exact-checked)."""
    n = 16
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for offset in (1, 3, 5):
            j = (i + offset) % n
            W[i, j] = W[j, i] = 1.0
    for target in (9, 11, 15, 3, 7):
        W[13, target] = W[target, 13] = 1.0
    np.fill_diagonal(W, 0.0)
    J = -W
    exact_e, _ = exact_ising_ground_state(J)
    exact_cut = float(round(0.25 * np.sum(W) - 0.5 * exact_e))
    return IsingProblem(
        name="Frustrated Hub-16 Max-Cut",
        description="16-node Max-Cut graph with odd-cycle frustration anchored on hub node 13 (exact brute-force verified).",
        J=J,
        W=W,
        exact_energy=exact_e,
        exact_cut=exact_cut,
    )


def make_erdos_renyi_maxcut(n: int = 200, edge_prob: float = 0.06, signed: bool = False, seed: int = 1) -> IsingProblem:
    """
    Gset-style random Max-Cut graph.
    Note: G1 (Stanford Gset) is an N=800 Erdos-Renyi graph with edge density ~6% (+1 weights);
    G11/G22/G55 classes span sparse toroidal, +/-1 random, and larger N=800-5000 graphs.
    """
    rng = np.random.default_rng(seed)
    mask = np.triu(rng.random((n, n)) < edge_prob, 1)
    if signed:
        weights = rng.choice([-1.0, 1.0], size=(n, n)) * mask
        tag = "+/-1"
    else:
        weights = mask.astype(np.float64)
        tag = "+1"
    W = weights + weights.T
    J = -W
    m_edges = int(np.sum(mask))
    exact_e = None
    exact_cut = None
    if n <= 18:
        exact_e, _ = exact_ising_ground_state(J)
        exact_cut = float(0.25 * np.sum(W) - 0.5 * exact_e)
    return IsingProblem(
        name=f"ER-{n} Max-Cut ({m_edges} edges, {tag})",
        description=f"Gset-style random graph Max-Cut (N={n}, |E|={m_edges}, density={edge_prob:.2%}, weights={tag}).",
        J=J,
        W=W,
        exact_energy=exact_e,
        exact_cut=exact_cut,
    )


def make_toroidal_grid_maxcut(side: int = 16, signed: bool = True, seed: int = 7) -> IsingProblem:
    """2D periodic square lattice spin glass (G11/G12/G13 Gset class, N = side^2)."""
    rng = np.random.default_rng(seed)
    n = side * side
    W = np.zeros((n, n), dtype=np.float64)
    for r in range(side):
        for c in range(side):
            u = r * side + c
            v_right = r * side + ((c + 1) % side)
            v_down = ((r + 1) % side) * side + c
            for v in (v_right, v_down):
                w = float(rng.choice([-1.0, 1.0])) if signed else 1.0
                W[u, v] = W[v, u] = w
    J = -W
    tag = "+/-1 Edwards-Anderson" if signed else "antiferromagnetic"
    return IsingProblem(
        name=f"Torus-{side}x{side} (N={n}, {tag})",
        description=f"2D periodic toroidal spin-glass lattice (Gset G11-class, N={n}).",
        J=J,
        W=W,
    )


# Published best-known Max-Cut values for classic Stanford Gset instances
GSET_BEST_KNOWN: dict[str, float] = {
    "G1": 11624.0, "G2": 11620.0, "G3": 11622.0, "G4": 11646.0, "G5": 11631.0,
    "G6": 2178.0,  "G7": 2006.0,  "G8": 2005.0,  "G9": 2054.0,  "G10": 2000.0,
    "G11": 564.0,  "G12": 556.0,  "G13": 582.0,  "G14": 3064.0, "G15": 3050.0,
    "G22": 13359.0, "G23": 13344.0, "G24": 13337.0, "G43": 6660.0, "G55": 10299.0,
}


def load_graph_text_file(path: str | Path) -> IsingProblem:
    """
    Universal text-file graph loader for Saturn (.txt, .gset, .csv, .edgelist).

    Automatically detects:
      1. Official Stanford Gset format:
             Line 1: <num_nodes> <num_edges>
             Next lines: <u> <v> <weight>  (1-indexed)
      2. Plain edge-list (space, tab, or comma separated, 0- or 1-indexed):
             <u> <v> [weight]
      3. Dense square N x N adjacency / coupling matrix (.txt or .csv).
    """
    p = Path(path)
    raw_lines = [
        ln.strip()
        for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "%", "//"))
    ]
    if not raw_lines:
        raise ValueError(f"File '{p.name}' contains no numeric data.")

    def split_tokens(line: str) -> list[str]:
        return [tok for tok in line.replace(",", " ").replace("\t", " ").split() if tok]

    parsed_rows = []
    for ln in raw_lines:
        toks = split_tokens(ln)
        try:
            nums = [float(t) for t in toks]
        except ValueError:
            # Skip header text lines like "u,v,weight"
            continue
        if nums:
            parsed_rows.append(nums)

    if not parsed_rows:
        raise ValueError(f"Could not parse any numeric rows from '{p.name}'.")

    # Case 3: Dense square N x N matrix (first row has >= 4 numbers and matches row count)
    row_len0 = len(parsed_rows[0])
    if row_len0 >= 4 and len(parsed_rows) == row_len0 and all(len(r) == row_len0 for r in parsed_rows):
        M = np.asarray(parsed_rows, dtype=np.float64)
        np.fill_diagonal(M, 0.0)
        M = 0.5 * (M + M.T)
        # Treat positive-dominant matrix as Max-Cut weights W (J = -W); otherwise symmetric J
        n = M.shape[0]
        m_edges = int(np.count_nonzero(np.triu(M, 1)))
        if np.min(M) >= 0.0:
            W, J = M, -M
            fmt = "dense weight matrix"
        else:
            W, J = None, M
            fmt = "dense Ising J matrix"
        exact_e = exact_cut = None
        if n <= 18:
            exact_e, _ = exact_ising_ground_state(J)
            if W is not None:
                exact_cut = float(0.25 * np.sum(W) - 0.5 * exact_e)
        return IsingProblem(
            name=f"{p.stem} (N={n}, |E|={m_edges})",
            description=f"Loaded {fmt} from {p.name} (N={n}, |E|={m_edges}).",
            J=J,
            W=W,
            exact_energy=exact_e,
            exact_cut=exact_cut,
        )

    # Case 1: Stanford Gset format -> first row has 2 integers [N, M] and remaining rows have 2-3 cols
    first = parsed_rows[0]
    is_gset_header = (
        len(first) == 2
        and len(parsed_rows) >= 2
        and first[0] >= 2
        and first[1] >= 1
        and float(first[0]).is_integer()
        and float(first[1]).is_integer()
        and (len(parsed_rows) - 1 == int(first[1]) or len(parsed_rows[1]) == 3)
    )

    if is_gset_header:
        n = int(first[0])
        edge_rows = parsed_rows[1:]
        fmt = "Gset edge list"
    else:
        edge_rows = parsed_rows
        fmt = "plain edge list"

    edges = []
    min_id, max_id = 10**9, -1
    for r in edge_rows:
        if len(r) < 2:
            continue
        u, v = int(round(r[0])), int(round(r[1]))
        w = float(r[2]) if len(r) >= 3 else 1.0
        min_id = min(min_id, u, v)
        max_id = max(max_id, u, v)
        edges.append((u, v, w))

    if not edges:
        raise ValueError(f"No valid edges found in '{p.name}'.")

    # Detect 1-indexed vs 0-indexed automatically
    offset = 1 if (is_gset_header or min_id >= 1) else 0
    if not is_gset_header:
        n = max_id - offset + 1

    W = np.zeros((n, n), dtype=np.float64)
    for u, v, w in edges:
        ui, vi = u - offset, v - offset
        if 0 <= ui < n and 0 <= vi < n and ui != vi:
            W[ui, vi] = w
            W[vi, ui] = w
    J = -W
    m_edges = int(np.count_nonzero(np.triu(W, 1)))

    exact_e = exact_cut = None
    if n <= 18:
        exact_e, _ = exact_ising_ground_state(J)
        exact_cut = float(0.25 * np.sum(W) - 0.5 * exact_e)

    ref_cut = GSET_BEST_KNOWN.get(p.stem.upper())
    ref_note = f", published best cut = {ref_cut:.0f}" if ref_cut is not None else ""
    return IsingProblem(
        name=f"{p.stem} (N={n}, |E|={m_edges})",
        description=f"Loaded {fmt} from {p.name} (N={n}, |E|={m_edges}{ref_note}).",
        J=J,
        W=W,
        exact_energy=exact_e,
        exact_cut=exact_cut,
        reference_cut=ref_cut,
    )


def load_gset_file(path: str | Path) -> IsingProblem:
    """Backward-compatible alias for load_graph_text_file."""
    return load_graph_text_file(path)
