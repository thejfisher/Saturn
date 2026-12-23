"""
Real-World Problem Builders -> Ising / QUBO Encoders & Decoders for Saturn.

Allows students and educators to formulate recognizable real-world combinatorial puzzles
(Graph Coloring, Invertible Logic / Max-2-SAT, and City Routing / TSP) as Ising Hamiltonians
H(s) = -0.5 * s^T J s - h^T s and verify decoded solutions directly.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core.benchmarks import IsingProblem


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Convert binary QUBO E(x) = x^T Q x (x in {0, 1}^n, Q symmetric)
    to Ising H(s) = -0.5 * s^T J s - h^T s + const  (s in {-1, +1}^n, x = (1 + s)/2).
    """
    Q = 0.5 * (Q + Q.T)
    diag = np.diag(Q).copy()
    Q_off = Q.copy()
    np.fill_diagonal(Q_off, 0.0)

    # x_i x_j = 0.25 * (1 + s_i + s_j + s_i s_j)
    # x_i^2 = x_i = 0.5 * (1 + s_i)
    # E(s) = const + sum_i (0.5*diag_i + 0.5*sum_j Q_off_ij) s_i + 0.25 * sum_{i!=j} Q_off_ij s_i s_j
    # Match H(s) = -0.5 * s^T J s - h^T s + const:
    J = -0.5 * Q_off
    h = -(0.5 * diag + 0.5 * np.sum(Q_off, axis=1))
    const = float(0.5 * np.sum(diag) + 0.25 * np.sum(Q_off))
    return J, h, const


@dataclass
class RealWorldProblem:
    problem: IsingProblem
    kind: str            # "coloring", "maxsat", "tsp"
    meta: dict           # Extra structure for decoding & verification


def make_graph_coloring_problem(n_nodes: int = 10, n_colors: int = 3, preset: str = "petersen", seed: int = 42) -> RealWorldProblem:
    """
    Map / Graph K-Coloring -> QUBO -> Ising.
    Variables: x_{v, c} in {0, 1} = 1 if vertex v gets color c (total spins = n_nodes * n_colors).
    Constraints:
      1. One-hot per vertex: P_onehot * (sum_c x_{v,c} - 1)^2
      2. Adjacent vertices differ: P_edge * sum_{(u,v) in E} sum_c x_{u,c} * x_{v,c}
    """
    edges: list[tuple[int, int]] = []
    if preset == "petersen":
        n_nodes = 10
        # Classic Petersen graph (chromatic number = 3, 10 nodes, 15 edges)
        outer = [(i, (i + 1) % 5) for i in range(5)]
        inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
        spokes = [(i, 5 + i) for i in range(5)]
        edges = outer + inner + spokes
        title = f"Graph {n_colors}-Coloring — Petersen Graph (10 nodes, 15 edges)"
    else:
        rng = np.random.default_rng(seed)
        # Generate a guaranteed K-colorable graph by assigning hidden colors first, then adding cross-color edges
        hidden = rng.integers(0, n_colors, size=n_nodes)
        for u in range(n_nodes):
            for v in range(u + 1, n_nodes):
                if hidden[u] != hidden[v] and rng.random() < 0.45:
                    edges.append((u, v))
        title = f"Graph {n_colors}-Coloring — Random {n_nodes}-Node Map ({len(edges)} edges)"

    n_vars = n_nodes * n_colors
    Q = np.zeros((n_vars, n_vars), dtype=np.float64)
    P_onehot = 4.0
    P_edge = 2.0

    # One-hot penalty: (sum_c x_{v,c} - 1)^2 = sum_c (-x_{v,c}) + 2 * sum_{c1<c2} x_{v,c1} x_{v,c2} + 1
    for v in range(n_nodes):
        for c1 in range(n_colors):
            idx1 = v * n_colors + c1
            Q[idx1, idx1] -= P_onehot
            for c2 in range(c1 + 1, n_colors):
                idx2 = v * n_colors + c2
                Q[idx1, idx2] += P_onehot
                Q[idx2, idx1] += P_onehot

    # Edge conflict penalty
    for u, v in edges:
        for c in range(n_colors):
            iu = u * n_colors + c
            iv = v * n_colors + c
            Q[iu, iv] += 0.5 * P_edge
            Q[iv, iu] += 0.5 * P_edge

    J, h, const = qubo_to_ising(Q)
    prob = IsingProblem(
        name=title,
        description=f"QUBO-encoded {n_colors}-coloring ({n_vars} Ising spins, {len(edges)} conflict edges).",
        J=J,
        W=None,
        h=h,
    )
    return RealWorldProblem(
        problem=prob,
        kind="coloring",
        meta={"n_nodes": n_nodes, "n_colors": n_colors, "edges": edges, "qubo_const": const},
    )


def make_max2sat_problem(n_vars: int = 24, n_clauses: int = 60, seed: int = 42) -> RealWorldProblem:
    """
    Planted satisfiable Max-2-SAT / Logic Constraint Problem -> Ising.
    Every 2-literal clause (l_i OR l_j) with signs s_i, s_j in {-1, +1} adds penalty
    0.25 * (1 - s_i * x_i) * (1 - s_j * x_j) = 0 iff clause is satisfied!
    """
    rng = np.random.default_rng(seed)
    planted = rng.choice([-1, 1], size=n_vars)
    clauses: list[tuple[int, int, int, int]] = []  # (i, sign_i, j, sign_j)

    J = np.zeros((n_vars, n_vars), dtype=np.float64)
    h = np.zeros(n_vars, dtype=np.float64)

    for _ in range(n_clauses):
        i, j = rng.choice(n_vars, size=2, replace=False)
        si = int(rng.choice([-1, 1]))
        sj = int(rng.choice([-1, 1]))
        # Ensure planted solution satisfies every clause (so exact max = n_clauses)
        if si * planted[i] < 0 and sj * planted[j] < 0:
            if rng.random() < 0.5:
                si = -si
            else:
                sj = -sj
        clauses.append((int(i), si, int(j), sj))
        # Penalty = 0.25 * (1 - si*x_i - sj*x_j + si*sj*x_i*x_j)
        # Match H(x) = -0.5 * x^T J x - h^T x -> J_ij += -0.25*si*sj, h_i += +0.25*si, h_j += +0.25*sj
        J[i, j] -= 0.25 * si * sj
        J[j, i] -= 0.25 * si * sj
        h[i] += 0.25 * si
        h[j] += 0.25 * sj

    e_opt = float(-0.5 * (planted @ (J @ planted)) - h @ planted)
    prob = IsingProblem(
        name=f"Max-2-SAT Logic ({n_vars} vars, {n_clauses} clauses)",
        description=f"Satisfiable 2-SAT constraint system ({n_vars} Boolean spins, {n_clauses} logic clauses, 100% satisfiable).",
        J=J,
        W=None,
        h=h,
        exact_energy=e_opt,
    )
    return RealWorldProblem(
        problem=prob,
        kind="maxsat",
        meta={"n_vars": n_vars, "clauses": clauses},
    )


def make_tsp_qubo_problem(n_cities: int = 6, seed: int = 42) -> RealWorldProblem:
    """
    Small Delivery Routing (TSP) -> QUBO -> Ising (n_cities^2 spins).
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, size=(n_cities, 2))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    d_max = float(np.max(dist))
    A_pen = 1.6 * d_max

    n_vars = n_cities * n_cities
    Q = np.zeros((n_vars, n_vars), dtype=np.float64)

    def idx(city: int, pos: int) -> int:
        return city * n_cities + pos

    # Constraint 1: each city visited once
    for c in range(n_cities):
        for p1 in range(n_cities):
            i1 = idx(c, p1)
            Q[i1, i1] -= A_pen
            for p2 in range(p1 + 1, n_cities):
                i2 = idx(c, p2)
                Q[i1, i2] += A_pen
                Q[i2, i1] += A_pen

    # Constraint 2: each time slot has one city
    for p in range(n_cities):
        for c1 in range(n_cities):
            i1 = idx(c1, p)
            Q[i1, i1] -= A_pen
            for c2 in range(c1 + 1, n_cities):
                i2 = idx(c2, p)
                Q[i1, i2] += A_pen
                Q[i2, i1] += A_pen

    # Tour distance objective
    for p in range(n_cities):
        p_next = (p + 1) % n_cities
        for c1 in range(n_cities):
            for c2 in range(n_cities):
                if c1 != c2:
                    i1 = idx(c1, p)
                    i2 = idx(c2, p_next)
                    Q[i1, i2] += 0.5 * dist[c1, c2]
                    Q[i2, i1] += 0.5 * dist[c1, c2]

    J, h, const = qubo_to_ising(Q)
    prob = IsingProblem(
        name=f"Delivery Routing TSP ({n_cities} cities, {n_vars} spins)",
        description=f"QUBO-encoded {n_cities}-city Traveling Salesman routing ({n_vars} Ising spins).",
        J=J,
        W=None,
        h=h,
    )
    return RealWorldProblem(
        problem=prob,
        kind="tsp",
        meta={"n_cities": n_cities, "coords": coords, "dist": dist},
    )


def decode_real_world_solution(rwp: RealWorldProblem, spins: np.ndarray) -> str:
    """Decode an Ising spin vector back into human-readable domain verification."""
    x = (np.asarray(spins) > 0).astype(int)
    m = rwp.meta

    if rwp.kind == "coloring":
        n, k, edges = m["n_nodes"], m["n_colors"], m["edges"]
        mat = x.reshape(n, k)
        row_sums = mat.sum(axis=1)
        bad_onehot = int(np.sum(row_sums != 1))
        colors = [int(np.argmax(mat[v])) if row_sums[v] == 1 else -1 for v in range(n)]
        conflicts = sum(1 for u, v in edges if colors[u] >= 0 and colors[u] == colors[v])
        color_names = ["Red", "Blue", "Green", "Yellow", "Purple"]
        valid = (bad_onehot == 0 and conflicts == 0)
        status = "VALID COLORING (0 conflicts!)" if valid else f"INVALID ({bad_onehot} bad one-hot, {conflicts} edge conflicts)"
        assigned = ", ".join(f"v{v}:{color_names[c] if c >= 0 else '?'}" for v, c in enumerate(colors))
        return f"Graph Coloring Check: {status}\n  Assignments: {assigned}"

    if rwp.kind == "maxsat":
        clauses = m["clauses"]
        s = np.where(spins >= 0, 1, -1)
        sat = sum(1 for i, si, j, sj in clauses if (si * s[i] > 0) or (sj * s[j] > 0))
        pct = 100.0 * sat / max(len(clauses), 1)
        bits = "".join("1" if v > 0 else "0" for v in s)
        return f"Max-2-SAT Check: {sat} / {len(clauses)} clauses satisfied ({pct:.1f}%)\n  Boolean vector: {bits}"

    if rwp.kind == "tsp":
        nc, dist = m["n_cities"], m["dist"]
        mat = x.reshape(nc, nc)
        valid_rows = bool(np.all(mat.sum(axis=1) == 1))
        valid_cols = bool(np.all(mat.sum(axis=0) == 1))
        if valid_rows and valid_cols:
            tour = [int(np.argmax(mat[:, p])) for p in range(nc)]
            length = sum(float(dist[tour[p], tour[(p + 1) % nc]]) for p in range(nc))
            route_str = " -> ".join(f"C{c}" for c in tour) + f" -> C{tour[0]}"
            return f"TSP Routing Check: VALID TOUR | Total distance = {length:.2f}\n  Route: {route_str}"
        return f"TSP Routing Check: INVALID TOUR (row sums={mat.sum(axis=1).tolist()}, col sums={mat.sum(axis=0).tolist()})"

    return ""
