"""Classical baselines. Every baseline has the same signature

    fn(gd: GraphData, k: int, epsilon: float, seed: int) -> int64 array [n] with values in [0, k)

so learned methods can be evaluated through exactly the same code (see ``evaluation.py``).

random   : random order, each node to the currently least-loaded partition (ties random). Perfectly
           balanced for unit weights; ignores edges. A sanity floor, not a strong baseline.
greedy   : nodes in the SAME fixed order as the RL env (default BFS); each node goes to the feasible
           partition (shared masking rule) holding the most already-assigned neighbour weight; ties ->
           least-loaded, then lowest id. Deterministic.
kl       : Kernighan-Lin (networkx) balanced bisection; k = 2^j via recursive bisection. Stochastic
           (random initial split). NOTE: networkx balances node COUNT, not node weight.
spectral : recursive spectral bisection with the Fiedler vector of the combinatorial Laplacian
           (scipy.linalg.eigh), split at the (weighted) median so halves are balanced. Deterministic.
           k must be a power of two.
METIS is optional in the assignment and is NOT included (keeps installation simple on Windows/Colab).

random / kl / spectral do not use epsilon (they aim for the most balanced split possible); feasibility
w.r.t. capacity ceil((1+eps) W/k) is checked afterwards by the metrics, so violations are reported honestly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np
import scipy.linalg

from src.graph_data import GraphData, compute_node_order
from src.metrics import capacity, feasible_mask

AssignFn = Callable[[GraphData, int, float, int], np.ndarray]


# ----------------------------------------------------------------------------- random
def random_balanced(gd: GraphData, k: int, epsilon: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    loads = np.zeros(k)
    assignment = np.full(gd.n, -1, dtype=np.int64)
    for v in rng.permutation(gd.n):
        p = int(rng.choice(np.flatnonzero(loads == loads.min())))
        assignment[v] = p
        loads[p] += gd.node_weight[v]
    return assignment


# ----------------------------------------------------------------------------- greedy
def greedy(gd: GraphData, k: int, epsilon: float, seed: int = 0, node_order: str = "bfs") -> np.ndarray:
    cap = capacity(gd.total_node_weight, k, epsilon)
    loads = np.zeros(k)
    assignment = np.full(gd.n, -1, dtype=np.int64)
    for v in compute_node_order(gd, node_order):
        mask = feasible_mask(loads, gd.node_weight[v], cap)
        nb_part = assignment[gd.nbrs[v]]
        seen = nb_part >= 0
        score = np.zeros(k)
        np.add.at(score, nb_part[seen], gd.nbr_w[v][seen])      # assigned-neighbour weight per partition
        masked = np.where(mask, score, -np.inf)
        cands = np.flatnonzero(masked == masked.max())
        p = int(cands[np.argmin(loads[cands])])                  # tie-break: least loaded, then lowest id
        assignment[v] = p
        loads[p] += gd.node_weight[v]
    return assignment


# ----------------------------------------------------------------------------- recursive bisection
def _is_power_of_two(k: int) -> bool:
    return k >= 2 and (k & (k - 1)) == 0


def _recursive_bisection(gd: GraphData, k: int, bisect) -> np.ndarray:
    if not _is_power_of_two(k):
        raise NotImplementedError("KL / spectral baselines support k = 2, 4, 8, ... (recursive bisection)")
    assignment = np.full(gd.n, -1, dtype=np.int64)

    def rec(nodes: np.ndarray, parts: list[int]) -> None:
        if len(parts) == 1 or len(nodes) < 2:
            assignment[nodes] = parts[0]
            return
        left, right = bisect(nodes)
        half = len(parts) // 2
        rec(left, parts[:half])
        rec(right, parts[half:])

    rec(np.arange(gd.n, dtype=np.int64), list(range(k)))
    return assignment


def _induced_adjacency(gd: GraphData, nodes: np.ndarray) -> np.ndarray:
    """Dense weighted adjacency of the subgraph induced by ``nodes`` (n <= ~500, so dense is fine)."""
    local = np.full(gd.n, -1, dtype=np.int64)
    local[nodes] = np.arange(len(nodes))
    iu, iv = local[gd.edge_u], local[gd.edge_v]
    keep = (iu >= 0) & (iv >= 0)
    A = np.zeros((len(nodes), len(nodes)))
    A[iu[keep], iv[keep]] = gd.edge_w[keep]
    A[iv[keep], iu[keep]] = gd.edge_w[keep]
    return A


def kernighan_lin(gd: GraphData, k: int, epsilon: float, seed: int, max_iter: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)

    def bisect(nodes: np.ndarray):
        A = _induced_adjacency(gd, nodes)
        H = nx.Graph()
        H.add_nodes_from(int(v) for v in nodes)          # sorted insertion -> deterministic given seed
        for i, j in zip(*np.nonzero(np.triu(A, 1))):
            H.add_edge(int(nodes[i]), int(nodes[j]), weight=float(A[i, j]))
        a, b = nx.algorithms.community.kernighan_lin_bisection(
            H, max_iter=max_iter, weight="weight", seed=int(rng.integers(0, 2**31 - 1)))
        return np.array(sorted(a), dtype=np.int64), np.array(sorted(b), dtype=np.int64)

    return _recursive_bisection(gd, k, bisect)


def spectral(gd: GraphData, k: int, epsilon: float, seed: int = 0) -> np.ndarray:
    def bisect(nodes: np.ndarray):
        A = _induced_adjacency(gd, nodes)
        L = np.diag(A.sum(axis=1)) - A                      # combinatorial Laplacian D - A
        _, vecs = scipy.linalg.eigh(L, subset_by_index=[0, 1])
        order = np.argsort(vecs[:, 1], kind="stable")       # sort by Fiedler vector; ties by position
        cum = np.cumsum(gd.node_weight[nodes[order]])
        cut_at = int(np.searchsorted(cum, cum[-1] / 2.0 - 1e-9)) + 1   # smallest prefix with weight >= half
        cut_at = min(max(cut_at, 1), len(nodes) - 1)
        return np.sort(nodes[order[:cut_at]]), np.sort(nodes[order[cut_at:]])

    return _recursive_bisection(gd, k, bisect)


# ----------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Baseline:
    name: str
    fn: AssignFn
    stochastic: bool          # stochastic methods are run with several seeds
    description: str


BASELINES: dict[str, Baseline] = {
    "random": Baseline("random", random_balanced, True, "random order, least-loaded partition"),
    "greedy": Baseline("greedy", greedy, False, "most assigned neighbours subject to capacity"),
    "kl": Baseline("kl", kernighan_lin, True, "Kernighan-Lin, recursive bisection (networkx)"),
    "spectral": Baseline("spectral", spectral, False, "recursive spectral bisection (scipy)"),
}


def run_baseline(name: str, gd: GraphData, k: int, epsilon: float, seed: int = 0) -> np.ndarray:
    if name not in BASELINES:
        raise ValueError(f"Unknown baseline {name!r}; choose from {list(BASELINES)}")
    return BASELINES[name].fn(gd, k, epsilon, seed)
