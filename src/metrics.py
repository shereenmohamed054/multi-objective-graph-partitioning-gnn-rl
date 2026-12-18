"""Partition-quality metrics. These definitions are used by BOTH the environment's
reward bookkeeping and the final evaluation, so they cannot drift apart.

Definitions (k partitions, total node weight W, ideal load = W/k):
  edge cut            = total weight of edges whose endpoints are in different partitions
  edge-cut ratio      = edge cut / total edge weight                     (in [0, 1])
  imbalance           = max_load / (W/k) - 1                             (>= 0; 0 = perfect)
  capacity            = ceil((1 + epsilon) * W / k)
  violations          = number of partitions whose load exceeds capacity
"""
from __future__ import annotations

import math

import numpy as np

from src.graph_data import GraphLike, GraphData, as_graph_data


def capacity(total_weight: float, k: int, epsilon: float) -> float:
    """ceil((1+eps) W / k). The round() guards against float noise such as
    1.1*30/3 = 11.000000000000002, which would otherwise ceil to 12."""
    return float(math.ceil(round((1.0 + epsilon) * total_weight / k, 9)))


def feasible_mask(loads: np.ndarray, node_weight: float, cap: float) -> np.ndarray:
    """Boolean [k]: partitions that can take a node of weight ``node_weight`` without exceeding ``cap``.

    Single source of truth for the masking rule: used by the environment AND by the greedy baseline.
    If nothing fits (possible only with non-unit weights) the least-loaded partition (ties: lowest id)
    is allowed so an episode can never deadlock; the resulting overflow is then counted as a violation.
    """
    feasible = (loads + node_weight) <= cap + 1e-9
    if not feasible.any():
        feasible = np.zeros(loads.shape[0], dtype=bool)
        feasible[int(np.argmin(loads))] = True
    return feasible


def partition_loads(node_weight: np.ndarray, assignment: np.ndarray, k: int) -> np.ndarray:
    """Per-partition load; nodes with assignment -1 (unassigned) are ignored."""
    loads = np.zeros(k, dtype=np.float64)
    mask = assignment >= 0
    np.add.at(loads, assignment[mask], node_weight[mask])
    return loads


def edge_cut_weight(gd: GraphData, assignment: np.ndarray) -> float:
    """Cut weight among edges whose endpoints are both assigned."""
    a = assignment[gd.edge_u]
    b = assignment[gd.edge_v]
    cut_mask = (a >= 0) & (b >= 0) & (a != b)
    return float(gd.edge_w[cut_mask].sum())


def cut_ratio(gd: GraphData, assignment: np.ndarray) -> float:
    total = gd.total_edge_weight
    return edge_cut_weight(gd, assignment) / total if total > 0 else 0.0


def imbalance(loads: np.ndarray, total_weight: float, k: int) -> float:
    return float(loads.max() / (total_weight / k) - 1.0)


def count_violations(loads: np.ndarray, cap: float) -> tuple[int, float]:
    """(number of partitions over capacity, total overflow weight)."""
    over = np.maximum(loads - cap, 0.0)
    return int((over > 1e-9).sum()), float(over.sum())


def evaluate_partition(graph: GraphLike, assignment, k: int, epsilon: float) -> dict:
    """Full metric dict for a COMPLETE assignment (all entries in [0, k))."""
    gd = as_graph_data(graph)
    assignment = np.asarray(assignment, dtype=np.int64)
    if assignment.shape != (gd.n,):
        raise ValueError(f"assignment must have shape ({gd.n},), got {assignment.shape}")
    if (assignment < 0).any() or (assignment >= k).any():
        raise ValueError("assignment must be complete with values in [0, k)")
    loads = partition_loads(gd.node_weight, assignment, k)
    cap = capacity(gd.total_node_weight, k, epsilon)
    n_viol, overflow = count_violations(loads, cap)
    cut = edge_cut_weight(gd, assignment)
    return {
        "cut": cut,
        "cut_ratio": cut / gd.total_edge_weight if gd.total_edge_weight > 0 else 0.0,
        "imbalance": imbalance(loads, gd.total_node_weight, k),
        "violations": n_viol,
        "overflow": overflow,
        "loads": loads.tolist(),
        "capacity": cap,
        "feasible": n_viol == 0,
        "n": gd.n,
        "m": gd.m,
        "k": k,
    }
