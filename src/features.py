"""Static node features (computed once per graph) and helper graph statistics.

Static node features (columns of ``node_features``):
  0 degree_rel      weighted degree / mean weighted degree   (scale-free across graph sizes)
  1 degree_norm     weighted degree / max weighted degree    (in [0, 1])
  2 clustering      local clustering coefficient             (in [0, 1])
  3 node_weight     node weight / mean node weight           (1 for unit weights)
  4 pagerank        PageRank * n (so the mean is 1)          (optional)

Raw degrees grow with graph size, which would hurt the size-generalisation study
(train 50-100 nodes, test 200-500); hence the relative scalings above.

Dynamic (per-step) features live in the environment: one-hot assignment + "unassigned"
flag per node, and global features [load_p/capacity for each p, fraction assigned, cut/total].
"""
from __future__ import annotations

import numpy as np

from src.graph_data import GraphData

STATIC_FEATURE_NAMES = ["degree_rel", "degree_norm", "clustering", "node_weight", "pagerank"]


def clustering_coefficients(gd: GraphData) -> np.ndarray:
    """Local clustering coefficient (unweighted), same definition as networkx.clustering."""
    nbr_sets = [set(a.tolist()) for a in gd.nbrs]
    c = np.zeros(gd.n, dtype=np.float64)
    for v in range(gd.n):
        d = len(nbr_sets[v])
        if d < 2:
            continue
        # each triangle through v is seen from both of its other corners -> links = 2 * (#edges among nbrs)
        links = sum(len(nbr_sets[u] & nbr_sets[v]) for u in nbr_sets[v])
        c[v] = links / (d * (d - 1))
    return c


def pagerank(gd: GraphData, damping: float = 0.85, iters: int = 200, tol: float = 1e-12) -> np.ndarray:
    """Weighted PageRank by power iteration; dangling (isolated) nodes spread mass uniformly."""
    n = gd.n
    strength = gd.strength
    src, dst, w = gd.directed_edges()
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = np.zeros(n)
        if src.size:
            np.add.at(new, dst, x[src] * w / strength[src])
        dangling = x[strength == 0].sum()
        new = damping * (new + dangling / n) + (1.0 - damping) / n
        if np.abs(new - x).sum() < tol:
            x = new
            break
        x = new
    return x


def static_node_features(gd: GraphData, include_pagerank: bool = True) -> np.ndarray:
    """float32 array [n, 4 or 5]; see module docstring for column meaning."""
    strength = gd.strength
    mean_s = strength.mean() if strength.mean() > 0 else 1.0
    max_s = strength.max() if strength.max() > 0 else 1.0
    cols = [
        strength / mean_s,
        strength / max_s,
        clustering_coefficients(gd),
        gd.node_weight / gd.node_weight.mean(),
    ]
    if include_pagerank:
        cols.append(pagerank(gd) * gd.n)
    return np.stack(cols, axis=1).astype(np.float32)
