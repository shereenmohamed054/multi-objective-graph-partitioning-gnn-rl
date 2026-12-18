"""Array-based graph container used by the environment, features and metrics.

Why not use NetworkX inside the RL loop?  The env is stepped hundreds of
thousands of times; plain NumPy adjacency arrays are much faster. NetworkX is
used only for *generating* graphs (see ``generators.py``).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Union

import networkx as nx
import numpy as np

NODE_ORDERS = ("bfs", "degree", "index")


@dataclass
class GraphData:
    """Undirected weighted graph with nodes relabelled to 0..n-1.

    Attributes
    ----------
    node_weight : float64 [n]     load contributed by each node (default 1)
    edge_u, edge_v : int64 [m]    unique undirected edges with edge_u < edge_v
    edge_w : float64 [m]          edge weights (default 1)
    nbrs, nbr_w : per-node arrays of neighbour ids / edge weights (sorted by id)
    """

    n: int
    node_weight: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_w: np.ndarray
    nbrs: list
    nbr_w: list

    # ---- basic stats -------------------------------------------------
    @property
    def m(self) -> int:
        return int(self.edge_u.shape[0])

    @property
    def total_node_weight(self) -> float:
        return float(self.node_weight.sum())

    @property
    def total_edge_weight(self) -> float:
        return float(self.edge_w.sum())

    @property
    def degree(self) -> np.ndarray:
        return np.array([len(a) for a in self.nbrs], dtype=np.float64)

    @property
    def strength(self) -> np.ndarray:
        """Weighted degree (sum of incident edge weights)."""
        return np.array([w.sum() for w in self.nbr_w], dtype=np.float64)

    # ---- tensors for GNNs --------------------------------------------
    def directed_edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(src, dst, weight) with both directions of every undirected edge."""
        src = np.concatenate([self.edge_u, self.edge_v])
        dst = np.concatenate([self.edge_v, self.edge_u])
        w = np.concatenate([self.edge_w, self.edge_w])
        return src, dst, w

    def edge_index(self) -> np.ndarray:
        """int64 array [2, 2m] in PyTorch-Geometric ``edge_index`` layout."""
        src, dst, _ = self.directed_edges()
        return np.stack([src, dst]).astype(np.int64)

    def directed_edge_weight(self) -> np.ndarray:
        return self.directed_edges()[2].astype(np.float32)

    # ---- construction ------------------------------------------------
    @classmethod
    def from_networkx(cls, G: nx.Graph) -> "GraphData":
        nodes = sorted(G.nodes())
        index = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        node_w = np.array([float(G.nodes[v].get("weight", 1.0)) for v in nodes], dtype=np.float64)
        if (node_w <= 0).any():
            raise ValueError("Node weights must be positive")
        edges = []
        for a, b, d in G.edges(data=True):
            if a == b:  # self-loops never contribute to a cut
                continue
            i, j = index[a], index[b]
            if i > j:
                i, j = j, i
            w = float(d.get("weight", 1.0))
            if w <= 0:
                raise ValueError("Edge weights must be positive")
            edges.append((i, j, w))
        edges.sort()  # deterministic order
        nb = [[] for _ in range(n)]
        nbw = [[] for _ in range(n)]
        for i, j, w in edges:
            nb[i].append(j); nbw[i].append(w)
            nb[j].append(i); nbw[j].append(w)
        # Because edges are sorted by (i, j), each neighbour list is already ascending.
        eu = np.array([e[0] for e in edges], dtype=np.int64)
        ev = np.array([e[1] for e in edges], dtype=np.int64)
        ew = np.array([e[2] for e in edges], dtype=np.float64)
        return cls(
            n=n, node_weight=node_w, edge_u=eu, edge_v=ev, edge_w=ew,
            nbrs=[np.array(a, dtype=np.int64) for a in nb],
            nbr_w=[np.array(a, dtype=np.float64) for a in nbw],
        )


GraphLike = Union[nx.Graph, GraphData]


def as_graph_data(g: GraphLike) -> GraphData:
    return g if isinstance(g, GraphData) else GraphData.from_networkx(g)


def compute_node_order(gd: GraphData, mode: str = "bfs") -> np.ndarray:
    """Fixed, documented order in which the agent assigns nodes.

    * ``bfs``    : breadth-first from the highest-weighted-degree node; neighbours are
                   visited in descending degree. Every node (except the first of each
                   component) then has an already-assigned neighbour when it is
                   placed, so the policy always has cut information. DEFAULT.
    * ``degree`` : descending weighted degree (ties by node id).
    * ``index``  : 0..n-1.
    Ties are always broken by node id, so the order is deterministic.
    """
    n = gd.n
    if mode == "index":
        return np.arange(n, dtype=np.int64)
    strength = gd.strength
    by_strength = sorted(range(n), key=lambda v: (-strength[v], v))
    if mode == "degree":
        return np.array(by_strength, dtype=np.int64)
    if mode == "bfs":
        visited = np.zeros(n, dtype=bool)
        order: list[int] = []
        for s in by_strength:  # restart from the best unvisited node for each component
            if visited[s]:
                continue
            visited[s] = True
            q = deque([s])
            while q:
                v = q.popleft()
                order.append(v)
                for u in sorted(gd.nbrs[v].tolist(), key=lambda x: (-strength[x], x)):
                    if not visited[u]:
                        visited[u] = True
                        q.append(u)
        return np.array(order, dtype=np.int64)
    raise ValueError(f"Unknown node order {mode!r}; choose from {NODE_ORDERS}")
