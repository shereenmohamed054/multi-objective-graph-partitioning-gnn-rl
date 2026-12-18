"""Synthetic graph generators and the leakage-free seed scheme.

Families
  in-distribution (training): er (Erdos-Renyi), ba (Barabasi-Albert), sbm (stochastic block model)
  unseen (test only)        : rgg (random geometric), ws (Watts-Strogatz small world)

Every generated graph is
  * simple, undirected, relabelled to 0..n-1, and CONNECTED (components are chained by
    one extra edge each; the number added is stored in ``G.graph['n_connect_edges']``),
  * given node attribute ``weight`` and edge attribute ``weight`` (all 1 by default).

Seed scheme (prevents train/val/test leakage by construction)
  seed = SPLIT_OFFSET[split] + FAMILY_ID[family]*100_000 + n*100 + index,  0 <= index < 100
Each split owns a disjoint block of 1,000,000 seeds, so no graph can appear in two splits.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Sequence

import networkx as nx
import numpy as np

FAMILY_IDS = {"er": 0, "ba": 1, "sbm": 2, "rgg": 3, "ws": 4}
SPLIT_OFFSETS = {"train": 0, "val": 1_000_000, "test": 2_000_000}
MAX_GRAPHS_PER_CELL = 100  # graphs per (split, family, n)

DEFAULT_GRAPH_PARAMS: dict = {
    "weight_mode": "unit",  # "unit" (all weights 1) or "random" (integers 1..3)
    "er": {"avg_degree_range": [4.0, 8.0]},
    "ba": {"m_choices": [2, 3]},
    "sbm": {"n_blocks_choices": [2, 3, 4], "d_in_range": [5.0, 8.0], "d_out_range": [0.8, 2.0]},
    "rgg": {"avg_degree": 6.0},
    "ws": {"k_nearest": 6, "rewire_p": 0.1},
}


def graph_seed(split: str, family: str, n: int, index: int) -> int:
    if split not in SPLIT_OFFSETS:
        raise ValueError(f"split must be one of {list(SPLIT_OFFSETS)}")
    if family not in FAMILY_IDS:
        raise ValueError(f"family must be one of {list(FAMILY_IDS)}")
    if not 0 <= index < MAX_GRAPHS_PER_CELL:
        raise ValueError(f"index must be in [0, {MAX_GRAPHS_PER_CELL})")
    if not 1 <= n < 1000:
        raise ValueError("n must be in [1, 1000)")
    return SPLIT_OFFSETS[split] + FAMILY_IDS[family] * 100_000 + n * 100 + index


def _params(gcfg: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT_GRAPH_PARAMS)
    for key, value in (gcfg or {}).items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key].update(value)
        elif key in out:
            out[key] = value
    return out


def _sub_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _make_connected(G: nx.Graph, rng: np.random.Generator) -> int:
    comps = [sorted(c) for c in nx.connected_components(G)]
    comps.sort(key=lambda c: c[0])
    added = 0
    for a, b in zip(comps[:-1], comps[1:]):
        G.add_edge(int(rng.choice(a)), int(rng.choice(b)))
        added += 1
    return added


def generate_graph(family: str, n: int, seed: int, gcfg: dict | None = None) -> nx.Graph:
    """Generate one graph. Fully determined by (family, n, seed, gcfg)."""
    if n < 4:
        raise ValueError("n must be >= 4")
    p = _params(gcfg)
    rng = np.random.default_rng(seed)

    if family == "er":
        avg_deg = rng.uniform(*p["er"]["avg_degree_range"])
        G = nx.gnp_random_graph(n, min(1.0, avg_deg / (n - 1)), seed=_sub_seed(rng))
    elif family == "ba":
        m = min(int(rng.choice(p["ba"]["m_choices"])), n - 1)
        G = nx.barabasi_albert_graph(n, m, seed=_sub_seed(rng))
    elif family == "sbm":
        b = int(rng.choice(p["sbm"]["n_blocks_choices"]))
        b = max(2, min(b, n // 2))
        sizes = [n // b + (1 if i < n % b else 0) for i in range(b)]
        d_in = rng.uniform(*p["sbm"]["d_in_range"])
        d_out = rng.uniform(*p["sbm"]["d_out_range"])
        p_in = min(1.0, d_in / max(1, max(sizes) - 1))
        p_out = min(1.0, d_out / max(1, n - max(sizes)))
        probs = [[p_in if i == j else p_out for j in range(b)] for i in range(b)]
        G = nx.stochastic_block_model(sizes, probs, seed=_sub_seed(rng))
    elif family == "rgg":
        radius = math.sqrt(p["rgg"]["avg_degree"] / (math.pi * n))
        G = nx.random_geometric_graph(n, radius, seed=_sub_seed(rng))
    elif family == "ws":
        k_near = int(p["ws"]["k_nearest"])
        k_near = min(k_near, n - 1 - ((n - 1) % 2))  # must be even and < n
        k_near -= k_near % 2
        G = nx.watts_strogatz_graph(n, max(2, k_near), p["ws"]["rewire_p"], seed=_sub_seed(rng))
    else:
        raise ValueError(f"Unknown family {family!r}; choose from {list(FAMILY_IDS)}")

    G = nx.Graph(G)  # drop multigraph/class subtleties
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    n_connect = _make_connected(G, rng)
    return _finalize(G, rng, p["weight_mode"], family, seed, n_connect)


def _finalize(G: nx.Graph, rng: np.random.Generator, weight_mode: str,
              family: str, seed: int | None, n_connect: int) -> nx.Graph:
    if weight_mode == "unit":
        for v in G.nodes:
            G.nodes[v]["weight"] = 1.0
        for u, v in G.edges:
            G[u][v]["weight"] = 1.0
    elif weight_mode == "random":
        for v in sorted(G.nodes):
            G.nodes[v]["weight"] = float(rng.integers(1, 4))
        for u, v in sorted(G.edges):
            G[u][v]["weight"] = float(rng.integers(1, 4))
    else:
        raise ValueError("weight_mode must be 'unit' or 'random'")
    G.graph.update(family=family, seed=seed, n=G.number_of_nodes(), n_connect_edges=n_connect)
    if "partition" in G.graph:  # SBM planted communities -> labels usable for supervised learning
        planted = {}
        for b, block in enumerate(G.graph["partition"]):
            for v in block:
                planted[v] = b
        for v in G.nodes:
            G.nodes[v]["block"] = planted[v]
        G.graph["partition"] = [sorted(s) for s in G.graph["partition"]]
    return G


class GraphSampler:
    """Draws random graphs for one split: family ~ uniform, n ~ uniform integer range."""

    def __init__(self, split: str, families: Sequence[str], size_range: Sequence[int],
                 gcfg: dict | None = None):
        self.split, self.families = split, list(families)
        self.lo, self.hi = int(size_range[0]), int(size_range[1])
        self.gcfg = gcfg

    def __call__(self, rng: np.random.Generator) -> nx.Graph:
        family = self.families[int(rng.integers(0, len(self.families)))]
        n = int(rng.integers(self.lo, self.hi + 1))
        index = int(rng.integers(0, MAX_GRAPHS_PER_CELL))
        return generate_graph(family, n, graph_seed(self.split, family, n, index), self.gcfg)


def graph_set(split: str, family: str, n: int, count: int, gcfg: dict | None = None) -> list[nx.Graph]:
    """A fixed, reproducible evaluation set of ``count`` graphs (count <= 100)."""
    return [generate_graph(family, n, graph_seed(split, family, n, i), gcfg) for i in range(count)]


def perturb_topology(G: nx.Graph, fraction: float, seed: int, mode: str = "both") -> nx.Graph:
    """Robustness test: remove and/or add ``fraction * |E|`` random edges.

    mode: "remove", "add" or "both" (removes AND adds that many). Added edges get weight 1.
    Returns a copy; the input graph is untouched. Connectivity is NOT enforced.
    """
    if mode not in ("remove", "add", "both"):
        raise ValueError("mode must be 'remove', 'add' or 'both'")
    rng = np.random.default_rng(seed)
    H = G.copy()
    n_change = int(round(fraction * H.number_of_edges()))
    if mode in ("remove", "both") and n_change > 0:
        edges = sorted(H.edges())
        pick = rng.choice(len(edges), size=min(n_change, len(edges)), replace=False)
        H.remove_edges_from([edges[i] for i in pick])
    if mode in ("add", "both") and n_change > 0:
        nodes = sorted(H.nodes())
        added, tries = 0, 0
        while added < n_change and tries < 100 * n_change + 1000:
            tries += 1
            u, v = (int(x) for x in rng.choice(nodes, size=2, replace=False))
            if not H.has_edge(u, v):
                H.add_edge(u, v, weight=1.0)
                added += 1
    H.graph["perturbed"] = {"fraction": fraction, "mode": mode, "seed": seed}
    return H


def load_karate() -> nx.Graph:
    """Zachary's karate club (34 nodes), bundled with NetworkX, so no download is needed.
    Unit weights are used (the NetworkX copy stores interaction counts, which we ignore)."""
    G = nx.Graph(nx.karate_club_graph())
    return _finalize(G, np.random.default_rng(0), "unit", "karate", None, 0)
