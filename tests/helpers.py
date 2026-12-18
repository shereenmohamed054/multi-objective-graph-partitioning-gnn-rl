"""Shared test helpers."""
import networkx as nx
import numpy as np


def path_graph(n=4, **kw):
    G = nx.path_graph(n)
    for v in G.nodes: G.nodes[v]["weight"] = 1.0
    for u, v in G.edges: G[u][v]["weight"] = 1.0
    return G


def run_random_masked(env, rng, seed=0):
    """Play one episode choosing uniformly among allowed partitions; return (rewards, infos)."""
    env.reset(seed=seed)
    rewards, infos, done = [], [], False
    while not done:
        allowed = np.flatnonzero(env.action_masks())
        _, r, done, _, info = env.step(int(rng.choice(allowed)))
        rewards.append(r); infos.append(info)
    return rewards, infos
