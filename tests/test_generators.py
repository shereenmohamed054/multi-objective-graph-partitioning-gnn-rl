import networkx as nx
import numpy as np
import pytest

from src.generators import (FAMILY_IDS, GraphSampler, generate_graph, graph_seed, graph_set,
                            load_karate, perturb_topology)

ALL = list(FAMILY_IDS)


@pytest.mark.parametrize("family", ALL)
@pytest.mark.parametrize("n", [20, 75, 200])
def test_basic_properties(family, n):
    G = generate_graph(family, n, seed=3)
    assert G.number_of_nodes() == n
    assert sorted(G.nodes) == list(range(n))
    assert nx.is_connected(G)
    assert nx.number_of_selfloops(G) == 0
    assert all(G.nodes[v]["weight"] == 1.0 for v in G.nodes)
    assert all(d["weight"] == 1.0 for _, _, d in G.edges(data=True))


@pytest.mark.parametrize("family", ALL)
def test_deterministic_given_seed(family):
    a, b = generate_graph(family, 60, 11), generate_graph(family, 60, 11)
    assert sorted(a.edges) == sorted(b.edges)
    c = generate_graph(family, 60, 12)
    assert sorted(a.edges) != sorted(c.edges)


def test_sbm_has_planted_labels():
    G = generate_graph("sbm", 60, 5)
    blocks = {G.nodes[v]["block"] for v in G.nodes}
    assert len(blocks) >= 2 and all("block" in G.nodes[v] for v in G.nodes)


def test_random_weight_mode():
    G = generate_graph("er", 50, 1, {"weight_mode": "random"})
    assert {G.nodes[v]["weight"] for v in G.nodes} <= {1.0, 2.0, 3.0}
    assert {d["weight"] for _, _, d in G.edges(data=True)} <= {1.0, 2.0, 3.0}


def test_split_seeds_are_disjoint():
    seeds = {s: set() for s in ("train", "val", "test")}
    for split in seeds:
        for fam in ALL:
            for n in (50, 75, 100, 200, 500):
                for i in (0, 50, 99):
                    seeds[split].add(graph_seed(split, fam, n, i))
    assert not (seeds["train"] & seeds["val"]) and not (seeds["train"] & seeds["test"]) and not (seeds["val"] & seeds["test"])


def test_seed_is_unique_within_split():
    s = {graph_seed("train", f, n, i) for f in ALL for n in range(50, 101) for i in range(100)}
    assert len(s) == len(ALL) * 51 * 100


def test_graph_seed_validation():
    with pytest.raises(ValueError): graph_seed("train", "er", 50, 100)
    with pytest.raises(ValueError): graph_seed("dev", "er", 50, 0)
    with pytest.raises(ValueError): graph_seed("train", "xx", 50, 0)


def test_sampler_range_and_families():
    s = GraphSampler("train", ["er", "ba", "sbm"], [50, 100])
    rng = np.random.default_rng(0)
    graphs = [s(rng) for _ in range(30)]
    assert all(50 <= g.number_of_nodes() <= 100 for g in graphs)
    assert {g.graph["family"] for g in graphs} <= {"er", "ba", "sbm"}
    assert all(g.graph["seed"] < 1_000_000 for g in graphs)  # train block


def test_graph_set_reproducible_and_split_specific():
    a = graph_set("test", "er", 50, 3)
    b = graph_set("test", "er", 50, 3)
    assert [sorted(g.edges) for g in a] == [sorted(g.edges) for g in b]
    v = graph_set("val", "er", 50, 3)
    assert [sorted(g.edges) for g in a] != [sorted(g.edges) for g in v]


def test_perturb_topology():
    G = generate_graph("er", 80, 2)
    m = G.number_of_edges()
    H = perturb_topology(G, 0.10, seed=1, mode="both")
    assert G.number_of_edges() == m  # input untouched
    assert H.number_of_edges() == m  # removed k, added k
    assert len(set(G.edges) ^ set(H.edges)) > 0
    R = perturb_topology(G, 0.10, seed=1, mode="remove")
    assert R.number_of_edges() == m - round(0.10 * m)
    assert sorted(perturb_topology(G, 0.1, 1).edges) == sorted(H.edges)  # reproducible


def test_karate():
    G = load_karate()
    assert G.number_of_nodes() == 34 and nx.is_connected(G)
