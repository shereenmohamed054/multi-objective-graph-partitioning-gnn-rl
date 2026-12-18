import networkx as nx
import numpy as np
import pytest

from src.baselines import BASELINES, greedy, kernighan_lin, random_balanced, run_baseline, spectral
from src.generators import generate_graph, graph_set
from src.graph_data import GraphData
from src.metrics import evaluate_partition, feasible_mask
from src.partition_env import PartitionEnv
from tests.helpers import path_graph

ALL = list(BASELINES)


def two_cliques(m=8):
    """Two K_m cliques joined by a single bridge: the optimal balanced bisection cuts exactly 1 edge."""
    G = nx.disjoint_union(nx.complete_graph(m), nx.complete_graph(m))
    G.add_edge(m - 1, m)
    for v in G.nodes: G.nodes[v]["weight"] = 1.0
    for u, v in G.edges: G[u][v]["weight"] = 1.0
    return G


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("k", [2, 4])
def test_valid_complete_assignment_and_feasible(name, k):
    for seed, fam in enumerate(["er", "ba", "sbm", "rgg", "ws"]):
        G = generate_graph(fam, 60 + seed, seed)
        gd = GraphData.from_networkx(G)
        a = run_baseline(name, gd, k, 0.1, seed)
        assert a.shape == (gd.n,) and a.min() >= 0 and a.max() < k
        res = evaluate_partition(gd, a, k, 0.1)
        assert res["violations"] == 0, (name, fam)


def test_random_balanced_is_balanced_and_seeded():
    gd = GraphData.from_networkx(generate_graph("er", 51, 0))
    a = random_balanced(gd, 4, 0.1, seed=3)
    loads = np.bincount(a, minlength=4)
    assert loads.max() - loads.min() <= 1
    assert (random_balanced(gd, 4, 0.1, 3) == a).all()
    assert not (random_balanced(gd, 4, 0.1, 4) == a).all()


def test_greedy_deterministic_and_beats_random_on_average():
    graphs = graph_set("val", "sbm", 80, 15) + graph_set("val", "er", 80, 15)
    g_cut, r_cut = [], []
    for G in graphs:
        gd = GraphData.from_networkx(G)
        a = greedy(gd, 2, 0.1)
        assert (a == greedy(gd, 2, 0.1)).all()
        g_cut.append(evaluate_partition(gd, a, 2, 0.1)["cut_ratio"])
        r_cut.append(evaluate_partition(gd, random_balanced(gd, 2, 0.1, 0), 2, 0.1)["cut_ratio"])
    assert np.mean(g_cut) < np.mean(r_cut)


def test_greedy_respects_capacity_even_when_tight():
    gd = GraphData.from_networkx(generate_graph("ba", 50, 1))
    res = evaluate_partition(gd, greedy(gd, 4, 0.0), 4, 0.0)
    assert res["violations"] == 0 and max(res["loads"]) <= 13


def test_greedy_uses_same_mask_rule_as_env():
    G = generate_graph("er", 40, 2)
    env = PartitionEnv(k=3, epsilon=0.05, graph=G)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(40):
        w = env.gd.node_weight[env.order[env.t]]
        assert (env.action_masks() == feasible_mask(env.loads, w, env.capacity).astype(np.int8)).all()
        _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        if done: break


def test_kl_and_spectral_find_the_bridge_cut():
    gd = GraphData.from_networkx(two_cliques())
    for seed in range(5):
        assert evaluate_partition(gd, kernighan_lin(gd, 2, 0.1, seed), 2, 0.1)["cut"] == 1.0
    assert evaluate_partition(gd, spectral(gd, 2, 0.1), 2, 0.1)["cut"] == 1.0


def test_kl_seeded_and_spectral_deterministic():
    gd = GraphData.from_networkx(generate_graph("sbm", 70, 4))
    assert (kernighan_lin(gd, 4, 0.1, 7) == kernighan_lin(gd, 4, 0.1, 7)).all()
    assert (spectral(gd, 4, 0.1) == spectral(gd, 4, 0.1)).all()


def test_kl_beats_random_substantially():
    gd = GraphData.from_networkx(generate_graph("sbm", 80, 5))
    kl = evaluate_partition(gd, kernighan_lin(gd, 2, 0.1, 0), 2, 0.1)["cut_ratio"]
    rnd = evaluate_partition(gd, random_balanced(gd, 2, 0.1, 0), 2, 0.1)["cut_ratio"]
    assert kl < 0.6 * rnd


def test_balanced_bisection_sizes_for_kl_and_spectral():
    gd = GraphData.from_networkx(generate_graph("er", 51, 3))
    for fn in (lambda: kernighan_lin(gd, 2, 0.1, 0), lambda: spectral(gd, 2, 0.1)):
        sizes = sorted(np.bincount(fn(), minlength=2))
        assert sizes == [25, 26]


@pytest.mark.parametrize("fn", [kernighan_lin, spectral])
def test_non_power_of_two_k_not_supported(fn):
    gd = GraphData.from_networkx(path_graph(12))
    with pytest.raises(NotImplementedError):
        fn(gd, 3, 0.1, 0)


def test_weighted_nodes_do_not_crash():
    G = generate_graph("er", 40, 1, {"weight_mode": "random"})
    gd = GraphData.from_networkx(G)
    for name in ALL:
        a = run_baseline(name, gd, 2, 0.1, 0)
        assert a.min() >= 0 and a.max() < 2   # may violate capacity (KL/spectral ignore node weights); metrics report it


def test_unknown_baseline_raises():
    with pytest.raises(ValueError):
        run_baseline("metis", GraphData.from_networkx(path_graph(4)), 2, 0.1)
